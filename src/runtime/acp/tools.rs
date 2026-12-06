//! Coding tools belong to ACP mode only. HTTP inference never executes tools.
use super::{
    Session,
    peer::{Error, Peer, Result, check_cancel, text},
};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    process::Stdio,
};
use tokio::{io::AsyncReadExt, sync::watch};

const FILE_LIMIT: usize = 128 * 1024;
const OUTPUT_LIMIT: usize = 64 * 1024;

pub(super) fn definitions(plan: bool, mcp: bool) -> Vec<Value> {
    fn tool(name: &str, description: &str, properties: Value, required: &[&str]) -> Value {
        json!({"type":"function","function":{"name":name,"description":description,
            "parameters":{"type":"object","properties":properties,"required":required,"additionalProperties":false}}})
    }
    let mut result = vec![
        tool(
            "read_file",
            "Read a UTF-8 file within the workspace, at most 128 KiB.",
            json!({"path":{"type":"string"}}),
            &["path"],
        ),
        tool(
            "list_files",
            "List one workspace directory; paths are relative to the workspace.",
            json!({"path":{"type":"string"}}),
            &["path"],
        ),
        tool(
            "read_lines",
            "Read a page of UTF-8 text by 1-based line number. Use to inspect a large file or continue a truncated read. Up to 120 lines and 8 KiB per page.",
            json!({"path":{"type":"string"},"start_line":{"type":"integer","minimum":1},"line_count":{"type":"integer","minimum":1,"maximum":120}}),
            &["path", "start_line", "line_count"],
        ),
        tool(
            "search_text",
            "Search workspace source for a literal string. Returns relative paths, 1-based line numbers and matching lines. Scope path to a file or directory.",
            json!({"path":{"type":"string"},"query":{"type":"string"}}),
            &["path", "query"],
        ),
    ];
    if !plan {
        result.push(tool("edit_file","Replace exactly one occurrence of old_text with new_text. Inspect first. Empty old_text creates a NEW file only; existing files are never overwritten in that case.",
            json!({"path":{"type":"string"},"old_text":{"type":"string"},"new_text":{"type":"string"}}), &["path","old_text","new_text"]));
        result.push(tool("run_command","Run a shell command in the workspace after client permission. Commands have a 60 second limit and bounded output. Shell execution is not sandboxed.",
            json!({"command":{"type":"string"}}), &["command"]));
    }
    if mcp {
        result.push(tool("mcp_list","Inspect configured MCP tool descriptions and input schemas. Use query to filter by name or description.",json!({"query":{"type":"string"}}), &["query"]));
        if !plan {
            result.push(tool("mcp_call","Call a discovered MCP tool after client permission. arguments_json is a JSON-encoded object matching the tool's inputSchema.",
            json!({"server":{"type":"string"},"tool":{"type":"string"},"arguments_json":{"type":"string"}}), &["server","tool","arguments_json"]));
        }
    }
    result
}

pub(super) async fn execute(
    session: &Session,
    session_id: &str,
    call: &Value,
    peer: &Peer,
    cancel: &mut watch::Receiver<bool>,
) -> Result<String> {
    check_cancel(cancel)?;
    let id = text(call, "id")?;
    let function = &call["function"];
    let name = text(function, "name")?;
    let args: Value = serde_json::from_str(text(function, "arguments")?)
        .map_err(|_| Error::invalid("Invalid tool arguments"))?;
    if !args.is_object() {
        return Err(Error::invalid("Tool arguments must be an object"));
    }
    let kind = match name {
        "read_file" | "read_lines" => "read",
        "list_files" | "search_text" | "mcp_list" => "search",
        "edit_file" => "edit",
        "run_command" => "execute",
        "mcp_call" => "other",
        _ => return Err(Error::invalid("Unknown tool")),
    };
    let changing = matches!(name, "edit_file" | "run_command" | "mcp_call");
    let mut update = json!({"sessionUpdate":"tool_call","toolCallId":id,"name":name,"title":name,"kind":kind,"status":"pending","rawInput":args});
    if let Some(path) = args["path"].as_str() {
        let path = scoped(&session.cwd, path, name == "edit_file")?;
        update["title"] = json!(format!(
            "{name}: {}",
            path.strip_prefix(&session.cwd).unwrap_or(&path).display()
        ));
        update["locations"] = json!([{"path":path}]);
    }
    peer.update(session_id, update.clone())?;
    let result = async {
        if changing {
            if session.plan() { return Err(Error::invalid("Plan mode does not allow this tool")); }
            let mut tool_call = update.clone(); tool_call.as_object_mut().unwrap().remove("sessionUpdate");
            let decision = peer.request("session/request_permission",json!({"sessionId":session_id,"toolCall":tool_call,
                "options":[{"optionId":"allow-once","name":"Allow once","kind":"allow_once"},{"optionId":"reject-once","name":"Reject","kind":"reject_once"}]}),cancel).await?;
            check_cancel(cancel)?;
            if decision["outcome"]["outcome"] != "selected" || decision["outcome"]["optionId"] != "allow-once" {
                return Err(Error::invalid("Permission denied; action was not executed"));
            }
            if session.plan() { return Err(Error::invalid("Mode changed to Plan; action was not executed")); }
        }
        peer.update(session_id,json!({"sessionUpdate":"tool_call_update","toolCallId":id,"status":"in_progress"}))?;
        match name {
            "run_command" => command(&session.cwd,text(&args,"command")?,cancel).await,
            "mcp_list" => session.mcp().list(text(&args,"query")?,cancel).await,
            "mcp_call" => {
                let arguments = serde_json::from_str(text(&args,"arguments_json")?).map_err(|_| Error::invalid("arguments_json must encode a JSON object"))?;
                session.mcp().call(text(&args,"server")?,text(&args,"tool")?,arguments,cancel).await
            }
            _ => {
                check_cancel(cancel)?;
                let cwd = session.cwd.clone(); let name = name.to_owned(); let args = args.clone();
                tokio::task::spawn_blocking(move || file_tool(&cwd,&name,&args)).await.map_err(|e| Error::internal(e.to_string()))?
            }
        }
    }.await;
    let (status, output) = match &result {
        Ok(text) => ("completed", text.clone()),
        Err(e) => ("failed", e.message.clone()),
    };
    let content = vec![
        json!({"type":"content","content":{"type":"text","text":bounded(output,OUTPUT_LIMIT)}}),
    ];
    peer.update(session_id,json!({"sessionUpdate":"tool_call_update","toolCallId":id,"status":status,"content":content}))?;
    result
}

fn scoped(root: &Path, name: &str, creating: bool) -> Result<PathBuf> {
    if name.is_empty() || name.contains('\0') {
        return Err(Error::invalid("File path is empty or contains NUL"));
    }
    let path = if Path::new(name).is_absolute() {
        PathBuf::from(name)
    } else {
        root.join(name)
    };
    let resolved = if creating && !path.exists() {
        let parent = path
            .parent()
            .ok_or_else(|| Error::invalid("Invalid file path"))?
            .canonicalize()?;
        parent.join(
            path.file_name()
                .ok_or_else(|| Error::invalid("Invalid file name"))?,
        )
    } else {
        path.canonicalize()?
    };
    if !resolved.starts_with(root) {
        return Err(Error::invalid(
            "File tools are restricted to the session workspace",
        ));
    }
    Ok(resolved)
}
fn read_file(path: &Path) -> Result<String> {
    use std::io::Read;
    if !path.metadata()?.is_file() {
        return Err(Error::invalid("Expected a regular file"));
    }
    let file = std::fs::File::open(path)?;
    let mut bytes = Vec::new();
    file.take((FILE_LIMIT + 1) as u64).read_to_end(&mut bytes)?;
    if bytes.len() > FILE_LIMIT {
        return Err(Error::invalid("File exceeds 128 KiB"));
    }
    String::from_utf8(bytes).map_err(|_| Error::invalid("File is not UTF-8 text"))
}
fn file_tool(root: &Path, name: &str, args: &Value) -> Result<String> {
    let path = scoped(root, text(args, "path")?, name == "edit_file")?;
    match name {
        "read_file" => read_file(&path),
        "read_lines" => read_lines(
            &path,
            args["start_line"]
                .as_u64()
                .filter(|n| (1..=1_000_000).contains(n))
                .ok_or_else(|| Error::invalid("start_line must be between 1 and 1000000"))?
                as usize,
            args["line_count"]
                .as_u64()
                .filter(|n| (1..=120).contains(n))
                .ok_or_else(|| Error::invalid("line_count must be between 1 and 120"))?
                as usize,
        ),
        "search_text" => search_text(root, &path, text(args, "query")?),
        "list_files" => {
            let mut entries = Vec::new();
            for entry in std::fs::read_dir(&path)?.take(513) {
                let entry = entry?;
                entries.push(format!(
                    "{}{}",
                    entry.file_name().to_string_lossy(),
                    if entry.file_type()?.is_dir() { "/" } else { "" }
                ));
            }
            entries.sort();
            if entries.len() > 512 {
                entries.truncate(512);
                entries.push("[directory truncated]".into());
            }
            Ok(bounded(entries.join("\n"), OUTPUT_LIMIT))
        }
        "edit_file" => {
            use std::io::Write;
            let old = text(args, "old_text")?;
            let new = text(args, "new_text")?;
            if new.len() > FILE_LIMIT {
                return Err(Error::invalid("Edit exceeds 128 KiB"));
            }
            if old.is_empty() {
                let mut file = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&path)?;
                file.write_all(new.as_bytes())?;
                file.sync_all()?;
            } else {
                let contents = read_file(&path)?;
                if contents.matches(old).count() != 1 {
                    return Err(Error::invalid(
                        "old_text must match exactly once; read the file and retry",
                    ));
                }
                let replacement = contents.replacen(old, new, 1);
                if replacement.len() > FILE_LIMIT {
                    return Err(Error::invalid("Resulting file exceeds 128 KiB"));
                }
                let mut temporary = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
                temporary
                    .as_file()
                    .set_permissions(std::fs::metadata(&path)?.permissions())?;
                temporary.write_all(replacement.as_bytes())?;
                temporary.as_file().sync_all()?;
                if read_file(&path)? != contents {
                    return Err(Error::invalid("File changed during edit; read it again"));
                }
                temporary
                    .persist(&path)
                    .map_err(|e| Error::internal(e.error.to_string()))?;
            }
            Ok("Edit applied".into())
        }
        _ => Err(Error::invalid("Unknown file tool")),
    }
}
fn read_lines(path: &Path, start: usize, count: usize) -> Result<String> {
    use std::io::{BufRead, BufReader, Read};
    if !path.metadata()?.is_file() {
        return Err(Error::invalid("Expected a regular file"));
    }
    const SCAN: u64 = 8 * 1024 * 1024;
    let mut input = BufReader::new(std::fs::File::open(path)?.take(SCAN + 1));
    let mut line = Vec::new();
    let mut output = String::new();
    let mut next = start;
    for index in 1..start.saturating_add(count) {
        line.clear();
        let count = input.read_until(b'\n', &mut line)?;
        if input.get_ref().limit() == 0 {
            return Err(Error::invalid(
                "Requested lines exceed the 8 MiB scan budget",
            ));
        }
        if count == 0 {
            return Ok(format!("{output}End of file"));
        }
        if index < start {
            continue;
        }
        let body =
            std::str::from_utf8(&line).map_err(|_| Error::invalid("File is not UTF-8 text"))?;
        let entry = format!(
            "{index}: {}",
            bounded(body.trim_end_matches(['\r', '\n']).into(), 2048)
        );
        if output.len() + entry.len() > 7900 {
            break;
        }
        output.push_str(&entry);
        output.push('\n');
        next = index + 1;
    }
    Ok(format!("{output}Next line: {next}"))
}

fn search_text(root: &Path, start: &Path, query: &str) -> Result<String> {
    if query.is_empty() || query.len() > 256 || query.contains(['\r', '\n']) {
        return Err(Error::invalid(
            "Search query must be one line of 1–256 bytes",
        ));
    }
    let mut candidates = vec![start.to_owned()];
    let mut visited = 0usize;
    let mut remaining = 8 * 1024 * 1024usize;
    let mut output = String::new();
    let mut hits = 0;
    let mut truncated = false;
    while let Some(path) = candidates.pop() {
        visited += 1;
        if visited > 4096 || remaining == 0 {
            truncated = true;
            break;
        }
        let Ok(metadata) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if metadata.is_dir() {
            let Ok(entries) = std::fs::read_dir(&path) else {
                continue;
            };
            let mut children = Vec::new();
            for entry in entries.take(4097).flatten() {
                if matches!(
                    entry.file_name().to_str(),
                    Some(".git" | ".hg" | ".svn" | "target" | "node_modules" | ".venv")
                ) {
                    continue;
                }
                if candidates.len() + children.len() >= 4096 {
                    truncated = true;
                    break;
                }
                children.push(entry.path());
            }
            children.sort_unstable_by(|a, b| b.cmp(a));
            candidates.extend(children);
        } else if metadata.is_file() && metadata.len() <= FILE_LIMIT as u64 {
            if metadata.len() as usize > remaining {
                truncated = true;
                break;
            }
            remaining -= metadata.len() as usize;
            let Ok(contents) = read_file(&path) else {
                continue;
            };
            if contents.as_bytes().contains(&0) {
                continue;
            }
            let relative = path.strip_prefix(root).unwrap_or(&path).display();
            for (i, line) in contents.lines().enumerate() {
                if let Some(offset) = line.find(query) {
                    let mut start = offset.saturating_sub(160);
                    while !line.is_char_boundary(start) {
                        start += 1;
                    }
                    let entry = format!(
                        "{relative}:{}: {}\n",
                        i + 1,
                        bounded(line[start..].into(), 400)
                    );
                    if hits == 60 || output.len() + entry.len() > 7900 {
                        output.push_str("[more matches omitted]");
                        return Ok(output);
                    }
                    output.push_str(&entry);
                    hits += 1;
                }
            }
        }
    }
    if hits == 0 {
        output.push_str("No matches found.");
    }
    if truncated {
        output.push_str("\n[search budget reached; use a narrower path]");
    }
    Ok(output)
}

pub(super) fn bounded(mut value: String, limit: usize) -> String {
    if value.len() > limit {
        let mut end = limit.saturating_sub(32);
        while !value.is_char_boundary(end) {
            end -= 1;
        }
        value.truncate(end);
        value.push_str("\n[output truncated]");
    }
    value
}
async fn capture(mut reader: impl tokio::io::AsyncRead + Unpin) -> std::io::Result<Vec<u8>> {
    let mut stored = Vec::new();
    let mut buffer = [0; 8192];
    loop {
        let n = reader.read(&mut buffer).await?;
        if n == 0 {
            break;
        }
        let take = n.min((OUTPUT_LIMIT + 1usize).saturating_sub(stored.len()));
        stored.extend_from_slice(&buffer[..take]);
    }
    Ok(stored)
}
async fn command(cwd: &Path, command: &str, cancel: &mut watch::Receiver<bool>) -> Result<String> {
    if command.len() > 16 * 1024 {
        return Err(Error::invalid("Command exceeds 16 KiB"));
    }
    check_cancel(cancel)?;
    #[cfg(unix)]
    let mut process = {
        let mut c = tokio::process::Command::new("/bin/sh");
        c.args(["-c", command]);
        c
    };
    #[cfg(not(unix))]
    let mut process = {
        let mut c = tokio::process::Command::new("cmd.exe");
        c.args(["/D", "/S", "/C", command]);
        c
    };
    process
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    ProcessGroup::configure(&mut process);
    let mut child = process.spawn()?;
    let group = ProcessGroup::new(child.id());
    let mut stdout = tokio::spawn(capture(child.stdout.take().unwrap()));
    let mut stderr = tokio::spawn(capture(child.stderr.take().unwrap()));
    let result = tokio::select! { biased;
        _ = cancel.changed() => Err(Error::cancelled()),
        result = tokio::time::timeout(std::time::Duration::from_secs(60),child.wait()) => {
            result.map_err(|_| Error::internal("Command timed out")).and_then(|status| status.map_err(Error::from))
        }
    };
    drop(group); // Also stop descendants retaining pipe handles after their parent exits.
    let status = match result {
        Ok(status) => status,
        Err(error) => {
            stdout.abort();
            stderr.abort();
            let _ = child.kill().await;
            return Err(error);
        }
    };
    let (out, err) = match tokio::time::timeout(std::time::Duration::from_secs(2), async {
        tokio::join!(&mut stdout, &mut stderr)
    })
    .await
    {
        Ok(pipes) => pipes,
        Err(_) => {
            // A descendant outside the owned process group may still have an
            // inherited writer. Never wait for that process to close its pipes.
            stdout.abort();
            stderr.abort();
            return Err(Error::internal(format!("{status}; command output pipes did not close")));
        }
    };
    let out = out.map_err(|e| Error::internal(e.to_string()))??;
    let err = err.map_err(|e| Error::internal(e.to_string()))??;
    let header = format!("{status}\nstdout:\n");
    let separator = "\nstderr:\n";
    let available = OUTPUT_LIMIT - header.len() - separator.len();
    let err = String::from_utf8_lossy(&err);
    let out = bounded(
        String::from_utf8_lossy(&out).into_owned(),
        available - err.len().min(available / 2),
    );
    let err = bounded(err.into_owned(), available - out.len());
    let output = format!("{header}{out}{separator}{err}");
    if status.success() {
        Ok(output)
    } else {
        Err(Error::internal(output))
    }
}

/// Every owned subprocess gets its own group; cancellation never signals the client.
pub(super) struct ProcessGroup(Option<u32>);
impl ProcessGroup {
    pub fn configure(command: &mut tokio::process::Command) {
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.as_std_mut().process_group(0);
        }
        #[cfg(not(unix))]
        let _ = command;
    }
    pub fn new(id: Option<u32>) -> Self {
        Self(id)
    }
    pub fn terminate(&mut self) {
        #[cfg(unix)]
        if let Some(id) = self.0.take() {
            unsafe extern "C" {
                fn kill(pid: i32, signal: i32) -> i32;
            }
            // Only signal the process group created for this owned subprocess.
            unsafe {
                kill(-(id as i32), 9);
            }
        }
    }
}
impl Drop for ProcessGroup {
    fn drop(&mut self) {
        self.terminate();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn edits_require_a_unique_match_and_cannot_create_over_existing_files() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::write(root.join("sample"), "same same").unwrap();
        for old in ["same", "", "missing"] {
            assert!(
                file_tool(
                    &root,
                    "edit_file",
                    &json!({"path":"sample","old_text":old,"new_text":"changed"})
                )
                .is_err()
            );
            assert_eq!(
                std::fs::read_to_string(root.join("sample")).unwrap(),
                "same same"
            );
        }
        file_tool(
            &root,
            "edit_file",
            &json!({"path":"sample","old_text":"same same","new_text":"changed"}),
        )
        .unwrap();
        assert_eq!(
            file_tool(&root, "read_file", &json!({"path":"sample"})).unwrap(),
            "changed"
        );
        file_tool(
            &root,
            "edit_file",
            &json!({"path":"created","old_text":"","new_text":"new"}),
        )
        .unwrap();
        assert!(scoped(&root, "../outside", true).is_err());
    }
    #[tokio::test]
    #[cfg(unix)]
    async fn cancellation_kills_commands_and_their_descendants() {
        let directory = tempfile::tempdir().unwrap();
        let (tx, mut cancel) = watch::channel(false);
        let cwd = directory.path().to_owned();
        let task = tokio::spawn(async move {
            command(&cwd, "sleep 2; printf bad > should-not-exist", &mut cancel).await
        });
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        tx.send(true).unwrap();
        let result = tokio::time::timeout(std::time::Duration::from_secs(2), task)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(result.unwrap_err().code, -32800);
        assert!(!directory.path().join("should-not-exist").exists());
    }
    #[tokio::test]
    #[cfg(unix)]
    async fn failed_commands_keep_diagnostics_after_verbose_stdout() {
        let dir = tempfile::tempdir().unwrap();
        let (_tx, mut cancel) = watch::channel(false);
        let error = command(
            dir.path(),
            "i=0; while [ $i -lt 10000 ]; do printf 'abcdefghij'; i=$((i+1)); done; printf 'build failed' >&2; exit 7",
            &mut cancel,
        )
        .await
        .unwrap_err();
        assert!(error.message.starts_with("exit status: 7"));
        assert!(error.message.contains("[output truncated]"));
        assert!(error.message.ends_with("\nstderr:\nbuild failed"));
        assert!(error.message.len() <= OUTPUT_LIMIT);
    }
    #[tokio::test]
    #[cfg(unix)]
    async fn commands_drain_output_without_unbounded_capture() {
        let dir = tempfile::tempdir().unwrap();
        let (_tx, mut cancel) = watch::channel(false);
        let result = command(
            dir.path(),
            "i=0; while [ $i -lt 10000 ]; do printf 'abcdefghij'; i=$((i+1)); done",
            &mut cancel,
        )
        .await
        .unwrap();
        assert!(result.len() <= OUTPUT_LIMIT);
        assert!(result.contains("[output truncated]"));
    }
    #[test]
    fn truncation_preserves_utf8() {
        assert!(bounded("🌎".repeat(100), 101).len() <= 101);
    }
}

#[cfg(test)]
mod workspace_tests {
    use super::*;
    #[test]
    fn inspection_supports_paged_reads_and_search_without_traversing_builds() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let file = root.join("source.rs");
        std::fs::write(&file, "zero\none\nneedle here\nlast\n").unwrap();
        assert_eq!(
            read_lines(&file, 2, 2).unwrap(),
            "2: one\n3: needle here\nNext line: 4"
        );
        std::fs::create_dir(root.join("target")).unwrap();
        std::fs::write(root.join("target/build.log"), "needle build").unwrap();
        assert_eq!(
            search_text(&root, &root, "needle").unwrap(),
            "source.rs:3: needle here\n"
        );
    }
}
