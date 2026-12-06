//! Private, versioned session snapshots. An OS file lock permits one live writer.
use std::{
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    time::SystemTime,
};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::peer::{Error, Result};

const VERSION: u32 = 1;
const HEADER_LIMIT: usize = 32 * 1024;
pub(super) const ARCHIVE_LIMIT: usize = 16 * 1024 * 1024;
const PAGE: usize = 50;

#[derive(Clone)]
pub(super) struct Store(PathBuf);

pub(super) struct Lease {
    path: PathBuf,
    _lock: File,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct Header {
    version: u32,
    pub cwd: PathBuf,
    pub model: String,
    pub mode: String,
    pub title: String,
    pub updated_at: String,
}

#[derive(Default, Debug, Serialize, Deserialize)]
pub(super) struct Conversation {
    pub history: Vec<Value>,
    pub kept_from: usize,
    pub summary: String,
    #[serde(skip)]
    pub last_tokens: usize,
    #[serde(skip)]
    archive_bytes: usize,
}

impl Conversation {
    pub fn push(&mut self, message: Value) {
        self.archive_bytes += message.to_string().len() + 1;
        self.history.push(message);
    }
    pub fn bytes(&self) -> usize {
        self.archive_bytes
    }
    /// A process may die after an approved action starts and before its result is recorded.
    /// Repair the transcript without guessing the outcome or executing the action again.
    fn repair(&mut self) {
        let mut pending = Vec::new();
        for message in self
            .history
            .iter()
            .rev()
            .take_while(|m| m["role"] != "user")
        {
            if let Some(calls) = message["tool_calls"].as_array() {
                pending.extend(calls.iter().filter_map(|call| {
                    let id = call["id"].as_str()?;
                    (!self
                        .history
                        .iter()
                        .rev()
                        .take_while(|m| m["role"] != "user")
                        .any(|m| m["role"] == "tool" && m["tool_call_id"] == id))
                    .then(|| id.to_owned())
                }));
                break;
            }
        }
        for id in pending {
            self.push(json!({"role":"tool","tool_call_id":id,
                "content":"Interrupted before a result was saved. Check the workspace before retrying; the action may have run.",
                "lma_status":"failed"}));
        }
    }
}

impl Store {
    pub fn new(root: PathBuf) -> Result<Self> {
        if !root.is_absolute() {
            return Err(Error::invalid(
                "LMA_ACP_SESSION_DIR must be an absolute path",
            ));
        }
        Ok(Self(root))
    }
    fn mkdir(&self) -> Result<()> {
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(&self.0)?;
        let meta = fs::symlink_metadata(&self.0)?;
        if !meta.is_dir() {
            return Err(Error::invalid(
                "ACP session directory must be a real directory",
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if meta.permissions().mode() & 0o077 != 0 {
                return Err(Error::invalid(
                    "ACP session directory must be private (chmod 700)",
                ));
            }
        }
        Ok(())
    }
    pub fn id() -> String {
        // Process, clock and counter distinguish concurrently created local sessions.
        // IDs are only persisted when the session receives its first prompt.
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let now = SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default();
        format!(
            "lma-{:x}-{:x}-{:x}",
            now.as_nanos(),
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        )
    }
    fn path(&self, id: &str) -> Result<PathBuf> {
        if !id.starts_with("lma-")
            || id.len() > 96
            || !id
                .bytes()
                .all(|b| b.is_ascii_hexdigit() || matches!(b, b'l' | b'm' | b'-'))
        {
            return Err(Error::invalid("Invalid LMA session ID"));
        }
        Ok(self.0.join(format!("{id}.jsonl")))
    }
    pub fn acquire(&self, id: &str) -> Result<Lease> {
        let path = self.path(id)?;
        self.mkdir()?;
        let lock_path = self.0.join(format!("{id}.lock"));
        if fs::symlink_metadata(&lock_path).is_ok_and(|m| !m.is_file()) {
            return Err(Error::invalid("Invalid ACP session lock file"));
        }
        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true).truncate(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let lock = options.open(lock_path)?;
        lock.try_lock().map_err(|e| match e {
            std::fs::TryLockError::WouldBlock => {
                Error::invalid("Session is already open in another agent process")
            }
            std::fs::TryLockError::Error(e) => e.into(),
        })?;
        Ok(Lease { path, _lock: lock })
    }
    pub fn load(&self, id: &str, cwd: &Path) -> Result<(Header, Conversation, Lease)> {
        let path = self.path(id)?;
        if !path.is_file() {
            return Err(Error::invalid("Unknown saved session"));
        }
        let lease = self.acquire(id)?;
        let mut reader = reader(&lease.path)?;
        let header = header(&mut reader)?;
        if header.cwd != cwd {
            return Err(Error::invalid("Session belongs to a different workspace"));
        }
        let mut bytes = Vec::new();
        reader
            .take((ARCHIVE_LIMIT + 1) as u64)
            .read_to_end(&mut bytes)?;
        if bytes.len() > ARCHIVE_LIMIT {
            return Err(Error::invalid(
                "Saved conversation exceeds its archive limit",
            ));
        }
        let mut conversation: Conversation = serde_json::from_slice(&bytes)
            .map_err(|_| Error::invalid("Saved conversation is invalid"))?;
        if conversation.kept_from > conversation.history.len()
            || conversation
                .history
                .get(conversation.kept_from)
                .is_some_and(|m| m["role"] == "tool")
        {
            return Err(Error::invalid("Saved context boundary is invalid"));
        }
        conversation.archive_bytes = conversation
            .history
            .iter()
            .map(|m| m.to_string().len() + 1)
            .sum();
        conversation.repair();
        Ok((header, conversation, lease))
    }
    pub fn list(&self, cwd: Option<&Path>, cursor: Option<&str>) -> Result<Value> {
        let mut entries = Vec::new();
        let files = match fs::read_dir(&self.0) {
            Ok(files) => files,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(json!({"sessions":[]}));
            }
            Err(e) => return Err(e.into()),
        };
        for entry in files {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("jsonl") {
                continue;
            }
            let Some(id) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            if self.path(id).is_err() {
                continue;
            }
            let Ok(info) = reader(&path).and_then(|mut r| header(&mut r)) else {
                continue;
            };
            if cwd.is_some_and(|cwd| info.cwd != cwd) {
                continue;
            }
            let key = format!("{}/{}", info.updated_at, id);
            if cursor.is_some_and(|cursor| key.as_str() >= cursor) {
                continue;
            }
            entries.push((key, json!({"sessionId":id,"cwd":info.cwd,"title":info.title,"updatedAt":info.updated_at})));
        }
        entries.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        let next = (entries.len() > PAGE).then(|| entries[PAGE - 1].0.clone());
        let sessions: Vec<_> = entries
            .into_iter()
            .take(PAGE)
            .map(|(_, info)| info)
            .collect();
        Ok(json!({"sessions":sessions,"nextCursor":next}))
    }
}

impl Header {
    pub fn new(cwd: &Path, model: String, mode: String, title: &str) -> Self {
        Self {
            version: VERSION,
            cwd: cwd.into(),
            model,
            mode,
            title: title.into(),
            updated_at: super::super::ollama::timestamp(SystemTime::now()),
        }
    }
}

impl Lease {
    pub fn save(&self, info: &Header, conversation: &Conversation) -> Result<()> {
        let parent = self.path.parent().unwrap();
        let mut file = tempfile::NamedTempFile::new_in(parent)?;
        serde_json::to_writer(&mut file, info).map_err(|e| Error::internal(e.to_string()))?;
        file.write_all(b"\n")?;
        let header_bytes = file.as_file().metadata()?.len();
        if header_bytes > HEADER_LIMIT as u64 {
            return Err(Error::invalid("Saved session header exceeds its limit"));
        }
        serde_json::to_writer(&mut file, conversation)
            .map_err(|e| Error::internal(e.to_string()))?;
        if file.as_file().metadata()?.len() - header_bytes > ARCHIVE_LIMIT as u64 {
            return Err(Error::invalid(
                "Saved conversation reached its archive limit",
            ));
        }
        file.as_file().sync_all()?;
        file.persist(&self.path)
            .map_err(|e| Error::internal(e.error.to_string()))?;
        #[cfg(unix)]
        File::open(parent)?.sync_all()?;
        Ok(())
    }
}

fn reader(path: &Path) -> Result<BufReader<File>> {
    if !fs::symlink_metadata(path)?.is_file() {
        return Err(Error::invalid("Invalid saved session file"));
    }
    Ok(BufReader::new(File::open(path)?))
}

fn header(reader: &mut BufReader<File>) -> Result<Header> {
    let mut line = Vec::new();
    reader
        .take(HEADER_LIMIT as u64)
        .read_until(b'\n', &mut line)?;
    if !line.ends_with(b"\n") {
        return Err(Error::invalid("Saved session header is invalid"));
    }
    let header: Header = serde_json::from_slice(&line)
        .map_err(|_| Error::invalid("Saved session header is invalid"))?;
    if header.version != VERSION {
        return Err(Error::invalid("Unsupported saved session version"));
    }
    Ok(header)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writer_rejects_headers_and_escaped_bodies_the_reader_cannot_restore() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::new(dir.path().join("sessions")).unwrap();
        let cwd = dir.path().canonicalize().unwrap();
        let id = Store::id();
        let lease = store.acquire(&id).unwrap();
        let info = Header::new(&cwd, "model".into(), "plan".into(), "First snapshot");
        let mut conversation = Conversation::default();
        conversation.push(json!({"role":"user","content":"Preserve this"}));
        lease.save(&info, &conversation).unwrap();

        let mut oversized_header = info.clone();
        oversized_header.title = "x".repeat(HEADER_LIMIT);
        assert!(lease.save(&oversized_header, &conversation).is_err());
        conversation.summary = "\u{1}".repeat(ARCHIVE_LIMIT / 6 + 1);
        assert!(lease.save(&info, &conversation).is_err());
        drop(lease);

        let (header, restored, _) = store.load(&id, &cwd).unwrap();
        assert_eq!(header.title, info.title);
        assert!(restored.summary.is_empty());
        assert_eq!(restored.history[0]["content"], "Preserve this");
    }

    #[test]
    fn locked_checkpoint_recovers_an_unfinished_tool_without_rerunning_it() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::new(dir.path().join("sessions")).unwrap();
        let cwd = dir.path().canonicalize().unwrap();
        let id = Store::id();
        let lease = store.acquire(&id).unwrap();
        assert!(store.acquire(&id).is_err());
        assert!(store.acquire("lma-../../outside").is_err());
        let mut conversation = Conversation::default();
        conversation.push(json!({"role":"user","content":"Example goal"}));
        conversation.push(json!({"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function","function":{"name":"edit_file","arguments":"{}"}}]}));
        let info = Header::new(&cwd, "model".into(), "plan".into(), "Example");
        lease.save(&info, &conversation).unwrap();
        assert!(store.load(&id, &cwd).is_err());
        drop(lease);
        assert!(store.load(&id, &cwd.join("different")).is_err());
        let (restored, contents, _) = store.load(&id, &cwd).unwrap();
        assert_eq!(restored.mode, "plan");
        assert_eq!(contents.history[2]["tool_call_id"], "call_1");
        assert!(
            contents.history[2]["content"]
                .as_str()
                .unwrap()
                .contains("may have run")
        );
    }
}
