//! Stdio MCP servers supplied by the ACP client. No implicit server discovery.
use super::{
    peer::{Error, RECORD_LIMIT, Result, text},
    tools::ProcessGroup,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    process::Stdio,
    sync::Arc,
};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout},
    sync::{Mutex, watch},
};

#[derive(Default)]
pub(super) struct Servers(BTreeMap<String, Arc<Server>>);
struct Server {
    cwd: PathBuf,
    command: String,
    args: Vec<String>,
    env: Vec<(String, String)>,
    connection: Mutex<Option<Connection>>,
}
struct Connection {
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    child: Child,
    group: ProcessGroup,
    next: u64,
    tools: Vec<Value>,
}
impl Servers {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn configure(servers: Option<&Value>, cwd: &Path) -> Result<Self> {
        let Some(servers) = servers.filter(|value| !value.is_null()) else {
            return Ok(Self::default());
        };
        let servers = servers
            .as_array()
            .ok_or_else(|| Error::invalid("mcpServers must be an array"))?;
        if servers.len() > 32 {
            return Err(Error::invalid("At most 32 MCP servers are supported"));
        }
        let mut result = Self::default();
        for server in servers {
            if server.get("type").is_some_and(|t| t != "stdio") {
                // The ACP client may include transports this agent did not advertise.
                continue;
            }
            let name = text(server, "name")?.to_owned();
            if name.is_empty() || name.len() > 128 || result.0.contains_key(&name) {
                return Err(Error::invalid(
                    "MCP server names must be unique and nonempty",
                ));
            }
            let command = text(server, "command")?.to_owned();
            let args = server["args"]
                .as_array()
                .ok_or_else(|| Error::invalid("MCP args must be an array"))?
                .iter()
                .map(|arg| {
                    arg.as_str()
                        .filter(|s| !s.contains('\0'))
                        .map(str::to_owned)
                        .ok_or_else(|| Error::invalid("MCP arguments must be strings without NUL"))
                })
                .collect::<Result<Vec<_>>>()?;
            let env = server["env"]
                .as_array()
                .ok_or_else(|| Error::invalid("MCP env must be an array"))?
                .iter()
                .map(|entry| {
                    Ok((
                        text(entry, "name")?.to_owned(),
                        text(entry, "value")?.to_owned(),
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            result.0.insert(
                name,
                Arc::new(Server {
                    cwd: cwd.to_owned(),
                    command,
                    args,
                    env,
                    connection: Mutex::new(None),
                }),
            );
        }
        Ok(result)
    }
    pub(super) fn keep_unchanged_connections(&mut self, previous: &Self) {
        for (name, server) in &mut self.0 {
            if let Some(old) = previous.0.get(name)
                && old.cwd == server.cwd
                && old.command == server.command
                && old.args == server.args
                && old.env == server.env
            {
                *server = old.clone();
            }
        }
    }
    pub async fn list(&self, query: &str, cancel: &mut watch::Receiver<bool>) -> Result<String> {
        let mut found = Vec::new();
        let mut total = 0;
        let mut errors = Vec::new();
        let query = query.to_lowercase();
        for (name, server) in &self.0 {
            let mut slot = server.connection.lock().await;
            let connection = match server.ensure(name, &mut slot, cancel).await {
                Ok(connection) => connection,
                Err(e) if e.code == -32800 => return Err(e),
                Err(e) => {
                    errors.push(json!({"server":name,"error":e.message}));
                    continue;
                }
            };
            for tool in &connection.tools {
                if query.is_empty()
                    || format!("{name} {} {}", tool["name"], tool["description"])
                        .to_lowercase()
                        .contains(&query)
                {
                    total += 1;
                    if found.len() < 16 {
                        found.push(json!({"server":name,"tool":tool}));
                    }
                }
            }
        }
        Ok(super::tools::bounded(json!({"matches":total,"tools":found,"errors":errors,"note":"Filter with query to narrow large inventories"}).to_string(),64*1024))
    }

    pub async fn call(
        &self,
        name: &str,
        tool: &str,
        arguments: Value,
        cancel: &mut watch::Receiver<bool>,
    ) -> Result<String> {
        if !arguments.is_object() {
            return Err(Error::invalid("MCP arguments_json must encode an object"));
        }
        let server = self
            .0
            .get(name)
            .ok_or_else(|| Error::invalid("Unknown MCP server"))?;
        let mut slot = tokio::select! { biased; _=cancel.changed()=>return Err(Error::cancelled()), slot=server.connection.lock()=>slot };
        let connection = server.ensure(name, &mut slot, cancel).await?;
        if !connection.tools.iter().any(|t| t["name"] == tool) {
            return Err(Error::invalid("Unknown MCP tool; inspect mcp_list first"));
        }
        let result = connection
            .request(
                "tools/call",
                json!({"name":tool,"arguments":arguments}),
                cancel,
            )
            .await;
        if result.is_err() {
            *slot = None;
        }
        let result = result?;
        if result["isError"] == true {
            return Err(Error::internal(super::tools::bounded(
                result.to_string(),
                64 * 1024,
            )));
        }
        Ok(super::tools::bounded(result.to_string(), 64 * 1024))
    }
}

fn executable(command: &str) -> Result<PathBuf> {
    let path = Path::new(command);
    if path.is_absolute() {
        return Ok(path.into());
    }
    // A client may supply a bare executable (T3's injected MCP bridge does).
    // Resolve only against absolute PATH entries, never against the workspace.
    if command.is_empty() || command.contains(['/', '\\', ':']) || command == "." || command == ".."
    {
        return Err(Error::invalid(
            "MCP command must be an absolute path or a bare executable name",
        ));
    }
    let paths = std::env::var_os("PATH").unwrap_or_default();
    for directory in std::env::split_paths(&paths).filter(|path| path.is_absolute()) {
        let candidate = directory.join(command);
        if runnable(&candidate) {
            return Ok(candidate);
        }
        #[cfg(windows)]
        {
            let candidate = candidate.with_extension("exe");
            if runnable(&candidate) {
                return Ok(candidate);
            }
        }
    }
    Err(Error::internal(format!(
        "MCP executable '{command}' was not found on PATH"
    )))
}
fn runnable(path: &Path) -> bool {
    let Ok(metadata) = path.metadata() else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        metadata.is_file() && metadata.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    metadata.is_file()
}

impl Server {
    async fn ensure<'a>(
        &self,
        name: &str,
        slot: &'a mut Option<Connection>,
        cancel: &mut watch::Receiver<bool>,
    ) -> Result<&'a mut Connection> {
        super::peer::check_cancel(cancel)?;
        if let Some(connection) = slot
            && connection.child.try_wait()?.is_some()
        {
            *slot = None;
        }
        if slot.is_none() {
            *slot = Some(
                tokio::time::timeout(std::time::Duration::from_secs(8), self.start(name, cancel))
                    .await
                    .map_err(|_| {
                        Error::internal(format!("MCP server '{name}' did not finish discovery"))
                    })??,
            );
        }
        Ok(slot.as_mut().unwrap())
    }
    async fn start(&self, name: &str, cancel: &mut watch::Receiver<bool>) -> Result<Connection> {
        super::peer::check_cancel(cancel)?;
        let executable = executable(&self.command)?;
        let mut command = tokio::process::Command::new(executable);
        command
            .current_dir(&self.cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true);
        command
            .args(&self.args)
            .envs(self.env.iter().map(|(key, value)| (key, value)));
        ProcessGroup::configure(&mut command);
        let mut child = command
            .spawn()
            .map_err(|_| Error::internal(format!("Cannot start MCP server '{name}'")))?;
        let group = ProcessGroup::new(child.id());
        let mut connection = Connection {
            input: child.stdin.take().unwrap(),
            output: BufReader::new(child.stdout.take().unwrap()),
            child,
            group,
            next: 1,
            tools: Vec::new(),
        };
        let init = connection
            .request(
                "initialize",
                json!({"protocolVersion":"2024-11-05","capabilities":{},
                "clientInfo":{"name":"lma","version":env!("CARGO_PKG_VERSION")}}),
                cancel,
            )
            .await?;
        if init["protocolVersion"].as_str().is_none() {
            return Err(Error::internal("Invalid MCP initialization response"));
        }
        connection
            .send(json!({"jsonrpc":"2.0","method":"notifications/initialized"}))
            .await?;
        let mut cursor = None;
        for _ in 0..16 {
            let page = connection
                .request(
                    "tools/list",
                    cursor
                        .as_ref()
                        .map(|c| json!({"cursor":c}))
                        .unwrap_or_else(|| json!({})),
                    cancel,
                )
                .await?;
            let tools = page["tools"]
                .as_array()
                .ok_or_else(|| Error::internal("Invalid MCP tools response"))?;
            connection.tools.extend(tools.iter().cloned());
            if connection.tools.len() > 2048
                || connection
                    .tools
                    .iter()
                    .map(|t| t.to_string().len())
                    .sum::<usize>()
                    > 2 * 1024 * 1024
            {
                return Err(Error::internal("MCP tool inventory exceeds limit"));
            }
            cursor = page
                .get("nextCursor")
                .and_then(Value::as_str)
                .map(str::to_owned);
            if cursor.is_none() {
                break;
            }
        }
        if cursor.is_some() {
            return Err(Error::internal("MCP tool pagination exceeds limit"));
        }
        Ok(connection)
    }
}
impl Connection {
    async fn send(&mut self, value: Value) -> Result<()> {
        let mut bytes = serde_json::to_vec(&value).map_err(|e| Error::internal(e.to_string()))?;
        if bytes.len() > RECORD_LIMIT {
            return Err(Error::invalid("MCP request exceeds limit"));
        }
        bytes.push(b'\n');
        self.input.write_all(&bytes).await?;
        self.input.flush().await?;
        Ok(())
    }
    async fn request(
        &mut self,
        method: &str,
        params: Value,
        cancel: &mut watch::Receiver<bool>,
    ) -> Result<Value> {
        let id = self.next;
        self.next += 1;
        super::peer::check_cancel(cancel)?;
        let exchange = async {
            self.send(json!({"jsonrpc":"2.0","id":id,"method":method,"params":params}))
                .await?;
            loop {
                let mut line = Vec::new();
                loop {
                    let bytes = self.output.fill_buf().await?;
                    if bytes.is_empty() {
                        return Err(Error::internal("MCP server disconnected"));
                    }
                    let end = bytes.iter().position(|b| *b == b'\n');
                    let count = end.map_or(bytes.len(), |i| i + 1);
                    if line.len() + count > RECORD_LIMIT {
                        return Err(Error::internal("MCP record exceeds limit"));
                    }
                    line.extend_from_slice(&bytes[..count]);
                    self.output.consume(count);
                    if end.is_some() {
                        break;
                    }
                }
                let value: Value = serde_json::from_slice(&line)
                    .map_err(|_| Error::internal("Invalid MCP JSON"))?;
                if value.get("method").is_some() {
                    if value.get("id").is_some() {
                        self.send(json!({"jsonrpc":"2.0","id":value["id"],"error":{"code":-32601,"message":"Client method is not supported"}})).await?;
                    }
                } else if value["id"] == id {
                    if value.get("error").is_some() {
                        return Err(Error::internal("MCP server rejected the request"));
                    }
                    return value
                        .get("result")
                        .cloned()
                        .ok_or_else(|| Error::internal("Invalid MCP response"));
                }
            }
        };
        tokio::select! { biased;
            _ = cancel.changed() => { self.group.terminate(); let _ = self.child.start_kill(); Err(Error::cancelled()) },
            result = tokio::time::timeout(std::time::Duration::from_secs(60),exchange) => {
                match result { Ok(result)=>result, Err(_)=>{ self.group.terminate(); let _=self.child.start_kill(); Err(Error::internal("MCP request timed out")) } }
            }
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    #[tokio::test]
    async fn stdio_mcp_initializes_discovers_tools_and_calls_only_known_tools() {
        let directory = tempfile::tempdir().unwrap();
        let script = r#"IFS= read -r init
printf '%s\n' '{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2024-11-05","capabilities":{"tools":{}}}}'
IFS= read -r ready
IFS= read -r list
printf '%s\n' '{"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"echo","description":"Echo input","inputSchema":{"type":"object"}}]}}'
IFS= read -r call
printf '%s\n' '{"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"pong"}]}}'
while IFS= read -r line; do :; done
"#;
        let servers = Servers::configure(
            Some(&json!([{"name":"fixture","command":"sh","args":["-c",script],"env":[]}])),
            directory.path(),
        )
        .unwrap();
        let (_tx, mut cancel) = watch::channel(false);
        assert!(
            servers
                .list("echo", &mut cancel)
                .await
                .unwrap()
                .contains("Echo input")
        );
        assert!(
            servers
                .call("fixture", "missing", json!({}), &mut cancel)
                .await
                .is_err()
        );
        let response = servers
            .call("fixture", "echo", json!({}), &mut cancel)
            .await
            .unwrap();
        assert!(response.contains("pong"));
        let mut refreshed = Servers::configure(
            Some(&json!([{"name":"fixture","command":"sh","args":["-c",script],"env":[]}])),
            directory.path(),
        )
        .unwrap();
        refreshed.keep_unchanged_connections(&servers);
        assert!(Arc::ptr_eq(&refreshed.0["fixture"], &servers.0["fixture"]));
        {
            let mut slot = refreshed.0["fixture"].connection.lock().await;
            let connection = slot.as_mut().unwrap();
            connection.child.kill().await.unwrap();
        }
        assert!(
            refreshed
                .call("fixture", "echo", json!({}), &mut cancel)
                .await
                .unwrap()
                .contains("pong")
        );
        let unavailable=Servers::configure(Some(&json!([{"name":"missing","command":"lma-test-command-not-found","args":[],"env":[]} ])),directory.path()).unwrap();
        assert!(
            unavailable
                .list("", &mut cancel)
                .await
                .unwrap()
                .contains("was not found on PATH")
        );
        assert!(executable("./workspace-command").is_err());
    }
}
