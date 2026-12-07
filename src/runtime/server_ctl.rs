//! Process registry, discovery, graceful kill, and detached restart for `lma s` servers.
use std::{
    collections::BTreeMap,
    fs,
    net::{SocketAddr, TcpStream},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::{
    config::{PsConfig, ServerControlConfig},
    terminal_style::{TerminalStyle, safe},
};

const SERVERS_SUBDIR: &str = "servers";
const GRACEFUL_TIMEOUT: Duration = Duration::from_secs(5);
const RESTART_READY_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ServerRecord {
    pub pid: u32,
    pub host: String,
    pub port: u16,
    pub args: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(default)]
    pub started_at: u64,
    #[serde(skip)]
    pub record_path: Option<PathBuf>,
}

/// RAII registration guard held for the lifetime of `server::run`.
pub(crate) struct ServerRegistration {
    path: PathBuf,
    pid: u32,
}

impl ServerRegistration {
    pub(crate) fn register(address: SocketAddr, host: &str) -> Option<Self> {
        let dir = servers_dir().ok()?;
        fs::create_dir_all(&dir).ok()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o700));
        }
        let pid = std::process::id();
        let port = address.port();
        let path = dir.join(format!("port-{port}.json"));
        let args = sanitize_recorded_args(std::env::args().skip(1).collect());
        let cwd = std::env::current_dir()
            .ok()
            .and_then(|p| p.into_os_string().into_string().ok());
        let started_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let record = ServerRecord {
            pid,
            host: host.to_string(),
            port,
            args,
            cwd,
            started_at,
            record_path: None,
        };
        let payload = serde_json::to_vec_pretty(&record).ok()?;
        let tmp = dir.join(format!(".port-{port}.{pid}.tmp"));
        fs::write(&tmp, payload).ok()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600));
        }
        if fs::rename(&tmp, &path).is_err() {
            let _ = fs::remove_file(&tmp);
            return None;
        }
        Some(Self { path, pid })
    }
}

impl Drop for ServerRegistration {
    fn drop(&mut self) {
        if let Ok(bytes) = fs::read(&self.path)
            && let Ok(record) = serde_json::from_slice::<ServerRecord>(&bytes)
            && record.pid == self.pid
        {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Wait for Ctrl-C (all platforms) or SIGTERM (Unix) so `lma k` / `lma r` can
/// shut down servers cleanly and release GPU buffers before exit.
pub(crate) async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        match signal(SignalKind::terminate()) {
            Ok(mut sigterm) => {
                tokio::select! {
                    result = tokio::signal::ctrl_c() => {
                        if let Err(error) = result {
                            eprintln!("Ctrl-C handler failed: {error}; shutting down");
                        }
                    }
                    _ = sigterm.recv() => {}
                }
            }
            Err(_) => {
                if let Err(error) = tokio::signal::ctrl_c().await {
                    eprintln!("Ctrl-C handler failed: {error}; shutting down");
                }
            }
        }
    }
    #[cfg(not(unix))]
    {
        if let Err(error) = tokio::signal::ctrl_c().await {
            eprintln!("Ctrl-C handler failed: {error}; shutting down");
        }
    }
}

fn servers_dir() -> Result<PathBuf, String> {
    Ok(crate::models::storage::root()?.join(SERVERS_SUBDIR))
}

/// Remove CLI API keys before writing process metadata to disk.
pub(crate) fn sanitize_recorded_args(args: Vec<String>) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut skip_next = false;
    for arg in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if matches!(arg.as_str(), "-ay" | "--api-key") {
            skip_next = true;
            continue;
        }
        if arg.starts_with("-ay=") || arg.starts_with("--api-key=") {
            continue;
        }
        out.push(arg);
    }
    out
}

pub fn run_kill(config: ServerControlConfig, dry_run: bool, json_out: bool) -> Result<(), String> {
    let servers = discover_servers();
    if dry_run {
        let targets = select_targets(&servers, &config, "kill").unwrap_or_default();
        let preview = json!({
            "command": "kill",
            "dry_run": true,
            "force": config.force,
            "targets": targets,
        });
        return emit_output(&preview, json_out, || {
            let mut out = String::from("Dry run: kill\n");
            if targets.is_empty() {
                out.push_str("  no matching running lma servers\n");
            } else {
                for server in &targets {
                    out.push_str(&format!(
                        "  would kill pid {} ({}:{})\n",
                        server.pid, server.host, server.port
                    ));
                }
            }
            out
        });
    }
    let targets = select_targets(&servers, &config, "kill")?;

    let mut killed = Vec::new();
    for server in &targets {
        let forced = terminate_process(server.pid, config.force)?;
        cleanup_record(server);
        killed.push(json!({
            "pid": server.pid,
            "host": server.host,
            "port": server.port,
            "forced": forced,
        }));
    }

    let payload = json!({
        "command": "kill",
        "killed": killed,
    });
    emit_output(&payload, json_out, || {
        let mut out = String::new();
        for item in payload["killed"].as_array().into_iter().flatten() {
            let pid = item["pid"].as_u64().unwrap_or(0);
            let host = item["host"].as_str().unwrap_or("127.0.0.1");
            let port = item["port"].as_u64().unwrap_or(0);
            let mode = if item["forced"].as_bool().unwrap_or(false) {
                "force-killed"
            } else {
                "stopped"
            };
            out.push_str(&format!("Server {mode}: pid {pid} ({host}:{port})\n"));
        }
        out
    })
}

pub fn run_restart(
    config: ServerControlConfig,
    dry_run: bool,
    json_out: bool,
) -> Result<(), String> {
    let servers = discover_servers();
    let exe = std::env::current_exe()
        .map_err(|error| format!("cannot locate current lma binary: {error}"))?;
    if dry_run {
        let targets = select_targets(&servers, &config, "restart").unwrap_or_default();
        let preview = json!({
            "command": "restart",
            "dry_run": true,
            "binary": exe.display().to_string(),
            "force": config.force,
            "targets": targets,
        });
        return emit_output(&preview, json_out, || {
            let mut out = format!("Dry run: restart (binary: {})\n", exe.display());
            if targets.is_empty() {
                out.push_str("  no matching running lma servers\n");
            } else {
                for server in &targets {
                    out.push_str(&format!(
                        "  would restart pid {} ({}:{}) with args: {}\n",
                        server.pid,
                        server.host,
                        server.port,
                        server.args.join(" ")
                    ));
                }
            }
            out
        });
    }
    let targets = select_targets(&servers, &config, "restart")?;

    let dir = servers_dir()?;
    fs::create_dir_all(&dir).map_err(|error| format!("cannot create {}: {error}", dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o700));
    }

    let mut restarted = Vec::new();
    for server in &targets {
        if server.args.is_empty() {
            return Err(format!(
                "cannot restart pid {} ({}:{}): original serve arguments are unavailable",
                server.pid, server.host, server.port
            ));
        }
        let forced = terminate_process(server.pid, config.force)?;
        cleanup_record(server);
        wait_port_released(&server.host, server.port, Duration::from_secs(4));

        let log_path = dir.join(format!("port-{}.log", server.port));
        let new_pid = spawn_detached(&exe, &server.args, server.cwd.as_deref(), &log_path)?;
        let ready = wait_server_ready(new_pid, &server.host, server.port, RESTART_READY_TIMEOUT)?;
        restarted.push(json!({
            "old_pid": server.pid,
            "new_pid": new_pid,
            "host": server.host,
            "port": server.port,
            "forced_stop": forced,
            "ready": ready,
            "log": log_path.display().to_string(),
            "args": server.args,
        }));
    }

    let payload = json!({
        "command": "restart",
        "binary": exe.display().to_string(),
        "restarted": restarted,
    });
    emit_output(&payload, json_out, || {
        let mut out = String::new();
        for item in payload["restarted"].as_array().into_iter().flatten() {
            let old_pid = item["old_pid"].as_u64().unwrap_or(0);
            let new_pid = item["new_pid"].as_u64().unwrap_or(0);
            let host = item["host"].as_str().unwrap_or("127.0.0.1");
            let port = item["port"].as_u64().unwrap_or(0);
            let log = item["log"].as_str().unwrap_or("");
            let status = if item["ready"].as_bool().unwrap_or(false) {
                "listening"
            } else {
                "starting (loading model)"
            };
            out.push_str(&format!(
                "Server restarted: pid {old_pid} -> {new_pid} ({host}:{port}, {status})\n  log: {log}\n"
            ));
        }
        out
    })
}

fn emit_output(
    value: &serde_json::Value,
    json_out: bool,
    human: impl FnOnce() -> String,
) -> Result<(), String> {
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(value).map_err(|e| e.to_string())?
        );
    } else {
        print!("{}", human());
    }
    Ok(())
}

#[derive(Clone, Debug, Serialize)]
struct PsLoadedModel {
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    context_length: Option<u64>,
}

#[derive(Clone, Debug, Serialize)]
struct PsEntry {
    #[serde(skip_serializing_if = "Option::is_none")]
    pid: Option<u32>,
    host: String,
    port: u16,
    status: String,
    models: Vec<PsLoadedModel>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rss_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    uptime: Option<String>,
}

pub fn run_ps(config: PsConfig, json_out: bool) -> Result<(), String> {
    if let Some(host) = config.host.as_deref()
        && !matches!(host, "127.0.0.1" | "localhost" | "::1")
    {
        return Err("ps requires a loopback host; no remote host is contacted".into());
    }

    let discovered = discover_servers();
    let targets: Vec<(Option<u32>, String, u16)> = if config.host.is_some() || config.port.is_some()
    {
        let port = config.port.unwrap_or(8080);
        let host = config.host.clone().unwrap_or_else(|| "127.0.0.1".into());
        let matched = discovered.iter().find(|s| s.port == port);
        vec![(
            matched.map(|s| s.pid),
            matched
                .filter(|_| config.host.is_none())
                .map(|s| s.host.clone())
                .unwrap_or(host),
            port,
        )]
    } else {
        discovered
            .iter()
            .map(|s| (Some(s.pid), s.host.clone(), s.port))
            .collect()
    };

    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .connect_timeout(Duration::from_millis(1200))
        .timeout(Duration::from_millis(2000))
        .build()
        .map_err(|e| e.to_string())?;

    let mut entries = Vec::with_capacity(targets.len());
    let explicit_target = config.host.is_some() || config.port.is_some();
    for (pid, host, port) in targets {
        let (status, models, reachable) =
            probe_server_models(&client, &host, port, config.api_key.as_deref());
        if explicit_target && pid.is_none() && !reachable {
            return Err(format!(
                "no running lma server responded at {host}:{port}"
            ));
        }
        let (rss_bytes, uptime) = pid.map(process_stats).unwrap_or((None, None));
        entries.push(PsEntry {
            pid,
            host,
            port,
            status,
            models,
            rss_bytes,
            uptime,
        });
    }

    let payload = json!({ "servers": entries });
    emit_output(&payload, json_out, || format_ps_table(&entries))
}

fn probe_server_models(
    client: &reqwest::blocking::Client,
    host: &str,
    port: u16,
    api_key: Option<&str>,
) -> (String, Vec<PsLoadedModel>, bool) {
    let connect = probe_connect_host(host);
    let authority = if connect.contains(':') && !connect.starts_with('[') {
        format!("[{connect}]:{port}")
    } else {
        format!("{connect}:{port}")
    };

    let mut req = client.get(format!("http://{authority}/api/ps"));
    if let Some(key) = api_key {
        req = req.bearer_auth(key);
    }
    match req.send() {
        Ok(resp) if resp.status().is_success() => {
            if let Ok(value) = resp.json::<serde_json::Value>() {
                let models: Vec<PsLoadedModel> = value
                    .get("models")
                    .and_then(serde_json::Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(|m| {
                        let name = m
                            .get("name")
                            .or_else(|| m.get("model"))
                            .and_then(serde_json::Value::as_str)?
                            .to_string();
                        let context_length = m
                            .get("context_length")
                            .and_then(serde_json::Value::as_u64);
                        Some(PsLoadedModel {
                            name,
                            context_length,
                        })
                    })
                    .collect();
                let status = if models.is_empty() { "idle" } else { "loaded" };
                return (status.into(), models, true);
            }
            return ("running".into(), Vec::new(), true);
        }
        Ok(resp) => {
            let auth_required = resp.status() == reqwest::StatusCode::UNAUTHORIZED;
            // Fallback to /health (always unauthenticated and available on every API profile).
            if let Ok(health) = client.get(format!("http://{authority}/health")).send()
                && health.status().is_success()
                && let Ok(val) = health.json::<serde_json::Value>()
            {
                let loaded = val.get("loaded").and_then(serde_json::Value::as_bool);
                let status = match (loaded, auth_required) {
                    (Some(true), true) => "loaded (auth)",
                    (Some(true), false) => "loaded",
                    (Some(false), _) => "idle",
                    (None, true) => "auth required",
                    (None, false) => "running",
                };
                return (status.into(), Vec::new(), true);
            }
            let status = if auth_required {
                "auth required"
            } else {
                "running"
            };
            return (status.into(), Vec::new(), true);
        }
        Err(_) => {}
    }

    if let Ok(health) = client.get(format!("http://{authority}/health")).send()
        && health.status().is_success()
    {
        return ("running".into(), Vec::new(), true);
    }
    ("starting".into(), Vec::new(), false)
}

#[cfg(unix)]
fn process_stats(pid: u32) -> (Option<u64>, Option<String>) {
    let Ok(output) = Command::new("ps")
        .args(["-p", &pid.to_string(), "-o", "rss=,etime="])
        .stdin(Stdio::null())
        .output()
    else {
        return (None, None);
    };
    if !output.status.success() {
        return (None, None);
    }
    let line = String::from_utf8_lossy(&output.stdout);
    let mut parts = line.split_whitespace();
    let rss = parts
        .next()
        .and_then(|s| s.parse::<u64>().ok())
        .map(|kb| kb.saturating_mul(1024));
    let uptime = parts.next().map(format_etime);
    (rss, uptime)
}

#[cfg(not(unix))]
fn process_stats(_pid: u32) -> (Option<u64>, Option<String>) {
    (None, None)
}

pub(crate) fn format_etime(raw: &str) -> String {
    let raw = raw.trim();
    let (days, rest) = match raw.split_once('-') {
        Some((d, r)) => (d.parse::<u64>().unwrap_or(0), r),
        None => (0, raw),
    };
    let nums: Vec<u64> = rest
        .split(':')
        .filter_map(|p| p.parse::<u64>().ok())
        .collect();
    let (hours, mins, secs) = match nums.as_slice() {
        [h, m, s] => (*h, *m, *s),
        [m, s] => (0, *m, *s),
        _ => return raw.to_string(),
    };
    if days > 0 {
        format!("{days}d {hours}h")
    } else if hours > 0 {
        format!("{hours}h {mins:02}m")
    } else if mins > 0 {
        format!("{mins}m {secs:02}s")
    } else {
        format!("{secs}s")
    }
}

fn format_bytes(bytes: u64) -> String {
    if bytes < 1024 * 1024 {
        format!("{:.0} KiB", bytes as f64 / 1024.0)
    } else if bytes < 1024 * 1024 * 1024 {
        format!("{:.1} MiB", bytes as f64 / (1024.0 * 1024.0))
    } else {
        format!("{:.1} GiB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
    }
}

fn format_ps_table(entries: &[PsEntry]) -> String {
    if entries.is_empty() {
        return "No running lma servers.\n".into();
    }
    let style = TerminalStyle::stdout();
    let mut rows: Vec<[String; 7]> = Vec::new();
    for entry in entries {
        let pid_str = entry
            .pid
            .map(|p| p.to_string())
            .unwrap_or_else(|| "-".into());
        let addr = if entry.host == "0.0.0.0" {
            if let Some(lan_ip) = super::lan::local_lan_ipv4() {
                format!("{lan_ip}:{} (LAN)", entry.port)
            } else {
                format!("{}:{} (LAN)", safe(&entry.host), entry.port)
            }
        } else {
            format!("{}:{}", safe(&entry.host), entry.port)
        };
        let mem = entry
            .rss_bytes
            .map(format_bytes)
            .unwrap_or_else(|| "-".into());
        let up = entry
            .uptime
            .as_deref()
            .map(safe)
            .unwrap_or_else(|| "-".into());
        let status = safe(&entry.status);
        if entry.models.is_empty() {
            let model_label = if entry.status == "idle" {
                "(idle)".into()
            } else {
                "-".into()
            };
            rows.push([model_label, pid_str, addr, "-".into(), mem, up, status]);
        } else {
            for model in &entry.models {
                let ctx = model
                    .context_length
                    .map(|c| c.to_string())
                    .unwrap_or_else(|| "-".into());
                rows.push([
                    safe(&model.name),
                    pid_str.clone(),
                    addr.clone(),
                    ctx,
                    mem.clone(),
                    up.clone(),
                    status.clone(),
                ]);
            }
        }
    }

    let headers = ["NAME", "PID", "ADDRESS", "CONTEXT", "MEMORY", "UPTIME", "STATUS"];
    let mut widths = headers.map(str::len);
    for row in &rows {
        for (i, cell) in row.iter().enumerate() {
            widths[i] = widths[i].max(cell.len());
        }
    }

    let mut out = String::new();
    let header_line = format!(
        "{:<w0$}  {:>w1$}  {:<w2$}  {:>w3$}  {:>w4$}  {:>w5$}  {}",
        headers[0],
        headers[1],
        headers[2],
        headers[3],
        headers[4],
        headers[5],
        headers[6],
        w0 = widths[0],
        w1 = widths[1],
        w2 = widths[2],
        w3 = widths[3],
        w4 = widths[4],
        w5 = widths[5],
    );
    out.push_str(&style.heading(&header_line));
    out.push('\n');
    for row in &rows {
        out.push_str(&format!(
            "{:<w0$}  {:>w1$}  {:<w2$}  {:>w3$}  {:>w4$}  {:>w5$}  {}\n",
            row[0],
            row[1],
            row[2],
            row[3],
            row[4],
            row[5],
            row[6],
            w0 = widths[0],
            w1 = widths[1],
            w2 = widths[2],
            w3 = widths[3],
            w4 = widths[4],
            w5 = widths[5],
        ));
    }
    out
}

fn select_targets(
    servers: &[ServerRecord],
    config: &ServerControlConfig,
    verb: &str,
) -> Result<Vec<ServerRecord>, String> {
    if servers.is_empty() {
        return Err("no running lma servers found".into());
    }
    if config.all {
        return Ok(servers.to_vec());
    }
    if let Some(pid) = config.pid {
        let found: Vec<_> = servers.iter().filter(|s| s.pid == pid).cloned().collect();
        if found.is_empty() {
            return Err(format!(
                "no running lma server with pid {pid} ({})",
                describe_running(servers)
            ));
        }
        return Ok(found);
    }
    if let Some(port) = config.port {
        let found: Vec<_> = servers.iter().filter(|s| s.port == port).cloned().collect();
        if found.is_empty() {
            return Err(format!(
                "no running lma server on port {port} ({})",
                describe_running(servers)
            ));
        }
        return Ok(found);
    }
    // Default selection: port 8080 if present, else sole running server, else ask user to disambiguate.
    let on_default: Vec<_> = servers.iter().filter(|s| s.port == 8080).cloned().collect();
    if !on_default.is_empty() {
        return Ok(on_default);
    }
    if servers.len() == 1 {
        return Ok(servers.to_vec());
    }
    let short_cmd = if verb == "kill" { "k" } else { "r" };
    Err(format!(
        "multiple lma servers are running ({}); specify a port (`lma {short_cmd} PORT`), `-pd PID`, or `-a` (`--all`)",
        describe_running(servers)
    ))
}

fn describe_running(servers: &[ServerRecord]) -> String {
    servers
        .iter()
        .map(|s| format!("pid {} on {}:{}", s.pid, s.host, s.port))
        .collect::<Vec<_>>()
        .join(", ")
}

fn discover_servers() -> Vec<ServerRecord> {
    let self_pid = std::process::id();
    let mut by_pid: BTreeMap<u32, ServerRecord> = BTreeMap::new();

    if let Ok(dir) = servers_dir()
        && let Ok(entries) = fs::read_dir(&dir)
    {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let Ok(bytes) = fs::read(&path) else {
                continue;
            };
            let Ok(mut record) = serde_json::from_slice::<ServerRecord>(&bytes) else {
                continue;
            };
            if record.pid == self_pid {
                continue;
            }
            if is_process_alive(record.pid) && is_lma_server_process(record.pid) {
                record.record_path = Some(path);
                by_pid.insert(record.pid, record);
            } else {
                let _ = fs::remove_file(&path);
            }
        }
    }

    #[cfg(unix)]
    for discovered in discover_unix_ps_servers(self_pid) {
        by_pid.entry(discovered.pid).or_insert(discovered);
    }

    let mut list: Vec<ServerRecord> = by_pid.into_values().collect();
    list.sort_by_key(|s| (s.port, s.pid));
    list
}

fn cleanup_record(server: &ServerRecord) {
    if let Some(path) = &server.record_path {
        let _ = fs::remove_file(path);
    } else if let Ok(dir) = servers_dir() {
        let path = dir.join(format!("port-{}.json", server.port));
        if let Ok(bytes) = fs::read(&path)
            && let Ok(rec) = serde_json::from_slice::<ServerRecord>(&bytes)
            && rec.pid == server.pid
        {
            let _ = fs::remove_file(path);
        }
    }
}

#[cfg(unix)]
fn discover_unix_ps_servers(self_pid: u32) -> Vec<ServerRecord> {
    let Ok(output) = Command::new("ps")
        .args(["-axo", "pid=,stat=,command="])
        .stdin(Stdio::null())
        .output()
    else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut found = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        let Some((pid_str, rest)) = trimmed.split_once(char::is_whitespace) else {
            continue;
        };
        let rest = rest.trim_start();
        let Some((stat, cmdline)) = rest.split_once(char::is_whitespace) else {
            continue;
        };
        if stat.starts_with('Z') {
            continue;
        }
        let Ok(pid) = pid_str.trim().parse::<u32>() else {
            continue;
        };
        if pid == self_pid || pid == 0 {
            continue;
        }
        if let Some(record) = parse_ps_lma_serve_line(pid, cmdline.trim()) {
            found.push(record);
        }
    }
    found
}

pub(crate) fn parse_ps_lma_serve_line(pid: u32, cmdline: &str) -> Option<ServerRecord> {
    let tokens = split_cmdline(cmdline);
    let first = tokens.first()?;
    let bin = Path::new(first)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(first);
    if bin != "lma" {
        return None;
    }
    let args = &tokens[1..];
    let is_serve = match args.first().map(String::as_str) {
        Some("s") => true,
        Some("nss") => args
            .iter()
            .skip(1)
            .find(|a| !a.starts_with('-'))
            .is_some_and(|cmd| matches!(cmd.as_str(), "serve" | "server")),
        _ => false,
    };
    if !is_serve {
        return None;
    }
    let (host, port) = extract_host_port(args);
    Some(ServerRecord {
        pid,
        host,
        port,
        args: sanitize_recorded_args(args.to_vec()),
        cwd: None,
        started_at: 0,
        record_path: None,
    })
}

fn split_cmdline(cmdline: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut escape = false;
    for ch in cmdline.chars() {
        if escape {
            current.push(ch);
            escape = false;
            continue;
        }
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            } else if q == '"' && ch == '\\' {
                escape = true;
            } else {
                current.push(ch);
            }
            continue;
        }
        match ch {
            '\\' => escape = true,
            '\'' | '"' => quote = Some(ch),
            c if c.is_whitespace() => {
                if !current.is_empty() {
                    tokens.push(std::mem::take(&mut current));
                }
            }
            _ => current.push(ch),
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

fn extract_host_port(args: &[String]) -> (String, u16) {
    let mut host = "127.0.0.1".to_string();
    let mut explicit_host = false;
    let mut lan = false;
    let mut port = 8080u16;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if matches!(arg, "-l" | "--lan") {
            lan = true;
            i += 1;
            continue;
        }
        if matches!(arg, "-pt" | "--port") {
            if let Some(val) = args.get(i + 1)
                && let Ok(parsed) = val.parse::<u16>()
            {
                port = parsed;
            }
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("-pt=").or_else(|| arg.strip_prefix("--port=")) {
            if let Ok(parsed) = val.parse::<u16>() {
                port = parsed;
            }
            i += 1;
            continue;
        }
        if matches!(arg, "-ht" | "--host") {
            if let Some(val) = args.get(i + 1) {
                host = val.clone();
                explicit_host = true;
            }
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("-ht=").or_else(|| arg.strip_prefix("--host=")) {
            host = val.to_string();
            explicit_host = true;
            i += 1;
            continue;
        }
        i += 1;
    }
    if lan && !explicit_host {
        host = "0.0.0.0".into();
    }
    (host, port)
}

#[cfg(unix)]
fn is_process_alive(pid: u32) -> bool {
    let Ok(raw) = i32::try_from(pid) else {
        return false;
    };
    if raw <= 0 {
        return false;
    }
    // SAFETY: kill(pid, 0) checks process existence without delivering a signal.
    let rc = unsafe { libc::kill(raw, 0) };
    let exists = if rc == 0 {
        true
    } else {
        std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    };
    if !exists {
        return false;
    }
    // Unreaped zombies still respond to kill(pid, 0) with 0, even though they
    // have already exited and released all sockets/resources.
    if let Ok(output) = Command::new("ps")
        .args(["-p", &pid.to_string(), "-o", "stat="])
        .stdin(Stdio::null())
        .output()
    {
        if !output.status.success() {
            return false;
        }
        let stat = String::from_utf8_lossy(&output.stdout);
        let stat = stat.trim();
        if stat.is_empty() || stat.starts_with('Z') {
            return false;
        }
    }
    true
}

#[cfg(not(unix))]
fn is_process_alive(pid: u32) -> bool {
    Command::new("tasklist")
        .args(["/FI", &format!("PID eq {pid}"), "/NH"])
        .stdin(Stdio::null())
        .output()
        .map(|o| {
            o.status.success()
                && String::from_utf8_lossy(&o.stdout)
                    .to_ascii_lowercase()
                    .contains(&pid.to_string())
        })
        .unwrap_or(false)
}

#[cfg(unix)]
fn is_lma_server_process(pid: u32) -> bool {
    let Ok(output) = Command::new("ps")
        .args(["-p", &pid.to_string(), "-o", "command="])
        .stdin(Stdio::null())
        .output()
    else {
        return false;
    };
    if !output.status.success() {
        return false;
    }
    let line = String::from_utf8_lossy(&output.stdout);
    parse_ps_lma_serve_line(pid, line.trim()).is_some()
}

#[cfg(not(unix))]
fn is_lma_server_process(pid: u32) -> bool {
    Command::new("tasklist")
        .args(["/FI", &format!("PID eq {pid}"), "/NH"])
        .stdin(Stdio::null())
        .output()
        .map(|o| {
            o.status.success()
                && String::from_utf8_lossy(&o.stdout)
                    .to_ascii_lowercase()
                    .contains("lma")
        })
        .unwrap_or(false)
}

#[cfg(unix)]
fn terminate_process(pid: u32, force: bool) -> Result<bool, String> {
    let raw = i32::try_from(pid).map_err(|_| format!("invalid pid {pid}"))?;
    let initial_sig = if force { libc::SIGKILL } else { libc::SIGTERM };
    // SAFETY: verified target is a live lma serve process belonging to this user.
    let rc = unsafe { libc::kill(raw, initial_sig) };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ESRCH) {
            return Ok(force);
        }
        return Err(format!("failed to signal pid {pid}: {err}"));
    }
    let deadline = Instant::now() + GRACEFUL_TIMEOUT;
    while Instant::now() < deadline {
        if !is_process_alive(pid) {
            return Ok(force);
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    if !force {
        let rc = unsafe { libc::kill(raw, libc::SIGKILL) };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() != Some(libc::ESRCH) {
                return Err(format!("failed to force-kill pid {pid}: {err}"));
            }
        }
        let kill_deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < kill_deadline {
            if !is_process_alive(pid) {
                return Ok(true);
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }
    if is_process_alive(pid) {
        Err(format!("pid {pid} did not exit after kill signal"))
    } else {
        Ok(true)
    }
}

#[cfg(not(unix))]
fn terminate_process(pid: u32, force: bool) -> Result<bool, String> {
    let mut cmd = Command::new("taskkill");
    cmd.args(["/PID", &pid.to_string(), "/T"]);
    if force {
        cmd.arg("/F");
    }
    let status = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map_err(|error| format!("failed to run taskkill for pid {pid}: {error}"))?;
    if !status.success() && !force {
        let _ = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        return Ok(true);
    }
    Ok(force)
}

fn spawn_detached(
    exe: &Path,
    args: &[String],
    cwd: Option<&str>,
    log_path: &Path,
) -> Result<u32, String> {
    let log_file = fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(log_path)
        .map_err(|error| format!("cannot open server log {}: {error}", log_path.display()))?;
    let log_err = log_file
        .try_clone()
        .map_err(|error| format!("cannot clone server log handle: {error}"))?;

    let mut cmd = Command::new(exe);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_err));
    if let Some(dir) = cwd
        && Path::new(dir).is_dir()
    {
        cmd.current_dir(dir);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: setsid() is async-signal-safe and detaches the restarted server
        // from the caller's controlling terminal/session.
        unsafe {
            cmd.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        cmd.creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP);
    }
    let child = cmd
        .spawn()
        .map_err(|error| format!("failed to launch restarted server: {error}"))?;
    Ok(child.id())
}

fn probe_connect_host(host: &str) -> &str {
    match host {
        "0.0.0.0" | "" => "127.0.0.1",
        "::" | "[::]" => "::1",
        other => other,
    }
}

fn wait_port_released(host: &str, port: u16, timeout: Duration) {
    let target = probe_connect_host(host);
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if TcpStream::connect((target, port)).is_err() {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn wait_server_ready(
    pid: u32,
    host: &str,
    port: u16,
    timeout: Duration,
) -> Result<bool, String> {
    let target = probe_connect_host(host);
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if !is_process_alive(pid) {
            let tail = servers_dir()
                .ok()
                .and_then(|d| fs::read_to_string(d.join(format!("port-{port}.log"))).ok())
                .map(|s| {
                    s.lines()
                        .rev()
                        .take(8)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect::<Vec<_>>()
                        .join("\n")
                })
                .unwrap_or_default();
            return Err(format!(
                "restarted server (pid {pid}) exited before binding {host}:{port}{}",
                if tail.is_empty() {
                    String::new()
                } else {
                    format!(":\n{tail}")
                }
            ));
        }
        if TcpStream::connect((target, port)).is_ok() {
            return Ok(true);
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    // Still alive (e.g., loading a large model before bind); report starting cleanly.
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_strips_api_key_flags_and_values() {
        let args = vec![
            "s".into(),
            "-pt".into(),
            "11438".into(),
            "-ay".into(),
            "secret1".into(),
            "--api-key=secret2".into(),
            "-ay=secret3".into(),
            "--api-key".into(),
            "secret4".into(),
            "-g".into(),
            "all".into(),
        ];
        let clean = sanitize_recorded_args(args);
        assert_eq!(clean, vec!["s", "-pt", "11438", "-g", "all"]);
    }

    #[test]
    fn parses_unix_ps_lma_serve_lines_including_legacy_instances() {
        let rec = parse_ps_lma_serve_line(
            43379,
            "/usr/local/bin/lma s -a all -pt 11438 -g all -c 4096 -f on",
        )
        .unwrap();
        assert_eq!(rec.pid, 43379);
        assert_eq!(rec.host, "127.0.0.1");
        assert_eq!(rec.port, 11438);
        assert_eq!(rec.args[0], "s");

        let nss = parse_ps_lma_serve_line(
            999,
            "lma nss serve --host 0.0.0.0 --port=9090 --api-key=hidden",
        )
        .unwrap();
        assert_eq!(nss.host, "0.0.0.0");
        assert_eq!(nss.port, 9090);
        assert!(!nss.args.iter().any(|a| a.contains("hidden")));

        assert!(parse_ps_lma_serve_line(100, "lma l").is_none());
        assert!(parse_ps_lma_serve_line(101, "lma k -a").is_none());
        assert!(parse_ps_lma_serve_line(102, "/usr/libexec/modelmanagerd").is_none());
    }

    #[test]
    fn target_selection_prefers_default_port_or_sole_server_and_refuses_ambiguous() {
        let s1 = ServerRecord {
            pid: 10,
            host: "127.0.0.1".into(),
            port: 11438,
            args: vec!["s".into(), "-pt".into(), "11438".into()],
            cwd: None,
            started_at: 0,
            record_path: None,
        };
        let s2 = ServerRecord {
            pid: 20,
            host: "127.0.0.1".into(),
            port: 9090,
            args: vec!["s".into(), "-pt".into(), "9090".into()],
            cwd: None,
            started_at: 0,
            record_path: None,
        };
        let s_def = ServerRecord {
            pid: 30,
            host: "127.0.0.1".into(),
            port: 8080,
            args: vec!["s".into()],
            cwd: None,
            started_at: 0,
            record_path: None,
        };
        let default_cfg = ServerControlConfig::default();
        assert_eq!(
            select_targets(&[s1.clone()], &default_cfg, "kill").unwrap()[0].pid,
            10
        );
        assert!(select_targets(&[s1.clone(), s2.clone()], &default_cfg, "kill").is_err());
        assert_eq!(
            select_targets(&[s1.clone(), s_def.clone()], &default_cfg, "kill").unwrap()[0].pid,
            30
        );
        let by_port = ServerControlConfig {
            port: Some(11438),
            ..Default::default()
        };
        assert_eq!(
            select_targets(&[s1.clone(), s2.clone()], &by_port, "restart").unwrap()[0].pid,
            10
        );
        let all = ServerControlConfig {
            all: true,
            ..Default::default()
        };
        assert_eq!(
            select_targets(&[s1, s2], &all, "kill").unwrap().len(),
            2
        );
    }

    #[test]
    fn formats_ps_uptime_and_table_cleanly() {
        assert_eq!(format_etime("00:42"), "42s");
        assert_eq!(format_etime("05:09"), "5m 09s");
        assert_eq!(format_etime("02:15:30"), "2h 15m");
        assert_eq!(format_etime("3-04:10:00"), "3d 4h");
        assert_eq!(format_ps_table(&[]), "No running lma servers.\n");
        let table = format_ps_table(&[PsEntry {
            pid: Some(79252),
            host: "127.0.0.1".into(),
            port: 11438,
            status: "loaded".into(),
            models: vec![PsLoadedModel {
                name: "Zeta2.1:8B".into(),
                context_length: Some(4096),
            }],
            rss_bytes: Some(5 * 1024 * 1024 * 1024),
            uptime: Some("12m 30s".into()),
        }]);
        assert!(table.contains("Zeta2.1:8B"));
        assert!(table.contains("127.0.0.1:11438"));
        assert!(table.contains("4096"));
        assert!(table.contains("5.0 GiB"));
        assert!(table.contains("loaded"));
    }
}
