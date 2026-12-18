use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

fn lma() -> Command {
    Command::new(env!("CARGO_BIN_EXE_lma"))
}

fn isolated_lma(temp: &TempDir) -> Command {
    let mut command = lma();
    command.current_dir(&temp.0).env("PATH", "");
    command
}

fn stdout(output: &Output) -> String {
    String::from_utf8(output.stdout.clone()).unwrap()
}
fn stderr(output: &Output) -> String {
    String::from_utf8(output.stderr.clone()).unwrap()
}

struct TempDir(PathBuf);
impl TempDir {
    fn new() -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "lma-cli-test-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn color_never_leaks_into_pipes_or_machine_output() {
    let temp = TempDir::new();
    for (term, no_color) in [("xterm-256color", ""), ("xterm", "0"), ("dumb", "")] {
        for argv in [
            vec!["h"],
            vec!["-v"],
            vec!["l"],
            vec!["l", "-j"],
            vec!["l", "-d", "-j"],
            vec!["c", "example", "-d", "-j"],
            vec!["unknown-command"],
            vec!["q", "missing.gguf"],
        ] {
            let output = isolated_lma(&temp)
                .env_clear()
                .env("TERM", term)
                .env("NO_COLOR", no_color)
                .env("FORCE_COLOR", "1")
                .env("CLICOLOR_FORCE", "1")
                .args(&argv)
                .output()
                .unwrap();
            assert!(
                !output.stdout.contains(&0x1b),
                "{argv:?}: {}",
                stdout(&output)
            );
            assert!(
                !output.stderr.contains(&0x1b),
                "{argv:?}: {}",
                stderr(&output)
            );
            if argv.contains(&"-j") || argv.contains(&"-d") {
                assert!(output.status.success(), "{}", stderr(&output));
                serde_json::from_slice::<serde_json::Value>(&output.stdout).unwrap();
            }
        }
    }
    let output = isolated_lma(&temp)
        .arg("bad\x1b]8;;https://example.org\x07\r\n\u{202e}")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    let error = stderr(&output);
    assert!(!error.contains('\x1b') && !error.contains('\x07') && !error.contains('\u{202e}'));
    assert!(error.contains("\\u{1b}") && error.contains("\\u{202e}"));
}

// The optional PTY driver uses Python's standard library, not a shell or new crate.
// Pure Rust tests above and in terminal_style still run on every platform.
#[cfg(unix)]
#[derive(Clone, Copy)]
struct TerminalOptions {
    stdout: bool,
    stderr: bool,
    width: u16,
    term: &'static str,
    no_color: Option<&'static str>,
}

#[cfg(unix)]
impl Default for TerminalOptions {
    fn default() -> Self {
        Self {
            stdout: true,
            stderr: true,
            width: 80,
            term: "xterm-256color",
            no_color: None,
        }
    }
}

#[cfg(unix)]
#[derive(serde::Deserialize)]
struct TerminalOutput {
    code: i32,
    stdout: String,
    stderr: String,
}

#[cfg(unix)]
fn terminal_lma(temp: &TempDir, argv: &[&str], options: TerminalOptions) -> Option<TerminalOutput> {
    const DRIVER: &str = r#"
import errno, fcntl, json, os, pty, struct, subprocess, sys, tempfile, termios, threading
binary, cwd, settings = sys.argv[1:4]
settings = json.loads(settings)
env = {
    'PATH': '', 'TERM': settings['term'], 'HOME': cwd + '/missing-home',
    'USERPROFILE': cwd + '/missing-home', 'OLLAMA_MODELS': cwd + '/missing-ollama',
}
if settings['no_color'] is not None:
    env['NO_COLOR'] = settings['no_color']
streams, masters, results = [], [], [bytearray(), bytearray()]
for enabled in (settings['stdout'], settings['stderr']):
    if enabled:
        master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack('HHHH', 24, settings['width'], 0, 0))
        streams.append(os.fdopen(slave, 'wb', buffering=0))
        masters.append(master)
    else:
        streams.append(tempfile.TemporaryFile())
        masters.append(None)
def claim_terminal():
    for stream, master in zip(streams, masters):
        if master is not None:
            fcntl.ioctl(stream.fileno(), termios.TIOCSCTTY, 0)
            break
def read_terminal(index, master):
    while True:
        try:
            chunk = os.read(master, 65536)
        except OSError as error:
            if error.errno == errno.EIO:
                break
            raise
        if not chunk:
            break
        results[index].extend(chunk)
threads = []
for index, master in enumerate(masters):
    if master is not None:
        thread = threading.Thread(target=read_terminal, args=(index, master), daemon=True)
        thread.start()
        threads.append(thread)
child = subprocess.Popen([binary] + sys.argv[4:], cwd=cwd, env=env,
    stdin=subprocess.DEVNULL, stdout=streams[0], stderr=streams[1],
    start_new_session=True, preexec_fn=claim_terminal)
for index, master in enumerate(masters):
    if master is not None:
        streams[index].close()
try:
    code = child.wait(timeout=15)
finally:
    if child.poll() is None:
        child.kill()
        child.wait()
for thread in threads:
    thread.join(timeout=5)
    assert not thread.is_alive(), 'PTY output reader timed out'
for index, master in enumerate(masters):
    if master is None:
        streams[index].seek(0)
        results[index].extend(streams[index].read())
        streams[index].close()
    else:
        os.close(master)
print(json.dumps(dict(code=code,
    stdout=results[0].decode('utf-8').replace('\r\n', '\n'),
    stderr=results[1].decode('utf-8').replace('\r\n', '\n'))))
"#;
    let settings = serde_json::json!({
        "stdout": options.stdout, "stderr": options.stderr, "width": options.width,
        "term": options.term, "no_color": options.no_color,
    });
    let output = match Command::new("python3")
        .args(["-c", DRIVER, env!("CARGO_BIN_EXE_lma")])
        .arg(&temp.0)
        .arg(settings.to_string())
        .args(argv)
        .output()
    {
        Ok(output) => output,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            eprintln!("skipping optional PTY color test: python3 is unavailable");
            return None;
        }
        Err(error) => panic!("cannot run PTY test driver: {error}"),
    };
    assert!(output.status.success(), "PTY driver: {}", stderr(&output));
    Some(serde_json::from_slice(&output.stdout).unwrap())
}

#[cfg(unix)]
fn without_sgr(text: &str) -> String {
    let mut plain = String::new();
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c != '\x1b' {
            plain.push(c);
            continue;
        }
        assert_eq!(chars.next(), Some('['), "only styling SGR is allowed");
        loop {
            match chars.next() {
                Some('m') => break,
                Some(c) if c.is_ascii_digit() || c == ';' => {}
                other => panic!("unexpected terminal escape: {other:?}"),
            }
        }
    }
    plain
}

#[cfg(unix)]
#[test]
fn terminal_color_respects_each_stream_no_color_and_dumb() {
    let temp = TempDir::new();
    for options in [
        TerminalOptions::default(),
        TerminalOptions {
            no_color: Some(""),
            ..Default::default()
        },
        TerminalOptions {
            no_color: Some("0"),
            ..Default::default()
        },
        TerminalOptions {
            no_color: Some("1"),
            ..Default::default()
        },
        TerminalOptions {
            term: "dumb",
            ..Default::default()
        },
        TerminalOptions {
            stdout: false,
            ..Default::default()
        },
        TerminalOptions {
            stderr: false,
            ..Default::default()
        },
    ] {
        let color = options.term != "dumb" && !options.no_color.is_some_and(|v| !v.is_empty());
        for argv in [vec!["h"], vec!["-v"], vec!["nss", "chat", "--help"]] {
            let Some(output) = terminal_lma(&temp, &argv, options) else {
                return;
            };
            assert_eq!(output.code, 0, "{}", output.stderr);
            assert_eq!(output.stdout.contains('\x1b'), color && options.stdout);
            let piped = isolated_lma(&temp)
                .env_clear()
                .args(&argv)
                .output()
                .unwrap();
            assert_eq!(without_sgr(&output.stdout), stdout(&piped));
            assert!(output.stderr.is_empty());
        }
        for (argv, code) in [(vec!["unknown-command"], 2), (vec!["q", "missing.gguf"], 1)] {
            let Some(output) = terminal_lma(&temp, &argv, options) else {
                return;
            };
            assert_eq!(output.code, code, "{}", output.stderr);
            assert_eq!(output.stderr.contains('\x1b'), color && options.stderr);
            assert!(without_sgr(&output.stderr).starts_with("lma: "));
            assert!(output.stdout.is_empty());
        }
    }
}

#[cfg(unix)]
#[test]
fn terminal_model_lists_fit_width_and_keep_json_and_warnings_separate() {
    use unicode_width::UnicodeWidthStr;
    let temp = TempDir::new();
    let models = temp.0.join("models");
    fs::create_dir(&models).unwrap();
    let filename = "模型-very-long-model-name-that-needs-wrapping.gguf";
    fs::write(models.join(filename), b"GGUFfixture").unwrap();
    let warning_file = "not-a-directory\x1b[2J\u{202e}";
    fs::write(temp.0.join(warning_file), b"fixture").unwrap();
    for width in [24, 60, 80, 120] {
        let options = TerminalOptions {
            width,
            ..Default::default()
        };
        let Some(output) = terminal_lma(&temp, &["l"], options) else {
            return;
        };
        assert_eq!(output.code, 0, "{}", output.stderr);
        assert!(output.stdout.contains('\x1b'));
        let plain = without_sgr(&output.stdout);
        assert!(
            plain.lines().all(|line| line.width() <= usize::from(width)),
            "{width}: {plain}"
        );
        if width < 76 {
            assert!(plain.starts_with("INSTALLED MODELS"));
            assert!(!plain.contains('…'));
        } else {
            assert!(plain.starts_with("NAME"));
            assert!(plain.contains("SOURCE") && plain.contains("SIZE") && plain.contains("MODEL"));
            assert!(plain.contains('…'));
        }
    }
    for options in [
        TerminalOptions::default(),
        TerminalOptions {
            no_color: Some("1"),
            ..Default::default()
        },
        TerminalOptions {
            stdout: false,
            ..Default::default()
        },
        TerminalOptions {
            stderr: false,
            ..Default::default()
        },
        TerminalOptions {
            term: "dumb",
            ..Default::default()
        },
    ] {
        let Some(output) = terminal_lma(&temp, &["l", "-dr", warning_file], options) else {
            return;
        };
        assert_eq!(output.code, 0, "{}", output.stderr);
        let color = options.term != "dumb" && options.no_color.is_none();
        assert_eq!(output.stdout.contains('\x1b'), color && options.stdout);
        assert_eq!(output.stderr.contains('\x1b'), color && options.stderr);
        let warning = without_sgr(&output.stderr);
        assert!(warning.contains("not a directory"));
        assert!(warning.contains("\\u{1b}") && warning.contains("\\u{202e}"));
        assert!(!warning.contains('\u{202e}'));
        if !options.stdout {
            assert!(output.stdout.starts_with("NAME"));
            assert!(output.stdout.contains(filename));
        }
        for argv in [vec!["l", "-j", "-dr", warning_file], vec!["l", "-d", "-j"]] {
            let Some(output) = terminal_lma(&temp, &argv, options) else {
                return;
            };
            assert_eq!(output.code, 0, "{}", output.stderr);
            assert!(!output.stdout.contains('\x1b'));
            assert!(output.stderr.is_empty());
            let json: serde_json::Value = serde_json::from_str(&output.stdout).unwrap();
            if !argv.contains(&"-d") {
                assert_eq!(json["models"][0]["name"], filename);
                assert!(!json["warnings"].as_array().unwrap().is_empty());
            }
        }
    }
}

#[cfg(unix)]
#[test]
fn terminal_model_names_escape_controls_but_json_preserves_original_data() {
    let temp = TempDir::new();
    let models = temp.0.join("models");
    fs::create_dir(&models).unwrap();
    let filename = "unsafe\x1b[2J\u{202e}\n.gguf";
    fs::write(models.join(filename), b"GGUFfixture").unwrap();
    for options in [
        TerminalOptions {
            width: 240,
            ..Default::default()
        },
        TerminalOptions {
            stdout: false,
            ..Default::default()
        },
    ] {
        let Some(output) = terminal_lma(&temp, &["l"], options) else {
            return;
        };
        assert_eq!(output.code, 0, "{}", output.stderr);
        let plain = without_sgr(&output.stdout);
        assert!(
            plain.contains("\\u{1b}") && plain.contains("\\u{202e}"),
            "{plain}"
        );
        assert!(!plain.contains('\u{202e}'));
        assert!(!plain.chars().any(|c| c.is_control() && c != '\n'));
        let Some(output) = terminal_lma(&temp, &["l", "-j"], options) else {
            return;
        };
        assert_eq!(output.code, 0, "{}", output.stderr);
        assert!(!output.stdout.contains('\x1b'));
        let json: serde_json::Value = serde_json::from_str(&output.stdout).unwrap();
        assert_eq!(json["models"][0]["name"], filename);
    }
}

#[test]
fn help_and_version_need_no_external_executable() {
    for argv in [
        vec![],
        vec!["nss", "help"],
        vec!["nss", "help", "serve"],
        vec!["nss", "help", "serve", "advanced"],
        vec!["nss", "help", "q", "--all"],
        vec!["nss", "serve", "--help-all"],
        vec!["nss", "quant", "--help"],
        vec!["nss", "help", "launch"],
        vec!["nss", "help", "lh"],
        vec!["nss", "launch", "--help"],
        vec!["nss", "lh", "-h"],
        vec!["nss", "help", "l", "advanced"],
        vec!["nss", "help", "chat", "--all"],
        vec!["nss", "launch", "--help-all"],
        vec!["nss", "list", "-h"],
        vec!["nss", "chat", "--help"],
        vec!["nss", "imagen", "--help"],
        vec!["nss", "import", "--help"],
        vec!["nss", "create", "--help"],
        vec!["nss", "help", "create"],
        vec!["nss", "create", "-h"],
        vec!["nss", "help", "create"],
        vec!["nss", "help", "import"],
        vec!["nss", "import", "-h"],
        vec!["nss", "transcribe", "--help"],
        vec!["nss", "help", "transcribe"],
        vec!["nss", "help", "transcribe", "advanced"],
        vec!["nss", "transcribe", "-h"],
        vec!["nss", "launch", "-h"],
        vec!["nss", "chat", "--help"],
        vec!["nss", "--help"],
        vec!["nss", "--version"],
    ] {
        let output = lma().env("PATH", "").args(argv).output().unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        assert!(stdout(&output).contains("lma"));
    }
}

#[test]
fn short_commands_pair_with_nss_and_removed_long_forms_are_actionable() {
    for (short, long) in [
        ("h", "help"),
        ("l", "list"),
        ("lh", "launch"),
        ("c", "chat"),
        ("t", "transcribe"),
        ("s", "serve"),
        ("sp", "stop"),
        ("q", "quantize"),
        ("f", "fetch"),
        ("i", "image"),
        ("it", "import"),
        ("ce", "create"),
        ("d", "delete"),
    ] {
        let short_output = lma().env("PATH", "").args([short, "-h"]).output().unwrap();
        let long_output = lma()
            .env("PATH", "")
            .args(["nss", long, "--help"])
            .output()
            .unwrap();
        assert!(
            short_output.status.success(),
            "{short}: {}",
            stderr(&short_output)
        );
        assert!(
            long_output.status.success(),
            "{long}: {}",
            stderr(&long_output)
        );
        assert_eq!(stdout(&short_output), stdout(&long_output));
    }
    let temp = TempDir::new();
    for old in [
        "help",
        "serve",
        "server",
        "stop",
        "launch",
        "list",
        "chat",
        "transcribe",
        "quantize",
        "quant",
        "fetch",
        "image",
        "imagen",
        "image-gen",
        "img",
        "import",
        "create",
        "delete",
    ] {
        let output = isolated_lma(&temp).args([old, "--help"]).output().unwrap();
        assert_eq!(output.status.code(), Some(2), "{old}: {}", stderr(&output));
        assert!(stderr(&output).contains(&format!("lma nss {old}")));
        assert!(stderr(&output).contains("lma nss help"));
        assert!(stdout(&output).is_empty());
        let help = isolated_lma(&temp)
            .args(["nss", old, "--help"])
            .output()
            .unwrap();
        assert!(help.status.success(), "{old}: {}", stderr(&help));
        assert!(stdout(&help).contains("lma"));
        assert!(stderr(&help).is_empty());
        assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
    }
    let help = isolated_lma(&temp)
        .args(["nss", "lh", "--help"])
        .output()
        .unwrap();
    assert!(help.status.success(), "{}", stderr(&help));
    assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
}

#[test]
fn canonical_root_dry_runs_match_explicit_nss_configuration_for_every_family() {
    let temp = TempDir::new();
    let cases: &[(&[&str], &[&str], &str)] = &[
        (
            &[
                "s",
                "-p",
                "missing.gguf",
                "-c",
                "8k",
                "-t",
                "2",
                "-g",
                "cpu",
                "-b",
                "32",
                "-mh",
                "8",
                "-f",
                "on",
                "-pr",
                "projector.gguf",
                "-ce",
                "plain",
                "-pe",
                "-n",
                "-k",
                "q8_0",
                "-mk",
                "mmap",
                "-a",
                "openai",
                "-ct",
                "zed",
                "-ht",
                "localhost",
                "-pt",
                "9001",
                "-ay",
                "parity-secret",
            ],
            &[
                "serve",
                "--path",
                "missing.gguf",
                "--ctx-size",
                "8k",
                "--threads",
                "2",
                "--gpu",
                "cpu",
                "--batch-size",
                "32",
                "--ubatch-size",
                "8",
                "--flash-attn",
                "on",
                "--projector",
                "projector.gguf",
                "--chat-template",
                "plain",
                "--prompt-cache",
                "--no-prompt-cache",
                "--kv-cache",
                "q8_0",
                "--memory-fallback",
                "mmap",
                "--api",
                "openai",
                "--client",
                "zed",
                "--host",
                "localhost",
                "--port",
                "9001",
                "--api-key",
                "parity-secret",
            ],
            "serve",
        ),
        (
            &[
                "c",
                "-m=model.gguf",
                "-or=missing-store",
                "-g=cpu",
                "-e=16",
                "-i",
            ],
            &[
                "chat",
                "--model=model.gguf",
                "--ollama-dir=missing-store",
                "--gpu=cpu",
                "--expert-cache-mib=16",
                "--interactive",
            ],
            "launch",
        ),
        (
            &[
                "lh",
                "-o=local:latest",
                "-or=missing-store",
                "-tt=codex",
                "-ct=zed",
                "-a=ollama",
                "-i",
            ],
            &[
                "launch",
                "--ollama=local:latest",
                "--ollama-dir=missing-store",
                "--target=codex",
                "--client=zed",
                "--api=ollama",
                "--interactive",
            ],
            "launch",
        ),
        (
            &[
                "sp",
                "-m=local:latest",
                "-ht=localhost",
                "-p=9002",
                "-a=parity-secret",
            ],
            &[
                "stop",
                "--model=local:latest",
                "--host=localhost",
                "--port=9002",
                "--api-key=parity-secret",
            ],
            "stop",
        ),
        (
            &[
                "l",
                "tiny",
                "-j",
                "-dr=first",
                "-dr",
                "second",
                "-o=missing-store",
            ],
            &[
                "list",
                "tiny",
                "--json",
                "--dir=first",
                "--dir",
                "second",
                "--ollama-dir=missing-store",
            ],
            "list",
        ),
        (
            &[
                "q",
                "in.gguf",
                "-t=q8_0",
                "-ts=2",
                "-o=out.gguf",
                "-p",
                "-l",
                "-a",
                "-f",
            ],
            &[
                "quantize",
                "in.gguf",
                "--type=q8_0",
                "--threads=2",
                "--out=out.gguf",
                "--pure",
                "--leave-output-tensor",
                "--allow-requantize",
                "--force",
            ],
            "quantize",
        ),
        (
            &[
                "f",
                "owner/repo",
                "-oe",
                "-le",
                "-l",
                "-f=weights.gguf",
                "-o=downloads",
            ],
            &[
                "fetch",
                "owner/repo",
                "--ollama-database",
                "--lm-studio-database",
                "--list",
                "--file=weights.gguf",
                "--out=downloads",
            ],
            "fetch",
        ),
        (
            &[
                "i",
                "-m=sd15",
                "-p=a fox",
                "-n=blurry",
                "-o=fox.png",
                "-t=tokenizer.json",
                "-w=64",
                "-ht=128",
                "-s=3",
                "-sd=0",
                "-g=1",
                "-de=cpu",
                "-a=8",
                "-gs",
            ],
            &[
                "image",
                "--model=sd15",
                "--prompt=a fox",
                "--negative-prompt=blurry",
                "--out=fox.png",
                "--tokenizer=tokenizer.json",
                "--width=64",
                "--height=128",
                "--steps=3",
                "--seed=0",
                "--guidance=1",
                "--device=cpu",
                "--attention-slicing=8",
                "--sequential-guidance",
            ],
            "image",
        ),
        (
            &[
                "t",
                "-m=whisper",
                "-a=missing.wav",
                "-l=en",
                "-t=2",
                "-g=off",
                "-j",
            ],
            &[
                "transcribe",
                "--model=whisper",
                "--audio=missing.wav",
                "--language=en",
                "--threads=2",
                "--gpu=off",
                "--json",
            ],
            "transcribe",
        ),
    ];
    for &(root, nss, family) in cases {
        let run = |prefix: &[&str], argv: &[&str], dry_run: &str| {
            isolated_lma(&temp)
                .env_clear()
                .env("PATH", "")
                .env("HOME", temp.0.join("missing-home"))
                .env("OLLAMA_MODELS", temp.0.join("missing-store"))
                .stdin(std::process::Stdio::null())
                .args(prefix)
                .args(argv)
                .arg(dry_run)
                .args(if argv.contains(&"-j") || argv.contains(&"--json") {
                    vec![]
                } else {
                    vec!["-j"]
                })
                .output()
                .unwrap()
        };
        let short = run(&[], root, "-d");
        let long = run(&["nss"], nss, "--dry-run");
        assert!(short.status.success(), "{root:?}: {}", stderr(&short));
        assert!(long.status.success(), "{nss:?}: {}", stderr(&long));
        let short_plan: serde_json::Value = serde_json::from_str(&stdout(&short)).unwrap();
        let long_plan: serde_json::Value = serde_json::from_str(&stdout(&long)).unwrap();
        assert_eq!(short_plan, long_plan, "{root:?} vs {nss:?}");
        assert_eq!(short_plan["command"], family);
        assert_eq!(short_plan["dry_run"], true);
        if root[0] == "c" || root[0] == "lh" {
            assert_eq!(
                short_plan["options"]["mode"],
                if root[0] == "c" { "chat" } else { "launch" }
            );
            assert_eq!(short_plan["options"]["interactive"], true);
        }
        assert!(!stdout(&short).contains("parity-secret"));
        assert!(!stdout(&long).contains("parity-secret"));
        assert_eq!(stderr(&short), stderr(&long));
        assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
    }
}

#[test]
fn canonical_create_and_import_reach_the_same_runtime_validation_as_nss() {
    let temp = TempDir::new();
    fs::create_dir(temp.0.join("local-hf")).unwrap();
    let cases: &[(&[&str], &[&str], &str)] = &[
        (
            &[
                "ce",
                "local",
                "-f=missing-Modelfile",
                "-o=missing-store",
                "-d",
            ],
            &[
                "nss",
                "create",
                "local",
                "--file=missing-Modelfile",
                "--ollama-dir=missing-store",
                "--dry-run",
            ],
            "missing-Modelfile",
        ),
        (
            &[
                "it",
                "-o=local:latest",
                "-or=missing-store",
                "-ot=new.gguf",
                "-d",
            ],
            &[
                "nss",
                "import",
                "--ollama=local:latest",
                "--ollama-dir=missing-store",
                "--out=new.gguf",
                "--dry-run",
            ],
            "cannot access Ollama model store",
        ),
        (
            &[
                "it",
                "-m=local:latest",
                "-or=missing-store",
                "-ot=new.gguf",
                "-d",
            ],
            &[
                "nss",
                "import",
                "--model=local:latest",
                "--ollama-dir=missing-store",
                "--out=new.gguf",
                "--dry-run",
            ],
            "cannot access Ollama model store",
        ),
        (
            &["it", "-hr=local-hf", "-ot=new.gguf", "-d"],
            &[
                "nss",
                "import",
                "--hf-dir=local-hf",
                "--out=new.gguf",
                "--dry-run",
            ],
            "config.json",
        ),
    ];
    for &(root, nss, expected) in cases {
        let run = |argv: &[&str]| {
            isolated_lma(&temp)
                .env_clear()
                .env("PATH", "")
                .env("HOME", temp.0.join("missing-home"))
                .args(argv)
                .output()
                .unwrap()
        };
        let short = run(root);
        let long = run(nss);
        assert_eq!(short.status.code(), Some(1), "{root:?}: {}", stderr(&short));
        assert_eq!(long.status.code(), Some(1), "{nss:?}: {}", stderr(&long));
        assert_eq!(stderr(&short), stderr(&long));
        assert!(
            stderr(&short).contains(expected),
            "{root:?}: {}",
            stderr(&short)
        );
        assert!(stdout(&short).is_empty());
        assert!(stdout(&long).is_empty());
        assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 1);
        assert_eq!(fs::read_dir(temp.0.join("local-hf")).unwrap().count(), 0);
    }
}

#[test]
fn root_rejects_all_long_flags_and_legacy_option_aliases_even_after_help() {
    let temp = TempDir::new();
    let host_flags = "--model --path --ollama --ollama-dir --ctx-size --context --threads --gpu --n-gpu-layers --batch --batch-size --micro-batch --ubatch-size --flash --flash-attn --projector --mmproj --chat-template --prompt-cache --no-prompt-cache --kv-cache --memory-fallback --expert-cache-mib --api --client --host --port --api-key --target --interactive --mode -od";
    for (family, flags) in [
        ("s", host_flags),
        ("c", host_flags),
        ("lh", host_flags),
        ("sp", "--model --host --port --api-key"),
        ("l", "--json --dir --ollama-dir -od"),
        (
            "q",
            "--type --threads --out --pure --leave-output --leave-output-tensor --allow-requantize --force -q",
        ),
        (
            "f",
            "--list --file --out --output --ollama-database --lm-studio-database",
        ),
        (
            "i",
            "--model --model-dir --prompt --negative-prompt --out --output --tokenizer --width --height --steps --seed --guidance --device --attention-slicing --sequential-guidance",
        ),
        (
            "it",
            "--model --ollama --ollama-dir --hf-dir --out --output -od",
        ),
        ("ce", "--file --ollama-dir -od"),
        ("t", "--model --audio --language --threads --gpu --json"),
    ] {
        for flag in flags.split_whitespace().chain([
            "--",
            "--help",
            "--help-all",
            "--version",
            "--dry-run",
            "--future-option",
            "-V",
        ]) {
            for argv in [
                vec![family, flag],
                vec![family, "-h", flag],
                vec![family, flag, "-h"],
            ] {
                let output = isolated_lma(&temp).args(&argv).output().unwrap();
                assert_eq!(
                    output.status.code(),
                    Some(2),
                    "{argv:?}: {}",
                    stdout(&output)
                );
                let error = stderr(&output);
                assert!(
                    error.contains("unsupported root option"),
                    "{argv:?}: {error}"
                );
                assert!(error.contains(flag), "{argv:?}: {error}");
                assert!(error.contains("lma nss help"), "{argv:?}: {error}");
                assert!(stdout(&output).is_empty());
            }
        }
    }
    for flag in ["--help", "--help-all", "--version", "--dry-run", "--", "-V"] {
        let output = isolated_lma(&temp).arg(flag).output().unwrap();
        assert_eq!(output.status.code(), Some(2));
        assert!(stdout(&output).is_empty());
        assert!(stderr(&output).contains("lma"));
    }
    assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
}

#[test]
fn stop_previews_are_local_redacted_and_do_not_start_or_contact_a_host() {
    let temp = TempDir::new();
    for prefix in [
        vec!["nss", "stop"],
        vec!["nss", "stop"],
        vec!["nss", "stop"],
        vec!["nss", "--dry-run", "--json", "stop"],
    ] {
        let mut command = isolated_lma(&temp);
        command.args(&prefix).args([
            "-m=llama3.2",
            "--host=localhost",
            "--port=9000",
            "--api-key=private-stop-key",
        ]);
        if !prefix.contains(&"--dry-run") {
            command.arg("--dry-run").arg("--json");
        }
        let output = command.output().unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        let plan: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
        assert_eq!(plan["command"], "stop");
        assert_eq!(plan["options"]["model"], "llama3.2");
        assert_eq!(plan["options"]["host"], "localhost");
        assert_eq!(plan["options"]["port"], 9000);
        assert_eq!(plan["options"]["api_key"], "[redacted]");
        assert!(!stdout(&output).contains("private-stop-key"));
    }
    let output = isolated_lma(&temp)
        .args(["nss", "stop", "--dry-run", "--json"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let plan: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
    assert!(plan["options"]["model"].is_null());
    assert_eq!(plan["options"]["host"], "127.0.0.1");
    assert_eq!(plan["options"]["port"], 8080);
    let output = isolated_lma(&temp)
        .args(["nss", "stop", "model.gguf", "--dry-run", "--json"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("lma s -p FILE"));
    assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
}

#[test]
fn explicit_paths_are_distinct_from_installed_names_and_modes_are_removed() {
    let temp = TempDir::new();
    for prefix in [
        vec!["nss", "serve"],
        vec!["nss", "chat"],
        vec!["nss", "launch"],
        vec!["nss", "serve"],
        vec!["nss", "chat"],
    ] {
        for (flag, expected) in [
            ("--model", PathBuf::from("tiny")),
            ("--path", PathBuf::from(".").join("tiny")),
        ] {
            let output = isolated_lma(&temp)
                .args(&prefix)
                .args([flag, "tiny", "--dry-run", "--json"])
                .output()
                .unwrap();
            assert!(output.status.success(), "{}", stderr(&output));
            let plan: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
            assert_eq!(plan["options"]["model"], serde_json::json!(expected));
        }
        for mode in ["chat", "host"] {
            let output = isolated_lma(&temp)
                .args(&prefix)
                .args(["--mode", mode, "--dry-run", "--json"])
                .output()
                .unwrap();
            assert_eq!(output.status.code(), Some(2));
            assert!(stderr(&output).contains("--mode has been removed"));
        }
    }
    let absolute = temp.0.join("not-loaded.gguf");
    let output = isolated_lma(&temp)
        .args(["nss", "serve", "--path"])
        .arg(&absolute)
        .arg("--dry-run")
        .arg("--json")
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let plan: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
    assert_eq!(plan["options"]["model"], serde_json::json!(absolute));
    assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
}

#[test]
fn modelfile_create_preview_registration_and_profile_resolution_never_load_or_copy_weights() {
    let temp = TempDir::new();
    let home = temp.0.join("home");
    fs::create_dir(&home).unwrap();
    let weights = temp.0.join("weights.gguf");
    fs::write(&weights, b"GGUFfixture").unwrap();
    fs::write(temp.0.join("Modelfile"), "FROM ./weights.gguf\nSYSTEM Be concise.\nPARAMETER temperature 0\nPARAMETER num_ctx 256\nPARAMETER num_gpu 0\n").unwrap();
    let run = |args: &[&str]| {
        isolated_lma(&temp)
            .env("HOME", &home)
            .env("USERPROFILE", &home)
            .env_remove("LMA_MODELS")
            .env("OLLAMA_MODELS", home.join("missing-ollama"))
            .args(args)
            .output()
            .unwrap()
    };
    let preview = run(&["nss", "create", "custom", "--dry-run", "--json"]);
    assert!(preview.status.success(), "{}", stderr(&preview));
    let root_preview = run(&["ce", "custom", "-f", "Modelfile", "-d", "-j"]);
    assert!(root_preview.status.success(), "{}", stderr(&root_preview));
    let preview: serde_json::Value = serde_json::from_str(&stdout(&preview)).unwrap();
    let root_preview: serde_json::Value = serde_json::from_str(&stdout(&root_preview)).unwrap();
    assert_eq!(root_preview, preview);
    assert_eq!(preview["definition"]["system"], "Be concise.");
    assert!(!home.join(".lma").exists());
    assert!(
        run(&["nss", "create", "custom", "-f", "Modelfile"])
            .status
            .success()
    );
    let registry = home.join(".lma/models/.registry-v1.json");
    let before = fs::read(&registry).unwrap();
    assert!(!run(&["nss", "create", "custom"]).status.success());
    assert_eq!(fs::read(&registry).unwrap(), before);
    assert_eq!(fs::read_dir(registry.parent().unwrap()).unwrap().count(), 2);
    assert_eq!(fs::read(&weights).unwrap(), b"GGUFfixture");
    let resolved = run(&["nss", "serve", "lma:custom:latest", "--dry-run", "--json"]);
    assert!(resolved.status.success(), "{}", stderr(&resolved));
    let plan: serde_json::Value = serde_json::from_str(&stdout(&resolved)).unwrap();
    assert_eq!(plan["options"]["definition"]["system"], "Be concise.");
    assert_eq!(plan["options"]["context"], 256);
    assert_eq!(plan["options"]["gpu_layers"], 0);
    let override_context = run(&[
        "nss",
        "serve",
        "lma:custom:latest",
        "--context",
        "512",
        "--dry-run",
        "--json",
    ]);
    assert!(
        override_context.status.success(),
        "{}",
        stderr(&override_context)
    );
    let plan: serde_json::Value = serde_json::from_str(&stdout(&override_context)).unwrap();
    assert_eq!(plan["options"]["context"], 512);

    // A bare alias must not fall through to same-named Ollama weights, and an
    // explicit Ollama selector must not inherit an unrelated lma definition.
    let store = home.join("ollama-store");
    let manifest = store.join("manifests/registry.ollama.ai/library/custom/latest");
    let digest = "1".repeat(64);
    let blob = store.join("blobs").join(format!("sha256-{digest}"));
    fs::create_dir_all(manifest.parent().unwrap()).unwrap();
    fs::create_dir_all(blob.parent().unwrap()).unwrap();
    fs::write(&blob, b"GGUFother").unwrap();
    fs::write(&manifest, serde_json::to_vec(&serde_json::json!({
        "schemaVersion": 2,
        "layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": format!("sha256:{digest}"), "size": 9}]
    })).unwrap()).unwrap();
    for (selector, expected_weights, expected_system) in [
        ("custom", &weights, serde_json::json!("Be concise.")),
        ("ollama:custom", &blob, serde_json::Value::Null),
    ] {
        let output = run(&[
            "nss",
            "serve",
            selector,
            "--ollama-dir",
            store.to_str().unwrap(),
            "--dry-run",
            "--json",
        ]);
        assert!(output.status.success(), "{}", stderr(&output));
        let plan: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
        assert_eq!(
            fs::canonicalize(plan["options"]["model"].as_str().unwrap()).unwrap(),
            fs::canonicalize(expected_weights).unwrap()
        );
        assert_eq!(plan["options"]["definition"]["system"], expected_system);
    }
    assert_eq!(fs::read(&weights).unwrap(), b"GGUFfixture");
    assert_eq!(fs::read(&blob).unwrap(), b"GGUFother");
}

#[test]
fn create_help_documents_the_supported_modelfile_subset_without_opening_files() {
    let temp = TempDir::new();
    for argv in [
        vec!["nss", "create", "--help"],
        vec!["nss", "help", "create", "advanced"],
        vec!["nss", "create", "-h"],
        vec!["nss", "help", "create"],
    ] {
        let output = isolated_lma(&temp).args(&argv).output().unwrap();
        assert!(output.status.success(), "{argv:?}: {}", stderr(&output));
        let help = stdout(&output);
        for expected in [
            "lma ce NAME",
            "lma nss create NAME",
            "-f PATH",
            "default: ./Modelfile",
            "FROM MODEL",
            "SYSTEM TEXT",
            "MESSAGE ROLE TEXT",
            "LICENSE TEXT",
            "TEMPLATE NAME",
            "temperature",
            "top_p",
            "seed",
            "num_predict",
            "num_ctx",
            "num_gpu",
            "num_thread",
            "num_batch",
            "u_batch",
            "Custom Ollama Go TEMPLATE",
            "rejected, not silently accepted",
            "1 MiB",
            "preview without registry writes",
            "not automatically discover",
        ] {
            assert!(
                help.contains(expected),
                "{argv:?}: missing {expected}: {help}"
            );
        }
        assert!(stderr(&output).is_empty());
        assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
    }
}

#[test]
fn create_argument_errors_are_rejected_before_modelfile_io() {
    let temp = TempDir::new();
    for argv in [
        vec!["nss", "create"],
        vec!["nss", "create", ""],
        vec!["nss", "create", "one", "two"],
        vec!["nss", "create", "one", "-f", "first", "--file", "second"],
        vec!["nss", "create", "one", "-f"],
        vec!["nss", "create", "one", "--file="],
        vec!["nss", "create", "one", "--file", "--dry-run"],
        vec!["nss", "create", "one", "--force"],
        vec!["nss", "create", "one", "--unknown"],
        vec!["nss", "create", "one", "--dry-run=true"],
        vec![
            "nss",
            "create",
            "one",
            "-od",
            "first",
            "--ollama-dir",
            "second",
        ],
        vec!["nss", "create", "../outside"],
        vec!["nss", "create", "ollama:one"],
        vec!["nss", "create", "one", "two"],
        vec!["nss", "create", "one", "--file=first", "-f=second"],
        vec!["nss", "create", "one", "--future-flag"],
    ] {
        let output = isolated_lma(&temp)
            .args(&argv)
            .arg("--dry-run")
            .output()
            .unwrap();
        assert_eq!(
            output.status.code(),
            Some(2),
            "{argv:?}: {}",
            stderr(&output)
        );
        assert!(stdout(&output).is_empty());
        assert!(!stderr(&output).is_empty());
        assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
    }
}

#[test]
fn serve_dry_run_never_autodiscovers_a_cwd_modelfile_or_serializes_override_bookkeeping() {
    let temp = TempDir::new();
    let modelfile = temp.0.join("Modelfile");
    fs::write(&modelfile, "RUN do-not-execute-or-parse-this\n").unwrap();
    let output = isolated_lma(&temp)
        .env("HOME", temp.0.join("missing-home"))
        .args([
            "nss",
            "serve",
            "missing-model.gguf",
            "--context=4096",
            "--chat-template=auto",
            "--dry-run",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let json: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
    assert_eq!(json["command"], "serve");
    assert!(json["options"].get("definition").is_none());
    assert!(json["options"].get("explicit_load").is_none());
    assert!(stderr(&output).is_empty());
    assert_eq!(
        fs::read_to_string(modelfile).unwrap(),
        "RUN do-not-execute-or-parse-this\n"
    );
    assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 1);
}

#[test]
fn preview_is_embedded_configuration_not_a_shell_command() {
    let output = lma()
        .args([
            "nss",
            "serve",
            "missing model.gguf",
            "--gpu",
            "all",
            "--context",
            "8k",
            "--api-key",
            "secret-value",
            "--dry-run",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let text = stdout(&output);
    assert!(!text.contains("secret-value"));
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(value["command"], "serve");
    assert_eq!(value["options"]["context"], 8192);
    assert_eq!(value["options"]["gpu_layers"], 999);
    assert_eq!(value["options"]["api_key"], "[redacted]");
}

#[test]
fn serve_gpu_default_is_feature_aware_and_explicit_cpu_always_wins() {
    let default_layers = if cfg!(any(
        feature = "metal",
        feature = "cuda",
        feature = "vulkan",
        feature = "rocm",
        all(target_os = "macos", target_arch = "aarch64")
    )) {
        999
    } else {
        0
    };
    for prefix in [
        vec!["nss", "serve"],
        vec!["nss", "server"],
        vec!["nss", "serve"],
    ] {
        for fallback in ["error", "mmap"] {
            for (flags, expected) in [
                (vec![], default_layers),
                (vec!["--gpu", "cpu"], 0),
                (vec!["--gpu=0"], 0),
                (vec!["--n-gpu-layers", "0"], 0),
                (vec!["--gpu", "all", "--gpu", "cpu"], 0),
                (vec!["--gpu", "1"], 1),
            ] {
                let output = lma()
                    .args(&prefix)
                    .args(["--model", "missing.gguf", "--memory-fallback", fallback])
                    .args(flags)
                    .arg("--dry-run")
                    .arg("--json")
                    .output()
                    .unwrap();
                assert!(output.status.success(), "{}", stderr(&output));
                let json: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
                assert_eq!(json["options"]["gpu_layers"], expected);
                assert_eq!(json["options"]["memory_fallback"], fallback);
                assert!(!stderr(&output).contains("Retrying"));
            }
        }
    }
}

#[test]
fn serve_help_explains_backend_defaults_and_actual_placement() {
    let output = lma().args(["nss", "serve", "--help"]).output().unwrap();
    assert!(output.status.success());
    let help = stdout(&output);
    for expected in [
        "default: all with Metal/CUDA/Vulkan/ROCm, else cpu",
        "actual placement",
        "not automatic memory fitting",
        "-g cpu",
    ] {
        assert!(help.contains(expected), "missing {expected}: {help}");
    }
}

#[test]
fn gpu_request_reports_runtime_availability_without_silent_fallback() {
    let temp = TempDir::new();
    let model = temp.0.join("header-only.gguf");
    // Enough for local header validation. With a GPU, the native loader must
    // preserve the malformed-model error; without one, availability fails first.
    fs::write(&model, b"GGUF\x03\x00\x00\x00").unwrap();
    let output = lma()
        .args(["nss", "serve"])
        .arg(&model)
        .args(["--gpu", "1"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    let error = stderr(&output);
    for expected in [
        "Backend request: compiled=cpu",
        "requested=gpu",
        "effective gpu_layers=1; mode=Requested",
    ] {
        assert!(error.contains(expected), "missing {expected}: {error}");
    }
    if error.contains("GPU offload available=false") {
        for expected in [
            "GPU layers requested (1) but no GPU backend is available",
            "metal (macOS)",
            "vulkan (Linux/Windows)",
            "-g cpu",
        ] {
            assert!(error.contains(expected), "missing {expected}: {error}");
        }
    } else {
        assert!(error.contains("GPU offload available=true"), "{error}");
        assert!(error.contains("failed to load"), "{error}");
        assert!(error.contains("header-only.gguf"), "{error}");
        assert!(!error.contains("no GPU backend is available"), "{error}");
    }
    assert!(!error.contains("Retrying"));
    assert!(!error.contains("CPU/pageable mmap weights"));
}

#[test]
fn memory_and_cache_options_are_opt_in_without_changing_gpu_selection() {
    let output = lma()
        .args([
            "nss",
            "serve",
            "m.gguf",
            "--gpu",
            "all",
            "--dry-run",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let json: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
    assert_eq!(json["options"]["memory_fallback"], "error");
    assert_eq!(json["options"]["expert_cache_mib"], 0);
    assert_eq!(json["options"]["micro_batch"], 128);
    assert_eq!(json["options"]["kv_cache"], "f16");
    assert_eq!(json["options"]["prompt_cache"], true);
    let output = lma()
        .args([
            "nss",
            "serve",
            "-m",
            "m.gguf",
            "--gpu",
            "all",
            "--memory-fallback",
            "mmap",
            "--kv-cache",
            "q8_0",
            "--flash",
            "on",
            "--no-prompt-cache",
            "--dry-run",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let json: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
    assert_eq!(json["options"]["memory_fallback"], "mmap");
    assert_eq!(json["options"]["gpu_layers"], 999);
    assert_eq!(json["options"]["kv_cache"], "q8_0");
    assert_eq!(json["options"]["prompt_cache"], false);
    assert!(!stderr(&output).contains("WARNING"));
}

#[test]
fn expert_cache_dry_runs_share_host_settings_across_command_families() {
    let temp = TempDir::new();
    for prefix in [
        vec!["nss", "serve"],
        vec!["nss", "chat"],
        vec!["nss", "chat"],
        vec!["nss", "launch"],
        vec!["nss", "serve"],
        vec!["nss", "chat"],
        vec!["nss", "launch"],
        vec!["nss", "lh"],
        vec!["nss", "serve", "--"],
        vec!["nss", "chat", "--"],
        vec!["nss", "launch", "--"],
    ] {
        for (flags, budget, micro_batch, gpu_layers) in [
            (vec![], 0, 128, 999),
            (vec!["--expert-cache-mib", "1"], 1, 128, 999),
            (vec!["--expert-cache-mib=1048576"], 1_048_576, 128, 999),
            (
                vec!["--expert-cache-mib=64", "--batch-size=32"],
                64,
                32,
                999,
            ),
            (
                vec!["--batch-size=32", "--expert-cache-mib=64"],
                64,
                32,
                999,
            ),
            (vec!["--expert-cache-mib=64", "--ubatch-size=1"], 64, 1, 999),
            (vec!["--ubatch-size=1", "--expert-cache-mib=64"], 64, 1, 999),
            (
                vec!["--expert-cache-mib=64", "--n-gpu-layers=0"],
                64,
                128,
                0,
            ),
            (
                vec!["--n-gpu-layers=1", "--expert-cache-mib=64"],
                64,
                128,
                1,
            ),
            (vec!["--expert-cache-mib=64", "--ubatch-size=2"], 64, 2, 999),
            (
                vec!["--ubatch-size=32", "--expert-cache-mib=64"],
                64,
                32,
                999,
            ),
        ] {
            let output = isolated_lma(&temp)
                .stdin(std::process::Stdio::null())
                .env("HOME", temp.0.join("missing-home"))
                .env("OLLAMA_MODELS", temp.0.join("missing-store"))
                .args(["nss", "--json"])
                .args(&prefix[1..])
                .args(["--path", "missing.gguf", "--n-gpu-layers=999"])
                .args(&flags)
                .arg("--dry-run")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{prefix:?} {flags:?}: {}",
                stderr(&output)
            );
            let json: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
            assert_eq!(json["dry_run"], true);
            assert_eq!(json["options"]["expert_cache_mib"], budget);
            assert_eq!(json["options"]["micro_batch"], micro_batch);
            assert_eq!(json["options"]["gpu_layers"], gpu_layers);
            assert!(json["options"].get("explicit_load").is_none());
            assert!(stderr(&output).is_empty(), "{}", stderr(&output));
            assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
        }
    }
}

#[test]
fn expert_cache_invalid_budgets_fail_before_loading_or_store_resolution() {
    let temp = TempDir::new();
    for prefix in [
        vec!["nss", "serve"],
        vec!["nss", "chat"],
        vec!["nss", "launch"],
        vec!["nss", "serve", "--"],
        vec!["nss", "chat", "--"],
        vec!["nss", "launch", "--"],
    ] {
        for flags in [
            vec!["--expert-cache-mib", "0"],
            vec!["--expert-cache-mib=0"],
            vec!["--expert-cache-mib=-1"],
            vec!["--expert-cache-mib=invalid"],
            vec!["--expert-cache-mib=1.5"],
            vec!["--expert-cache-mib=1k"],
            vec!["--expert-cache-mib=1048577"],
            vec!["--expert-cache-mib=4294967295"],
            vec!["--expert-cache-mib=4294967296"],
            vec!["--expert-cache-mib="],
            vec!["--expert-cache-mib"],
        ] {
            for dry_run in [false, true] {
                let mut command = isolated_lma(&temp);
                command
                    .args(&prefix)
                    .args([
                        "--ollama",
                        "missing:latest",
                        "--ollama-dir",
                        "missing-store",
                    ])
                    .args(&flags);
                if dry_run {
                    command.arg("--dry-run");
                }
                let output = command.output().unwrap();
                assert_eq!(
                    output.status.code(),
                    Some(2),
                    "{prefix:?} {flags:?}: {}",
                    stderr(&output)
                );
                assert!(stderr(&output).contains("--expert-cache-mib"));
                assert!(stdout(&output).is_empty());
                assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
            }
        }
    }
}

#[test]
fn expert_cache_rejects_projectors_in_either_order() {
    let temp = TempDir::new();
    for prefix in [
        vec!["nss", "serve"],
        vec!["nss", "chat"],
        vec!["nss", "launch"],
        vec!["nss", "serve"],
        vec!["nss", "chat"],
        vec!["nss", "launch"],
        vec!["nss", "serve", "--"],
        vec!["nss", "chat", "--"],
        vec!["nss", "launch", "--"],
    ] {
        for (flag, value, error) in [
            ("--projector", "missing-projector.gguf", "vision projector"),
            ("--mmproj", "missing-projector.gguf", "vision projector"),
        ] {
            if prefix.contains(&"--") && flag == "--micro-batch" {
                continue;
            }
            for cache_first in [false, true] {
                let cache = ["--expert-cache-mib", "64"];
                let incompatible = [flag, value];
                let (first, second) = if cache_first {
                    (cache, incompatible)
                } else {
                    (incompatible, cache)
                };
                let output = isolated_lma(&temp)
                    .args(&prefix)
                    .args(["--model", "missing.gguf"])
                    .args(first)
                    .args(second)
                    .arg("--dry-run")
                    .output()
                    .unwrap();
                assert_eq!(output.status.code(), Some(2), "{}", stderr(&output));
                assert!(stderr(&output).contains(error), "{}", stderr(&output));
                assert!(stdout(&output).is_empty());
                assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
            }
        }
    }
}

#[test]
fn expert_cache_help_documents_budget_backing_and_limits_without_a_model() {
    for prefix in [
        vec!["s", "-h"],
        vec!["c", "-h"],
        vec!["lh", "-h"],
        vec!["nss", "serve", "--help"],
        vec!["nss", "chat", "--help"],
        vec!["nss", "launch", "--help"],
    ] {
        let output = lma().env("PATH", "").args(&prefix).output().unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        let help = stdout(&output);
        for expected in [
            "-e N",
            "not total RSS",
            "mmap GGUF",
            "GPU-resident",
            "no projector",
            "requested batch/micro-batch",
            "2..16 local tokens",
            "-mh 16",
            "metadata/workspaces",
            "synchronous",
            "prefill",
            "Unsupported architectures error",
            "Modelfile",
        ] {
            assert!(
                help.contains(expected),
                "{prefix:?}: missing {expected}: {help}"
            );
        }
    }
}

#[test]
fn invalid_memory_and_cache_options_are_errors() {
    for flags in [
        vec!["--memory-fallback", "swap-on"],
        vec!["--kv-cache", "q8_0"],
        vec!["--kv-cache", "made-up"],
        vec!["--no-prompt-cache=true"],
    ] {
        let output = lma()
            .args(["nss", "serve", "m.gguf"])
            .args(flags)
            .arg("--dry-run")
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
    }
}

#[test]
fn ollama_preview_resolves_existing_blobs_and_projector_without_a_daemon() {
    let temp = TempDir::new();
    let manifest_dir = temp
        .0
        .join("manifests/registry.ollama.ai/library/vision-test");
    let blobs = temp.0.join("blobs");
    fs::create_dir_all(&manifest_dir).unwrap();
    fs::create_dir(&blobs).unwrap();
    let model_hash = "a".repeat(64);
    let projector_hash = "b".repeat(64);
    let model_path = blobs.join(format!("sha256-{model_hash}"));
    let projector_path = blobs.join(format!("sha256-{projector_hash}"));
    fs::write(&model_path, b"GGUFfixture").unwrap();
    fs::write(&projector_path, b"GGUFfixture").unwrap();
    let manifest = serde_json::json!({"schemaVersion":2,"layers":[
        {"mediaType":"application/vnd.ollama.image.model","digest":format!("sha256:{model_hash}")},
        {"mediaType":"application/vnd.ollama.image.projector","digest":format!("sha256:{projector_hash}")}
    ]});
    fs::write(manifest_dir.join("latest"), manifest.to_string()).unwrap();
    for (args, directory_flag) in [
        (
            vec!["nss", "serve", "--ollama", "vision-test"],
            "--ollama-dir",
        ),
        (vec!["nss", "serve", "-o", "vision-test"], "-od"),
        (
            vec!["nss", "serve", "-o=vision-test:latest"],
            "--ollama-dir",
        ),
        (vec!["nss", "serve", "-o", "vision-test:latest"], "-od"),
    ] {
        let output = lma()
            .env("PATH", "")
            .env("OLLAMA_MODELS", "/does-not-exist")
            .args(args)
            .arg(directory_flag)
            .arg(&temp.0)
            .arg("--dry-run")
            .arg("--json")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        let json: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
        assert_eq!(json["options"]["model"], model_path.to_str().unwrap());
        assert_eq!(
            json["options"]["projector"],
            projector_path.to_str().unwrap()
        );
        assert_eq!(json["options"]["model_id"], "vision-test:latest");
        assert!(stderr(&output).contains("are not applied"));
    }
    let output = lma()
        .env("OLLAMA_MODELS", &temp.0)
        .args([
            "nss",
            "serve",
            "ollama:vision-test",
            "--mmproj",
            "override.gguf",
            "--dry-run",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let json: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
    assert_eq!(json["options"]["projector"], "override.gguf");
    assert_eq!(fs::read(model_path).unwrap(), b"GGUFfixture");
    assert_eq!(fs::read(projector_path).unwrap(), b"GGUFfixture");
}

#[test]
fn quantization_preview_creates_no_files() {
    let temp = TempDir::new();
    let output = lma()
        .current_dir(&temp.0)
        .args([
            "nss",
            "quantize",
            "in.gguf",
            "--type",
            "q8_0",
            "--dry-run",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let json: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
    assert_eq!(json["command"], "quantize");
    assert_eq!(json["options"]["output"], "in.Q8_0.gguf");
    assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
}

#[test]
fn fetch_dry_run_defaults_to_combined_catalogs_without_network_or_files() {
    let temp = TempDir::new();
    for argv in [
        vec![
            "nss",
            "fetch",
            "  owner/repository  ",
            "--dry-run",
            "--json",
        ],
        vec!["f", "  owner/repository  ", "-d", "-j"],
    ] {
        let output = isolated_lma(&temp)
            .env("HOME", &temp.0)
            .env("USERPROFILE", &temp.0)
            .env("LMA_MODELS", "ignored-download-override")
            .args(&argv)
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        let plan: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
        assert_eq!(
            plan,
            serde_json::json!({
                "command": "fetch",
                "dry_run": true,
                "options": {
                    "query": "owner/repository",
                    "ollama_database": true,
                    "lm_studio_database": true,
                    "list": false,
                    "index": 50,
                    "file": null,
                    "output": temp.0.join(".lma/models")
                }
            })
        );
        assert!(stderr(&output).is_empty(), "{}", stderr(&output));
        assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
    }
}

#[test]
fn release_updater_is_short_at_root_and_dry_run_is_completely_local() {
    let temp = TempDir::new();
    for argv in [
        vec!["u", "-c", "-v", "0.4.0", "-d", "-j"],
        vec![
            "nss",
            "update",
            "--check",
            "--version",
            "v0.4.0",
            "--dry-run",
            "--json",
        ],
    ] {
        let output = isolated_lma(&temp)
            .env_clear()
            .env("PATH", "")
            .env("HOME", &temp.0)
            .env("GH_TOKEN", "not-a-real-secret")
            .args(argv)
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        let plan: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
        assert_eq!(
            plan,
            serde_json::json!({"command":"update","dry_run":true,"options":{"check":true,"version":"v0.4.0"}})
        );
        assert!(!stdout(&output).contains("not-a-real-secret"));
        assert!(stderr(&output).is_empty());
        assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
    }
    for argv in [
        vec!["h", "u"],
        vec!["nss", "help", "update"],
        vec!["u", "-h"],
    ] {
        let output = isolated_lma(&temp)
            .env_clear()
            .env("PATH", "")
            .args(argv)
            .output()
            .unwrap();
        assert!(output.status.success());
        assert!(stdout(&output).contains("SHA256SUMS"));
    }
    for argv in [
        vec!["update"],
        vec!["u", "--check"],
        vec!["u", "-v", "../bad"],
        vec!["nss", "u"],
    ] {
        assert!(
            !isolated_lma(&temp)
                .args(argv)
                .output()
                .unwrap()
                .status
                .success()
        );
    }
}

#[test]
fn fetch_popular_listing_and_index_are_network_free_in_dry_run() {
    let temp = TempDir::new();
    for (argv, expected) in [
        (vec!["f", "-l", "-d", "-j"], 50),
        (vec!["f", "-l", "-i", "20", "-d", "-j"], 20),
        (
            vec![
                "nss",
                "fetch",
                "--list",
                "--index=10",
                "--dry-run",
                "--json",
            ],
            10,
        ),
    ] {
        let output = isolated_lma(&temp)
            .env("HOME", &temp.0)
            .env("USERPROFILE", &temp.0)
            .args(argv)
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        let plan: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
        assert_eq!(plan["options"]["query"], "");
        assert_eq!(plan["options"]["index"], expected);
        assert_eq!(plan["options"]["list"], true);
        assert!(stderr(&output).is_empty());
        assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
    }
}

#[test]
fn fetch_default_is_independent_of_cwd_and_missing_home_never_falls_back_to_cwd() {
    let home = TempDir::new();
    let first = TempDir::new();
    let second = TempDir::new();
    for cwd in [&first, &second] {
        let output = isolated_lma(cwd)
            .env_clear()
            .env("PATH", "")
            .env("HOME", &home.0)
            .env("USERPROFILE", &home.0)
            .args(["nss", "fetch", "owner/repo", "--dry-run", "--json"])
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        let plan: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
        assert_eq!(
            plan["options"]["output"],
            serde_json::json!(home.0.join(".lma/models"))
        );
        for relative_home in [None, Some("relative-home")] {
            let mut command = isolated_lma(cwd);
            command.env_clear().env("PATH", "");
            if let Some(value) = relative_home {
                command.env("HOME", value).env("USERPROFILE", value);
            }
            let output = command
                .args(["nss", "fetch", "owner/repo", "--dry-run", "--json"])
                .output()
                .unwrap();
            assert_eq!(output.status.code(), Some(2));
            assert!(stderr(&output).contains("absolute home directory"));
        }
        let output = isolated_lma(cwd)
            .env_clear()
            .env("PATH", "")
            .args([
                "nss",
                "fetch",
                "owner/repo",
                "--out",
                ".",
                "--dry-run",
                "--json",
            ])
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        let plan: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
        assert_eq!(plan["options"]["output"], ".");
        assert_eq!(fs::read_dir(&cwd.0).unwrap().count(), 0);
    }
    assert_eq!(fs::read_dir(&home.0).unwrap().count(), 0);
}

#[test]
fn fetch_dry_run_honors_source_filters_and_selection_options() {
    let temp = TempDir::new();
    for (flags, ollama, lm_studio, file) in [
        (vec!["--ollama-database"], true, false, None),
        (
            vec!["--lm-studio-database", "--file", "weights/model.gguf"],
            false,
            true,
            Some("weights/model.gguf"),
        ),
        (
            vec!["--ollama-database", "--lm-studio-database"],
            true,
            true,
            None,
        ),
    ] {
        let output = isolated_lma(&temp)
            .args(["nss", "--dry-run", "--json", "fetch", "owner/repository"])
            .args(&flags)
            .args(["--list", "-o", "downloads"])
            .output()
            .unwrap();
        assert!(output.status.success(), "{flags:?}: {}", stderr(&output));
        let plan: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
        assert_eq!(plan["command"], "fetch");
        assert_eq!(plan["dry_run"], true);
        assert_eq!(plan["options"]["ollama_database"], ollama);
        assert_eq!(plan["options"]["lm_studio_database"], lm_studio);
        assert_eq!(plan["options"]["list"], true);
        assert_eq!(plan["options"]["file"], serde_json::json!(file));
        assert_eq!(plan["options"]["output"], "downloads");
        assert!(stderr(&output).is_empty(), "{}", stderr(&output));
        assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
    }
    let output = isolated_lma(&temp)
        .args([
            "nss",
            "fetch",
            "model",
            "--ollama-database",
            "--file",
            "model.gguf",
            "--dry-run",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("--lm-studio-database"));
    assert!(stdout(&output).is_empty());
    assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
}

#[test]
fn image_dry_run_needs_no_model_or_backend_and_creates_no_files() {
    let temp = TempDir::new();
    for argv in [
        vec![
            "nss",
            "image",
            "missing-sd15",
            "a red fox",
            "--dry-run",
            "--json",
        ],
        vec![
            "nss",
            "imagen",
            "missing-sd15",
            "a red fox",
            "--dry-run",
            "--json",
        ],
        vec![
            "nss",
            "image-gen",
            "missing-sd15",
            "a red fox",
            "--dry-run",
            "--json",
        ],
        vec![
            "nss",
            "img",
            "missing-sd15",
            "a red fox",
            "--dry-run",
            "--json",
        ],
        vec!["i", "missing-sd15", "a red fox", "-d", "-j"],
    ] {
        let output = isolated_lma(&temp).args(&argv).output().unwrap();
        assert!(output.status.success(), "{argv:?}: {}", stderr(&output));
        let plan: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
        assert_eq!(
            plan,
            serde_json::json!({
                "command": "image",
                "dry_run": true,
                "options": {
                    "model_dir": "missing-sd15",
                    "tokenizer": null,
                    "prompt": "a red fox",
                    "negative_prompt": "",
                    "output": "image.png",
                    "width": 512,
                    "height": 512,
                    "steps": 20,
                    "seed": 42,
                    "guidance": 7.5,
                    "device": "auto",
                    "attention_slicing": null
                }
            })
        );
        assert!(stderr(&output).is_empty(), "{}", stderr(&output));
        assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
    }
}

#[test]
fn nss_image_accepts_full_names_and_option_shortcuts() {
    let temp = TempDir::new();
    for command in ["image", "imagen", "image-gen", "img"] {
        let output = isolated_lma(&temp)
            .args([
                "nss",
                "--dry-run",
                "--json",
                command,
                "-m",
                "missing-sd15",
                "-p",
                "a red fox",
                "-n",
                "blurry",
                "-o",
                "result.png",
                "--tokenizer",
                "missing-tokenizer.json",
                "--width",
                "64",
                "--height",
                "1024",
                "--steps",
                "150",
                "--seed",
                "0",
                "--guidance",
                "1",
                "--device",
                "cpu",
                "--attention-slicing",
                "8",
            ])
            .output()
            .unwrap();
        assert!(output.status.success(), "{command}: {}", stderr(&output));
        let plan: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
        assert_eq!(plan["command"], "image");
        assert_eq!(plan["dry_run"], true);
        assert_eq!(
            plan["options"],
            serde_json::json!({
                "model_dir": "missing-sd15",
                "tokenizer": "missing-tokenizer.json",
                "prompt": "a red fox",
                "negative_prompt": "blurry",
                "output": "result.png",
                "width": 64,
                "height": 1024,
                "steps": 150,
                "seed": 0,
                "guidance": 1.0,
                "device": "cpu",
                "attention_slicing": 8
            })
        );
        assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
    }
}

#[test]
fn image_dry_run_still_validates_options() {
    let temp = TempDir::new();
    for (flags, message) in [
        (vec!["--width", "56"], "width and height"),
        (vec!["--width", "511"], "width and height"),
        (vec!["--height", "1032"], "width and height"),
        (vec!["--height", "65"], "width and height"),
        (vec!["--steps", "0"], "steps"),
        (vec!["--steps", "151"], "steps"),
        (vec!["--seed", "-1"], "seed"),
        (vec!["--guidance", "NaN"], "guidance"),
        (vec!["--guidance", "inf"], "guidance"),
        (vec!["--guidance", "0.5"], "guidance"),
        (vec!["--guidance", "21"], "guidance"),
        (vec!["--device", "unknown"], "device"),
        (vec!["--attention-slicing", "0"], "attention slicing"),
        (vec!["--attention-slicing", "3"], "attention slicing"),
        (
            vec!["--guidance", "1", "--attention-slicing", "16"],
            "positive divisor of 8",
        ),
        (vec!["-m", "other"], "model directory specified twice"),
        (vec!["-p", "other"], "prompt specified twice"),
        (vec!["extra"], "too many image arguments"),
    ] {
        let output = isolated_lma(&temp)
            .args([
                "nss",
                "image",
                "-m",
                "missing-sd15",
                "-p",
                "a red fox",
                "--dry-run",
            ])
            .args(&flags)
            .output()
            .unwrap();
        assert_eq!(
            output.status.code(),
            Some(2),
            "{flags:?}: {}",
            stderr(&output)
        );
        assert!(
            stderr(&output).contains(message),
            "{flags:?}: {}",
            stderr(&output)
        );
        assert!(stdout(&output).is_empty());
        assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
    }
    for args in [
        vec![],
        vec!["missing-sd15"],
        vec!["", "prompt"],
        vec!["missing-sd15", "   "],
    ] {
        let output = isolated_lma(&temp)
            .args(["nss", "image"])
            .args(&args)
            .arg("--dry-run")
            .output()
            .unwrap();
        assert_eq!(
            output.status.code(),
            Some(2),
            "{args:?}: {}",
            stderr(&output)
        );
        assert!(stdout(&output).is_empty());
    }
}

#[test]
fn nss_uses_supported_long_options() {
    let output = lma()
        .args([
            "nss",
            "--dry-run",
            "--json",
            "serve",
            "--model",
            "model.gguf",
            "--ctx-size",
            "8192",
        ])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let json: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
    assert_eq!(json["options"]["context"], 8192);
    let output = lma()
        .args([
            "nss",
            "quantize",
            "in",
            "out",
            "Q8_0",
            "4",
            "--dry-run",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let json: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
    assert_eq!(json["options"]["kind"], "Q8_0");
    assert_eq!(json["options"]["threads"], 4);
}

#[test]
fn nss_rejects_single_letter_commands_without_changing_normal_shortcuts() {
    for alias in ["s", "sp", "q", "f", "i", "it", "ce", "l", "c", "t", "h"] {
        for prefix in [vec!["nss"], vec!["nss", "--dry-run"]] {
            let output = lma().args(prefix).args([alias, "--help"]).output().unwrap();
            assert_eq!(output.status.code(), Some(2), "alias {alias} was accepted");
            assert!(stderr(&output).contains("root short commands are disabled"));
        }
        let output = lma().args([alias, "-h"]).output().unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
    }
}

#[test]
fn nss_preserves_option_shortcuts_and_longer_command_aliases() {
    for command in ["serve", "server"] {
        for arguments in [vec!["-m", "model.gguf"], vec!["model.gguf"]] {
            let output = lma()
                .args(["nss", command])
                .args(arguments)
                .args(["-c", "8k", "-t", "2", "--gpu", "cpu", "--dry-run", "--json"])
                .output()
                .unwrap();
            assert!(output.status.success(), "{}", stderr(&output));
            let config: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
            assert_eq!(config["options"]["context"], 8192);
            assert_eq!(config["options"]["threads"], 2);
        }
    }
    for command in ["quantize", "quant"] {
        let output = lma()
            .args([
                "nss",
                command,
                "in.gguf",
                "-o",
                "out.gguf",
                "-q",
                "q8_0",
                "-t",
                "2",
                "--dry-run",
                "--json",
            ])
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        let config: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
        assert_eq!(config["options"]["kind"], "Q8_0");
        assert_eq!(config["options"]["output"], "out.gguf");
    }
    for argv in [
        vec!["nss", "-h"],
        vec!["nss", "serve", "-h"],
        vec!["nss", "quantize", "-h"],
    ] {
        let output = lma().args(argv).output().unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
    }
}

#[test]
fn executable_selection_and_unknown_features_are_rejected() {
    for argv in [
        vec!["nss", "serve", "m", "--backend", "program"],
        vec!["nss", "serve", "--backend-help"],
        vec!["nss", "serve", "m", "--", "--jinja"],
        vec!["nss", "serve", "--model", "m", "--future-option"],
        vec!["nss", "quantize", "in", "--importance", "matrix"],
    ] {
        let output = lma().args(argv).output().unwrap();
        assert_eq!(output.status.code(), Some(2));
        assert!(stderr(&output).contains("unsupported"));
    }
}

#[test]
fn old_executable_environment_variables_are_not_used() {
    let output = lma()
        .env("LMA_SERVER", "do-not-run-me")
        .env("LMA_QUANTIZE", "do-not-run-me")
        .env("PATH", "")
        .args(["nss", "serve", "m", "--dry-run"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(!stdout(&output).contains("do-not-run-me"));
}

#[test]
fn quantization_refuses_missing_input_without_creating_output() {
    let temp = TempDir::new();
    let output = lma()
        .current_dir(&temp.0)
        .env("PATH", "")
        .args(["nss", "quantize", "missing.gguf"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(stderr(&output).contains("cannot access input"));
    assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
}

#[test]
fn quantization_never_overwrites_input_including_nss() {
    let temp = TempDir::new();
    let input = temp.0.join("model.gguf");
    fs::write(&input, "original model").unwrap();
    for command in [vec!["nss", "quantize"], vec!["nss", "quantize"]] {
        let output = lma()
            .args(command)
            .arg(&input)
            .arg(&input)
            .arg("--force")
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1));
        assert!(stderr(&output).contains("same file"));
        assert_eq!(fs::read_to_string(&input).unwrap(), "original model");
    }
}

#[test]
fn quantization_existing_output_requires_force() {
    let temp = TempDir::new();
    let input = temp.0.join("in.gguf");
    let output_path = temp.0.join("out.gguf");
    fs::write(&input, "input").unwrap();
    fs::write(&output_path, "original output").unwrap();
    let output = lma()
        .args(["nss", "quantize"])
        .arg(&input)
        .arg(&output_path)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(stderr(&output).contains("--force"));
    assert_eq!(fs::read_to_string(&output_path).unwrap(), "original output");
}

#[test]
fn root_help_is_a_local_versioned_command_tree() {
    let temp = TempDir::new();
    let output = isolated_lma(&temp)
        .env_clear()
        .env("PATH", "")
        .env("HOME", temp.0.join("missing-home"))
        .env("OLLAMA_MODELS", temp.0.join("missing-store"))
        .args(["-h"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let text = stdout(&output);
    assert!(text.starts_with(concat!("lma ", env!("CARGO_PKG_VERSION"))));
    for expected in [
        "├─ h [COMMAND]",
        "├─ l [FILTER]",
        "├─ lh [NAME]",
        "├─ c [NAME]",
        "├─ t [OPTIONS]",
        "├─ s [NAME]",
        "├─ sp [-m NAME]",
        "│  ├─ s -p FILE",
        "│  └─ s -ct PRESET",
        "├─ q INPUT",
        "├─ f [QUERY]",
        "├─ it",
        "├─ ce NAME",
        "├─ i DIR PROMPT",
        "imagen",
        "└─ nss COMMAND",
        "lma nss help",
        "lma nss list",
        "lma nss launch",
        "lma nss chat",
        "lma nss transcribe",
        "lma nss stop",
        "lma COMMAND -h",
        "lma h s -a",
        "lma nss help serve advanced",
    ] {
        assert!(text.contains(expected), "missing {expected}: {text}");
    }
    assert!(text.lines().count() <= 52, "root help should stay concise");
    assert!(stderr(&output).is_empty());
    assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
}

#[test]
fn command_help_describes_connection_and_imagegen_limits() {
    for command in ["serve", "launch", "chat"] {
        let output = lma()
            .env("PATH", "")
            .args(["nss", command, "--help"])
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        let help = stdout(&output);
        for expected in ["-a ", "-ct ", "-d ", "-g ", "-or ", "-p "] {
            assert!(help.contains(expected), "{command}: missing {expected}");
        }
        for client in ["zed", "vscode", "opencode"] {
            assert!(help.contains(client), "{command}: missing {client}");
        }
    }
    let output = lma()
        .env("PATH", "")
        .args(["nss", "help", "serve", "advanced"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let help = stdout(&output);
    for expected in [
        "/v1/messages",
        "/v1/messages/count_tokens",
        "HTTP 200",
        "{\"input_tokens\":N}",
        "served GGUF tokenizer",
        "applied chat template",
        "generation special tokens",
        "not Anthropic's proprietary token count",
        "/v1/responses",
        "constrained/buffered",
        "native streaming",
        "client-executed",
        "no hosted shell",
        "not full",
        "Tools",
        "unsupported",
        "n             1..128",
        "top_logprobs",
        "best_of:1..128",
        "/v1/files",
        "storage on Windows/FreeBSD is not yet supported",
    ] {
        assert!(help.contains(expected), "HTTP help missing {expected}");
    }
    for obsolete in [
        "count_tokens returns HTTP 400",
        "exact token counting unsupported",
        "unsupported count_tokens endpoint",
        "n             1 only",
        "Token logprobs, n>1",
    ] {
        assert!(!help.contains(obsolete), "obsolete HTTP help: {obsolete}");
    }
    let output = lma()
        .env("PATH", "")
        .args(["nss", "imagen", "--help"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let help = stdout(&output);
    for expected in [
        "SD1.5",
        "source builds",
        "No automatic model downloads",
        "not GGUF, SDXL, Flux",
        "-a N",
        "Unavailable: Candle 0.11 tensor-rank bug",
        "rejects any value before loading weights",
        "-d can still preview config",
        "omit this flag for generation",
    ] {
        assert!(help.contains(expected), "image help missing {expected}");
    }
}

#[test]
fn terminal_reply_caps_are_configurable_without_changing_host_api_limits() {
    let temp = TempDir::new();
    for argv in [
        vec!["c", "model", "-ts", "off", "-c", "8k", "-d", "-j"],
        vec!["lh", "model", "-ts", "0", "-d", "-j"],
        vec![
            "nss",
            "chat",
            "model",
            "--tokens",
            "off",
            "--dry-run",
            "--json",
        ],
    ] {
        let output = isolated_lma(&temp).args(argv).output().unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        let plan: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(plan["options"]["chat_tokens"], 0);
    }
    let output = isolated_lma(&temp)
        .args(["c", "model", "-ts", "2048", "-c", "8k", "-d", "-j"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let plan: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(plan["options"]["chat_tokens"], 2048);
    for argv in [
        vec!["c", "model", "-ts", "4096", "-d", "-j"],
        vec!["c", "model", "-ts", "nope", "-d", "-j"],
        vec!["c", "model", "-ts=-1", "-d", "-j"],
        vec!["c", "model", "--tokens", "off", "-d", "-j"],
        vec!["s", "model", "-ts", "off", "-d", "-j"],
        vec![
            "nss",
            "serve",
            "model",
            "--tokens",
            "off",
            "--dry-run",
            "--json",
        ],
    ] {
        let output = isolated_lma(&temp).args(&argv).output().unwrap();
        assert_eq!(output.status.code(), Some(2), "{argv:?}");
        assert!(output.stdout.is_empty());
    }
    assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
}

#[test]
fn terminal_help_documents_final_keys_slashes_and_attachment_limits() {
    let output = lma()
        .env("PATH", "")
        .args(["nss", "launch", "--help"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let help = stdout(&output);
    for expected in [
        "Up/Down",
        "Tab/Shift+Tab",
        "Left/Right",
        "Enter edits",
        "Esc cancels an edit or quits setup",
        "lma h c",
    ] {
        assert!(help.contains(expected), "launch help missing {expected}");
    }
    let output = lma()
        .env("PATH", "")
        .args(["nss", "chat", "--help"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let help = stdout(&output);
    for expected in [
        "Enter / Ctrl+Enter",
        "Shift+Enter",
        "Alt+Enter",
        "Newline fallback",
        "reported distinctly by the terminal",
        "Keyboard enhancement",
        "only on terminals supporting it",
        "Mouse wheel",
        "PgUp/PgDn",
        "Up / Down",
        "history is focused",
        "Home / End",
        "MARKDOWN DISPLAY",
        "headings, bold, italic",
        "inline/fenced code, lists, quotes, and links",
        "no commands are executed",
        "no URLs are opened",
        "Tab",
        "Esc",
        "Ctrl+C",
        "Cancel while generating; quit when idle",
        "Ctrl+Q",
        "PageUp / PageDown",
        "/help",
        "/new",
        "/models",
        "Unload model, clear conversation",
        "/system TEXT",
        "omit TEXT to clear",
        "/tokens N|off",
        "0 < N < context size",
        "-ts N|off",
        "off/0 removes the reply cap",
        "MODEL STAYS",
        "no automatic history truncation",
        "/plain",
        "/markdown",
        "/temperature N",
        "/raw",
        "/chat",
        "/image FILE",
        "Requires a projector",
        "max 8 images, 8 MiB/image",
        "16 MiB total",
        "24 MiB serialized JSON request",
        "/save FILE",
        "completed text and attachment names",
        "Existing files are never overwritten",
        "/logs",
        "/quit",
    ] {
        assert!(help.contains(expected), "chat help missing {expected}");
    }
}

#[test]
fn api_profiles_preview_without_models_and_reject_invalid_or_root_long_flags() {
    let temp = TempDir::new();
    assert_eq!(
        lma::config::API_PROFILES,
        ["all", "openai", "ollama", "llama", "lma", "anthropic"]
    );
    for &profile in lma::config::API_PROFILES {
        for args in [
            vec!["s", "missing.gguf", "-a", profile, "-d", "-j"],
            vec![
                "nss",
                "serve",
                "missing.gguf",
                "--api",
                profile,
                "--dry-run",
                "--json",
            ],
        ] {
            let output = isolated_lma(&temp).args(&args).output().unwrap();
            assert!(output.status.success(), "{args:?}: {}", stderr(&output));
            let preview: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
            assert_eq!(preview["options"]["api"], profile);
        }
    }
    for profile in ["bogus", "LLAMA", "native", "openai,ollama"] {
        for args in [
            vec!["s", "missing.gguf", "-a", profile, "-d", "-j"],
            vec![
                "nss",
                "serve",
                "missing.gguf",
                "--api",
                profile,
                "--dry-run",
                "--json",
            ],
        ] {
            let output = isolated_lma(&temp).args(&args).output().unwrap();
            assert_eq!(output.status.code(), Some(2));
            assert!(stderr(&output).contains("all, openai, ollama, llama, lma, anthropic"));
        }
    }
    for args in [
        vec!["s", "missing.gguf", "--api", "llama", "-d", "-j"],
        vec!["s", "missing.gguf", "--api=lma", "-d", "-j"],
        vec!["s", "missing.gguf", "--", "--api", "lma", "-d", "-j"],
    ] {
        let output = isolated_lma(&temp).args(args).output().unwrap();
        assert_eq!(output.status.code(), Some(2));
    }
    assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
}

#[test]
fn api_profiles_help_describes_endpoint_subsets_and_shared_controls() {
    for args in [vec!["h", "s"], vec!["nss", "serve", "--help"]] {
        let output = lma().env("PATH", "").args(args).output().unwrap();
        assert!(output.status.success());
        let help = stdout(&output);
        for expected in [
            "all|openai|ollama|llama|lma|anthropic",
            "API info JSON",
            "same in-process engine",
            "docs/endpoints.md",
        ] {
            assert!(help.contains(expected), "missing {expected}: {help}");
        }
    }
    let output = lma()
        .env("PATH", "")
        .args(["h", "s", "-a"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let help = stdout(&output);
    for expected in [
        "/props",
        "/completion",
        "/tokenize",
        "/detokenize",
        "/lma/v1/status",
        "/lma/v1/generate",
        "/lma/v1/chat",
        "/health and /v1/models remain shared",
        "/api/stop is shared host control",
        "n_predict:positive|-1",
        "cache_prompt",
        "stop controls are rejected",
        "actual token IDs/model vocabulary",
        "add_special/parse_special booleans (default false)",
        "max_tokens?:positive|null",
        "explicit null means remaining context/no reply cap",
        "Zero/negative max_tokens are rejected",
        "api_version:1",
        "eos|token_limit|context_limit",
        "NDJSON start/delta/done/error",
        "without aggregate text",
        "1 MiB",
        "24 MiB",
        "Authorization: Bearer KEY",
        "Streaming host leases last until body done",
        "unknown names/filepaths",
        "not full llama-server or cloud parity",
        "no performance claim",
    ] {
        assert!(help.contains(expected), "missing {expected}: {help}");
    }
}

#[test]
fn client_presets_default_api_but_explicit_api_wins_in_either_order() {
    for prefix in [
        vec!["nss", "serve"],
        vec!["nss", "launch"],
        vec!["nss", "chat"],
        vec!["nss", "serve"],
    ] {
        for (client, expected_api) in [
            ("default", "all"),
            ("claude-code", "anthropic"),
            ("codex", "openai"),
            ("zed", "openai"),
            ("vscode", "openai"),
            ("opencode", "openai"),
            ("custom", "all"),
        ] {
            let output = lma()
                .args(&prefix)
                .args(["missing.gguf", "--client", client, "--dry-run", "--json"])
                .output()
                .unwrap();
            assert!(output.status.success(), "{}", stderr(&output));
            let json: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
            assert_eq!(json["options"]["client"], client);
            assert_eq!(json["options"]["api"], expected_api);
            for &api in lma::config::API_PROFILES {
                for flags in [
                    vec!["--api", api, "--client", client],
                    vec!["--client", client, "--api", api],
                ] {
                    let output = lma()
                        .args(&prefix)
                        .args(["missing.gguf", "--dry-run", "--json"])
                        .args(flags)
                        .output()
                        .unwrap();
                    assert!(output.status.success(), "{}", stderr(&output));
                    let json: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
                    assert_eq!(json["options"]["api"], api);
                    assert_eq!(json["options"]["client"], client);
                }
            }
        }
    }
}

#[test]
fn printed_client_profiles_escape_config_hide_auth_and_gate_disabled_apis() {
    use lma::{config::ServeConfig, runtime::clients::setup};
    let model = "org/model\"\n\\path\t\u{1b}\u{7f}";
    for client in ["claude-code", "codex", "zed", "vscode", "opencode"] {
        for authenticated in [false, true] {
            let mut config = ServeConfig {
                client: client.into(),
                client_json: true,
                api: if client == "claude-code" {
                    "anthropic"
                } else {
                    "openai"
                }
                .into(),
                model_id: Some(model.into()),
                api_key: authenticated.then(|| "do-not-print-this-key".into()),
                ..ServeConfig::default()
            };
            let address = "[::]:8099".parse().unwrap();
            let output = setup(&config, address);
            assert!(output.contains("http://[::1]:8099"));
            assert!(!output.contains("do-not-print-this-key"));
            assert!(!output.contains(model));
            assert!(!output.contains('\u{1b}'));
            assert!(!output.contains('\u{7f}'));
            let json_blocks: Vec<serde_json::Value> = output
                .split("```json\n")
                .skip(1)
                .map(|part| serde_json::from_str(part.split("\n```").next().unwrap()).unwrap())
                .collect();
            match client {
                "zed" => {
                    assert_eq!(
                        json_blocks[0]["language_models"]["openai_compatible"]["lma"]["available_models"]
                            [0]["name"],
                        model
                    );
                    assert_eq!(
                        json_blocks[1]["LMA_API_KEY"],
                        if authenticated {
                            "REPLACE_WITH_YOUR_LMA_API_KEY"
                        } else {
                            "local-not-required"
                        }
                    );
                }
                "opencode" => {
                    assert_eq!(
                        json_blocks[0]["provider"]["lma"]["npm"],
                        "@ai-sdk/openai-compatible"
                    );
                    assert_eq!(json_blocks[0]["model"], format!("lma/{model}"));
                    assert_eq!(json_blocks[0]["small_model"], json_blocks[0]["model"]);
                }
                "claude-code" => {
                    assert_eq!(json_blocks[0]["ANTHROPIC_MODEL"], model);
                    assert_eq!(json_blocks[0]["ANTHROPIC_DEFAULT_SONNET_MODEL"], model);
                    assert_eq!(
                        json_blocks[0]["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"],
                        "1"
                    );
                }
                "codex" | "vscode" => {
                    let prefix = if client == "codex" {
                        "model = "
                    } else {
                        "    model: "
                    };
                    let encoded = output
                        .lines()
                        .find_map(|line| line.strip_prefix(prefix))
                        .unwrap();
                    assert_eq!(serde_json::from_str::<String>(encoded).unwrap(), model);
                    if client == "codex" {
                        assert!(output.contains("supports_websockets = false"));
                        assert!(output.contains("enable_request_compression = false"));
                        assert!(output.contains("user-level ~/.codex/config.toml"));
                    } else {
                        assert!(output.contains("Continue extension"));
                        assert!(output.contains("useResponsesApi: false"));
                    }
                }
                _ => unreachable!(),
            }
            assert!(output.contains("end-to-end compatibility is not verified"));
            for &api in lma::config::API_PROFILES
                .iter()
                .filter(|&&api| api != "all" && api != lma::config::default_api_for_client(client))
            {
                config.api = api.into();
                let gated = setup(&config, address);
                assert!(
                    gated.contains("no usable client profile emitted"),
                    "{client}/{api}"
                );
                assert!(!gated.contains("```"));
                assert!(!gated.contains("do-not-print-this-key"));
            }
        }
    }
}

#[test]
fn new_client_presets_keep_nss_shortcuts_inline_values_and_auth_redaction() {
    let temp = TempDir::new();
    for client in ["zed", "vscode", "opencode"] {
        let output = isolated_lma(&temp)
            .args([
                "nss",
                "serve",
                "-m",
                "missing.gguf",
                "-c",
                "8k",
                "--api-key",
                "secret-value",
                "--dry-run",
                "--json",
            ])
            .arg(format!("--client={client}"))
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        let json: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
        assert_eq!(json["options"]["client"], client);
        assert_eq!(json["options"]["api"], "openai");
        assert_eq!(json["options"]["context"], 8192);
        assert_eq!(json["options"]["api_key"], "[redacted]");
        assert!(!stdout(&output).contains("secret-value"));
        assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
    }
    let output = lma()
        .args([
            "nss",
            "serve",
            "m.gguf",
            "--client",
            "continue",
            "--dry-run",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("--client must be one of:"));
}

#[test]
fn launch_and_chat_dry_runs_need_no_tty_or_model_and_do_not_resolve_stores() {
    let temp = TempDir::new();
    for prefix in [
        vec!["nss", "launch"],
        vec!["nss", "launch"],
        vec!["nss", "lh"],
        vec!["nss", "chat"],
        vec!["nss", "--dry-run", "launch"],
        vec!["nss", "chat"],
    ] {
        let expected_mode = if prefix.contains(&"chat") {
            "chat"
        } else {
            "launch"
        };
        let output = isolated_lma(&temp)
            .stdin(std::process::Stdio::null())
            .env("OLLAMA_MODELS", temp.0.join("does-not-exist"))
            .args(prefix)
            .args([
                "--ollama-dir",
                "missing-store",
                "--api-key",
                "secret",
                "--dry-run",
                "--json",
            ])
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        let json: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
        assert_eq!(json["command"], "launch");
        assert_eq!(json["dry_run"], true);
        assert_eq!(json["options"]["model"], "");
        assert_eq!(json["options"]["mode"], expected_mode);
        assert_eq!(json["options"]["target"], "chat");
        assert_eq!(json["options"]["interactive"], true);
        assert_eq!(json["options"]["api"], "all");
        assert_eq!(json["options"]["client"], "default");
        assert_eq!(json["options"]["ollama_dir"], "missing-store");
        assert_eq!(json["options"]["api_key"], "[redacted]");
        assert!(
            json["options"].get("serve").is_none(),
            "serve config must be flattened"
        );
        assert!(!stdout(&output).contains("secret"));
        assert!(stderr(&output).is_empty(), "{}", stderr(&output));
        assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
    }
}

#[test]
fn launch_shares_serve_options_and_preserves_model_refs_without_loading() {
    let temp = TempDir::new();
    for prefix in [
        vec!["nss", "launch"],
        vec!["nss", "launch"],
        vec!["nss", "launch"],
        vec!["nss", "lh"],
        vec!["nss", "chat"],
    ] {
        let expected_mode = if prefix.contains(&"chat") {
            "chat"
        } else {
            "launch"
        };
        for interactive in [false, true] {
            let mut command = isolated_lma(&temp);
            command.args(&prefix).args([
                "-o",
                "llama3.2:latest",
                "-od",
                "missing-store",
                "--gpu",
                "cpu",
                "-c",
                "8k",
                "-t",
                "2",
                "--batch",
                "64",
                "--flash",
                "on",
                "--kv-cache",
                "q8_0",
                "--dry-run",
                "--json",
            ]);
            if interactive {
                command.arg("--interactive");
            }
            let output = command.output().unwrap();
            assert!(output.status.success(), "{}", stderr(&output));
            let json: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
            let options = &json["options"];
            assert_eq!(options["model"], "ollama:llama3.2:latest");
            assert_eq!(options["interactive"], interactive);
            assert_eq!(options["mode"], expected_mode);
            assert_eq!(options["target"], "chat");
            assert_eq!(options["gpu_layers"], 0);
            assert_eq!(options["context"], 8192);
            assert_eq!(options["threads"], 2);
            assert_eq!(options["batch"], 64);
            assert_eq!(options["micro_batch"], 64);
            assert_eq!(options["kv_cache"], "q8_0");
        }
    }
    let output = isolated_lma(&temp)
        .args(["nss", "launch", "--client=codex", "--dry-run", "--json"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let json: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
    assert_eq!(json["options"]["mode"], "launch");
    assert_eq!(json["options"]["target"], "chat");
    assert_eq!(json["options"]["interactive"], true);
    assert_eq!(json["options"]["api"], "openai");
    assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
}

#[test]
fn launch_target_dry_runs_serialize_all_choices_without_starting_clients_or_models() {
    let temp = TempDir::new();
    for prefix in [vec!["nss", "launch"], vec!["nss", "launch"]] {
        for target in [
            "chat",
            "opencode",
            "codex",
            "claude",
            "opencode-desktop",
            "codex-desktop",
            "claude-desktop",
        ] {
            for model in [None, Some("tiny:latest")] {
                let mut command = isolated_lma(&temp);
                command
                    .stdin(std::process::Stdio::null())
                    .env("HOME", temp.0.join("missing-home"))
                    .env("OLLAMA_MODELS", temp.0.join("missing-store"))
                    .args(&prefix);
                if let Some(model) = model {
                    command.arg(model);
                }
                let output = command
                    .args([
                        "--target",
                        target,
                        "--client=claude-code",
                        "--api=ollama",
                        "--api-key=secret",
                        "--dry-run",
                        "--json",
                    ])
                    .output()
                    .unwrap();
                assert!(
                    output.status.success(),
                    "{prefix:?} {target}: {}",
                    stderr(&output)
                );
                let json: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
                let options = &json["options"];
                assert_eq!(json["command"], "launch");
                assert_eq!(json["dry_run"], true);
                assert_eq!(options["mode"], "launch");
                assert_eq!(options["target"], target);
                assert_eq!(options["model"], model.unwrap_or(""));
                assert_eq!(options["interactive"], model.is_none());
                assert_eq!(options["client"], "claude-code");
                assert_eq!(options["api"], "ollama");
                assert_eq!(options["api_key"], "[redacted]");
                assert!(!stdout(&output).contains("secret"));
                assert!(stderr(&output).is_empty(), "{}", stderr(&output));
                assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
            }
        }
    }
    let output = isolated_lma(&temp)
        .args([
            "nss",
            "launch",
            "tiny",
            "--target=codex-desktop",
            "--dry-run",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let json: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
    assert_eq!(json["options"]["target"], "codex-desktop");
    assert_eq!(json["options"]["client"], "default");
    assert_eq!(json["options"]["api"], "all");
    assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
}

#[test]
fn launch_target_errors_reject_non_launch_commands_and_invalid_choices() {
    for argv in [
        vec!["nss", "launch", "--target"],
        vec!["nss", "launch", "--target="],
        vec!["nss", "launch", "--target=desktop"],
        vec!["nss", "launch", "--target=CODEX"],
        vec!["nss", "chat", "--target=chat"],
        vec!["nss", "chat", "--target=opencode"],
        vec!["nss", "chat", "--target=codex"],
        vec!["nss", "serve", "tiny", "--target=claude"],
        vec!["nss", "serve", "tiny", "--target=chat"],
        vec!["nss", "launch", "one", "two", "--target=codex"],
    ] {
        let output = lma()
            .env("PATH", "")
            .args(&argv)
            .arg("--dry-run")
            .output()
            .unwrap();
        assert_eq!(
            output.status.code(),
            Some(2),
            "{argv:?}: {}",
            stdout(&output)
        );
        assert!(stdout(&output).is_empty());
        assert!(!stderr(&output).is_empty());
    }
}

#[test]
fn launch_target_help_documents_choices_desktop_gates_and_long_nss_examples() {
    let output = lma()
        .env("PATH", "")
        .args(["nss", "launch", "--help"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let help = stdout(&output);
    for expected in [
        "-tt CHOICE",
        "chat (default)",
        "opencode",
        "codex",
        "claude",
        "opencode-desktop",
        "codex-desktop",
        "claude-desktop",
        "gated",
        "-ct remains a print-only",
        "typed target",
        "desktop app opened",
        "lma nss launch llama3.2 --target codex",
    ] {
        assert!(help.contains(expected), "missing {expected}: {help}");
    }
    assert!(!help.contains("no external agent processes"));
    assert!(!help.contains("lma nss lh"));
}

#[test]
fn model_free_server_lists_ollama_tags_without_loading_weights_or_needing_a_tty() {
    use std::{
        process::Stdio,
        time::{Duration, Instant},
    };
    struct Server(Option<std::process::Child>);
    impl Drop for Server {
        fn drop(&mut self) {
            if let Some(child) = &mut self.0 {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
    let temp = TempDir::new();
    let local = temp.0.join("models");
    let store = temp.0.join("ollama");
    let manifests = store.join("manifests/registry.ollama.ai/library/idle");
    fs::create_dir_all(&local).unwrap();
    fs::create_dir_all(&manifests).unwrap();
    fs::create_dir_all(store.join("blobs")).unwrap();
    fs::write(local.join("local.gguf"), b"GGUFfixture").unwrap();
    let digest = "a".repeat(64);
    fs::write(store.join(format!("blobs/sha256-{digest}")), b"GGUFfixture").unwrap();
    fs::write(manifests.join("latest"),serde_json::json!({"schemaVersion":2,"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":format!("sha256:{digest}"),"size":11}]}).to_string()).unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let child = isolated_lma(&temp)
        .env_clear()
        .env("PATH", "")
        .env("HOME", temp.0.join("home"))
        .env("USERPROFILE", temp.0.join("home"))
        .env("OLLAMA_MODELS", &store)
        .args(["s", "-ht", "127.0.0.1", "-pt"])
        .arg(port.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut server = Server(Some(child));
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(2))
        .build()
        .unwrap();
    let root = format!("http://127.0.0.1:{port}");
    let deadline = Instant::now() + Duration::from_secs(12);
    loop {
        if let Ok(response) = client.get(format!("{root}/health")).send()
            && response.status().is_success()
        {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "idle server did not become ready"
        );
        assert!(
            server.0.as_mut().unwrap().try_wait().unwrap().is_none(),
            "idle server exited before becoming ready"
        );
        std::thread::sleep(Duration::from_millis(25));
    }
    let health: serde_json::Value = client
        .get(format!("{root}/health"))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(health["loaded"], false);
    let tags: serde_json::Value = client
        .get(format!("{root}/api/tags"))
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .unwrap();
    let models = tags["models"].as_array().unwrap();
    assert_eq!(models.len(), 2, "{tags}");
    assert!(
        models
            .iter()
            .any(|m| m["name"] == "idle:latest" && m["size"] == 11)
    );
    assert!(models.iter().any(|m| m["name"] == "local.gguf"));
    let listed: serde_json::Value = client
        .get(format!("{root}/v1/models"))
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(listed["data"].as_array().unwrap().len(), 2);
    for body in [
        serde_json::json!({"prompt":"hi","stream":false}),
        serde_json::json!({"model":"not-installed","prompt":"hi","stream":false}),
    ] {
        let response = client
            .post(format!("{root}/api/generate"))
            .json(&body)
            .send()
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);
    }
    let ps: serde_json::Value = client
        .get(format!("{root}/api/ps"))
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(ps, serde_json::json!({"models":[]}));
    let mut child = server.0.take().unwrap();
    child.kill().unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        !stderr(&output).contains("Backend request:"),
        "idle hosting must never initialize inference"
    );
    assert!(!stderr(&output).contains("Loading model"));
}

#[test]
fn serve_allows_an_idle_host_and_invalid_launch_profiles_are_explicit_errors() {
    let temp = TempDir::new();
    for argv in [
        vec!["s", "-d", "-j"],
        vec!["s", "-or", "missing-store", "-d", "-j"],
        vec!["nss", "serve", "--dry-run", "--json"],
        vec!["nss", "server", "--api", "ollama", "--dry-run", "--json"],
    ] {
        let output = isolated_lma(&temp)
            .env_clear()
            .env("PATH", "")
            .args(argv)
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        let plan: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(plan["command"], "serve");
        assert_eq!(plan["options"]["model"], "");
        assert!(plan["options"].get("interactive").is_none());
        assert!(stderr(&output).is_empty());
    }
    assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
    for command in ["serve", "launch", "chat"] {
        for (flag, value, expected) in [
            (
                "--api",
                "bogus",
                "--api must be one of: all, openai, ollama, llama, lma, anthropic",
            ),
            (
                "--client",
                "bogus",
                "--client must be one of: default, claude-code, codex, zed, vscode, opencode, custom",
            ),
        ] {
            let output = lma()
                .args(["nss", command, "m.gguf", flag, value, "--dry-run", "--json"])
                .output()
                .unwrap();
            assert_eq!(output.status.code(), Some(2));
            assert!(stderr(&output).contains(expected), "{}", stderr(&output));
        }
    }
    for argv in [
        vec!["nss", "chat", "--mode", "host", "--dry-run", "--json"],
        vec!["nss", "chat", "--mode=host", "--dry-run", "--json"],
        vec!["nss", "launch", "--mode", "agent", "--dry-run", "--json"],
        vec![
            "nss",
            "launch",
            "m",
            "--context",
            "1",
            "--dry-run",
            "--json",
        ],
        vec![
            "nss",
            "launch",
            "m",
            "--kv-cache",
            "q8_0",
            "--dry-run",
            "--json",
        ],
        vec!["nss", "launch", "--interactive=yes", "--dry-run", "--json"],
        vec![
            "nss",
            "launch",
            "m",
            "--",
            "-o",
            "llama3.2",
            "--dry-run",
            "--json",
        ],
        vec!["nss", "serve", "m", "--mode", "chat", "--dry-run", "--json"],
    ] {
        let output = lma().args(&argv).output().unwrap();
        assert_eq!(
            output.status.code(),
            Some(2),
            "{argv:?}: {}",
            stdout(&output)
        );
        if argv.iter().any(|arg| arg.starts_with("--mode")) {
            assert!(stderr(&output).contains("--mode has been removed"));
        }
    }
}

#[test]
fn list_and_l_discover_local_and_ollama_models_without_a_daemon() {
    let temp = TempDir::new();
    let local = temp.0.join("models");
    let extra = temp.0.join("extra");
    let store = temp.0.join("ollama");
    let manifests = store.join("manifests/registry.ollama.ai/library/test-model");
    fs::create_dir_all(&local).unwrap();
    fs::create_dir_all(&extra).unwrap();
    fs::create_dir_all(&manifests).unwrap();
    fs::create_dir_all(store.join("blobs")).unwrap();
    fs::write(local.join("local.gguf"), b"GGUFfixture").unwrap();
    fs::write(extra.join("extra.gguf"), b"GGUFfixture").unwrap();
    fs::write(local.join("ignored.gguf.part"), b"GGUFfixture").unwrap();
    let hash = "a".repeat(64);
    fs::write(store.join(format!("blobs/sha256-{hash}")), b"GGUFfixture").unwrap();
    let manifest = serde_json::json!({"schemaVersion":2,"layers":[{
        "mediaType":"application/vnd.ollama.image.model", "digest":format!("sha256:{hash}")
    }]});
    fs::write(manifests.join("latest"), manifest.to_string()).unwrap();
    for prefix in [
        vec!["nss", "list"],
        vec!["nss", "list"],
        vec!["nss", "list"],
    ] {
        let output = isolated_lma(&temp)
            .env_clear()
            .env("PATH", "")
            .env("HOME", temp.0.join("missing-home"))
            .env("USERPROFILE", temp.0.join("missing-home"))
            .env("OLLAMA_MODELS", &store)
            .env("LMA_MODELS", &extra)
            .args(prefix)
            .arg("--json")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        let catalog: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
        let models = catalog["models"].as_array().unwrap();
        assert_eq!(models.len(), 3, "{catalog}");
        assert!(
            models
                .iter()
                .any(|m| m["name"] == "local.gguf" && m["ollama"] == false)
        );
        assert!(models.iter().any(|m| m["name"] == "extra.gguf"));
        let ollama = models.iter().find(|m| m["ollama"] == true).unwrap();
        assert_eq!(ollama["model"], "test-model:latest");
        assert_eq!(ollama["sizeBytes"], 11);
        assert!(catalog["warnings"].as_array().unwrap().is_empty());
        assert!(stderr(&output).is_empty());
    }
    let output = isolated_lma(&temp)
        .env_clear()
        .env("PATH", "")
        .args(["nss", "list", "TEST-MODEL", "-od"])
        .arg(&store)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let text = stdout(&output);
    for heading in ["NAME", "SOURCE", "SIZE", "MODEL"] {
        assert!(text.contains(heading));
    }
    assert!(text.contains("test-model:latest"));
    assert!(!text.contains("local.gguf"));
    assert_eq!(fs::read(local.join("local.gguf")).unwrap(), b"GGUFfixture");
    assert_eq!(
        fs::read(manifests.join("latest")).unwrap(),
        manifest.to_string().as_bytes()
    );
}

#[test]
fn list_empty_json_dry_run_help_and_nss_are_consistent() {
    let temp = TempDir::new();
    let output = isolated_lma(&temp)
        .env_clear()
        .env("PATH", "")
        .args(["nss", "list", "--json", "-od", "missing-store"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let empty: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
    assert_eq!(empty, serde_json::json!({"models":[], "warnings":[]}));
    let output = isolated_lma(&temp)
        .env_clear()
        .env("PATH", "")
        .args([
            "nss",
            "list",
            "--dry-run",
            "--json",
            "--dir=missing-local",
            "-od=missing-store",
        ])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let plan: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
    assert_eq!(plan["command"], "list");
    assert_eq!(plan["dry_run"], true);
    assert_eq!(
        plan["options"]["local_dirs"],
        serde_json::json!(["missing-local"])
    );
    for argv in [
        vec!["nss", "list", "-h"],
        vec!["nss", "list", "--help"],
        vec!["nss", "help", "l"],
        vec!["nss", "list", "-h"],
    ] {
        let output = isolated_lma(&temp).args(argv).output().unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        assert!(stdout(&output).contains("lma l —"));
    }
    let output = isolated_lma(&temp).args(["nss", "l"]).output().unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("root short commands are disabled"));
    assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
}

#[test]
fn chat_template_overrides_work_across_cli_entrypoints_and_nss() {
    for prefix in [
        vec!["nss", "serve"],
        vec!["nss", "launch"],
        vec!["nss", "chat"],
        vec!["nss", "serve"],
        vec!["nss", "lh"],
    ] {
        for template in [
            "auto",
            "native",
            "plain",
            "chatml",
            "llama3",
            "gemma",
            "mistral-v7",
            "gpt-oss",
        ] {
            let output = lma()
                .env("PATH", "")
                .args(&prefix)
                .args([
                    "-m",
                    "not-loaded.gguf",
                    "--chat-template",
                    template,
                    "--dry-run",
                    "--json",
                ])
                .output()
                .unwrap();
            assert!(output.status.success(), "{}", stderr(&output));
            let plan: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
            assert_eq!(plan["options"]["chat_template"], template);
        }
    }
    let output = lma()
        .args(["nss", "serve", "not-loaded.gguf", "--dry-run", "--json"])
        .output()
        .unwrap();
    let plan: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap();
    assert_eq!(plan["options"]["chat_template"], "auto");
    for flags in [vec!["--chat-template"], vec!["--chat-template=made-up"]] {
        let output = lma()
            .args(["nss", "serve", "m.gguf"])
            .args(flags)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
        assert!(stderr(&output).contains("--chat-template"));
    }
}

#[test]
fn import_requires_explicit_output_and_reads_only_the_selected_store_on_dry_run() {
    let temp = TempDir::new();
    let output = isolated_lma(&temp)
        .args(["nss", "import", "-o", "gemma4:12b"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("--out"));
    let output = isolated_lma(&temp)
        .env("OLLAMA_MODELS", "unrelated-store")
        .args([
            "nss",
            "import",
            "-o",
            "gemma4:12b",
            "-od",
            "missing-store",
            "--out",
            "new.gguf",
            "--dry-run",
        ])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(stderr(&output).contains("cannot access Ollama model store"));
    assert!(stdout(&output).is_empty());
    assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
}

#[test]
fn delete_requires_confirmation_and_source_guard_and_never_deletes_external_alias_weights() {
    use lma::models::{registry, registry::Entry};
    let temp = TempDir::new();
    let home = temp.0.join("home");
    fs::create_dir(&home).unwrap();
    let root = home.join(".lma/models");
    let external = temp.0.join("external.gguf");
    fs::write(&external, b"GGUFexternal").unwrap();
    registry::put(
        &root,
        "shared",
        Entry {
            path: external.clone(),
            projector: None,
        },
    )
    .unwrap();
    let store = home.join("ollama-store");
    let manifest = store.join("manifests/registry.ollama.ai/library/shared/latest");
    let blob = store
        .join("blobs")
        .join(format!("sha256-{}", "a".repeat(64)));
    fs::create_dir_all(manifest.parent().unwrap()).unwrap();
    fs::create_dir_all(blob.parent().unwrap()).unwrap();
    fs::write(&blob, b"GGUFollama").unwrap();
    fs::write(&manifest, serde_json::to_vec(&serde_json::json!({"schemaVersion":2,"layers":[{
        "mediaType":"application/vnd.ollama.image.model","digest":format!("sha256:{}", "a".repeat(64)),"size":10
    }]})).unwrap()).unwrap();
    let run = |args: &[&str]| {
        isolated_lma(&temp)
            .stdin(std::process::Stdio::null())
            .env("HOME", &home)
            .env("USERPROFILE", &home)
            .env("LMA_MODELS", home.join("missing-models"))
            .env("OLLAMA_MODELS", &store)
            .args(args)
            .output()
            .unwrap()
    };
    let before = fs::read(root.join(".registry-v1.json")).unwrap();
    for args in [
        vec!["d", "shared", "-s", "lma", "-d", "-j"],
        vec![
            "nss",
            "delete",
            "shared",
            "--source",
            "lma",
            "--dry-run",
            "--json",
        ],
    ] {
        let preview = run(&args);
        assert!(preview.status.success(), "{}", stderr(&preview));
        let plan: serde_json::Value = serde_json::from_str(&stdout(&preview)).unwrap();
        assert_eq!(plan["command"], "delete");
        assert_eq!(plan["options"]["model"], "shared");
        assert_eq!(plan["options"]["yes"], false);
        assert_eq!(fs::read(root.join(".registry-v1.json")).unwrap(), before);
    }
    let refused = run(&["d", "shared", "-s", "lma"]);
    assert_eq!(refused.status.code(), Some(1));
    assert!(
        stderr(&refused).contains("confirmation"),
        "{}",
        stderr(&refused)
    );
    assert_eq!(fs::read(root.join(".registry-v1.json")).unwrap(), before);
    let ambiguous = run(&["d", "shared", "-y"]);
    assert_eq!(ambiguous.status.code(), Some(1));
    assert!(
        stderr(&ambiguous).contains("ambiguous"),
        "{}",
        stderr(&ambiguous)
    );
    assert!(manifest.exists());
    let deleted = run(&["d", "shared", "-s", "lma", "-y"]);
    assert!(deleted.status.success(), "{}", stderr(&deleted));
    assert!(!registry::read(&root).unwrap().contains_key("shared:latest"));
    assert_eq!(fs::read(&external).unwrap(), b"GGUFexternal");
    assert!(manifest.exists() && blob.exists());
    let deleted = run(&["nss", "delete", "shared", "--source", "ollama", "--yes"]);
    assert!(deleted.status.success(), "{}", stderr(&deleted));
    assert!(!manifest.exists());
    assert!(!blob.exists());
    assert_eq!(fs::read(&external).unwrap(), b"GGUFexternal");
}

#[test]
fn delete_managed_weights_only_after_the_last_alias_is_removed() {
    use lma::models::{registry, registry::Entry};
    let temp = TempDir::new();
    let home = temp.0.join("home");
    let root = home.join(".lma/models");
    fs::create_dir_all(&root).unwrap();
    let weights = root.join("managed.gguf");
    fs::write(&weights, b"GGUFmanaged").unwrap();
    for label in ["first", "second"] {
        registry::put(
            &root,
            label,
            Entry {
                path: weights.clone(),
                projector: None,
            },
        )
        .unwrap();
    }
    for (label, remains) in [("first", true), ("second", false)] {
        let output = isolated_lma(&temp)
            .stdin(std::process::Stdio::null())
            .env("HOME", &home)
            .env("USERPROFILE", &home)
            .env("LMA_MODELS", home.join("missing-models"))
            .env("OLLAMA_MODELS", home.join("missing-ollama"))
            .args(["d", label, "-s", "lma", "-y"])
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        assert_eq!(weights.exists(), remains);
    }
    assert!(registry::read(&root).unwrap().is_empty());
}

#[test]
fn import_previews_are_human_by_default_with_explicit_json_and_no_output_writes() {
    use serde_json::json;
    let temp = TempDir::new();
    let source = temp.0.join("source");
    fs::create_dir(&source).unwrap();
    let config = json!({"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_act":"silu","hidden_size":8,"intermediate_size":12,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"vocab_size":262,"max_position_embeddings":128,"rms_norm_eps":0.00001,"rope_theta":10000.0,"tie_word_embeddings":true,"bos_token_id":256,"eos_token_id":257});
    fs::write(
        source.join("config.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    let mut extra = 0;
    let mut vocab = serde_json::Map::new();
    for byte in 0..=255u32 {
        let codepoint = if (33..=126).contains(&byte)
            || (161..=172).contains(&byte)
            || (174..=255).contains(&byte)
        {
            byte
        } else {
            let codepoint = 256 + extra;
            extra += 1;
            codepoint
        };
        vocab.insert(char::from_u32(codepoint).unwrap().to_string(), json!(byte));
    }
    vocab.insert("ab".into(), json!(260));
    let added: Vec<_> = ["<s>", "</s>", "<|eot_id|>", "<|eom_id|>"].iter().enumerate().map(|(i, token)| json!({"id":256+i,"content":token,"special":true,"normalized":false,"lstrip":false,"rstrip":false,"single_word":false})).collect();
    let split = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    let tokenizer = json!({"version":"1.0","normalizer":null,"added_tokens":added,"model":{"type":"BPE","vocab":vocab,"merges":[["a","b"]],"ignore_merges":true,"byte_fallback":false},"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":split},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"use_regex":false,"trim_offsets":true}]},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true}});
    fs::write(
        source.join("tokenizer.json"),
        serde_json::to_vec(&tokenizer).unwrap(),
    )
    .unwrap();
    fs::write(source.join("tokenizer_config.json"), serde_json::to_vec(&json!({"bos_token":"<s>","eos_token":"</s>","add_bos_token":true,"add_eos_token":false})).unwrap()).unwrap();
    // Tiny synthetic tensor data exercises import validation without loading inference.
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape) in [
        ("model.embed_tokens.weight", vec![262, 8]),
        ("model.norm.weight", vec![8]),
        ("model.layers.0.input_layernorm.weight", vec![8]),
        ("model.layers.0.post_attention_layernorm.weight", vec![8]),
        ("model.layers.0.self_attn.q_proj.weight", vec![8, 8]),
        ("model.layers.0.self_attn.k_proj.weight", vec![4, 8]),
        ("model.layers.0.self_attn.v_proj.weight", vec![4, 8]),
        ("model.layers.0.self_attn.o_proj.weight", vec![8, 8]),
        ("model.layers.0.mlp.gate_proj.weight", vec![12, 8]),
        ("model.layers.0.mlp.up_proj.weight", vec![12, 8]),
        ("model.layers.0.mlp.down_proj.weight", vec![8, 12]),
    ] {
        let start = data.len();
        data.resize(start + shape.iter().product::<usize>() * 4, 0u8);
        header.insert(
            name.into(),
            json!({"dtype":"F32","shape":shape,"data_offsets":[start,data.len()]}),
        );
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut weights = (header.len() as u64).to_le_bytes().to_vec();
    weights.extend(header);
    weights.extend(data);
    fs::write(source.join("model.safetensors"), weights).unwrap();
    let before: Vec<_> = fs::read_dir(&source)
        .unwrap()
        .map(|entry| {
            let path = entry.unwrap().path();
            let bytes = fs::read(&path).unwrap();
            (path, bytes)
        })
        .collect();
    let mut expected = None;
    for arguments in [
        vec!["it", "-hr", "source", "-ot", "result.gguf", "-d"],
        vec![
            "nss",
            "import",
            "--hf-dir",
            "source",
            "--out",
            "result.gguf",
            "--dry-run",
        ],
    ] {
        for flag in [None, Some("-j")] {
            let mut command = isolated_lma(&temp);
            command
                .env_clear()
                .env("PATH", "")
                .env("HOME", temp.0.join("missing-home"))
                .args(&arguments);
            if let Some(flag) = flag {
                command.arg(flag);
            }
            let output = command.output().unwrap();
            assert!(
                output.status.success(),
                "{arguments:?}: {}",
                stderr(&output)
            );
            if flag.is_some() {
                let preview: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
                assert_eq!(preview["command"], "import");
                assert_eq!(preview["dry_run"], true);
                assert_eq!(preview["summary"]["tensor_count"], 11);
                assert!(preview["summary"]["output_bytes"].as_u64().unwrap() > 0);
                if let Some(expected) = &expected {
                    assert_eq!(&preview, expected);
                }
                expected = Some(preview);
            } else {
                let text = stdout(&output);
                assert!(text.starts_with("Dry run: import\n"));
                assert!(text.contains("summary:\n"));
                assert!(text.contains("tensor_count: 11\n"));
                assert!(serde_json::from_str::<serde_json::Value>(&text).is_err());
            }
            assert!(!temp.0.join("result.gguf").exists());
            assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 1);
            for (path, bytes) in &before {
                assert_eq!(&fs::read(path).unwrap(), bytes);
            }
        }
    }
}

#[test]
fn delete_results_are_human_unless_json_is_requested() {
    use lma::models::{registry, registry::Entry};
    let temp = TempDir::new();
    let home = temp.0.join("home");
    let root = home.join(".lma/models");
    fs::create_dir_all(&root).unwrap();
    let weights = temp.0.join("external.gguf");
    fs::write(&weights, b"GGUFfixture").unwrap();
    for (arguments, label, json) in [
        (
            vec!["d", "root-plain", "-s", "lma", "-y"],
            "root-plain",
            false,
        ),
        (
            vec!["nss", "delete", "nss-plain", "--source", "lma", "--yes"],
            "nss-plain",
            false,
        ),
        (
            vec!["d", "root-json", "-s", "lma", "-y", "-j"],
            "root-json",
            true,
        ),
        (
            vec![
                "nss", "delete", "nss-json", "--source", "lma", "--yes", "-jn",
            ],
            "nss-json",
            true,
        ),
    ] {
        registry::put(
            &root,
            label,
            Entry {
                path: weights.clone(),
                projector: None,
            },
        )
        .unwrap();
        let output = isolated_lma(&temp)
            .env_clear()
            .env("PATH", "")
            .env("HOME", &home)
            .env("USERPROFILE", &home)
            .env("LMA_MODELS", home.join("missing-models"))
            .env("OLLAMA_MODELS", home.join("missing-ollama"))
            .stdin(std::process::Stdio::null())
            .args(&arguments)
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        if json {
            let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
            assert_eq!(result["status"], "success");
            assert_eq!(result["model"], format!("{label}:latest"));
            assert_eq!(result["source"], "lma");
            assert_eq!(result["aliasDeleted"], true);
            assert_eq!(result["deletedBytes"], 0);
            assert_eq!(result["registryCleanupComplete"], true);
            assert!(
                result["warnings"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|warning| warning
                        .as_str()
                        .is_some_and(|text| text.contains("external alias target retained")))
            );
        } else {
            let text = stdout(&output);
            assert!(text.starts_with("Model deletion result:\n"));
            assert!(text.contains(&format!("model: {label}:latest\n")));
            assert!(text.contains("aliasDeleted: true\n"));
            assert!(text.contains("deletedBytes: 0\n"));
            assert!(text.contains("external alias target retained"));
            assert!(serde_json::from_str::<serde_json::Value>(&text).is_err());
        }
        assert!(registry::read(&root).unwrap().is_empty());
        assert_eq!(fs::read(&weights).unwrap(), b"GGUFfixture");
    }
}

#[test]
fn previews_are_human_by_default_and_json_is_explicit_across_command_families() {
    let temp = TempDir::new();
    let cases: &[(&[&str], &[&str], &str)] = &[
        (&["s", "missing.gguf"], &["serve", "missing.gguf"], "serve"),
        (&["sp"], &["stop"], "stop"),
        (&["lh"], &["launch"], "launch"),
        (&["c"], &["chat"], "launch"),
        (&["l"], &["list"], "list"),
        (
            &["q", "input.gguf"],
            &["quantize", "input.gguf"],
            "quantize",
        ),
        (&["f", "owner/model"], &["fetch", "owner/model"], "fetch"),
        (
            &["i", "missing-sd15", "a fox"],
            &["image", "missing-sd15", "a fox"],
            "image",
        ),
        (&["d", "missing"], &["delete", "missing"], "delete"),
        (
            &["t", "-m", "missing-whisper", "audio.wav"],
            &["transcribe", "-m", "missing-whisper", "audio.wav"],
            "transcribe",
        ),
        (&["u"], &["update"], "update"),
    ];
    for &(root, nss, family) in cases {
        let run = |prefix: &[&str], arguments: &[&str], suffix: &[&str]| {
            isolated_lma(&temp)
                .env_clear()
                .env("PATH", "")
                .env("HOME", temp.0.join("missing-home"))
                .env("OLLAMA_MODELS", temp.0.join("missing-store"))
                .args(prefix)
                .args(arguments)
                .args(suffix)
                .output()
                .unwrap()
        };
        let plain = run(&[], root, &["-d"]);
        let long_plain = run(&["nss"], nss, &["--dry-run"]);
        assert!(plain.status.success(), "{root:?}: {}", stderr(&plain));
        assert!(
            long_plain.status.success(),
            "{nss:?}: {}",
            stderr(&long_plain)
        );
        assert_eq!(stdout(&plain), stdout(&long_plain));
        assert!(stdout(&plain).starts_with(&format!("Dry run: {family}\n")));
        assert!(serde_json::from_slice::<serde_json::Value>(&plain.stdout).is_err());
        let explicit = run(&[], root, &["-d", "-j"]);
        assert!(explicit.status.success(), "{root:?}: {}", stderr(&explicit));
        let expected: serde_json::Value = serde_json::from_slice(&explicit.stdout).unwrap();
        assert_eq!(expected["command"], family);
        assert_eq!(expected["dry_run"], true);
        assert!(expected.get("json").is_none());
        for flag in ["--json", "-j", "-jn"] {
            let output = run(&["nss"], nss, &["--dry-run", flag]);
            assert!(
                output.status.success(),
                "{nss:?} {flag}: {}",
                stderr(&output)
            );
            assert_eq!(
                serde_json::from_slice::<serde_json::Value>(&output.stdout).unwrap(),
                expected
            );
        }
    }
    assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
}

#[test]
fn json_switches_preserve_values_terminators_redaction_and_short_root_policy() {
    let temp = TempDir::new();
    for flag in ["--json", "-jn"] {
        let output = isolated_lma(&temp)
            .args(["s", "-h", flag])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
        assert!(stderr(&output).contains("unsupported root option"));
    }
    for args in [
        vec!["nss", "serve", "--model", "--json", "fallback", "--dry-run"],
        vec!["nss", "serve", "--json=true", "--dry-run"],
        vec!["nss", "serve", "--json", "-jn", "--dry-run"],
        vec!["s", "-j=true", "-d"],
    ] {
        let output = isolated_lma(&temp).args(&args).output().unwrap();
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        assert!(stdout(&output).is_empty());
    }
    let output = isolated_lma(&temp)
        .args(["nss", "--json", "--dry-run", "list", "--", "-jn"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let plan: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(plan["options"]["filter"], "-jn");
    let plain = isolated_lma(&temp)
        .args(["nss", "list", "--dry-run", "--", "--json"])
        .output()
        .unwrap();
    assert!(plain.status.success(), "{}", stderr(&plain));
    assert!(stdout(&plain).contains("filter: --json"));
    assert!(serde_json::from_slice::<serde_json::Value>(&plain.stdout).is_err());
    for json in [false, true] {
        let mut command = isolated_lma(&temp);
        command.args(["s", "-m=bad\n\u{1b}\u{202e}", "-ay=never-print-this", "-d"]);
        if json {
            command.arg("-j");
        }
        let output = command.output().unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        let text = stdout(&output);
        assert!(text.contains("[redacted]"));
        assert!(!text.contains("never-print-this"));
        assert!(!text.contains('\u{1b}'));
        if json {
            let plan: serde_json::Value = serde_json::from_str(&text).unwrap();
            assert_eq!(plan["options"]["model"], "bad\n\u{1b}\u{202e}");
        } else {
            assert!(!text.contains('\u{202e}'));
            assert!(text.contains("\\u{1b}"));
        }
    }
}

#[test]
fn create_results_and_resolved_previews_are_human_unless_json_is_requested() {
    let temp = TempDir::new();
    let home = temp.0.join("home");
    fs::create_dir(&home).unwrap();
    fs::write(temp.0.join("fixture.gguf"), b"GGUFfixture").unwrap();
    fs::write(
        temp.0.join("Modelfile"),
        "FROM ./fixture.gguf\nSYSTEM \"A safe model\"\n",
    )
    .unwrap();
    let run = |arguments: &[&str]| {
        isolated_lma(&temp)
            .env_clear()
            .env("PATH", "")
            .env("HOME", &home)
            .env("USERPROFILE", &home)
            .args(arguments)
            .output()
            .unwrap()
    };
    let plain = run(&["ce", "plain", "-d"]);
    assert!(plain.status.success(), "{}", stderr(&plain));
    assert!(stdout(&plain).starts_with("Dry run: create\n"));
    assert!(stdout(&plain).contains("system: A safe model"));
    assert!(!home.join(".lma").exists());
    let json = run(&["nss", "create", "plain", "--dry-run", "--json"]);
    assert!(json.status.success(), "{}", stderr(&json));
    let preview: serde_json::Value = serde_json::from_slice(&json.stdout).unwrap();
    assert_eq!(preview["definition"]["system"], "A safe model");
    assert!(!home.join(".lma").exists());
    for (arguments, expected_model, json) in [
        (vec!["ce", "plain"], "plain:latest", false),
        (
            vec!["nss", "create", "long-plain"],
            "long-plain:latest",
            false,
        ),
        (vec!["ce", "structured", "-j"], "structured:latest", true),
        (
            vec!["nss", "create", "legacy", "-jn"],
            "legacy:latest",
            true,
        ),
    ] {
        let output = run(&arguments);
        assert!(output.status.success(), "{}", stderr(&output));
        if json {
            assert_eq!(
                serde_json::from_slice::<serde_json::Value>(&output.stdout).unwrap(),
                serde_json::json!({"status":"success", "model":expected_model})
            );
        } else {
            assert_eq!(
                stdout(&output),
                format!("Created model profile {expected_model}.\n")
            );
        }
    }
    assert_eq!(
        fs::read(temp.0.join("fixture.gguf")).unwrap(),
        b"GGUFfixture"
    );
}

#[test]
fn stop_real_results_use_explicit_json_with_only_a_fake_loopback_host() {
    use std::{
        io::{Read, Write},
        net::TcpListener,
        thread,
        time::{Duration, Instant},
    };
    let temp = TempDir::new();
    for (prefix, json_flag) in [
        (vec!["sp"], None),
        (vec!["nss", "stop"], None),
        (vec!["sp"], Some("-j")),
        (vec!["nss", "stop"], Some("-jn")),
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port().to_string();
        listener.set_nonblocking(true).unwrap();
        let server = thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut stream = loop {
                match listener.accept() {
                    Ok((stream, _)) => break stream,
                    Err(error)
                        if error.kind() == std::io::ErrorKind::WouldBlock
                            && Instant::now() < deadline =>
                    {
                        thread::sleep(Duration::from_millis(10))
                    }
                    Err(error) => panic!("fake stop host timed out or failed: {error}"),
                }
            };
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            let mut request = Vec::new();
            while !request.ends_with(b"\r\n\r\n") {
                let mut byte = [0];
                stream.read_exact(&mut byte).unwrap();
                request.push(byte[0]);
                assert!(request.len() < 16384);
            }
            let headers = String::from_utf8(request).unwrap().to_lowercase();
            assert!(headers.starts_with("post /api/stop http/1.1\r\n"));
            assert!(headers.contains("authorization: bearer private-fake-key"));
            let length: usize = headers
                .lines()
                .find_map(|line| line.strip_prefix("content-length: "))
                .unwrap()
                .parse()
                .unwrap();
            let mut body = vec![0; length];
            stream.read_exact(&mut body).unwrap();
            assert_eq!(
                serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
                serde_json::json!({"model":"fixture"})
            );
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                .unwrap();
        });
        let mut command = isolated_lma(&temp);
        command.args(&prefix).args(if prefix[0] == "sp" {
            vec!["-m", "fixture", "-p", &port, "-a", "private-fake-key"]
        } else {
            vec![
                "--model",
                "fixture",
                "--port",
                &port,
                "--api-key",
                "private-fake-key",
            ]
        });
        if let Some(flag) = json_flag {
            command.arg(flag);
        }
        let output = command.output().unwrap();
        server.join().unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        assert!(!stdout(&output).contains("private-fake-key"));
        if json_flag.is_some() {
            assert_eq!(
                serde_json::from_slice::<serde_json::Value>(&output.stdout).unwrap(),
                serde_json::json!({"status":"success", "model":"fixture"})
            );
        } else {
            assert_eq!(stdout(&output), "Model unloaded.\n");
        }
    }
}

#[test]
fn client_profile_json_snippets_are_opt_in_without_changing_connection_hints() {
    use lma::{config::ServeConfig, runtime::clients::setup};
    for client in ["claude-code", "codex", "zed", "vscode", "opencode"] {
        let mut config = ServeConfig {
            client: client.into(),
            model_id: Some("model\u{1b}\n\u{202e}.gguf".into()),
            api_key: Some("never-print-profile-secret".into()),
            ..Default::default()
        };
        let address = "127.0.0.1:8099".parse().unwrap();
        let plain = setup(&config, address);
        assert!(!plain.contains("```json"));
        if client != "vscode" {
            assert!(plain.contains("Settings summary only"));
        } else {
            assert!(plain.contains("```yaml"));
        }
        assert!(plain.contains("http://127.0.0.1:8099"));
        assert!(!plain.contains("never-print-profile-secret"));
        assert!(!plain.contains('\u{1b}') && !plain.contains('\u{202e}'));
        config.client_json = true;
        let explicit = setup(&config, address);
        assert_eq!(explicit.contains("```json"), client != "vscode");
        assert!(!explicit.contains("never-print-profile-secret"));
        assert!(explicit.contains("http://127.0.0.1:8099"));
    }
}

#[test]
fn application_process_launching_is_confined_to_explicit_process_modules() {
    fn check(path: &std::path::Path, allowed: &[PathBuf]) {
        for entry in fs::read_dir(path).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                check(&path, allowed);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                let source = fs::read_to_string(&path).unwrap();
                let is_allowed = allowed.iter().any(|candidate| candidate == &path);
                for forbidden in ["CommandExt", "std::process::exit", ".exec()"] {
                    if is_allowed && forbidden == "CommandExt" {
                        continue;
                    }
                    assert!(
                        !source.contains(forbidden),
                        "{} contains {forbidden}",
                        path.display()
                    );
                }
                for forbidden in ["Command::new", "process::Command"] {
                    if is_allowed {
                        continue;
                    }
                    assert!(
                        !source.contains(forbidden),
                        "{} contains {forbidden}",
                        path.display()
                    );
                }
            }
        }
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src");
    check(
        &root,
        &[
            root.join("runtime/launch.rs"),
            root.join("runtime/server_ctl.rs"),
            root.join("runtime/acp/tools.rs"),
            root.join("runtime/acp/mcp.rs"),
            root.join("speech/mic.rs"),
        ],
    );
}
