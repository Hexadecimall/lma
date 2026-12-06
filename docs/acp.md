# ACP coding agent

`lma a` (long form: `lma nss acp`) exposes an ACP v1 coding agent over
newline-delimited JSON-RPC on stdin/stdout. It uses the embedded inference
engine in-process. No HTTP server, cloud account, external agent CLI, or implicit
model download is involved. Diagnostics go to stderr.

```sh
lma a
lma a local-coder -c 16k -ts 2048
lma nss acp --model local-coder --ctx-size 16384 --tokens 2048
```

The optional model and standard inference options match `lma s`. Models are
discovered from the normal local stores. Weights load on the first prompt, so
an editor can discover LMA and its model list without loading a model.
Select the model through the editor's picker or specify it at launch. ACP mode
does not use HTTP host, port, API-key, or client-preset options.

## Connect T3 Code

1. Open **Settings → Providers → Add provider → Show more → Local ACP command**.
2. Choose the installed `lma` executable. Use its absolute path if the app cannot
   find it on `PATH`.
3. Add `a` as one argument and use **LMA** as the display name. Optional arguments
   such as `-m`, a model name, `-c`, and `16384` each occupy their own argument row.
4. Refresh provider status, select LMA and a local model, then open a coding task.

LMA can work alongside other providers in the same project. Each process keeps
its own model residency and opens saved sessions on demand; use distinct worktrees for independent
edits. Within one ACP process, inference is serialized across sessions.

## Tools and permission handling

Code mode offers `read_file`, `read_lines`, `list_files`, `search_text`,
`edit_file`, and `run_command`.
File tools resolve paths against the session's absolute working directory and
reject targets outside it, including resolved symlinks. Whole-file reads and
edits support UTF-8 files up to 128 KiB. Line paging can inspect larger files,
and literal search returns matching paths and line numbers. Edits replace one exact, unique text occurrence; an empty
match creates a new file and cannot overwrite an existing one.

Edits and shell commands send `session/request_permission` before execution.
Only an explicit selection of the offered **Allow once** option authorizes the
action. Denial, cancellation, client errors, and approval timeouts do not authorize
execution. The client's configured permission policy may answer automatically.
Plan mode exposes inspection tools and rejects mutating calls, including calls
that were proposed before a mode switch.

Shell commands run in the workspace with a 60-second limit and bounded output.
Nonzero exits are reported as failed tool calls, with room for stderr even
when stdout fills its share of the output budget.
They are not sandboxed: an approved command has the account's normal filesystem
and network access. On Unix, cancellation and timeouts terminate the owned process
group, including descendants. On other platforms, only direct child termination
is implemented. File scope checks are not an OS sandbox and assume the workspace
is not concurrently being retargeted by another process.

### MCP

ACP clients may supply up to 32 **stdio** MCP servers at session creation,
load, or resume. An explicit list replaces the old configuration, including
an empty list to remove it. An omitted list leaves existing live connections
alone. A server that exited is restarted before the next operation, but LMA
never automatically retries a tool call that was already sent.
LMA accepts absolute executable paths and bare names resolved through absolute
entries in its own PATH. It starts servers on demand and reports discovery
failures without blocking the coding session. It discovers their tools
and exposes `mcp_list` and `mcp_call` to the model. A bounded inventory search keeps
large tool catalogs out of every generation's prompt; `mcp_list` returns matching
tool descriptions and schemas. `mcp_call` takes a server name, tool name, and
JSON-encoded arguments. Each call requests client permission. MCP outputs are
untrusted input. Plan mode permits listing tools but cannot call them.

Remote HTTP/SSE MCP transports and MCP sampling, roots, and elicitation callbacks
are not implemented. Configured MCP programs run with normal account privileges;
the client-supplied executable, arguments, and environment are trusted launch
configuration, not model-generated commands.

## Saved sessions and compaction

LMA saves sessions after the first prompt in `~/.lma/acp/sessions`. Set
`LMA_ACP_SESSION_DIR` to choose a different private, absolute directory.
Clients can list saved sessions by workspace, load one with transcript replay,
or resume it without replay. Only one process can write a given session at a
time. LMA restores the selected model and mode. The client supplies MCP settings
again on reconnect. LMA never saves the MCP launch configuration or approval
grants with the transcript.

Before each side effect, LMA saves the pending tool call. If the process stops
before its result is saved, the restored transcript marks the result unknown.
The tool is never rerun automatically. Inspect the workspace first.

Compaction keeps the full saved transcript and gives the model a summary plus
recent turns, including complete tool call and result pairs. It runs
automatically near the model's context limit and retries on context overflow.
Use `/compact` to run it manually. If the model cannot produce a summary, LMA
keeps bounded excerpts from the older context. If a single prompt is still too
large, shorten it or use a larger model context.

## Current boundaries

- ACP v1 is negotiated even when a client initially proposes v2. Session model
  selection is available through config options and the older `session/set_model`
  method. Modes support both config options and `session/set_mode`.
- Text and embedded text resources are supported. Images, audio, and resource
  links are rejected; LMA does not fetch linked context.
- Session forking and ACP v2 are not implemented. Each saved transcript has a
  16 MiB archive limit. If it fills, start a new session. The old transcript is
  retained for replay.
- A turn runs at most 32 coding rounds plus bounded compaction and retries. Cancellation interrupts inference,
  queued generation, permission waits, and command execution. Already completed
  file edits are not rolled back by cancellation.
- There are at most 32 sessions per process and 4 MiB per protocol record.
- Model/template quality matters. A base or edit-completion model can speak the
  HTTP protocol while still being unsuitable for instruction following or reliable
  coding-tool selection. Malformed or incomplete generated tool calls are rejected
  before execution.

## Verification

```sh
cargo test --release --lib runtime::acp
python3 tests/acp_stdio.py /path/to/built/lma
python3 tests/acp_stdio.py /path/to/built/lma --model local-coder
```

The deterministic tests exercise permissions, exact edits, session isolation,
cancellation, restart recovery, compaction, protocol errors, and output limits. The optional real-model check
exercises the actual executable and local inference; it does not certify the
model's coding quality or every editor's integration.

Protocol references: [ACP v1](https://agentclientprotocol.com/protocol/v1/overview)
and [T3 local ACP commands](https://github.com/pingdotgg/t3code/blob/main/docs/user/providers-acp.md).
