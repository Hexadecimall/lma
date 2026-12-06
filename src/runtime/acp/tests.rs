use super::*;
use axum::{
    Json,
    response::IntoResponse,
    routing::{get, post},
};
use std::collections::VecDeque;
use std::io::Write;

#[derive(Clone)]
struct Output(Arc<Mutex<Vec<u8>>>);
impl Write for Output {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
impl Output {
    fn records(&self) -> Vec<Value> {
        self.0
            .lock()
            .unwrap()
            .split(|b| *b == b'\n')
            .filter(|s| !s.is_empty())
            .map(|s| serde_json::from_slice(s).unwrap())
            .collect()
    }
    async fn permission(&self) -> Value {
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                if let Some(record) = self
                    .records()
                    .into_iter()
                    .find(|r| r["method"] == "session/request_permission")
                {
                    return record;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap()
    }
}
fn harness(directory: &std::path::Path, messages: Vec<Value>) -> (Agent, Output) {
    let scripted = Arc::new(Mutex::new(VecDeque::from(messages)));
    let app = Router::new()
        .route(
            "/v1/models",
            get(|| async { Json(json!({"data":[{"id":"test-model"}]})) }),
        )
        .route(
            "/v1/chat/completions",
            post(move |Json(_body): Json<Value>| {
                let scripted = scripted.clone();
                async move {
                    let message = scripted
                        .lock()
                        .unwrap()
                        .pop_front()
                        .unwrap_or(json!({"content":"Done"}));
                    let mut delta = message.clone();
                    delta.as_object_mut().unwrap().remove("role");
                    if let Some(calls) = delta.get_mut("tool_calls").and_then(Value::as_array_mut) {
                        for (i, call) in calls.iter_mut().enumerate() {
                            call["index"] = json!(i);
                        }
                    }
                    let reason = if message.get("tool_calls").is_some() {
                        "tool_calls"
                    } else {
                        "stop"
                    };
                    (
                        [("content-type", "text/event-stream")],
                        format!(
                            "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
                            json!({"choices":[{"delta":delta,"finish_reason":null}]}),
                            json!({"choices":[{"delta":{},"finish_reason":reason}]})
                        ),
                    )
                        .into_response()
                }
            }),
        );
    let output = Output(Arc::default());
    (
        Agent {
            peer: Peer::new(output.clone()),
            app,
            initialized: false,
            sessions: HashMap::new(),
            catalog: Vec::new(),
            default_model: None,
            store: Store::new(directory.join("sessions")).unwrap(),
            context: 8192,
            compaction_updates: false,
            generation: Arc::new(AsyncMutex::new(())),
            tokens: 512,
        },
        output,
    )
}
async fn session(agent: &mut Agent, cwd: &std::path::Path) -> String {
    let init = agent
        .request("initialize", &json!({"protocolVersion":2}))
        .await
        .unwrap();
    assert_eq!(init["protocolVersion"], 1);
    let result = agent
        .request("session/new", &json!({"cwd":cwd,"mcpServers":[]}))
        .await
        .unwrap();
    result["sessionId"].as_str().unwrap().to_owned()
}
fn call(name: &str, args: Value) -> Value {
    json!({"id":"original","type":"function","function":{"name":name,"arguments":args.to_string()}})
}

#[test]
fn records_are_bounded_and_recover_after_oversized_input() {
    let mut input = vec![b'x'; peer::RECORD_LIMIT + 1];
    input.extend_from_slice(b"\n{}\n");
    let mut reader = std::io::Cursor::new(input);
    assert!(peer::read_record(&mut reader).is_err());
    assert_eq!(peer::read_record(&mut reader).unwrap().unwrap(), b"{}\n");
    assert!(peer::read_record(&mut reader).unwrap().is_none());
}
#[tokio::test]
async fn rejects_requests_before_initialization_and_preserves_string_ids() {
    let directory = tempfile::tempdir().unwrap();
    let (mut agent, output) = harness(directory.path(), vec![]);
    let mut turns = tokio::task::JoinSet::new();
    agent
        .dispatch(
            json!({"jsonrpc":"2.0","id":"a","method":"session/new","params":{"cwd":"/"}}),
            &mut turns,
        )
        .await
        .unwrap();
    assert_eq!(output.records()[0]["id"], "a");
    assert_eq!(output.records()[0]["error"]["code"], -32602);
    agent.dispatch(json!([1, 2]), &mut turns).await.unwrap();
    assert_eq!(output.records()[1]["error"]["code"], -32600);
}
#[tokio::test]
async fn model_selection_text_stream_and_separate_sessions() {
    let directory = tempfile::tempdir().unwrap();
    let (mut agent, output) = harness(directory.path(), vec![json!({"content":"Hello"})]);
    let id = session(&mut agent, directory.path()).await;
    assert!(
        agent
            .request(
                "session/set_model",
                &json!({"sessionId":id,"modelId":"missing"})
            )
            .await
            .is_err()
    );
    let second = agent
        .request(
            "session/new",
            &json!({"cwd":directory.path(),"mcpServers":[]}),
        )
        .await
        .unwrap()["sessionId"]
        .as_str()
        .unwrap()
        .to_owned();
    let mut turns = tokio::task::JoinSet::new();
    agent
        .start_prompt(
            &json!({"sessionId":id,"prompt":[{"type":"text","text":"Hi"}]}),
            json!(3),
            &mut turns,
        )
        .unwrap();
    assert!(
        agent
            .start_prompt(
                &json!({"sessionId":id,"prompt":[{"type":"text","text":"Again"}]}),
                json!(4),
                &mut turns
            )
            .is_err()
    );
    while turns.join_next().await.is_some() {}
    assert!(
        output
            .records()
            .iter()
            .any(|r| r["params"]["update"]["content"]["text"] == "Hello")
    );
    assert_eq!(
        output.records().last().unwrap()["result"]["stopReason"],
        "end_turn"
    );
    assert!(agent.sessions[&second].data.lock().await.history.is_empty());
}
#[tokio::test]
async fn edit_denial_never_writes_and_next_model_step_receives_failure() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("sample.txt");
    std::fs::write(&path, "before").unwrap();
    let edit = call(
        "edit_file",
        json!({"path":"sample.txt","old_text":"before","new_text":"after"}),
    );
    let (mut agent, output) = harness(
        directory.path(),
        vec![
            json!({"content":"","tool_calls":[edit]}),
            json!({"content":"Permission was denied"}),
        ],
    );
    let id = session(&mut agent, directory.path()).await;
    let mut turns = tokio::task::JoinSet::new();
    agent
        .start_prompt(
            &json!({"sessionId":id,"prompt":[{"type":"text","text":"Edit"}]}),
            json!(5),
            &mut turns,
        )
        .unwrap();
    let permission = output.permission().await;
    agent.peer.receive(&json!({"id":permission["id"],"result":{"outcome":{"outcome":"selected","optionId":"reject-once"}}}));
    while turns.join_next().await.is_some() {}
    assert_eq!(std::fs::read_to_string(path).unwrap(), "before");
    let history = &agent.sessions[&id].data.lock().await.history;
    assert!(history.iter().any(
        |m| m["role"] == "tool" && m["content"].as_str().unwrap().contains("Permission denied")
    ));
}
#[tokio::test]
async fn approved_exact_edit_and_cancelled_permission_request() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("sample.txt");
    std::fs::write(&path, "before").unwrap();
    let (mut agent, output) = harness(
        directory.path(),
        vec![
            json!({"content":"","tool_calls":[call("edit_file",json!({"path":"sample.txt","old_text":"before","new_text":"after"}))]}),
        ],
    );
    let id = session(&mut agent, directory.path()).await;
    let mut turns = tokio::task::JoinSet::new();
    agent
        .start_prompt(
            &json!({"sessionId":id,"prompt":[{"type":"text","text":"Edit"}]}),
            json!(1),
            &mut turns,
        )
        .unwrap();
    let permission = output.permission().await;
    agent.peer.receive(&json!({"id":permission["id"],"result":{"outcome":{"outcome":"selected","optionId":"allow-once"}}}));
    while turns.join_next().await.is_some() {}
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "after");
    let (mut agent, output) = harness(
        directory.path(),
        vec![
            json!({"content":"","tool_calls":[call("run_command",json!({"command":"touch must-not-exist"}))]}),
        ],
    );
    let id = session(&mut agent, directory.path()).await;
    agent
        .start_prompt(
            &json!({"sessionId":id,"prompt":[{"type":"text","text":"Run"}]}),
            json!(2),
            &mut turns,
        )
        .unwrap();
    output.permission().await;
    agent.sessions[&id].cancel();
    while turns.join_next().await.is_some() {}
    assert!(!directory.path().join("must-not-exist").exists());
    assert_eq!(
        output.records().last().unwrap()["result"]["stopReason"],
        "cancelled"
    );
    assert!(agent.peer.pending_count_for_test() == 0);
}
#[tokio::test]
async fn mode_switch_during_permission_does_not_block_client_responses() {
    let directory = tempfile::tempdir().unwrap();
    let (mut agent, output) = harness(
        directory.path(),
        vec![
            json!({"content":"","tool_calls":[call("run_command",json!({"command":"touch must-not-exist"}))]}),
        ],
    );
    let id = session(&mut agent, directory.path()).await;
    let mut turns = tokio::task::JoinSet::new();
    agent
        .start_prompt(
            &json!({"sessionId":id,"prompt":[{"type":"text","text":"Run"}]}),
            json!(2),
            &mut turns,
        )
        .unwrap();
    let permission = output.permission().await;
    agent
        .request("session/set_mode", &json!({"sessionId":id,"modeId":"plan"}))
        .await
        .unwrap();
    agent.peer.receive(&json!({"id":permission["id"],"result":{"outcome":{"outcome":"selected","optionId":"allow-once"}}}));
    while turns.join_next().await.is_some() {}
    assert!(!directory.path().join("must-not-exist").exists());
}
#[test]
fn prompt_content_is_validated_without_fetching_resource_links() {
    assert_eq!(prompt_text(&json!([{"type":"resource","resource":{"uri":"file:///example","text":"Context"}},{"type":"text","text":"Question"}])).unwrap(),"Context\nQuestion");
    assert!(prompt_text(&json!([{"type":"image","data":"x"}])).is_err());
    assert!(prompt_text(&json!([{"type":"resource_link","uri":"https://example.com"}])).is_err());
}

#[test]
fn changing_to_plan_retains_old_tool_context_without_offering_edit_tools() {
    let history = vec![
        json!({"role":"assistant","content":"","tool_calls":[call("edit_file",json!({"path":"x","old_text":"","new_text":"a"}))]}),
        json!({"role":"tool","tool_call_id":"original","content":"Edit applied"}),
    ];
    let definitions = tools::definitions(true, false);
    let prepared = history_for_tools(&history, &definitions);
    assert!(prepared[0].get("tool_calls").is_none());
    assert_eq!(prepared[1]["role"], "user");
    assert!(
        prepared[1]["content"]
            .as_str()
            .unwrap()
            .contains("Edit applied")
    );
    assert_eq!(history[1]["role"], "tool");
}

#[tokio::test]
async fn cancellation_interrupts_a_turn_queued_behind_another_generation() {
    let directory = tempfile::tempdir().unwrap();
    let (mut agent, output) = harness(directory.path(), vec![]);
    let id = session(&mut agent, directory.path()).await;
    let slot = agent.generation.clone().lock_owned().await;
    let mut turns = tokio::task::JoinSet::new();
    agent
        .start_prompt(
            &json!({"sessionId":id,"prompt":[{"type":"text","text":"Wait"}]}),
            json!(7),
            &mut turns,
        )
        .unwrap();
    tokio::task::yield_now().await;
    agent.sessions[&id].cancel();
    tokio::time::timeout(std::time::Duration::from_secs(1), async {
        while turns.join_next().await.is_some() {}
    })
    .await
    .unwrap();
    assert_eq!(
        output.records().last().unwrap()["result"]["stopReason"],
        "cancelled"
    );
    drop(slot);
}

#[tokio::test]
async fn reopening_an_idle_session_applies_the_clients_current_mcp_configuration() {
    let directory = tempfile::tempdir().unwrap();
    let cwd = directory.path();
    let (mut agent, _) = harness(cwd, vec![]);
    let id = session(&mut agent, cwd).await;
    let params = json!({"sessionId":id,"cwd":cwd});
    let mut invalid = params.clone();
    invalid["mcpServers"] = json!("not an array");
    assert!(agent.request("session/resume", &invalid).await.is_err());

    let mut configured = params.clone();
    configured["mcpServers"] = json!([{"name":"fixture","command":"sh","args":[],"env":[]}]);
    agent.request("session/resume", &configured).await.unwrap();
    assert!(!agent.sessions[&id].mcp().is_empty());
    assert!(agent.request("session/resume", &invalid).await.is_err());
    agent.request("session/resume", &params).await.unwrap();
    assert!(!agent.sessions[&id].mcp().is_empty());

    let mut cleared = params;
    cleared["mcpServers"] = json!([]);
    agent.request("session/load", &cleared).await.unwrap();
    assert!(agent.sessions[&id].mcp().is_empty());
}

#[tokio::test]
async fn sessions_survive_process_replacement_and_resume_without_replaying() {
    let directory = tempfile::tempdir().unwrap();
    let (mut first, _) = harness(directory.path(), vec![json!({"content":"First answer"})]);
    let id = session(&mut first, directory.path()).await;
    let mut turns = tokio::task::JoinSet::new();
    first
        .start_prompt(
            &json!({"sessionId":id,"prompt":[{"type":"text","text":"Remember the task"}]}),
            json!(1),
            &mut turns,
        )
        .unwrap();
    while turns.join_next().await.is_some() {}
    drop(first);
    let (mut restarted, output) =
        harness(directory.path(), vec![json!({"content":"Second answer"})]);
    restarted
        .request("initialize", &json!({"protocolVersion":1}))
        .await
        .unwrap();
    let listing = restarted
        .request("session/list", &json!({"cwd":directory.path()}))
        .await
        .unwrap();
    assert_eq!(listing["sessions"][0]["title"], "Remember the task");
    assert_eq!(listing["sessions"][0]["sessionId"], id);
    restarted
        .request(
            "session/resume",
            &json!({"sessionId":id,"cwd":directory.path()}),
        )
        .await
        .unwrap();
    assert!(output.records().is_empty());
    assert_eq!(
        restarted.sessions[&id].data.lock().await.history[1]["content"],
        "First answer"
    );
    restarted
        .request("session/close", &json!({"sessionId":id}))
        .await
        .unwrap();
    restarted
        .request(
            "session/load",
            &json!({"sessionId":id,"cwd":directory.path(),"mcpServers":[]}),
        )
        .await
        .unwrap();
    assert!(
        output
            .records()
            .iter()
            .any(|v| v["params"]["update"]["content"]["text"] == "First answer")
    );
    restarted
        .start_prompt(
            &json!({"sessionId":id,"prompt":[{"type":"text","text":"Next"}]}),
            json!(2),
            &mut turns,
        )
        .unwrap();
    while turns.join_next().await.is_some() {}
    let data = restarted.sessions[&id].data.lock().await;
    assert_eq!(data.history.len(), 4);
    assert_eq!(data.history[3]["content"], "Second answer");
}

#[tokio::test]
async fn manual_and_automatic_compaction_keep_the_full_archive() {
    let directory = tempfile::tempdir().unwrap();
    let (mut agent, output) = harness(
        directory.path(),
        vec![
            json!({"content":"Older goal: retain sentinel"}),
            json!({"content":"Automatic summary"}),
            json!({"content":"Follow-up answer"}),
        ],
    );
    agent.context = 1024;
    agent.tokens = 128;
    agent
        .request(
            "initialize",
            &json!({"protocolVersion":1,"clientCapabilities":{"session":{"compaction":{}}}}),
        )
        .await
        .unwrap();
    let id = agent
        .request(
            "session/new",
            &json!({"cwd":directory.path(),"mcpServers":[]}),
        )
        .await
        .unwrap()["sessionId"]
        .as_str()
        .unwrap()
        .to_owned();
    {
        let mut data = agent.sessions[&id].data.lock().await;
        data.push(json!({"role":"user","content":"Keep sentinel."}));
        data.push(json!({"role":"assistant","content":"I recorded it."}));
        data.push(json!({"role":"user","content":"middle"}));
        data.push(json!({"role":"assistant","content":"Still recorded."}));
        data.push(json!({"role":"user","content":"latest"}));
        data.push(json!({"role":"assistant","content":"Recent answer"}));
    }
    let mut turns = tokio::task::JoinSet::new();
    agent
        .start_prompt(
            &json!({"sessionId":id,"prompt":[{"type":"text","text":"/compact"}]}),
            json!(1),
            &mut turns,
        )
        .unwrap();
    while turns.join_next().await.is_some() {}
    assert!(
        output
            .records()
            .iter()
            .any(
                |v| v["params"]["update"]["sessionUpdate"] == "compaction_update"
                    && v["params"]["update"]["status"] == "completed"
            )
    );
    {
        let data = agent.sessions[&id].data.lock().await;
        assert_eq!(data.history.len(), 6);
        assert!(data.kept_from > 0);
        assert_eq!(data.summary, "Older goal: retain sentinel");
    }
    // Put enough ordinary history after the manual checkpoint to trigger auto compaction.
    {
        let mut data = agent.sessions[&id].data.lock().await;
        data.push(json!({"role":"user","content":"Long record".repeat(900)}));
        data.push(json!({"role":"assistant","content":"Long record processed"}));
    }
    agent
        .start_prompt(
            &json!({"sessionId":id,"prompt":[{"type":"text","text":"Continue"}]}),
            json!(2),
            &mut turns,
        )
        .unwrap();
    while turns.join_next().await.is_some() {}
    let data = agent.sessions[&id].data.lock().await;
    assert_eq!(data.summary, "Automatic summary");
    assert_eq!(data.history.len(), 10);
    assert_eq!(data.history[0]["content"], "Keep sentinel.");
    assert_eq!(data.history[9]["content"], "Follow-up answer");
}
