//! Adapt the existing embedded Chat Completions route, including its validated tools.
use super::peer::{Error, Peer, RECORD_LIMIT, Result, check_cancel};
use axum::{Router, body::Body, http::Request};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tokio::sync::watch;
use tower::ServiceExt;

pub(super) async fn models(app: Router) -> Result<Vec<Value>> {
    let response = app
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .map_err(|e| Error::internal(e.to_string()))?;
    let body = axum::body::to_bytes(response.into_body(), RECORD_LIMIT)
        .await
        .map_err(|e| Error::internal(e.to_string()))?;
    let value: Value = serde_json::from_slice(&body).map_err(|e| Error::internal(e.to_string()))?;
    Ok(value["data"].as_array().cloned().unwrap_or_default())
}

pub(super) const CONTEXT_OVERFLOW: i32 = -32015;
pub(super) struct Generation {
    pub reason: String,
    pub used: usize,
}

fn inference_error(value: &Value, fallback: &str) -> Error {
    let message = value["error"]["message"].as_str().unwrap_or(fallback);
    if message.contains("exceeds context size")
        || message.contains("exceeds the configured context")
        || message.contains("at most the configured context size")
    {
        Error {
            code: CONTEXT_OVERFLOW,
            message: message.into(),
        }
    } else {
        Error::internal(message)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn generate(
    app: Router,
    model: &str,
    messages: Vec<Value>,
    tools: Vec<Value>,
    tokens: u32,
    updates: Option<(&Peer, &str)>,
    message_index: usize,
    assistant: &mut Value,
    cancel: &mut watch::Receiver<bool>,
) -> Result<Generation> {
    let body = json!({"model":model,"messages":messages,"tools":tools,
        "max_tokens":tokens,"temperature":0.2,"stream":true,"stream_options":{"include_usage":true},"parallel_tool_calls":false});
    let request = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    check_cancel(cancel)?;
    let deadline = tokio::time::sleep(std::time::Duration::from_secs(300));
    tokio::pin!(deadline);
    let response = tokio::select! { biased;
        _ = cancel.changed() => return Err(Error::cancelled()),
        _ = &mut deadline => return Err(Error::internal("Inference timed out")),
        response = app.oneshot(request) => response.map_err(|e| Error::internal(e.to_string()))?,
    };
    if !response.status().is_success() {
        let bytes = tokio::select! { biased;
            _ = cancel.changed() => return Err(Error::cancelled()),
            _ = &mut deadline => return Err(Error::internal("Inference timed out")),
            bytes = axum::body::to_bytes(response.into_body(), RECORD_LIMIT) => bytes.map_err(|e| Error::internal(e.to_string()))?,
        };
        let value: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        return Err(inference_error(&value, "Embedded inference request failed"));
    }
    let mut body = response.into_body();
    let mut line = Vec::new();
    let mut total = 0;
    let mut calls: Vec<Value> = Vec::new();
    let mut finish = None;
    let mut done = false;
    let mut used = 0;
    while let Some(frame) = tokio::select! { biased;
        _ = cancel.changed() => return Err(Error::cancelled()),
        _ = &mut deadline => return Err(Error::internal("Inference timed out")),
        frame = body.frame() => frame,
    } {
        let frame = frame.map_err(|e| Error::internal(e.to_string()))?;
        let Ok(bytes) = frame.into_data() else {
            continue;
        };
        total += bytes.len();
        if total > RECORD_LIMIT {
            return Err(Error::internal("Inference output exceeds limit"));
        }
        for byte in bytes {
            if byte != b'\n' {
                line.push(byte);
                continue;
            }
            let data = line.strip_suffix(b"\r").unwrap_or(&line);
            if let Some(data) = data.strip_prefix(b"data:") {
                let data = data.strip_prefix(b" ").unwrap_or(data);
                if data == b"[DONE]" {
                    done = true;
                } else {
                    let value: Value = serde_json::from_slice(data)
                        .map_err(|_| Error::internal("Invalid inference stream JSON"))?;
                    if value.get("error").is_some() {
                        return Err(inference_error(&value, "Inference stream failed"));
                    }
                    if let Some(total) = value["usage"]["total_tokens"].as_u64() {
                        used = total as usize;
                    }
                    let choice = &value["choices"][0];
                    if let Some(text) = choice["delta"]["content"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                    {
                        let content =
                            assistant["content"].as_str().unwrap_or_default().to_owned() + text;
                        assistant["content"] = json!(content);
                        if let Some((peer, session)) = updates {
                            peer.update(session,json!({"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":text}}))?;
                        }
                    }
                    if let Some(deltas) = choice["delta"]["tool_calls"].as_array() {
                        for delta in deltas {
                            let index = delta["index"]
                                .as_u64()
                                .filter(|i| *i < 8)
                                .ok_or_else(|| Error::internal("Invalid tool call index"))?
                                as usize;
                            while calls.len() <= index {
                                calls.push(json!({"id":"","type":"function","function":{"name":"","arguments":""}}));
                            }
                            for path in ["name", "arguments"] {
                                if let Some(value) = delta["function"][path].as_str() {
                                    let joined = calls[index]["function"][path]
                                        .as_str()
                                        .unwrap_or_default()
                                        .to_owned()
                                        + value;
                                    calls[index]["function"][path] = json!(joined);
                                }
                            }
                        }
                    }
                    if let Some(reason) = choice["finish_reason"].as_str() {
                        finish = Some(reason.to_owned());
                    }
                }
            }
            line.clear();
        }
    }
    if !done || finish.is_none() {
        return Err(Error::internal("Inference stream ended before completion"));
    }
    if !calls.is_empty() {
        if finish.as_deref() != Some("tool_calls") {
            return Err(Error::internal("Incomplete tool call; no tool executed"));
        }
        for (i, call) in calls.iter_mut().enumerate() {
            call["id"] = json!(format!("acp_{message_index}_{i}"));
            if call["function"]["name"].as_str().is_none_or(str::is_empty)
                || serde_json::from_str::<Value>(
                    call["function"]["arguments"].as_str().unwrap_or_default(),
                )
                .is_err()
            {
                return Err(Error::internal("Invalid tool call; no tool executed"));
            }
        }
        assistant["tool_calls"] = json!(calls);
    }
    Ok(Generation {
        reason: finish.unwrap(),
        used,
    })
}
