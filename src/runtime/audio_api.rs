//! OpenAI-compatible warm HTTP speech-to-text endpoints:
//! - `GET  /v1/audio/status`          -> capability check for UI Mic button
//! - `POST /v1/audio/transcriptions`  -> standard OpenAI multipart WAV transcription
//! - `POST /v1/audio/stream/start`    -> open an incremental RNN-T dictation session
//! - `POST /v1/audio/stream/chunk`    -> push raw 16kHz mono PCM16 bytes (~33ms/chunk)
//! - `POST /v1/audio/stream/finish`   -> flush lookahead & close dictation session
use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Multipart, Query, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::Deserialize;
use serde_json::json;

use crate::config::ServeConfig;

const MAX_AUDIO_UPLOAD_BYTES: usize = 64 * 1024 * 1024;
const MAX_STREAM_CHUNK_BYTES: usize = 2 * 1024 * 1024;
const MAX_STREAM_SESSIONS: usize = 8;
const STREAM_TTL: Duration = Duration::from_secs(120);

#[cfg(feature = "speech")]
struct ActiveStream {
    session: Arc<Mutex<crate::speech::SttStreamSession>>,
    last_used: Instant,
}

#[derive(Clone)]
struct AudioState {
    api_key: Option<String>,
    #[cfg(feature = "speech")]
    engine: Option<Arc<crate::speech::SttEngine>>,
    #[cfg(feature = "speech")]
    streams: Arc<Mutex<HashMap<String, ActiveStream>>>,
    next_stream_id: Arc<AtomicU64>,
}

#[derive(Deserialize)]
struct StreamQuery {
    session_id: String,
}

pub(super) async fn build_router(config: &ServeConfig) -> Result<(Router, Option<String>), String> {
    #[cfg(feature = "speech")]
    let (engine, loaded_label) = if let Some(path) = config.stt_model.clone() {
        let threads = (config.threads.max(1) as usize).min(crate::speech::MAX_THREADS);
        let gpu = config.gpu_layers > 0 && crate::speech::gpu_available();
        let engine = tokio::task::spawn_blocking(move || {
            crate::speech::SttEngine::load(&path, threads, gpu)
        })
        .await
        .map_err(|e| format!("STT initialization task failed: {e}"))??;
        let label = format!("{} ({})", engine.model_name, engine.kind_label);
        eprintln!(
            "STT model loaded: {} ({}, POST /v1/audio/transcriptions{})",
            engine.model_name,
            engine.kind_label,
            if engine.supports_streaming() {
                " + /v1/audio/stream/*"
            } else {
                ""
            }
        );
        (Some(Arc::new(engine)), Some(label))
    } else {
        (None, None)
    };

    #[cfg(not(feature = "speech"))]
    let loaded_label: Option<String> = {
        if config.stt_model.is_some() {
            return Err("speech support is disabled; rebuild with --features speech".into());
        }
        None
    };

    let state = AudioState {
        api_key: config.api_key.clone(),
        #[cfg(feature = "speech")]
        engine,
        #[cfg(feature = "speech")]
        streams: Arc::new(Mutex::new(HashMap::new())),
        next_stream_id: Arc::new(AtomicU64::new(1)),
    };

    let router = Router::new()
        .route("/v1/audio/status", get(audio_status))
        .route(
            "/v1/audio/transcriptions",
            post(transcriptions).layer(DefaultBodyLimit::max(MAX_AUDIO_UPLOAD_BYTES)),
        )
        .route("/v1/audio/stream/start", post(stream_start))
        .route(
            "/v1/audio/stream/chunk",
            post(stream_chunk).layer(DefaultBodyLimit::max(MAX_STREAM_CHUNK_BYTES)),
        )
        .route("/v1/audio/stream/finish", post(stream_finish))
        .with_state(state);
    Ok((router, loaded_label))
}

fn check_auth(expected: Option<&str>, headers: &HeaderMap) -> Result<(), Response> {
    let Some(expected) = expected else {
        return Ok(());
    };
    let provided = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "));
    if provided == Some(expected) {
        return Ok(());
    }
    Err((
        StatusCode::UNAUTHORIZED,
        Json(json!({
            "error": {
                "type": "authentication_error",
                "code": "invalid_api_key",
                "message": "missing or invalid Authorization: Bearer API key",
            }
        })),
    )
        .into_response())
}

fn api_error(status: StatusCode, code: &str, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "type": "invalid_request_error",
                "code": code,
                "message": message.into(),
            }
        })),
    )
        .into_response()
}

async fn audio_status(State(state): State<AudioState>) -> Response {
    #[cfg(feature = "speech")]
    if let Some(engine) = &state.engine {
        return Json(json!({
            "available": true,
            "streaming": engine.supports_streaming(),
            "model": engine.model_name,
            "kind": engine.kind_label,
        }))
        .into_response();
    }
    Json(json!({
        "available": false,
        "streaming": false,
        "model": null,
    }))
    .into_response()
}

async fn stream_start(State(state): State<AudioState>, headers: HeaderMap) -> Response {
    if let Err(resp) = check_auth(state.api_key.as_deref(), &headers) {
        return resp;
    }
    #[cfg(not(feature = "speech"))]
    {
        return api_error(
            StatusCode::NOT_IMPLEMENTED,
            "speech_disabled",
            "speech support is disabled in this build",
        );
    }
    #[cfg(feature = "speech")]
    {
        let Some(engine) = state.engine.clone() else {
            return api_error(
                StatusCode::BAD_REQUEST,
                "stt_not_configured",
                "no STT model loaded; start with `lma s -st nemotron`",
            );
        };
        let session = match tokio::task::spawn_blocking(move || engine.start_stream()).await {
            Ok(Ok(s)) => s,
            Ok(Err(err)) => return api_error(StatusCode::BAD_REQUEST, "stream_unsupported", err),
            Err(err) => {
                return api_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "internal_error",
                    format!("stream init failed: {err}"),
                );
            }
        };
        let mut map = state.streams.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        map.retain(|_, v| now.duration_since(v.last_used) < STREAM_TTL);
        if map.len() >= MAX_STREAM_SESSIONS {
            return api_error(
                StatusCode::TOO_MANY_REQUESTS,
                "too_many_streams",
                "too many concurrent STT stream sessions",
            );
        }
        let id = format!(
            "stt-{}",
            state.next_stream_id.fetch_add(1, Ordering::Relaxed)
        );
        map.insert(
            id.clone(),
            ActiveStream {
                session: Arc::new(Mutex::new(session)),
                last_used: now,
            },
        );
        Json(json!({ "session_id": id, "sample_rate": 16000, "format": "pcm_s16le" }))
            .into_response()
    }
}

async fn stream_chunk(
    State(state): State<AudioState>,
    headers: HeaderMap,
    Query(query): Query<StreamQuery>,
    body: Bytes,
) -> Response {
    if let Err(resp) = check_auth(state.api_key.as_deref(), &headers) {
        return resp;
    }
    #[cfg(not(feature = "speech"))]
    {
        let _ = (query, body);
        return api_error(
            StatusCode::NOT_IMPLEMENTED,
            "speech_disabled",
            "speech support is disabled in this build",
        );
    }
    #[cfg(feature = "speech")]
    {
        let session = {
            let mut map = state.streams.lock().unwrap_or_else(|e| e.into_inner());
            let Some(entry) = map.get_mut(&query.session_id) else {
                return api_error(
                    StatusCode::NOT_FOUND,
                    "stream_not_found",
                    "unknown or expired STT stream session",
                );
            };
            entry.last_used = Instant::now();
            Arc::clone(&entry.session)
        };
        let bytes = body.to_vec();
        let res = tokio::task::spawn_blocking(move || {
            let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
            guard.push_pcm16(&bytes)
        })
        .await;
        match res {
            Ok(Ok((delta, text))) => Json(json!({ "delta": delta, "text": text })).into_response(),
            Ok(Err(err)) => api_error(StatusCode::BAD_REQUEST, "stream_failed", err),
            Err(err) => api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                format!("stream worker failed: {err}"),
            ),
        }
    }
}

async fn stream_finish(
    State(state): State<AudioState>,
    headers: HeaderMap,
    Query(query): Query<StreamQuery>,
) -> Response {
    if let Err(resp) = check_auth(state.api_key.as_deref(), &headers) {
        return resp;
    }
    #[cfg(not(feature = "speech"))]
    {
        let _ = query;
        return api_error(
            StatusCode::NOT_IMPLEMENTED,
            "speech_disabled",
            "speech support is disabled in this build",
        );
    }
    #[cfg(feature = "speech")]
    {
        let removed = {
            let mut map = state.streams.lock().unwrap_or_else(|e| e.into_inner());
            map.remove(&query.session_id)
        };
        let Some(entry) = removed else {
            return api_error(
                StatusCode::NOT_FOUND,
                "stream_not_found",
                "unknown or expired STT stream session",
            );
        };
        let session = entry.session;
        let res = tokio::task::spawn_blocking(move || {
            let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
            guard.finish()
        })
        .await;
        match res {
            Ok(Ok((delta, text))) => Json(json!({ "delta": delta, "text": text })).into_response(),
            Ok(Err(err)) => api_error(StatusCode::BAD_REQUEST, "stream_failed", err),
            Err(err) => api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                format!("stream finish failed: {err}"),
            ),
        }
    }
}

async fn transcriptions(
    State(state): State<AudioState>,
    headers: HeaderMap,
    mut multipart: Multipart,
) -> Response {
    if let Err(resp) = check_auth(state.api_key.as_deref(), &headers) {
        return resp;
    }

    #[cfg(not(feature = "speech"))]
    {
        let _ = &mut multipart;
        return api_error(
            StatusCode::NOT_IMPLEMENTED,
            "speech_disabled",
            "speech support is disabled in this build",
        );
    }

    #[cfg(feature = "speech")]
    {
        let Some(engine) = state.engine.clone() else {
            return api_error(
                StatusCode::BAD_REQUEST,
                "stt_not_configured",
                "no STT model loaded on this server; start with `lma s -st nemotron` or `lma s -st DIR`",
            );
        };

        let mut file_bytes: Option<Vec<u8>> = None;
        let mut language: Option<String> = None;
        let mut response_format = String::from("json");

        loop {
            let next = match multipart.next_field().await {
                Ok(field) => field,
                Err(err) => {
                    return api_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_multipart",
                        format!("invalid multipart audio request: {err}"),
                    );
                }
            };
            let Some(field) = next else {
                break;
            };
            let name = field.name().unwrap_or_default().to_string();
            match name.as_str() {
                "file" => match field.bytes().await {
                    Ok(bytes) => file_bytes = Some(bytes.to_vec()),
                    Err(err) => {
                        return api_error(
                            StatusCode::BAD_REQUEST,
                            "invalid_audio",
                            format!("failed reading uploaded audio file: {err}"),
                        );
                    }
                },
                "language" => {
                    if let Ok(text) = field.text().await {
                        let trimmed = text.trim();
                        if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("auto") {
                            language = Some(trimmed.to_string());
                        }
                    }
                }
                "response_format" => {
                    if let Ok(text) = field.text().await {
                        let trimmed = text.trim();
                        if !trimmed.is_empty() {
                            response_format = trimmed.to_string();
                        }
                    }
                }
                _ => {}
            }
        }

        let Some(wav_bytes) = file_bytes else {
            return api_error(
                StatusCode::BAD_REQUEST,
                "missing_file",
                "multipart form field 'file' (WAV audio) is required",
            );
        };
        if !matches!(response_format.as_str(), "json" | "text" | "verbose_json") {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_response_format",
                "response_format must be json, text, or verbose_json",
            );
        }

        let lang_clone = language.clone();
        let result = tokio::task::spawn_blocking(move || {
            engine.transcribe_wav_bytes(&wav_bytes, lang_clone.as_deref())
        })
        .await;

        let transcript = match result {
            Ok(Ok(t)) => t,
            Ok(Err(err)) => return api_error(StatusCode::BAD_REQUEST, "transcription_failed", err),
            Err(err) => {
                return api_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "internal_error",
                    format!("transcription worker failed: {err}"),
                );
            }
        };

        match response_format.as_str() {
            "text" => (StatusCode::OK, transcript.text).into_response(),
            "verbose_json" => {
                let segments: Vec<_> = transcript
                    .segments
                    .iter()
                    .enumerate()
                    .map(|(id, seg)| {
                        json!({
                            "id": id,
                            "start": seg.start_ms as f64 / 1000.0,
                            "end": seg.end_ms as f64 / 1000.0,
                            "text": seg.text,
                        })
                    })
                    .collect();
                let duration = transcript
                    .segments
                    .last()
                    .map(|s| s.end_ms as f64 / 1000.0)
                    .unwrap_or(0.0);
                Json(json!({
                    "task": "transcribe",
                    "language": transcript.language.unwrap_or_else(|| "en".into()),
                    "duration": duration,
                    "text": transcript.text,
                    "segments": segments,
                }))
                .into_response()
            }
            _ => Json(json!({ "text": transcript.text })).into_response(),
        }
    }
}
