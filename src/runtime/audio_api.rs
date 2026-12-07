//! OpenAI-compatible warm HTTP speech-to-text endpoint: `POST /v1/audio/transcriptions`.
//!
//! Keeps the configured STT engine (ONNX RNN-T such as Nemotron, ONNX Whisper,
//! or Candle Whisper) resident in memory so every transcription runs with zero
//! model-reload latency.
use std::sync::Arc;

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Multipart, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::post,
};
use serde_json::json;

use crate::config::ServeConfig;

const MAX_AUDIO_UPLOAD_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone)]
struct AudioState {
    api_key: Option<String>,
    #[cfg(feature = "speech")]
    engine: Option<Arc<crate::speech::SttEngine>>,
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
            "STT model loaded: {} ({}, POST /v1/audio/transcriptions active)",
            engine.model_name, engine.kind_label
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
    };

    let router = Router::new()
        .route(
            "/v1/audio/transcriptions",
            post(transcriptions).layer(DefaultBodyLimit::max(MAX_AUDIO_UPLOAD_BYTES)),
        )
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
