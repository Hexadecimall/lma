use super::{
    state::{Action, App, Focus},
    stream,
    terminal::Screen,
    view,
};
use crate::{config::ServeConfig, desktop::Session};
use crossterm::event::{self, Event, KeyEventKind};
use std::{
    future::{Future, poll_fn},
    panic::{AssertUnwindSafe, catch_unwind},
    path::PathBuf,
    sync::Arc,
    task::Poll,
    time::{Duration, Instant},
};
use tokio::{sync::mpsc, task::JoinHandle};

#[derive(Debug, PartialEq, Eq)]
pub enum Outcome {
    Quit,
    Models,
}

#[derive(Default)]
struct RequestTask {
    handle: Option<JoinHandle<Result<serde_json::Value, String>>>,
    chunks: Option<mpsc::Receiver<String>>,
}
impl Drop for RequestTask {
    fn drop(&mut self) {
        if let Some(handle) = &self.handle {
            handle.abort();
        }
    }
}
impl RequestTask {
    async fn stop(&mut self) {
        if let Some(handle) = self.handle.take() {
            handle.abort();
            let _ = handle.await;
        }
    }
    fn drain(&mut self, app: &mut App) {
        if let Some(chunks) = &mut self.chunks {
            // Bound work per frame so a fast producer cannot starve input/cancel.
            for _ in 0..64 {
                let Ok(text) = chunks.try_recv() else { break };
                app.partial.push_str(&text);
            }
        }
    }
    fn finished(&self) -> bool {
        self.handle.as_ref().is_some_and(JoinHandle::is_finished)
    }
}

#[cfg(feature = "speech")]
enum VoiceEvent {
    LiveText { prefix: String, text: String },
    Done { prefix: String, text: String },
    Error(String),
}

#[cfg(feature = "speech")]
struct ActiveMic {
    capture: Option<crate::speech::mic::MicCapture>,
    worker: JoinHandle<()>,
    events: mpsc::Receiver<VoiceEvent>,
}

#[cfg(feature = "speech")]
#[derive(Default)]
struct VoiceState {
    engine: Option<Arc<crate::speech::SttEngine>>,
    active: Option<ActiveMic>,
}

#[cfg(not(feature = "speech"))]
#[derive(Default)]
struct VoiceState;

impl VoiceState {
    async fn preload(&mut self, config: &ServeConfig, app: &mut App) {
        #[cfg(feature = "speech")]
        if let Some(path) = config.stt_model.clone() {
            let _ = self.load_engine(path, config, app).await;
        }
        #[cfg(not(feature = "speech"))]
        let _ = (config, app);
    }

    #[cfg(feature = "speech")]
    async fn load_engine(
        &mut self,
        path: PathBuf,
        config: &ServeConfig,
        app: &mut App,
    ) -> Result<Arc<crate::speech::SttEngine>, String> {
        let threads = (config.threads.max(1) as usize).min(crate::speech::MAX_THREADS);
        let gpu = config.gpu_layers > 0 && crate::speech::gpu_available();
        let engine = tokio::task::spawn_blocking(move || {
            crate::speech::SttEngine::load(&path, threads, gpu)
        })
        .await
        .map_err(|e| format!("STT load task failed: {e}"))??;
        let label = format!("{} ({})", engine.model_name, engine.kind_label);
        app.stt_label = Some(label.clone());
        app.notice = format!("STT ready: {label} · Ctrl+T to dictate");
        let arc = Arc::new(engine);
        self.engine = Some(Arc::clone(&arc));
        Ok(arc)
    }

    async fn load_from_command(&mut self, target: &str, config: &ServeConfig, app: &mut App) {
        #[cfg(feature = "speech")]
        {
            self.stop_mic(app).await;
            if let Err(err) = self.load_engine(PathBuf::from(target), config, app).await {
                app.notice = format!("STT load failed: {err}");
            }
        }
        #[cfg(not(feature = "speech"))]
        {
            let _ = (target, config);
            app.notice = "Speech support is disabled in this build.".into();
        }
    }

    async fn transcribe_file(&mut self, path: &str, config: &ServeConfig, app: &mut App) {
        #[cfg(feature = "speech")]
        {
            self.stop_mic(app).await;
            let engine = match &self.engine {
                Some(e) => Arc::clone(e),
                None => {
                    let target = config
                        .stt_model
                        .clone()
                        .unwrap_or_else(|| PathBuf::from("auto"));
                    match self.load_engine(target, config, app).await {
                        Ok(e) => e,
                        Err(err) => {
                            app.notice = format!("STT unavailable: {err}");
                            return;
                        }
                    }
                }
            };
            let wav_path = PathBuf::from(path);
            let res = tokio::task::spawn_blocking(move || {
                let bytes = std::fs::read(&wav_path)
                    .map_err(|e| format!("cannot read {}: {e}", wav_path.display()))?;
                engine.transcribe_wav_bytes(&bytes, None)
            })
            .await;
            match res {
                Ok(Ok(transcript)) => {
                    apply_dictated(app, &app.editor.text.clone(), &transcript.text);
                    app.notice = format!("Transcribed {} ({} chars)", path, transcript.text.len());
                }
                Ok(Err(err)) => app.notice = format!("Transcription failed: {err}"),
                Err(err) => app.notice = format!("Transcription worker failed: {err}"),
            }
        }
        #[cfg(not(feature = "speech"))]
        {
            let _ = (path, config);
            app.notice = "Speech support is disabled in this build.".into();
        }
    }

    async fn toggle_mic(&mut self, config: &ServeConfig, app: &mut App) {
        #[cfg(feature = "speech")]
        {
            if self.active.is_some() {
                self.stop_mic(app).await;
                return;
            }
            let engine = match &self.engine {
                Some(e) => Arc::clone(e),
                None => {
                    let target = config
                        .stt_model
                        .clone()
                        .unwrap_or_else(|| PathBuf::from("auto"));
                    match self.load_engine(target, config, app).await {
                        Ok(e) => e,
                        Err(err) => {
                            app.notice = format!("Voice dictation unavailable: {err}");
                            return;
                        }
                    }
                }
            };
            let (pcm_tx, mut pcm_rx) = mpsc::channel::<Vec<u8>>(64);
            let capture = match crate::speech::mic::MicCapture::start(pcm_tx) {
                Ok(cap) => cap,
                Err(err) => {
                    app.notice = err;
                    return;
                }
            };
            let (ev_tx, ev_rx) = mpsc::channel::<VoiceEvent>(32);
            let prefix = app.editor.text.clone();
            let worker = tokio::task::spawn_blocking(move || {
                if engine.supports_streaming() {
                    let mut stream = match engine.start_stream() {
                        Ok(s) => s,
                        Err(err) => {
                            let _ = ev_tx.blocking_send(VoiceEvent::Error(err));
                            return;
                        }
                    };
                    let mut buf: Vec<u8> = Vec::with_capacity(17_920 * 2);
                    const CHUNK_BYTES: usize = 8960 * 2; // 560ms @ 16kHz PCM16
                    while let Some(chunk) = pcm_rx.blocking_recv() {
                        buf.extend_from_slice(&chunk);
                        while buf.len() >= CHUNK_BYTES {
                            let slice: Vec<u8> = buf.drain(..CHUNK_BYTES).collect();
                            match stream.push_pcm16(&slice) {
                                Ok((_, text)) if !text.is_empty() => {
                                    let _ = ev_tx.blocking_send(VoiceEvent::LiveText {
                                        prefix: prefix.clone(),
                                        text,
                                    });
                                }
                                Ok(_) => {}
                                Err(err) => {
                                    let _ = ev_tx.blocking_send(VoiceEvent::Error(err));
                                    return;
                                }
                            }
                        }
                    }
                    if !buf.is_empty() {
                        let even = buf.len() & !1;
                        if even > 0 {
                            let _ = stream.push_pcm16(&buf[..even]);
                        }
                    }
                    match stream.finish() {
                        Ok((_, text)) => {
                            let _ = ev_tx.blocking_send(VoiceEvent::Done { prefix, text });
                        }
                        Err(err) => {
                            let _ = ev_tx.blocking_send(VoiceEvent::Error(err));
                        }
                    }
                } else {
                    // Non-streaming fallback (Whisper ONNX / Candle Whisper): capture PCM16, transcribe on stop.
                    let mut samples: Vec<f32> = Vec::new();
                    while let Some(chunk) = pcm_rx.blocking_recv() {
                        for pair in chunk.chunks_exact(2) {
                            let s = i16::from_le_bytes([pair[0], pair[1]]);
                            samples.push(f32::from(s) / 32768.0);
                        }
                    }
                    if samples.is_empty() {
                        let _ = ev_tx.blocking_send(VoiceEvent::Done {
                            prefix,
                            text: String::new(),
                        });
                        return;
                    }
                    match engine.transcribe_samples(&samples, None) {
                        Ok(t) => {
                            let _ = ev_tx.blocking_send(VoiceEvent::Done {
                                prefix,
                                text: t.text,
                            });
                        }
                        Err(err) => {
                            let _ = ev_tx.blocking_send(VoiceEvent::Error(err));
                        }
                    }
                }
            });
            self.active = Some(ActiveMic {
                capture: Some(capture),
                worker,
                events: ev_rx,
            });
            app.mic_recording = Some(Instant::now());
            app.notice = "Listening (live) · speak now · Ctrl+T or Esc to stop".into();
        }
        #[cfg(not(feature = "speech"))]
        {
            let _ = config;
            app.notice = "Speech support is disabled in this build.".into();
        }
    }

    async fn stop_mic(&mut self, app: &mut App) {
        #[cfg(feature = "speech")]
        if let Some(mut active) = self.active.take() {
            // Stop capture first so the PCM sender drops and the worker flushes cleanly.
            if let Some(capture) = active.capture.take() {
                let _ = tokio::task::spawn_blocking(move || capture.stop()).await;
            }
            let _ = active.worker.await;
            while let Ok(ev) = active.events.try_recv() {
                apply_voice_event(app, ev);
            }
            app.mic_recording = None;
        }
        #[cfg(not(feature = "speech"))]
        let _ = app;
    }

    fn drain(&mut self, app: &mut App) {
        #[cfg(feature = "speech")]
        if let Some(active) = &mut self.active {
            while let Ok(ev) = active.events.try_recv() {
                apply_voice_event(app, ev);
            }
        }
        #[cfg(not(feature = "speech"))]
        let _ = app;
    }
}

#[cfg(feature = "speech")]
fn apply_voice_event(app: &mut App, event: VoiceEvent) {
    match event {
        VoiceEvent::LiveText { prefix, text } => {
            apply_dictated(app, &prefix, &text);
        }
        VoiceEvent::Done { prefix, text } => {
            apply_dictated(app, &prefix, &text);
            app.notice = if text.trim().is_empty() {
                "Dictation stopped (no speech detected)".into()
            } else {
                "Dictation complete · press Enter to send".into()
            };
        }
        VoiceEvent::Error(err) => {
            app.notice = format!("Voice dictation error: {err}");
        }
    }
}

#[cfg(feature = "speech")]
fn apply_dictated(app: &mut App, prefix: &str, spoken: &str) {
    let clean = spoken.trim();
    let joined = if clean.is_empty() {
        prefix.to_string()
    } else if prefix.is_empty() || prefix.ends_with(char::is_whitespace) {
        format!("{prefix}{clean}")
    } else {
        format!("{prefix} {clean}")
    };
    app.editor.text = joined;
    app.editor.cursor = app.editor.text.len();
}

/// All error paths return through the same cancellation and worker-teardown barrier.
pub async fn run(session: Session, config: ServeConfig, vision: bool) -> Result<Outcome, String> {
    let session = Arc::new(session);
    let mut task = RequestTask::default();
    let mut voice = VoiceState::default();
    let mut app = App::new(config.clone(), vision);
    voice.preload(&config, &mut app).await;
    let result = catch_ui(interact(&session, &mut task, &mut voice, &mut app)).await;
    voice.stop_mic(&mut app).await;
    finish(session, &mut task, result).await
}

async fn catch_ui<T>(future: impl Future<Output = Result<T, String>>) -> Result<T, String> {
    let mut future = std::pin::pin!(future);
    poll_fn(
        |cx| match catch_unwind(AssertUnwindSafe(|| future.as_mut().poll(cx))) {
            Ok(poll) => poll,
            Err(_) => Poll::Ready(Err(
                "terminal workspace panicked; native session is shutting down".into(),
            )),
        },
    )
    .await
}

async fn finish(
    session: Arc<Session>,
    task: &mut RequestTask,
    result: Result<Outcome, String>,
) -> Result<Outcome, String> {
    task.stop().await;
    let session = Arc::try_unwrap(session)
        .map_err(|_| "request still owns the native session after cancellation".to_string())?;
    let shutdown = session.shutdown().await;
    match (result, shutdown) {
        (Err(error), Err(shutdown)) => Err(format!("{error}; shutdown: {shutdown}")),
        (Err(error), _) | (_, Err(error)) => Err(error),
        (Ok(outcome), Ok(())) => Ok(outcome),
    }
}

async fn interact(
    session: &Arc<Session>,
    task: &mut RequestTask,
    voice: &mut VoiceState,
    app: &mut App,
) -> Result<Outcome, String> {
    let mut screen = Screen::enter()?;
    loop {
        task.drain(app);
        voice.drain(app);
        if task.finished() {
            let result = task
                .handle
                .take()
                .unwrap()
                .await
                .map_err(|e| format!("generation task failed: {e}"))
                .and_then(|result| result);
            task.drain(app);
            task.chunks = None;
            match result {
                Ok(usage) => {
                    let text = std::mem::take(&mut app.partial);
                    app.complete(text, &usage);
                }
                Err(error) => app.fail(&error),
            }
        }
        let action = step(&mut screen, app)?;
        match action {
            Action::Quit => return Ok(Outcome::Quit),
            Action::Models => return Ok(Outcome::Models),
            Action::ToggleMic => {
                let cfg = app.config.clone();
                voice.toggle_mic(&cfg, app).await;
            }
            Action::LoadStt(target) => {
                let cfg = app.config.clone();
                voice.load_from_command(&target, &cfg, app).await;
            }
            Action::TranscribeFile(path) => {
                let cfg = app.config.clone();
                voice.transcribe_file(&path, &cfg, app).await;
            }
            Action::Cancel => {
                task.stop().await;
                task.drain(app);
                task.chunks = None;
                app.cancel();
            }
            Action::Send => {
                voice.stop_mic(app).await;
                match app.request() {
                    Ok((path, body)) => {
                        let session = Arc::clone(session);
                        let context_limit = app.tokens == 0;
                        let (send, receive) = mpsc::channel(32);
                        task.chunks = Some(receive);
                        task.handle = Some(tokio::spawn(async move {
                            stream::generate(&session, path, body, send, context_limit).await
                        }));
                        app.begin();
                    }
                    Err(error) => app.notice = error,
                }
            }
            Action::None => {}
        }
    }
}

fn step(screen: &mut Screen, app: &mut App) -> Result<Action, String> {
    screen
        .draw(|frame| view::draw(frame, app))
        .map_err(|e| format!("terminal draw failed: {e}"))?;
    if !event::poll(Duration::from_millis(40)).map_err(|e| format!("terminal input failed: {e}"))? {
        return Ok(Action::None);
    }
    match event::read().map_err(|e| format!("terminal input failed: {e}"))? {
        Event::Key(key) if key.kind != KeyEventKind::Release => Ok(app.key(key)),
        Event::Paste(text)
            if app.busy.is_none() && app.focus == Focus::Composer && app.panel.is_none() =>
        {
            app.editor.insert(&text);
            Ok(Action::None)
        }
        Event::Mouse(mouse) => {
            app.mouse(mouse.kind);
            Ok(Action::None)
        }
        _ => Ok(Action::None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn error_and_panic_paths_await_worker_shutdown() {
        use std::sync::atomic::{AtomicBool, Ordering};
        for panic in [false, true] {
            let stopped = Arc::new(AtomicBool::new(false));
            let flag = stopped.clone();
            let (sender, mut receiver) = tokio::sync::mpsc::channel::<()>(1);
            let router = axum::Router::new().route(
                "/health",
                axum::routing::get(move || {
                    let _sender = sender.clone();
                    async move {
                        drop(_sender);
                        "ok"
                    }
                }),
            );
            let worker = tokio::spawn(async move {
                while receiver.recv().await.is_some() {}
                flag.store(true, Ordering::SeqCst);
            });
            let session = Arc::new(Session::new(router, worker));
            let borrowed = session.clone();
            let mut task = RequestTask {
                handle: Some(tokio::spawn(async move {
                    let _session = borrowed;
                    std::future::pending::<()>().await;
                    unreachable!()
                })),
                chunks: None,
            };
            let result = catch_ui(async {
                if panic {
                    panic!("simulated drawing panic");
                }
                Err::<Outcome, _>("simulated input error".into())
            })
            .await;
            assert!(finish(session, &mut task, result).await.is_err());
            assert!(stopped.load(Ordering::SeqCst));
            assert!(task.handle.is_none());
        }
    }

    #[tokio::test]
    async fn abort_joins_and_drops_request_resources() {
        struct Dropped(Arc<std::sync::atomic::AtomicBool>);
        impl Drop for Dropped {
            fn drop(&mut self) {
                self.0.store(true, std::sync::atomic::Ordering::SeqCst);
            }
        }
        let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let resource = Dropped(dropped.clone());
        let mut task = RequestTask {
            handle: Some(tokio::spawn(async move {
                let _resource = resource;
                std::future::pending::<()>().await;
                unreachable!()
            })),
            chunks: None,
        };
        tokio::task::yield_now().await;
        task.stop().await;
        assert!(dropped.load(std::sync::atomic::Ordering::SeqCst));
        assert!(task.handle.is_none());
    }
}
