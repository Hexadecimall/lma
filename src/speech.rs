//! Local, in-process speech-to-text (ONNX RNN-T streaming ASR such as VS Code's
//! Nemotron-Speech-Streaming-En-0.6B, ONNX Whisper, and Candle Whisper safetensors).
//!
//! Inference never downloads models; model installation is separate from speech.
//! Segments are encoder/audio chunk boundaries, not word-level alignment.

use serde::Serialize;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SttModelKind {
    OnnxRnnt,
    OnnxWhisper,
    CandleWhisper,
}

/// Resolve shortcuts (`nemotron` / `vscode`) or parent folders (such as VS Code's
/// `chatDictationModels`) down to the concrete model directory and detect its format.
pub fn resolve_model_directory(input: &Path) -> Result<(PathBuf, &'static str), String> {
    let (dir, kind) = resolve_model_inner(input)?;
    let label = match kind {
        SttModelKind::OnnxRnnt => "onnx-rnnt",
        SttModelKind::OnnxWhisper => "onnx-whisper",
        SttModelKind::CandleWhisper => "whisper-safetensors",
    };
    Ok((dir, label))
}

fn resolve_model_inner(input: &Path) -> Result<(PathBuf, SttModelKind), String> {
    if let Some(alias) = input.to_str() {
        let lower = alias.to_ascii_lowercase();
        if lower == "auto" {
            for root in default_stt_search_roots() {
                if let Some(found) = scan_for_stt_dir(&root, 4) {
                    return Ok(found);
                }
            }
            return Err(
                "no local STT model found automatically under ~/.lma/models or VS Code chatDictationModels; pass `-st DIR` with any ONNX RNN-T, ONNX Whisper, or Whisper safetensors directory".into(),
            );
        }
        if matches!(lower.as_str(), "nemotron" | "vscode" | "vscode-stt") {
            for root in vscode_dictation_roots() {
                if let Some(found) = scan_for_stt_dir(&root, 4) {
                    return Ok(found);
                }
            }
            return Err(
                "no VS Code dictation model found under chatDictationModels; pass -m DIR (or -st DIR) with your STT model directory".into(),
            );
        }
    }
    if let Some(kind) = detect_model_kind(input) {
        return Ok((input.to_path_buf(), kind));
    }
    if input.is_dir()
        && let Some(found) = scan_for_stt_dir(input, 3)
    {
        return Ok(found);
    }
    Err(format!(
        "STT model {} must be a local ONNX RNN-T directory (genai_config.json / encoder.onnx + decoder.onnx + joint.onnx), ONNX Whisper directory, or Hugging Face Whisper safetensors directory (config.json, tokenizer.json, model.safetensors)",
        input.display()
    ))
}

fn detect_model_kind(directory: &Path) -> Option<SttModelKind> {
    if !directory.is_dir() {
        return None;
    }
    if directory.join("genai_config.json").is_file()
        || (directory.join("encoder.onnx").is_file()
            && directory.join("decoder.onnx").is_file()
            && directory.join("joint.onnx").is_file())
    {
        return Some(SttModelKind::OnnxRnnt);
    }
    #[cfg(feature = "speech")]
    if onnx_whisper::find_whisper_onnx_files(directory).is_some()
        && directory.join("config.json").is_file()
        && directory.join("tokenizer.json").is_file()
    {
        return Some(SttModelKind::OnnxWhisper);
    }
    if directory.join("model.safetensors").is_file()
        && directory.join("config.json").is_file()
        && directory.join("tokenizer.json").is_file()
    {
        return Some(SttModelKind::CandleWhisper);
    }
    None
}

fn scan_for_stt_dir(root: &Path, depth: usize) -> Option<(PathBuf, SttModelKind)> {
    if !root.is_dir() {
        return None;
    }
    if let Some(kind) = detect_model_kind(root) {
        return Some((root.to_path_buf(), kind));
    }
    if depth == 0 {
        return None;
    }
    let Ok(entries) = std::fs::read_dir(root) else {
        return None;
    };
    let mut subdirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    // Prefer highest version folder (e.g. v3 over v2) deterministically.
    subdirs.sort();
    subdirs.reverse();
    for dir in subdirs {
        if let Some(found) = scan_for_stt_dir(&dir, depth - 1) {
            return Some(found);
        }
    }
    None
}

fn default_stt_search_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(root) = crate::models::storage::root() {
        roots.push(root.join("stt"));
        roots.push(root.join("models"));
    }
    roots.extend(vscode_dictation_roots());
    roots
}

fn vscode_dictation_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    #[cfg(target_os = "macos")]
    if let Ok(home) = crate::models::storage::home_dir() {
        for app in ["Code", "Code - Insiders"] {
            roots.push(
                home.join("Library/Application Support")
                    .join(app)
                    .join("chatDictationModels"),
            );
        }
    }
    #[cfg(target_os = "linux")]
    if let Ok(home) = crate::models::storage::home_dir() {
        for app in ["Code", "Code - Insiders"] {
            roots.push(home.join(".config").join(app).join("chatDictationModels"));
        }
    }
    #[cfg(windows)]
    if let Some(appdata) = std::env::var_os("APPDATA") {
        for app in ["Code", "Code - Insiders"] {
            roots.push(
                PathBuf::from(&appdata)
                    .join(app)
                    .join("chatDictationModels"),
            );
        }
    }
    roots
}

/// Check the directory/asset layout without loading weights or downloading anything.
pub fn validate_model_directory(directory: &Path) -> Result<(), String> {
    let (dir, kind) = resolve_model_inner(directory)?;
    match kind {
        SttModelKind::CandleWhisper => {
            for (name, limit) in [
                ("config.json", 1024 * 1024),
                ("tokenizer.json", 32 * 1024 * 1024),
                ("model.safetensors", 4u64 * 1024 * 1024 * 1024),
            ] {
                let file = crate::local_file::open_regular(&dir.join(name))?;
                let length = file.metadata().map_err(|e| e.to_string())?.len();
                if length == 0 || length > limit {
                    return Err(format!(
                        "Whisper {name} must be nonempty and at most {limit} bytes"
                    ));
                }
            }
            Ok(())
        }
        SttModelKind::OnnxRnnt => {
            if !dir.join("vocab.txt").is_file() && !dir.join("tokens.txt").is_file() {
                return Err(format!(
                    "ONNX RNN-T model {} is missing vocab.txt or tokens.txt",
                    dir.display()
                ));
            }
            Ok(())
        }
        SttModelKind::OnnxWhisper => Ok(()),
    }
}

pub const SAMPLE_RATE: usize = 16_000;
pub const MAX_DICTATION_SECONDS: usize = 120;
pub const MAX_AUDIO_SECONDS: usize = 30 * 60;
pub const MAX_THREADS: usize = 256;

#[derive(Debug, Clone, Serialize)]
pub struct TranscriptionOptions {
    pub model: PathBuf,
    pub audio: PathBuf,
    /// Whisper language code, or None for automatic detection.
    pub language: Option<String>,
    pub threads: usize,
    /// Request a compiled GPU backend; failure never silently falls back to CPU.
    pub gpu: bool,
}

/// CLI job payload; kept separate from the shared inference options.
#[derive(Debug, Clone, Serialize)]
pub struct TranscribeConfig {
    pub model: PathBuf,
    pub audio: PathBuf,
    pub language: Option<String>,
    pub threads: usize,
    pub gpu: bool,
    pub json: bool,
}

impl TranscribeConfig {
    pub fn options(&self) -> TranscriptionOptions {
        TranscriptionOptions {
            model: self.model.clone(),
            audio: self.audio.clone(),
            language: self.language.clone(),
            threads: self.threads,
            gpu: self.gpu,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Transcript {
    pub text: String,
    pub language: Option<String>,
    pub segments: Vec<Segment>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Segment {
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
}

pub fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(1)
}

pub const fn gpu_available() -> bool {
    cfg!(all(
        feature = "speech",
        any(
            all(feature = "metal", target_os = "macos"),
            all(feature = "cuda", not(target_os = "macos"))
        )
    ))
}

/// Validate syntax only: safe for `--dry-run` without local assets.
pub fn validate_options(options: &TranscriptionOptions) -> Result<(), String> {
    if options.model.as_os_str().is_empty() || options.audio.as_os_str().is_empty() {
        return Err("transcribe requires non-empty model and audio paths".into());
    }
    validate_settings(options.language.as_deref(), options.threads, options.gpu)
}

fn validate_settings(language: Option<&str>, threads: usize, gpu: bool) -> Result<(), String> {
    if !(1..=MAX_THREADS).contains(&threads) {
        return Err(format!(
            "speech threads must be between 1 and {MAX_THREADS}"
        ));
    }
    if let Some(language) = language
        && !LANGUAGES.split_whitespace().any(|code| code == language)
    {
        return Err(format!(
            "unsupported Whisper language code {language:?}; use a code such as en, fr, or zh, or auto"
        ));
    }
    if gpu && !gpu_available() {
        return Err("speech GPU requested but no supported GPU backend is compiled; build with --features metal (macOS) or cuda, or use -g off".into());
    }
    Ok(())
}

const LANGUAGES: &str = "en zh de es ru ko fr ja pt tr pl ca nl ar sv it id hi fi vi he uk el ms cs ro da hu ta no th ur hr bg lt la mi ml cy sk te fa lv bn sr az sl kn et mk br eu is hy ne mn bs kk sq sw gl mr pa si km sn yo so af oc ka be tg sd gu am yi lo uz fo ht ps tk nn mt sa lb my bo tl mg as tt haw ln ha ba jw su yue";

/// Persistent, warm STT engine kept loaded in memory by `lma s -st DIR` so
/// `/v1/audio/transcriptions` runs with zero model-reload overhead per utterance.
#[cfg(feature = "speech")]
pub struct SttEngine {
    inner: SttEngineInner,
    pub model_name: String,
    pub kind_label: &'static str,
}

#[cfg(feature = "speech")]
enum SttEngineInner {
    OnnxRnnt(std::sync::Arc<onnx_rnnt::OnnxRnntEngine>),
    OnnxWhisper(onnx_whisper::OnnxWhisperEngine),
    CandleWhisper {
        directory: PathBuf,
        threads: usize,
        gpu: bool,
    },
}

#[cfg(feature = "speech")]
pub struct SttStreamSession {
    inner: onnx_rnnt::RnntStreamSession,
}

#[cfg(feature = "speech")]
impl SttStreamSession {
    pub fn push_pcm16(&mut self, bytes: &[u8]) -> Result<(String, String), String> {
        if !bytes.len().is_multiple_of(2) {
            return Err("PCM16 stream chunk must have an even byte length".into());
        }
        let mut samples = Vec::with_capacity(bytes.len() / 2);
        for pair in bytes.chunks_exact(2) {
            let s = i16::from_le_bytes([pair[0], pair[1]]);
            samples.push(f32::from(s) / 32768.0);
        }
        self.inner.push_samples(&samples)
    }

    pub fn finish(&mut self) -> Result<(String, String), String> {
        self.inner.finish()
    }
}

#[cfg(feature = "speech")]
impl SttEngine {
    pub fn load(model: &Path, threads: usize, gpu: bool) -> Result<Self, String> {
        let (dir, kind) = resolve_model_inner(model)?;
        let model_name = dir
            .file_name()
            .and_then(|n| {
                let s = n.to_string_lossy();
                if s.starts_with('v') && s[1..].chars().all(|c| c.is_ascii_digit()) {
                    dir.parent().and_then(|p| p.file_name())
                } else {
                    Some(n)
                }
            })
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| model.display().to_string());

        let (inner, kind_label) = match kind {
            SttModelKind::OnnxRnnt => (
                SttEngineInner::OnnxRnnt(std::sync::Arc::new(onnx_rnnt::OnnxRnntEngine::load(
                    &dir, threads, gpu,
                )?)),
                "onnx-rnnt",
            ),
            SttModelKind::OnnxWhisper => (
                SttEngineInner::OnnxWhisper(onnx_whisper::OnnxWhisperEngine::load(
                    &dir, threads, gpu,
                )?),
                "onnx-whisper",
            ),
            SttModelKind::CandleWhisper => (
                SttEngineInner::CandleWhisper {
                    directory: dir,
                    threads,
                    gpu,
                },
                "whisper-safetensors",
            ),
        };
        Ok(Self {
            inner,
            model_name,
            kind_label,
        })
    }

    pub fn supports_streaming(&self) -> bool {
        matches!(self.inner, SttEngineInner::OnnxRnnt(_))
    }

    pub fn start_stream(&self) -> Result<SttStreamSession, String> {
        match &self.inner {
            SttEngineInner::OnnxRnnt(engine) => Ok(SttStreamSession {
                inner: engine.new_stream()?,
            }),
            _ => Err("streaming dictation requires an ONNX RNN-T model (such as nemotron)".into()),
        }
    }

    pub fn transcribe_samples(
        &self,
        samples: &[f32],
        language: Option<&str>,
    ) -> Result<Transcript, String> {
        validate_samples(samples, MAX_AUDIO_SECONDS)?;
        match &self.inner {
            SttEngineInner::OnnxRnnt(engine) => engine.transcribe(samples, language),
            SttEngineInner::OnnxWhisper(engine) => engine.transcribe(samples, language),
            SttEngineInner::CandleWhisper {
                directory,
                threads,
                gpu,
            } => backend::transcribe(directory, samples, language, *threads, *gpu),
        }
    }

    pub fn transcribe_wav_bytes(
        &self,
        wav_bytes: &[u8],
        language: Option<&str>,
    ) -> Result<Transcript, String> {
        let samples = audio::read_wav_bytes(wav_bytes)?;
        self.transcribe_samples(&samples, language)
    }
}

/// Transcribe a bounded local PCM16/float32 WAV (mono or stereo, <=30 minutes).
pub fn transcribe(options: TranscriptionOptions) -> Result<Transcript, String> {
    validate_options(&options)?;
    #[cfg(feature = "speech")]
    {
        let samples = audio::read_wav(&options.audio)?;
        let engine = SttEngine::load(&options.model, options.threads, options.gpu)?;
        engine.transcribe_samples(&samples, options.language.as_deref())
    }
    #[cfg(not(feature = "speech"))]
    Err("speech support is disabled; rebuild with --features speech".into())
}

/// Transcribe mono, 16 kHz floats in [-1, 1], already captured by the caller.
/// Rejects empty/non-finite/out-of-range input and recordings over 120 seconds.
/// This is blocking: desktop callers should use a dedicated blocking task.
pub fn transcribe_samples(
    model: &Path,
    samples: &[f32],
    language: Option<&str>,
    threads: usize,
    gpu: bool,
) -> Result<Transcript, String> {
    validate_settings(language, threads, gpu)?;
    validate_samples(samples, MAX_DICTATION_SECONDS)?;
    #[cfg(feature = "speech")]
    {
        let engine = SttEngine::load(model, threads, gpu)?;
        engine.transcribe_samples(samples, language)
    }
    #[cfg(not(feature = "speech"))]
    {
        let _ = model;
        Err("speech support is disabled; rebuild with --features speech".into())
    }
}

fn validate_samples(samples: &[f32], seconds: usize) -> Result<(), String> {
    if samples.is_empty() {
        return Err("audio contains no samples".into());
    }
    if samples.len() > SAMPLE_RATE * seconds {
        return Err(format!("audio exceeds the {seconds}-second limit"));
    }
    if samples.iter().any(|s| !s.is_finite() || s.abs() > 1.0) {
        return Err("audio samples must be finite floats in [-1, 1]".into());
    }
    Ok(())
}

#[cfg(feature = "speech")]
#[path = "speech/audio.rs"]
mod audio;
#[cfg(feature = "speech")]
#[path = "speech/backend.rs"]
mod backend;
#[cfg(feature = "speech")]
#[path = "speech/ort.rs"]
mod ort;
#[cfg(feature = "speech")]
#[path = "speech/mic.rs"]
pub mod mic;
#[cfg(feature = "speech")]
#[path = "speech/onnx_rnnt.rs"]
mod onnx_rnnt;
#[cfg(feature = "speech")]
#[path = "speech/onnx_whisper.rs"]
mod onnx_whisper;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_samples_before_model_loading() {
        for samples in [vec![], vec![f32::NAN], vec![f32::INFINITY], vec![1.01]] {
            assert!(transcribe_samples(Path::new("missing"), &samples, None, 1, false).is_err());
        }
        assert!(validate_samples(&vec![0.0; SAMPLE_RATE * 120 + 1], 120).is_err());
        assert!(validate_samples(&[-1.0, 0.0, 1.0], 120).is_ok());
    }

    #[test]
    fn validates_settings_without_assets() {
        let mut options = TranscriptionOptions {
            model: "not-installed".into(),
            audio: "not-recorded.wav".into(),
            language: Some("en".into()),
            threads: 1,
            gpu: false,
        };
        assert!(validate_options(&options).is_ok());
        options.threads = 0;
        assert!(validate_options(&options).is_err());
        options.threads = MAX_THREADS + 1;
        assert!(validate_options(&options).is_err());
        options.threads = 1;
        options.language = Some("english".into());
        assert!(validate_options(&options).is_err());
        if !gpu_available() {
            assert!(validate_settings(None, 1, true).is_err());
        }
    }

    #[test]
    fn model_layout_requires_all_regular_nonempty_assets() {
        let directory = tempfile::tempdir().unwrap();
        assert!(validate_model_directory(directory.path()).is_err());
        for name in ["config.json", "tokenizer.json", "model.safetensors"] {
            std::fs::write(directory.path().join(name), b"fixture").unwrap();
        }
        assert!(validate_model_directory(directory.path()).is_ok());
        let weights = directory.path().join("model.safetensors");
        std::fs::write(&weights, b"").unwrap();
        assert!(validate_model_directory(directory.path()).is_err());
        std::fs::remove_file(&weights).unwrap();
        std::fs::create_dir(&weights).unwrap();
        assert!(validate_model_directory(directory.path()).is_err());
    }

    #[test]
    fn transcript_json_contract() {
        let transcript = Transcript {
            text: "hello".into(),
            language: Some("en".into()),
            segments: vec![Segment {
                start_ms: 0,
                end_ms: 100,
                text: "hello".into(),
            }],
        };
        let json = serde_json::to_value(transcript).unwrap();
        assert_eq!(json["segments"][0]["end_ms"], 100);
        assert_eq!(json["language"], "en");
    }

    #[test]
    fn links_llama_alongside_speech_without_initializing_it() {
        // Retain the native llama references in this component's test executable.
        let _ = std::hint::black_box(llama_cpp_2::llama_backend::LlamaBackend::init);
    }

    #[cfg(feature = "speech")]
    #[test]
    fn missing_model_is_actionable() {
        let dir = tempfile::tempdir().unwrap();
        let error = transcribe_samples(dir.path(), &[0.0; 100], None, 1, false).unwrap_err();
        assert!(error.contains("config.json"), "{error}");
    }

    #[cfg(not(feature = "speech"))]
    #[test]
    fn disabled_backend_is_actionable() {
        assert!(
            transcribe_samples(Path::new("model"), &[0.0], None, 1, false)
                .unwrap_err()
                .contains("--features speech")
        );
    }
}
