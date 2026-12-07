//! Fast streaming ONNX RNN-T speech-to-text engine (NVIDIA Nemotron-Speech-Streaming,
//! Parakeet-RNNT, and generic `encoder.onnx` + `decoder.onnx` + `joint.onnx` models).
//!
//! Optimizations:
//! - Active worker spinning (`allow_spinning=1`) with optimal intra-op thread count
//! - Pre-planned `rustfft` Slaney mel spectrograms
//! - Zero-copy `OrtValue` ping-pong buffers for streaming Conformer/LSTM caches
//! - Batched `joint.onnx` lookahead across remaining encoder frames (bit-exact greedy RNN-T)
//! - Leading/trailing silence trimming with safety margin for batch audio
//! - True incremental `RnntStreamSession` (~33ms/chunk real-time dictation)
use std::{
    ffi::CString,
    fs,
    path::Path,
    sync::Arc,
};

use rustfft::{Fft, FftPlanner, num_complex::Complex};
use serde::Deserialize;

use super::{
    SAMPLE_RATE, Segment, Transcript,
    ort::{OrtSession, OrtValue, shared_runtime},
};

#[derive(Deserialize)]
struct GenAiConfig {
    model: RnntModelSpec,
}

#[derive(Deserialize)]
struct RnntModelSpec {
    #[serde(default)]
    #[serde(rename = "type")]
    model_type: String,
    #[serde(default = "default_vocab_size")]
    vocab_size: usize,
    #[serde(default = "default_num_mels")]
    num_mels: usize,
    #[serde(default = "default_fft_size")]
    fft_size: usize,
    #[serde(default = "default_hop_length")]
    hop_length: usize,
    #[serde(default = "default_win_length")]
    win_length: usize,
    #[serde(default = "default_preemph")]
    preemph: f32,
    #[serde(default = "default_log_eps")]
    log_eps: f32,
    #[serde(default = "default_subsampling")]
    subsampling_factor: usize,
    #[serde(default = "default_left_context")]
    left_context: usize,
    #[serde(default = "default_conv_context")]
    conv_context: usize,
    #[serde(default = "default_pre_encode_cache")]
    pre_encode_cache_size: usize,
    #[serde(default = "default_sample_rate")]
    sample_rate: usize,
    #[serde(default = "default_chunk_samples")]
    chunk_samples: usize,
    #[serde(default = "default_blank_id")]
    blank_id: usize,
    #[serde(default = "default_max_symbols")]
    max_symbols_per_step: usize,
    encoder: EncoderSpec,
    decoder: DecoderSpec,
    joiner: JoinerSpec,
}

#[derive(Deserialize)]
struct EncoderSpec {
    #[serde(default = "default_encoder_file")]
    filename: String,
    #[serde(default = "default_enc_hidden")]
    hidden_size: usize,
    #[serde(default = "default_enc_layers")]
    num_hidden_layers: usize,
    inputs: EncoderInputs,
    outputs: EncoderOutputs,
}

#[derive(Deserialize)]
struct EncoderInputs {
    audio_features: String,
    input_lengths: String,
    cache_last_channel: String,
    cache_last_time: String,
    cache_last_channel_len: String,
}

#[derive(Deserialize)]
struct EncoderOutputs {
    encoder_outputs: String,
    output_lengths: String,
    cache_last_channel_next: String,
    cache_last_time_next: String,
    cache_last_channel_len_next: String,
}

#[derive(Deserialize)]
struct DecoderSpec {
    #[serde(default = "default_decoder_file")]
    filename: String,
    #[serde(default = "default_dec_hidden")]
    hidden_size: usize,
    #[serde(default = "default_dec_layers")]
    num_hidden_layers: usize,
    inputs: DecoderInputs,
    outputs: DecoderOutputs,
}

#[derive(Deserialize)]
struct DecoderInputs {
    targets: String,
    lstm_hidden_state: String,
    lstm_cell_state: String,
}

#[derive(Deserialize)]
struct DecoderOutputs {
    outputs: String,
    lstm_hidden_state: String,
    lstm_cell_state: String,
}

#[derive(Deserialize)]
struct JoinerSpec {
    #[serde(default = "default_joiner_file")]
    filename: String,
    inputs: JoinerInputs,
    outputs: JoinerOutputs,
}

#[derive(Deserialize)]
struct JoinerInputs {
    encoder_outputs: String,
    decoder_outputs: String,
}

#[derive(Deserialize)]
struct JoinerOutputs {
    logits: String,
}

fn default_vocab_size() -> usize { 1025 }
fn default_num_mels() -> usize { 128 }
fn default_fft_size() -> usize { 512 }
fn default_hop_length() -> usize { 160 }
fn default_win_length() -> usize { 400 }
fn default_preemph() -> f32 { 0.97 }
fn default_log_eps() -> f32 { 5.96046448e-8 }
fn default_subsampling() -> usize { 8 }
fn default_left_context() -> usize { 70 }
fn default_conv_context() -> usize { 8 }
fn default_pre_encode_cache() -> usize { 9 }
fn default_sample_rate() -> usize { SAMPLE_RATE }
fn default_chunk_samples() -> usize { 8960 }
fn default_blank_id() -> usize { 1024 }
fn default_max_symbols() -> usize { 10 }
fn default_encoder_file() -> String { "encoder.onnx".into() }
fn default_decoder_file() -> String { "decoder.onnx".into() }
fn default_joiner_file() -> String { "joint.onnx".into() }
fn default_enc_hidden() -> usize { 1024 }
fn default_enc_layers() -> usize { 24 }
fn default_dec_hidden() -> usize { 640 }
fn default_dec_layers() -> usize { 2 }

/// Persistent, warm ONNX RNN-T streaming engine (safe to reuse across many requests).
pub(crate) struct OnnxRnntEngine {
    spec: RnntModelSpec,
    encoder: OrtSession,
    decoder: OrtSession,
    joiner: OrtSession,
    vocab: Vec<String>,
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    mel_filters: Vec<f32>, // [num_mels * n_freqs] row-major
    n_freqs: usize,
    // Pre-allocated CStrings for zero-allocation ORT Run calls
    enc_in: [CString; 5],
    enc_out: [CString; 5],
    dec_in: [CString; 3],
    dec_out: [CString; 3],
    jnt_in: [CString; 2],
    jnt_out: [CString; 1],
}

/// Live incremental streaming dictation session (keeps Conformer & LSTM caches hot
/// between 560ms audio chunks so transcription happens in ~33ms as you speak!).
pub(crate) struct RnntStreamSession {
    engine: Arc<OnnxRnntEngine>,
    cache_ch: OrtValue,
    cache_tm: OrtValue,
    cache_len: OrtValue,
    dec_vec: Vec<f32>,
    dec_h: OrtValue,
    dec_c: OrtValue,
    pre_cache: Vec<f32>,
    // Rolling raw audio buffer for incremental STFT without boundary clicks
    pending_audio: Vec<f32>,
    prev_sample: Option<f32>,
    started: bool,
    emitted_tokens: Vec<(usize, u64)>,
    rendered_text: String,
    global_enc_frame: u64,
}

impl OnnxRnntEngine {
    pub(crate) fn load(directory: &Path, threads: usize, gpu: bool) -> Result<Self, String> {
        let cfg_path = directory.join("genai_config.json");
        let spec = if cfg_path.is_file() {
            let bytes = fs::read(&cfg_path)
                .map_err(|e| format!("cannot read {}: {e}", cfg_path.display()))?;
            let parsed: GenAiConfig = serde_json::from_slice(&bytes)
                .map_err(|e| format!("invalid {}: {e}", cfg_path.display()))?;
            parsed.model
        } else {
            default_generic_rnnt_spec()
        };

        if spec.sample_rate != SAMPLE_RATE {
            return Err(format!(
                "unsupported ONNX RNN-T sample rate {} (expected {SAMPLE_RATE})",
                spec.sample_rate
            ));
        }
        if !spec.fft_size.is_power_of_two() || spec.fft_size < spec.win_length || spec.hop_length == 0 {
            return Err("invalid ONNX RNN-T FFT/window/hop parameters".into());
        }

        let vocab = load_vocab(directory, spec.vocab_size)?;
        let runtime = shared_runtime()?;

        let path_lc = directory.to_string_lossy().to_ascii_lowercase();
        let cpu_int4_hint = path_lc.contains("generic-cpu") || path_lc.contains("int4");
        let use_coreml = gpu && !cpu_int4_hint && cfg!(target_os = "macos");

        // Cap encoder threads at 8 to avoid E-core straggling on Apple Silicon,
        // and keep spinning enabled (`disable_spinning = false`) for ~20% faster chunk latency.
        let enc_threads = threads.clamp(1, 8);
        let enc_path = directory.join(&spec.encoder.filename);
        let dec_path = directory.join(&spec.decoder.filename);
        let jnt_path = directory.join(&spec.joiner.filename);
        let t_load = std::time::Instant::now();
        let encoder = runtime.create_session(&enc_path, enc_threads, use_coreml, false)?;
        let decoder = runtime.create_session(&dec_path, threads.min(2), false, false)?;
        let joiner = runtime.create_session(&jnt_path, threads.min(2), false, false)?;
        crate::tui::logs::emit(
            "stt_rnnt_load",
            &format!(
                "dir={} | type={} | sr={} | mels={} | fft={} | hop={} | chunk={} ({:.0}ms) | subsampling={} | enc={}x{} | dec={}x{} | vocab={} (blank={}) | total_load={:.1} ms",
                directory.display(),
                if spec.model_type.is_empty() { "rnnt" } else { &spec.model_type },
                spec.sample_rate,
                spec.num_mels,
                spec.fft_size,
                spec.hop_length,
                spec.chunk_samples,
                spec.chunk_samples as f64 * 1000.0 / spec.sample_rate as f64,
                spec.subsampling_factor,
                spec.encoder.num_hidden_layers,
                spec.encoder.hidden_size,
                spec.decoder.num_hidden_layers,
                spec.decoder.hidden_size,
                vocab.len(),
                spec.blank_id,
                t_load.elapsed().as_secs_f64() * 1000.0,
            ),
        );

        let n_freqs = spec.fft_size / 2 + 1;
        let mel_filters = build_slaney_mel_filters(spec.num_mels, spec.fft_size, spec.sample_rate);
        let window = build_padded_hann_window(spec.fft_size, spec.win_length);
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(spec.fft_size);

        let enc_in = [
            cstr(&spec.encoder.inputs.audio_features)?,
            cstr(&spec.encoder.inputs.input_lengths)?,
            cstr(&spec.encoder.inputs.cache_last_channel)?,
            cstr(&spec.encoder.inputs.cache_last_time)?,
            cstr(&spec.encoder.inputs.cache_last_channel_len)?,
        ];
        let enc_out = [
            cstr(&spec.encoder.outputs.encoder_outputs)?,
            cstr(&spec.encoder.outputs.output_lengths)?,
            cstr(&spec.encoder.outputs.cache_last_channel_next)?,
            cstr(&spec.encoder.outputs.cache_last_time_next)?,
            cstr(&spec.encoder.outputs.cache_last_channel_len_next)?,
        ];
        let dec_in = [
            cstr(&spec.decoder.inputs.targets)?,
            cstr(&spec.decoder.inputs.lstm_hidden_state)?,
            cstr(&spec.decoder.inputs.lstm_cell_state)?,
        ];
        let dec_out = [
            cstr(&spec.decoder.outputs.outputs)?,
            cstr(&spec.decoder.outputs.lstm_hidden_state)?,
            cstr(&spec.decoder.outputs.lstm_cell_state)?,
        ];
        let jnt_in = [
            cstr(&spec.joiner.inputs.encoder_outputs)?,
            cstr(&spec.joiner.inputs.decoder_outputs)?,
        ];
        let jnt_out = [cstr(&spec.joiner.outputs.logits)?];

        let _ = &spec.model_type;
        Ok(Self {
            spec,
            encoder,
            decoder,
            joiner,
            vocab,
            fft,
            window,
            mel_filters,
            n_freqs,
            enc_in,
            enc_out,
            dec_in,
            dec_out,
            jnt_in,
            jnt_out,
        })
    }

    pub(crate) fn new_stream(self: &Arc<Self>) -> Result<RnntStreamSession, String> {
        let runtime = self.encoder.runtime();
        let enc_hidden = self.spec.encoder.hidden_size;
        let enc_layers = self.spec.encoder.num_hidden_layers;
        let left_ctx = self.spec.left_context;
        let conv_ctx = self.spec.conv_context;
        let dec_hidden = self.spec.decoder.hidden_size;
        let dec_layers = self.spec.decoder.num_hidden_layers;
        let pre_cache_frames = self.spec.pre_encode_cache_size;
        let n_mels = self.spec.num_mels;

        let cache_ch = runtime.tensor_f32(
            vec![0.0f32; enc_layers * left_ctx * enc_hidden],
            &[1, enc_layers as i64, left_ctx as i64, enc_hidden as i64],
        )?;
        let cache_tm = runtime.tensor_f32(
            vec![0.0f32; enc_layers * enc_hidden * conv_ctx],
            &[1, enc_layers as i64, enc_hidden as i64, conv_ctx as i64],
        )?;
        let cache_len = runtime.tensor_i64(vec![0i64], &[1])?;

        let init_h = runtime.tensor_f32(
            vec![0.0f32; dec_layers * dec_hidden],
            &[dec_layers as i64, 1, dec_hidden as i64],
        )?;
        let init_c = runtime.tensor_f32(
            vec![0.0f32; dec_layers * dec_hidden],
            &[dec_layers as i64, 1, dec_hidden as i64],
        )?;
        let (dec_vec, dec_h, dec_c) =
            self.run_decoder(self.spec.blank_id as i64, &init_h, &init_c)?;

        Ok(RnntStreamSession {
            engine: Arc::clone(self),
            cache_ch,
            cache_tm,
            cache_len,
            dec_vec,
            dec_h,
            dec_c,
            pre_cache: vec![0.0f32; pre_cache_frames * n_mels],
            pending_audio: Vec::with_capacity(self.spec.chunk_samples * 2),
            prev_sample: None,
            started: false,
            emitted_tokens: Vec::new(),
            rendered_text: String::new(),
            global_enc_frame: 0,
        })
    }

    pub(crate) fn transcribe(&self, samples: &[f32], language: Option<&str>) -> Result<Transcript, String> {
        if samples.is_empty() {
            return Ok(Transcript {
                text: String::new(),
                language: language.map(str::to_owned).or_else(|| Some("en".into())),
                segments: Vec::new(),
            });
        }

        // Trim leading and trailing dead silence (keeping 160ms margin) to avoid
        // encoding empty chunks through the 24-layer FastConformer.
        let t_total = std::time::Instant::now();
        let (trimmed, trim_offset_samples) = trim_silence(samples, 0.003, SAMPLE_RATE / 6);
        if trimmed.is_empty() {
            crate::tui::logs::emit(
                "stt_rnnt_infer",
                &format!(
                    "audio={:.2}s ({} samples) | all silence skipped",
                    samples.len() as f64 / SAMPLE_RATE as f64,
                    samples.len()
                ),
            );
            return Ok(Transcript {
                text: String::new(),
                language: language.map(str::to_owned).or_else(|| Some("en".into())),
                segments: Vec::new(),
            });
        }

        let runtime = self.encoder.runtime();
        let n_mels = self.spec.num_mels;
        let pre_cache_frames = self.spec.pre_encode_cache_size;
        let chunk_frames = (self.spec.chunk_samples / self.spec.hop_length).max(1);
        let window_frames = pre_cache_frames + chunk_frames;
        let enc_hidden = self.spec.encoder.hidden_size;
        let enc_layers = self.spec.encoder.num_hidden_layers;
        let left_ctx = self.spec.left_context;
        let conv_ctx = self.spec.conv_context;
        let dec_hidden = self.spec.decoder.hidden_size;
        let dec_layers = self.spec.decoder.num_hidden_layers;

        // 1 trailing flush chunk (560ms = 7 encoder steps) cleanly flushes the final word
        // without wasting an extra 33ms encoder pass.
        let t_mel0 = std::time::Instant::now();
        let total_frames = self.compute_mel_features(trimmed, self.spec.chunk_samples);
        let mel_ms = t_mel0.elapsed().as_secs_f64() * 1000.0;
        let n_mel_frames = total_frames.len() / n_mels;

        let mut cache_ch: OrtValue = runtime.tensor_f32(
            vec![0.0f32; enc_layers * left_ctx * enc_hidden],
            &[1, enc_layers as i64, left_ctx as i64, enc_hidden as i64],
        )?;
        let mut cache_tm: OrtValue = runtime.tensor_f32(
            vec![0.0f32; enc_layers * enc_hidden * conv_ctx],
            &[1, enc_layers as i64, enc_hidden as i64, conv_ctx as i64],
        )?;
        let mut cache_len: OrtValue = runtime.tensor_i64(vec![0i64], &[1])?;

        let init_h = runtime.tensor_f32(
            vec![0.0f32; dec_layers * dec_hidden],
            &[dec_layers as i64, 1, dec_hidden as i64],
        )?;
        let init_c = runtime.tensor_f32(
            vec![0.0f32; dec_layers * dec_hidden],
            &[dec_layers as i64, 1, dec_hidden as i64],
        )?;
        let (mut dec_vec, mut dec_h, mut dec_c) =
            self.run_decoder(self.spec.blank_id as i64, &init_h, &init_c)?;

        let mut pre_cache = vec![0.0f32; pre_cache_frames * n_mels];
        let mut emitted: Vec<(usize, u64)> = Vec::new();
        let frame_step_ms =
            ((self.spec.hop_length * self.spec.subsampling_factor) as u64 * 1000) / SAMPLE_RATE as u64;
        let trim_offset_ms = (trim_offset_samples as u64 * 1000) / SAMPLE_RATE as u64;
        let audio_duration_ms = (samples.len() as u64 * 1000) / SAMPLE_RATE as u64;
        let mut global_enc_frame = 0u64;

        let mut pos = 0usize;
        let mut chunks_run = 0usize;
        let t_enc0 = std::time::Instant::now();
        while pos < n_mel_frames {
            let take = (n_mel_frames - pos).min(chunk_frames);
            let mut window_buf = vec![0.0f32; window_frames * n_mels];
            window_buf[..pre_cache_frames * n_mels].copy_from_slice(&pre_cache);
            let src_start = pos * n_mels;
            let src_end = (pos + take) * n_mels;
            window_buf[pre_cache_frames * n_mels..pre_cache_frames * n_mels + (src_end - src_start)]
                .copy_from_slice(&total_frames[src_start..src_end]);

            let chunk_start_in_win = pre_cache_frames * n_mels;
            let tail_start = chunk_start_in_win + (chunk_frames - pre_cache_frames) * n_mels;
            pre_cache.copy_from_slice(&window_buf[tail_start..tail_start + pre_cache_frames * n_mels]);
            pos += chunk_frames;
            chunks_run += 1;

            self.process_encoder_window(
                window_buf,
                window_frames,
                &mut cache_ch,
                &mut cache_tm,
                &mut cache_len,
                &mut dec_vec,
                &mut dec_h,
                &mut dec_c,
                &mut emitted,
                &mut global_enc_frame,
                frame_step_ms,
                trim_offset_ms,
                audio_duration_ms,
            )?;
        }
        let infer_ms = t_enc0.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let audio_sec = samples.len() as f64 / SAMPLE_RATE as f64;
        crate::tui::logs::emit(
            "stt_rnnt_infer",
            &format!(
                "audio={:.2}s (trimmed={:.2}s) | mel={:.1}ms ({} frames) | chunks={} ({:.1}ms/chunk) | infer={:.1}ms | tokens={} | total={:.1}ms ({:.1}x RT)",
                audio_sec,
                trimmed.len() as f64 / SAMPLE_RATE as f64,
                mel_ms,
                n_mel_frames,
                chunks_run,
                if chunks_run > 0 { infer_ms / chunks_run as f64 } else { 0.0 },
                infer_ms,
                emitted.len(),
                total_ms,
                if total_ms > 0.0 { (audio_sec * 1000.0) / total_ms } else { 0.0 },
            ),
        );

        let text = decode_pieces(&self.vocab, &emitted);
        let segments = if text.is_empty() {
            Vec::new()
        } else {
            let start_ms = emitted.first().map(|(_, ms)| *ms).unwrap_or(trim_offset_ms);
            let end_ms = emitted
                .last()
                .map(|(_, ms)| (*ms + frame_step_ms).min(audio_duration_ms))
                .unwrap_or(audio_duration_ms)
                .max(start_ms);
            vec![Segment {
                start_ms,
                end_ms,
                text: text.clone(),
            }]
        };

        Ok(Transcript {
            text,
            language: language.map(str::to_owned).or_else(|| Some("en".into())),
            segments,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn process_encoder_window(
        &self,
        window_buf: Vec<f32>,
        window_frames: usize,
        cache_ch: &mut OrtValue,
        cache_tm: &mut OrtValue,
        cache_len: &mut OrtValue,
        dec_vec: &mut Vec<f32>,
        dec_h: &mut OrtValue,
        dec_c: &mut OrtValue,
        emitted: &mut Vec<(usize, u64)>,
        global_enc_frame: &mut u64,
        frame_step_ms: u64,
        offset_ms: u64,
        max_ms: u64,
    ) -> Result<(), String> {
        let runtime = self.encoder.runtime();
        let n_mels = self.spec.num_mels;
        let enc_hidden = self.spec.encoder.hidden_size;
        let blank_id = self.spec.blank_id;
        let vocab_size = self.spec.vocab_size;
        let max_sym = self.spec.max_symbols_per_step.max(1);

        let v_audio = runtime.tensor_f32(window_buf, &[1, window_frames as i64, n_mels as i64])?;
        let v_len = runtime.tensor_i64(vec![window_frames as i64], &[1])?;

        let mut outs = self.encoder.run(
            &[
                (self.enc_in[0].as_c_str(), &v_audio),
                (self.enc_in[1].as_c_str(), &v_len),
                (self.enc_in[2].as_c_str(), cache_ch),
                (self.enc_in[3].as_c_str(), cache_tm),
                (self.enc_in[4].as_c_str(), cache_len),
            ],
            &[
                self.enc_out[0].as_c_str(),
                self.enc_out[1].as_c_str(),
                self.enc_out[2].as_c_str(),
                self.enc_out[3].as_c_str(),
                self.enc_out[4].as_c_str(),
            ],
        )?;

        let next_cache_len = outs.pop().unwrap();
        let next_cache_tm = outs.pop().unwrap();
        let next_cache_ch = outs.pop().unwrap();
        let out_lengths = outs.pop().unwrap();
        let enc_outputs = outs.pop().unwrap();

        *cache_ch = next_cache_ch;
        *cache_tm = next_cache_tm;
        *cache_len = next_cache_len;

        let enc_shape = enc_outputs.shape()?;
        let max_t = enc_shape.get(1).copied().unwrap_or(0).max(0) as usize;
        let valid_t = out_lengths
            .as_i64_slice()?
            .first()
            .copied()
            .unwrap_or(max_t as i64)
            .clamp(0, max_t as i64) as usize;
        let enc_slice = enc_outputs.as_f32_slice()?;

        // Batched joint lookahead: evaluate all remaining encoder frames [t..valid_t]
        // in ONE `joint.onnx` call against the current decoder state, skipping consecutive
        // `<blank>` frames without extra ORT calls (100% bit-exact greedy RNN-T).
        let mut t = 0usize;
        let mut syms_on_frame = 0usize;
        while t < valid_t {
            let rem = valid_t - t;
            let start = t * enc_hidden;
            let end = valid_t * enc_hidden;
            if end > enc_slice.len() {
                break;
            }
            let logits_val = self.run_joiner_batch(&enc_slice[start..end], rem, dec_vec)?;
            let logits = logits_val.as_f32_slice()?;

            let mut advanced_decoder = false;
            for dt in 0..rem {
                let row_start = dt * vocab_size;
                if row_start + vocab_size > logits.len() {
                    t = valid_t;
                    break;
                }
                let tok = argmax(&logits[row_start..row_start + vocab_size], blank_id);
                if tok == blank_id {
                    t += 1;
                    *global_enc_frame += 1;
                    syms_on_frame = 0;
                    continue;
                }
                let frame_ms = (offset_ms + (*global_enc_frame) * frame_step_ms).min(max_ms);
                emitted.push((tok, frame_ms));
                let (new_vec, new_h, new_c) = self.run_decoder(tok as i64, dec_h, dec_c)?;
                *dec_vec = new_vec;
                *dec_h = new_h;
                *dec_c = new_c;
                syms_on_frame += 1;
                if syms_on_frame >= max_sym {
                    t += 1;
                    *global_enc_frame += 1;
                    syms_on_frame = 0;
                }
                advanced_decoder = true;
                break;
            }
            if !advanced_decoder {
                break;
            }
        }
        Ok(())
    }

    fn run_decoder(
        &self,
        token: i64,
        h_in: &OrtValue,
        c_in: &OrtValue,
    ) -> Result<(Vec<f32>, OrtValue, OrtValue), String> {
        let runtime = self.decoder.runtime();
        let v_tok = runtime.tensor_i64(vec![token], &[1, 1])?;
        let mut outs = self.decoder.run(
            &[
                (self.dec_in[0].as_c_str(), &v_tok),
                (self.dec_in[1].as_c_str(), h_in),
                (self.dec_in[2].as_c_str(), c_in),
            ],
            &[
                self.dec_out[0].as_c_str(),
                self.dec_out[1].as_c_str(),
                self.dec_out[2].as_c_str(),
            ],
        )?;
        let c_out = outs.pop().unwrap();
        let h_out = outs.pop().unwrap();
        let dec_out = outs.pop().unwrap();
        let vec = dec_out.as_f32_slice()?.to_vec();
        Ok((vec, h_out, c_out))
    }

    fn run_joiner_batch(
        &self,
        enc_frames: &[f32],
        n_frames: usize,
        dec_vec: &[f32],
    ) -> Result<OrtValue, String> {
        let runtime = self.joiner.runtime();
        let enc_hidden = self.spec.encoder.hidden_size;
        let v_enc = runtime.tensor_f32(
            enc_frames.to_vec(),
            &[1, n_frames as i64, enc_hidden as i64],
        )?;
        let v_dec = runtime.tensor_f32(dec_vec.to_vec(), &[1, 1, dec_vec.len() as i64])?;
        let mut outs = self.joiner.run(
            &[
                (self.jnt_in[0].as_c_str(), &v_enc),
                (self.jnt_in[1].as_c_str(), &v_dec),
            ],
            &[self.jnt_out[0].as_c_str()],
        )?;
        Ok(outs.pop().unwrap())
    }

    fn compute_mel_features(&self, samples: &[f32], flush_samples: usize) -> Vec<f32> {
        let n_fft = self.spec.fft_size;
        let hop = self.spec.hop_length;
        let preemph = self.spec.preemph;
        let pad = n_fft / 2;

        let total_len = pad + samples.len() + flush_samples + pad;
        let mut padded = vec![0.0f32; total_len];
        if !samples.is_empty() {
            padded[pad] = samples[0];
            for i in 1..samples.len() {
                padded[pad + i] = samples[i] - preemph * samples[i - 1];
            }
        }
        let n_frames = if total_len >= n_fft {
            (total_len - n_fft) / hop + 1
        } else {
            0
        };
        self.mel_from_preemph_padded(&padded, n_frames)
    }

    fn mel_from_preemph_padded(&self, padded: &[f32], n_frames: usize) -> Vec<f32> {
        let n_fft = self.spec.fft_size;
        let hop = self.spec.hop_length;
        let n_mels = self.spec.num_mels;
        let n_freqs = self.n_freqs;
        let eps = self.spec.log_eps;

        let mut feats = vec![0.0f32; n_frames * n_mels];
        let mut fft_buf = vec![Complex::new(0.0f32, 0.0f32); n_fft];
        let mut power = vec![0.0f32; n_freqs];

        for f in 0..n_frames {
            let start = f * hop;
            for i in 0..n_fft {
                fft_buf[i] = Complex::new(padded[start + i] * self.window[i], 0.0);
            }
            self.fft.process(&mut fft_buf);
            for k in 0..n_freqs {
                let c = fft_buf[k];
                power[k] = c.re * c.re + c.im * c.im;
            }
            let out_row = &mut feats[f * n_mels..(f + 1) * n_mels];
            for m in 0..n_mels {
                let filter_row = &self.mel_filters[m * n_freqs..(m + 1) * n_freqs];
                let mut sum = 0.0f32;
                for k in 0..n_freqs {
                    sum += filter_row[k] * power[k];
                }
                out_row[m] = (sum + eps).ln();
            }
        }
        feats
    }
}

impl RnntStreamSession {
    /// Push incremental 16 kHz mono samples (e.g. 560ms chunks from the browser mic)
    /// and immediately return `(delta_text, full_text)`.
    pub(crate) fn push_samples(&mut self, samples: &[f32]) -> Result<(String, String), String> {
        let n_fft = self.engine.spec.fft_size;
        let pad = n_fft / 2;
        let preemph = self.engine.spec.preemph;

        if !self.started {
            self.pending_audio.resize(pad, 0.0);
            self.started = true;
        }
        for &s in samples {
            let val = match self.prev_sample {
                Some(prev) => s - preemph * prev,
                None => s,
            };
            self.prev_sample = Some(s);
            self.pending_audio.push(val);
        }
        self.drain_ready_chunks(false)
    }

    /// Flush final lookahead silence when the user stops speaking and return `(delta, full_text)`.
    pub(crate) fn finish(&mut self) -> Result<(String, String), String> {
        if !self.started {
            return Ok((String::new(), String::new()));
        }
        let pad = self.engine.spec.fft_size / 2;
        let flush = self.engine.spec.chunk_samples + pad;
        self.pending_audio.resize(self.pending_audio.len() + flush, 0.0);
        self.drain_ready_chunks(true)
    }

    fn drain_ready_chunks(&mut self, flush_partial: bool) -> Result<(String, String), String> {
        let n_fft = self.engine.spec.fft_size;
        let hop = self.engine.spec.hop_length;
        let n_mels = self.engine.spec.num_mels;
        let pre_cache_frames = self.engine.spec.pre_encode_cache_size;
        let chunk_frames = (self.engine.spec.chunk_samples / hop).max(1);
        let window_frames = pre_cache_frames + chunk_frames;
        let frame_step_ms =
            ((hop * self.engine.spec.subsampling_factor) as u64 * 1000) / SAMPLE_RATE as u64;

        let t_chunk = std::time::Instant::now();
        let before_tokens = self.emitted_tokens.len();
        let mut chunks_ran = 0usize;
        let needed_for_full_chunk = (chunk_frames - 1) * hop + n_fft;
        loop {
            let avail_frames = if self.pending_audio.len() >= n_fft {
                (self.pending_audio.len() - n_fft) / hop + 1
            } else {
                0
            };
            if avail_frames == 0 {
                break;
            }
            if !flush_partial && self.pending_audio.len() < needed_for_full_chunk {
                break;
            }
            let take = avail_frames.min(chunk_frames);
            let mel = self.engine.mel_from_preemph_padded(&self.pending_audio, take);
            let consume = take * hop;
            if consume <= self.pending_audio.len() {
                self.pending_audio.drain(..consume);
            } else {
                self.pending_audio.clear();
            }

            let mut window_buf = vec![0.0f32; window_frames * n_mels];
            window_buf[..pre_cache_frames * n_mels].copy_from_slice(&self.pre_cache);
            window_buf[pre_cache_frames * n_mels..pre_cache_frames * n_mels + mel.len()]
                .copy_from_slice(&mel);
            let chunk_start = pre_cache_frames * n_mels;
            let tail_start = chunk_start + (chunk_frames - pre_cache_frames) * n_mels;
            self.pre_cache
                .copy_from_slice(&window_buf[tail_start..tail_start + pre_cache_frames * n_mels]);
            chunks_ran += 1;

            self.engine.process_encoder_window(
                window_buf,
                window_frames,
                &mut self.cache_ch,
                &mut self.cache_tm,
                &mut self.cache_len,
                &mut self.dec_vec,
                &mut self.dec_h,
                &mut self.dec_c,
                &mut self.emitted_tokens,
                &mut self.global_enc_frame,
                frame_step_ms,
                0,
                u64::MAX,
            )?;

            if flush_partial && take < chunk_frames {
                break;
            }
        }
        if chunks_ran > 0 {
            let elapsed_ms = t_chunk.elapsed().as_secs_f64() * 1000.0;
            crate::tui::logs::emit(
                if flush_partial { "stt_stream_finish" } else { "stt_stream_chunk" },
                &format!(
                    "chunks={} | elapsed={:.1}ms ({:.1}x RT) | new_tokens={} | total_tokens={}",
                    chunks_ran,
                    elapsed_ms,
                    if elapsed_ms > 0.0 { (chunks_ran as f64 * 560.0) / elapsed_ms } else { 0.0 },
                    self.emitted_tokens.len().saturating_sub(before_tokens),
                    self.emitted_tokens.len(),
                ),
            );
        }

        let full = decode_pieces(&self.engine.vocab, &self.emitted_tokens);
        let delta = if full.starts_with(&self.rendered_text) {
            full[self.rendered_text.len()..].to_string()
        } else {
            full.clone()
        };
        self.rendered_text = full.clone();
        Ok((delta, full))
    }
}

fn trim_silence(samples: &[f32], threshold: f32, margin: usize) -> (&[f32], usize) {
    let first = samples.iter().position(|&s| s.abs() >= threshold);
    let Some(first) = first else {
        return (&[], 0);
    };
    let last = samples
        .iter()
        .rposition(|&s| s.abs() >= threshold)
        .unwrap_or(first);
    let start = first.saturating_sub(margin);
    let end = (last + 1 + margin).min(samples.len());
    (&samples[start..end], start)
}

fn argmax(logits: &[f32], fallback: usize) -> usize {
    let mut best_id = fallback;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_id = i;
        }
    }
    best_id
}

fn cstr(s: &str) -> Result<CString, String> {
    CString::new(s).map_err(|_| format!("invalid ONNX tensor name containing NUL: {s:?}"))
}

fn load_vocab(directory: &Path, expected_size: usize) -> Result<Vec<String>, String> {
    for name in ["vocab.txt", "tokens.txt"] {
        let path = directory.join(name);
        if path.is_file() {
            let text = fs::read_to_string(&path)
                .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
            let mut pieces = Vec::with_capacity(expected_size);
            for line in text.lines() {
                let piece = if name == "tokens.txt" {
                    line.rsplit_once(' ')
                        .filter(|(_, id)| id.parse::<usize>().is_ok())
                        .map(|(p, _)| p)
                        .unwrap_or(line)
                } else {
                    line
                };
                pieces.push(piece.to_string());
            }
            if !pieces.is_empty() {
                return Ok(pieces);
            }
        }
    }
    Err(format!(
        "ONNX RNN-T model directory {} is missing vocab.txt or tokens.txt",
        directory.display()
    ))
}

fn decode_pieces(vocab: &[String], emitted: &[(usize, u64)]) -> String {
    let mut raw = String::new();
    for &(id, _) in emitted {
        if let Some(piece) = vocab.get(id) {
            if piece == "<blank>" || piece == "<unk>" || piece == "<pad>" {
                continue;
            }
            raw.push_str(piece);
        }
    }
    raw.replace('▁', " ").trim().to_string()
}

fn hz_to_mel_slaney(f: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if f >= min_log_hz {
        min_log_mel + (f / min_log_hz).ln() / logstep
    } else {
        f / f_sp
    }
}

fn mel_to_hz_slaney(m: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if m >= min_log_mel {
        min_log_hz * (logstep * (m - min_log_mel)).exp()
    } else {
        f_sp * m
    }
}

fn build_slaney_mel_filters(n_mels: usize, n_fft: usize, sample_rate: usize) -> Vec<f32> {
    let n_freqs = n_fft / 2 + 1;
    let m_min = hz_to_mel_slaney(0.0);
    let m_max = hz_to_mel_slaney((sample_rate as f64) / 2.0);
    let hz_pts: Vec<f64> = (0..n_mels + 2)
        .map(|i| mel_to_hz_slaney(m_min + (m_max - m_min) * (i as f64) / ((n_mels + 1) as f64)))
        .collect();
    let fft_freqs: Vec<f64> = (0..n_freqs)
        .map(|k| (sample_rate as f64) * (k as f64) / (n_fft as f64))
        .collect();
    let mut fb = vec![0.0f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let f_l = hz_pts[m];
        let f_c = hz_pts[m + 1];
        let f_r = hz_pts[m + 2];
        let enorm = 2.0 / (f_r - f_l);
        for (k, &f) in fft_freqs.iter().enumerate() {
            let w = if f > f_l && f < f_c {
                (f - f_l) / (f_c - f_l) * enorm
            } else if f >= f_c && f < f_r {
                (f_r - f) / (f_r - f_c) * enorm
            } else {
                0.0
            };
            fb[m * n_freqs + k] = w as f32;
        }
    }
    fb
}

fn build_padded_hann_window(n_fft: usize, win_len: usize) -> Vec<f32> {
    let mut win = vec![0.0f32; n_fft];
    let pad_l = (n_fft - win_len) / 2;
    for i in 0..win_len {
        let angle = 2.0 * std::f64::consts::PI * (i as f64) / (win_len as f64);
        win[pad_l + i] = (0.5 - 0.5 * angle.cos()) as f32;
    }
    win
}

fn default_generic_rnnt_spec() -> RnntModelSpec {
    RnntModelSpec {
        model_type: "rnnt".into(),
        vocab_size: default_vocab_size(),
        num_mels: default_num_mels(),
        fft_size: default_fft_size(),
        hop_length: default_hop_length(),
        win_length: default_win_length(),
        preemph: default_preemph(),
        log_eps: default_log_eps(),
        subsampling_factor: default_subsampling(),
        left_context: default_left_context(),
        conv_context: default_conv_context(),
        pre_encode_cache_size: default_pre_encode_cache(),
        sample_rate: default_sample_rate(),
        chunk_samples: default_chunk_samples(),
        blank_id: default_blank_id(),
        max_symbols_per_step: default_max_symbols(),
        encoder: EncoderSpec {
            filename: default_encoder_file(),
            hidden_size: default_enc_hidden(),
            num_hidden_layers: default_enc_layers(),
            inputs: EncoderInputs {
                audio_features: "audio_signal".into(),
                input_lengths: "length".into(),
                cache_last_channel: "cache_last_channel".into(),
                cache_last_time: "cache_last_time".into(),
                cache_last_channel_len: "cache_last_channel_len".into(),
            },
            outputs: EncoderOutputs {
                encoder_outputs: "outputs".into(),
                output_lengths: "encoded_lengths".into(),
                cache_last_channel_next: "cache_last_channel_next".into(),
                cache_last_time_next: "cache_last_time_next".into(),
                cache_last_channel_len_next: "cache_last_channel_len_next".into(),
            },
        },
        decoder: DecoderSpec {
            filename: default_decoder_file(),
            hidden_size: default_dec_hidden(),
            num_hidden_layers: default_dec_layers(),
            inputs: DecoderInputs {
                targets: "targets".into(),
                lstm_hidden_state: "h_in".into(),
                lstm_cell_state: "c_in".into(),
            },
            outputs: DecoderOutputs {
                outputs: "decoder_output".into(),
                lstm_hidden_state: "h_out".into(),
                lstm_cell_state: "c_out".into(),
            },
        },
        joiner: JoinerSpec {
            filename: default_joiner_file(),
            inputs: JoinerInputs {
                encoder_outputs: "encoder_output".into(),
                decoder_outputs: "decoder_output".into(),
            },
            outputs: JoinerOutputs {
                logits: "joint_output".into(),
            },
        },
    }
}
