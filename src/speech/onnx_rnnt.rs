//! Fast streaming ONNX RNN-T speech-to-text engine (NVIDIA Nemotron-Speech-Streaming,
//! Parakeet-RNNT, and generic `encoder.onnx` + `decoder.onnx` + `joint.onnx` models).
//!
//! Uses pre-planned `rustfft` Slaney mel spectrograms and zero-copy `OrtValue`
//! ping-pong buffers for streaming Conformer/LSTM state across chunks.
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
            // Generic RNN-T fallback for directories with encoder.onnx + decoder.onnx + joint.onnx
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

        // INT4 MatMulNBits CPU-quantized models (e.g. generic-cpu) run fastest on
        // multi-threaded ARM64/x86 NEON/AVX kernels without CoreML graph-split overhead.
        let path_lc = directory.to_string_lossy().to_ascii_lowercase();
        let cpu_int4_hint = path_lc.contains("generic-cpu") || path_lc.contains("int4");
        let use_coreml = gpu && !cpu_int4_hint && cfg!(target_os = "macos");

        let enc_path = directory.join(&spec.encoder.filename);
        let dec_path = directory.join(&spec.decoder.filename);
        let jnt_path = directory.join(&spec.joiner.filename);
        let encoder = runtime.create_session(&enc_path, threads, use_coreml, true)?;
        let decoder = runtime.create_session(&dec_path, threads.min(2), false, true)?;
        let joiner = runtime.create_session(&jnt_path, threads.min(2), false, true)?;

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

    pub(crate) fn transcribe(&self, samples: &[f32], language: Option<&str>) -> Result<Transcript, String> {
        if samples.is_empty() {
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
        let blank_id = self.spec.blank_id;
        let max_sym = self.spec.max_symbols_per_step.max(1);

        // Compute full Slaney log-mel spectrogram once with 2 trailing flush chunks
        // so the streaming FastConformer lookahead emits the final words cleanly.
        let total_frames = self.compute_mel_features(samples);
        let n_mel_frames = total_frames.len() / n_mels;

        // Zero-copy streaming state ping-pong buffers
        let mut cache_ch: OrtValue = runtime.tensor_f32(
            vec![0.0f32; enc_layers * left_ctx * enc_hidden],
            &[1, enc_layers as i64, left_ctx as i64, enc_hidden as i64],
        )?;
        let mut cache_tm: OrtValue = runtime.tensor_f32(
            vec![0.0f32; enc_layers * enc_hidden * conv_ctx],
            &[1, enc_layers as i64, enc_hidden as i64, conv_ctx as i64],
        )?;
        let mut cache_len: OrtValue = runtime.tensor_i64(vec![0i64], &[1])?;

        // Initialize RNN-T decoder with blank_id
        let init_h = runtime.tensor_f32(
            vec![0.0f32; dec_layers * dec_hidden],
            &[dec_layers as i64, 1, dec_hidden as i64],
        )?;
        let init_c = runtime.tensor_f32(
            vec![0.0f32; dec_layers * dec_hidden],
            &[dec_layers as i64, 1, dec_hidden as i64],
        )?;
        let (mut dec_vec, mut dec_h, mut dec_c) =
            self.run_decoder(blank_id as i64, &init_h, &init_c)?;

        let enc_in_names: [&std::ffi::CStr; 5] = [
            self.enc_in[0].as_c_str(),
            self.enc_in[1].as_c_str(),
            self.enc_in[2].as_c_str(),
            self.enc_in[3].as_c_str(),
            self.enc_in[4].as_c_str(),
        ];
        let enc_out_names: [&std::ffi::CStr; 5] = [
            self.enc_out[0].as_c_str(),
            self.enc_out[1].as_c_str(),
            self.enc_out[2].as_c_str(),
            self.enc_out[3].as_c_str(),
            self.enc_out[4].as_c_str(),
        ];

        let mut pre_cache = vec![0.0f32; pre_cache_frames * n_mels];
        let mut emitted: Vec<(usize, u64)> = Vec::new(); // (token_id, frame_ms)
        let frame_step_ms =
            ((self.spec.hop_length * self.spec.subsampling_factor) as u64 * 1000) / SAMPLE_RATE as u64;
        let audio_duration_ms = (samples.len() as u64 * 1000) / SAMPLE_RATE as u64;
        let mut global_enc_frame = 0u64;

        let mut pos = 0usize;
        while pos < n_mel_frames {
            let take = (n_mel_frames - pos).min(chunk_frames);
            let mut window_buf = vec![0.0f32; window_frames * n_mels];
            window_buf[..pre_cache_frames * n_mels].copy_from_slice(&pre_cache);
            let src_start = pos * n_mels;
            let src_end = (pos + take) * n_mels;
            window_buf[pre_cache_frames * n_mels..pre_cache_frames * n_mels + (src_end - src_start)]
                .copy_from_slice(&total_frames[src_start..src_end]);

            // Save last `pre_cache_frames` of this chunk for the next window
            let chunk_start_in_win = pre_cache_frames * n_mels;
            let tail_start = chunk_start_in_win + (chunk_frames - pre_cache_frames) * n_mels;
            pre_cache.copy_from_slice(&window_buf[tail_start..tail_start + pre_cache_frames * n_mels]);
            pos += chunk_frames;

            let v_audio = runtime.tensor_f32(window_buf, &[1, window_frames as i64, n_mels as i64])?;
            let v_len = runtime.tensor_i64(vec![window_frames as i64], &[1])?;

            let mut outs = self.encoder.run(
                &[
                    (enc_in_names[0], &v_audio),
                    (enc_in_names[1], &v_len),
                    (enc_in_names[2], &cache_ch),
                    (enc_in_names[3], &cache_tm),
                    (enc_in_names[4], &cache_len),
                ],
                &enc_out_names,
            )?;
            // Pop outputs in reverse order to move ownership cleanly (zero copy!).
            let next_cache_len = outs.pop().unwrap();
            let next_cache_tm = outs.pop().unwrap();
            let next_cache_ch = outs.pop().unwrap();
            let out_lengths = outs.pop().unwrap();
            let enc_outputs = outs.pop().unwrap();

            cache_ch = next_cache_ch;
            cache_tm = next_cache_tm;
            cache_len = next_cache_len;

            let enc_shape = enc_outputs.shape()?;
            let max_t = enc_shape.get(1).copied().unwrap_or(0).max(0) as usize;
            let valid_t = out_lengths
                .as_i64_slice()?
                .first()
                .copied()
                .unwrap_or(max_t as i64)
                .clamp(0, max_t as i64) as usize;
            let enc_slice = enc_outputs.as_f32_slice()?;

            for t in 0..valid_t {
                let frame_ms = (global_enc_frame * frame_step_ms).min(audio_duration_ms);
                global_enc_frame += 1;
                let e_start = t * enc_hidden;
                let e_end = e_start + enc_hidden;
                if e_end > enc_slice.len() {
                    break;
                }
                let e_frame = &enc_slice[e_start..e_end];

                for _ in 0..max_sym {
                    let tok = self.run_joiner(e_frame, &dec_vec)?;
                    if tok == blank_id {
                        break;
                    }
                    emitted.push((tok, frame_ms));
                    let (new_vec, new_h, new_c) = self.run_decoder(tok as i64, &dec_h, &dec_c)?;
                    dec_vec = new_vec;
                    dec_h = new_h;
                    dec_c = new_c;
                }
            }
        }

        let text = decode_pieces(&self.vocab, &emitted);
        let segments = if text.is_empty() {
            Vec::new()
        } else {
            let start_ms = emitted.first().map(|(_, ms)| *ms).unwrap_or(0);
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

    fn run_joiner(&self, enc_frame: &[f32], dec_vec: &[f32]) -> Result<usize, String> {
        let runtime = self.joiner.runtime();
        let v_enc = runtime.tensor_f32(enc_frame.to_vec(), &[1, 1, enc_frame.len() as i64])?;
        let v_dec = runtime.tensor_f32(dec_vec.to_vec(), &[1, 1, dec_vec.len() as i64])?;
        let outs = self.joiner.run(
            &[
                (self.jnt_in[0].as_c_str(), &v_enc),
                (self.jnt_in[1].as_c_str(), &v_dec),
            ],
            &[self.jnt_out[0].as_c_str()],
        )?;
        let logits = outs[0].as_f32_slice()?;
        let mut best_id = self.spec.blank_id;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = i;
            }
        }
        Ok(best_id)
    }

    fn compute_mel_features(&self, samples: &[f32]) -> Vec<f32> {
        let n_fft = self.spec.fft_size;
        let hop = self.spec.hop_length;
        let n_mels = self.spec.num_mels;
        let n_freqs = self.n_freqs;
        let preemph = self.spec.preemph;
        let eps = self.spec.log_eps;
        let flush_samples = self.spec.chunk_samples * 2;
        let pad = n_fft / 2;

        // Preemphasis + centered zero padding + trailing flush silence
        let total_len = pad + samples.len() + flush_samples + pad;
        let mut padded = vec![0.0f32; total_len];
        if !samples.is_empty() {
            padded[pad] = samples[0];
            for i in 1..samples.len() {
                padded[pad + i] = samples[i] - preemph * samples[i - 1];
            }
            if samples.len() > 0 && pad + samples.len() < total_len {
                // Keep trailing flush silence at 0.0 (exact match to NeMo streaming)
            }
        }

        let n_frames = if total_len >= n_fft {
            (total_len - n_fft) / hop + 1
        } else {
            0
        };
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
                // Support both Nemotron `piece` per line and Sherpa `piece id` format.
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
