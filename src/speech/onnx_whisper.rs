//! General ONNX Whisper encoder-decoder speech-to-text runner
//! (supports Hugging Face Optimum / `onnx-community/whisper-*` exports with
//! `encoder_model*.onnx`, `decoder_model*.onnx`, `config.json`, and `tokenizer.json`).
use std::{
    ffi::CString,
    fs,
    path::{Path, PathBuf},
};

use serde::Deserialize;
use tokenizers::Tokenizer;

use super::{
    SAMPLE_RATE, Segment, Transcript,
    backend::mel,
    ort::{OrtSession, shared_runtime},
};

const WHISPER_CHUNK_SAMPLES: usize = 30 * SAMPLE_RATE;
const WHISPER_N_FRAMES: usize = 3000;
const MAX_DECODE_TOKENS: usize = 224;

#[derive(Deserialize)]
struct WhisperOnnxConfig {
    #[serde(default = "default_mels")]
    num_mel_bins: usize,
    #[serde(default = "default_vocab")]
    vocab_size: usize,
}

fn default_mels() -> usize { 80 }
fn default_vocab() -> usize { 51865 }

pub(crate) struct OnnxWhisperEngine {
    encoder: OrtSession,
    decoder: OrtSession,
    tokenizer: Tokenizer,
    num_mel_bins: usize,
    vocab_size: usize,
    english_only: bool,
    sot: u32,
    eot: u32,
    transcribe: u32,
    no_timestamps: u32,
    enc_in_name: CString,
    enc_out_name: CString,
    dec_ids_name: CString,
    dec_enc_name: CString,
    dec_out_name: CString,
    filters: Vec<f32>,
    threads: usize,
}

pub(crate) fn find_whisper_onnx_files(directory: &Path) -> Option<(PathBuf, PathBuf)> {
    let search_dirs = [directory.to_path_buf(), directory.join("onnx")];
    for dir in search_dirs {
        let enc = [
            "encoder_model_quantized.onnx",
            "encoder_model_fp16.onnx",
            "encoder_model.onnx",
            "encoder.onnx",
        ]
        .into_iter()
        .map(|f| dir.join(f))
        .find(|p| p.is_file());
        let dec = [
            "decoder_model_quantized.onnx",
            "decoder_model_fp16.onnx",
            "decoder_model.onnx",
            "decoder.onnx",
        ]
        .into_iter()
        .map(|f| dir.join(f))
        .find(|p| p.is_file());
        if let (Some(e), Some(d)) = (enc, dec)
            && !dir.join("joint.onnx").is_file()
        {
            return Some((e, d));
        }
    }
    None
}

impl OnnxWhisperEngine {
    pub(crate) fn load(directory: &Path, threads: usize, gpu: bool) -> Result<Self, String> {
        let (enc_path, dec_path) = find_whisper_onnx_files(directory).ok_or_else(|| {
            format!(
                "no ONNX Whisper encoder/decoder files found in {}",
                directory.display()
            )
        })?;
        let cfg_bytes = fs::read(directory.join("config.json"))
            .map_err(|e| format!("cannot read Whisper config.json: {e}"))?;
        let cfg: WhisperOnnxConfig = serde_json::from_slice(&cfg_bytes)
            .map_err(|e| format!("invalid Whisper config.json: {e}"))?;
        if !matches!(cfg.num_mel_bins, 80 | 128) {
            return Err(format!(
                "unsupported Whisper ONNX num_mel_bins {}",
                cfg.num_mel_bins
            ));
        }
        let tok_bytes = fs::read(directory.join("tokenizer.json"))
            .map_err(|e| format!("cannot read Whisper tokenizer.json: {e}"))?;
        let tokenizer = Tokenizer::from_bytes(tok_bytes)
            .map_err(|e| format!("invalid Whisper tokenizer.json: {e}"))?;

        let sot = lookup_token(&tokenizer, "<|startoftranscript|>")?;
        let eot = lookup_token(&tokenizer, "<|endoftext|>")?;
        let transcribe = lookup_token(&tokenizer, "<|transcribe|>")?;
        let no_timestamps = lookup_token(&tokenizer, "<|notimestamps|>")?;

        let runtime = shared_runtime()?;
        let use_coreml = gpu && cfg!(target_os = "macos");
        let t_load = std::time::Instant::now();
        let encoder = runtime.create_session(&enc_path, threads, use_coreml, false)?;
        let decoder = runtime.create_session(&dec_path, threads, use_coreml, false)?;
        crate::tui::logs::emit(
            "stt_whisper_onnx_load",
            &format!(
                "dir={} | mels={} | vocab={} | load={:.1} ms",
                directory.display(),
                cfg.num_mel_bins,
                cfg.vocab_size,
                t_load.elapsed().as_secs_f64() * 1000.0,
            ),
        );

        let enc_in = encoder.input_names()?;
        let enc_out = encoder.output_names()?;
        let dec_in = decoder.input_names()?;
        let dec_out = decoder.output_names()?;

        let enc_in_name = CString::new(
            enc_in
                .first()
                .map(String::as_str)
                .unwrap_or("input_features"),
        )
        .map_err(|_| "invalid encoder input name")?;
        let enc_out_name = CString::new(
            enc_out
                .first()
                .map(String::as_str)
                .unwrap_or("last_hidden_state"),
        )
        .map_err(|_| "invalid encoder output name")?;
        let dec_ids_name = CString::new(
            dec_in
                .iter()
                .find(|n| n.contains("input_ids"))
                .or_else(|| dec_in.first())
                .map(String::as_str)
                .unwrap_or("input_ids"),
        )
        .map_err(|_| "invalid decoder input_ids name")?;
        let dec_enc_name = CString::new(
            dec_in
                .iter()
                .find(|n| n.contains("encoder"))
                .or_else(|| dec_in.get(1))
                .map(String::as_str)
                .unwrap_or("encoder_hidden_states"),
        )
        .map_err(|_| "invalid decoder encoder_hidden_states name")?;
        let dec_out_name = CString::new(
            dec_out
                .first()
                .map(String::as_str)
                .unwrap_or("logits"),
        )
        .map_err(|_| "invalid decoder output name")?;

        let filters = mel::filters(cfg.num_mel_bins);
        Ok(Self {
            encoder,
            decoder,
            tokenizer,
            num_mel_bins: cfg.num_mel_bins,
            vocab_size: cfg.vocab_size,
            english_only: cfg.vocab_size == 51864,
            sot,
            eot,
            transcribe,
            no_timestamps,
            enc_in_name,
            enc_out_name,
            dec_ids_name,
            dec_enc_name,
            dec_out_name,
            filters,
            threads,
        })
    }

    pub(crate) fn transcribe(
        &self,
        samples: &[f32],
        language: Option<&str>,
    ) -> Result<Transcript, String> {
        if self.english_only && language.is_some_and(|l| l != "en") {
            return Err("this English-only Whisper ONNX model supports only en or auto".into());
        }
        let runtime = self.encoder.runtime();
        let lang_code = language.unwrap_or("en");
        let lang_token = if self.english_only {
            None
        } else {
            self.tokenizer.token_to_id(&format!("<|{lang_code}|>"))
        };

        let t_total = std::time::Instant::now();
        let mut segments = Vec::new();
        for (chunk_idx, chunk) in samples.chunks(WHISPER_CHUNK_SAMPLES).enumerate() {
            if chunk.iter().all(|s| s.abs() < 1e-6) {
                continue;
            }
            let spec = mel::spectrogram(chunk, &self.filters, self.num_mel_bins, self.threads);
            let v_feat = runtime.tensor_f32(
                spec,
                &[1, self.num_mel_bins as i64, WHISPER_N_FRAMES as i64],
            )?;
            let enc_outs = self.encoder.run(
                &[(self.enc_in_name.as_c_str(), &v_feat)],
                &[self.enc_out_name.as_c_str()],
            )?;
            let hidden = &enc_outs[0];

            let mut tokens: Vec<i64> = vec![self.sot as i64];
            if let Some(lt) = lang_token {
                tokens.push(lt as i64);
                tokens.push(self.transcribe as i64);
            }
            tokens.push(self.no_timestamps as i64);
            let prompt_len = tokens.len();

            for _ in 0..MAX_DECODE_TOKENS {
                let v_ids = runtime.tensor_i64(tokens.clone(), &[1, tokens.len() as i64])?;
                let dec_outs = self.decoder.run(
                    &[
                        (self.dec_ids_name.as_c_str(), &v_ids),
                        (self.dec_enc_name.as_c_str(), hidden),
                    ],
                    &[self.dec_out_name.as_c_str()],
                )?;
                let logits = dec_outs[0].as_f32_slice()?;
                let step_offset = (tokens.len() - 1) * self.vocab_size;
                if step_offset + self.vocab_size > logits.len() {
                    break;
                }
                let last = &logits[step_offset..step_offset + self.vocab_size];
                let mut best_id = self.eot as usize;
                let mut best_val = f32::NEG_INFINITY;
                for (id, &val) in last.iter().enumerate() {
                    if val > best_val {
                        best_val = val;
                        best_id = id;
                    }
                }
                if best_id as u32 == self.eot {
                    break;
                }
                tokens.push(best_id as i64);
            }

            let generated: Vec<u32> = tokens[prompt_len..]
                .iter()
                .filter_map(|&t| u32::try_from(t).ok())
                .collect();
            let text = self
                .tokenizer
                .decode(&generated, true)
                .map_err(|e| format!("Whisper ONNX tokenizer decode failed: {e}"))?
                .trim()
                .to_string();
            if !text.is_empty() {
                let start = chunk_idx * WHISPER_CHUNK_SAMPLES;
                segments.push(Segment {
                    start_ms: (start as u64 * 1000) / SAMPLE_RATE as u64,
                    end_ms: ((start + chunk.len()) as u64 * 1000) / SAMPLE_RATE as u64,
                    text,
                });
            }
        }

        let text = segments
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let elapsed_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let audio_sec = samples.len() as f64 / SAMPLE_RATE as f64;
        crate::tui::logs::emit(
            "stt_whisper_onnx_infer",
            &format!(
                "audio={:.2}s | segments={} | elapsed={:.1}ms ({:.1}x RT)",
                audio_sec,
                segments.len(),
                elapsed_ms,
                if elapsed_ms > 0.0 { (audio_sec * 1000.0) / elapsed_ms } else { 0.0 },
            ),
        );
        Ok(Transcript {
            text,
            language: Some(lang_code.to_string()),
            segments,
        })
    }
}

fn lookup_token(tokenizer: &Tokenizer, name: &str) -> Result<u32, String> {
    tokenizer
        .token_to_id(name)
        .ok_or_else(|| format!("Whisper ONNX tokenizer missing special token {name}"))
}
