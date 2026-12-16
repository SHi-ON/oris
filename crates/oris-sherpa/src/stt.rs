//! Sherpa STT adapter: whisper-tiny.en int8 via `OfflineRecognizer`.
//!
//! One recognizer created once at load is
//! `Send + Sync` and safe for concurrent streams (a separate stream per
//! request; no mutex/pool needed) and transcribes `test_wavs/0.wav` to
//! "After early nightfall, the yellow lamps would light up here and there
//! the squalid quarter of the brothels."
//!
//! Model layout resolution under `models_dir`, tried in order:
//! 1. flat: `models_dir` itself contains the int8 files;
//! 2. `models_dir/sherpa-whisper-tiny-en/` (registry name);
//! 3. `models_dir/sherpa-onnx-whisper-tiny.en/` (extracted tarball name,
//!    the layout produced by extracting the tarball).
//!
//! Required files: `tiny.en-encoder.int8.onnx`,
//! `tiny.en-decoder.int8.onnx`, `tiny.en-tokens.txt`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use oris_core::{
    Audio16kMono, Engine, EngineError, EngineInfo, SynthAudio, SynthOpts, TranscribeOpts,
    Transcript, VoiceInfo,
};
use sherpa_onnx::{
    OfflineModelConfig, OfflineRecognizer, OfflineRecognizerConfig, OfflineWhisperModelConfig,
};

const ENCODER: &str = "tiny.en-encoder.int8.onnx";
const DECODER: &str = "tiny.en-decoder.int8.onnx";
const TOKENS: &str = "tiny.en-tokens.txt";
const SUBDIRS: [&str; 2] = ["sherpa-whisper-tiny-en", "sherpa-onnx-whisper-tiny.en"];

pub struct SherpaStt {
    recognizer: OfflineRecognizer,
}

fn path_string(path: &Path) -> Result<String, EngineError> {
    path.to_str()
        .map(str::to_string)
        .ok_or_else(|| EngineError::Model(format!("non-UTF-8 model path: {}", path.display())))
}

fn resolve_whisper_dir(models_dir: &Path) -> Result<PathBuf, EngineError> {
    let mut candidates = vec![models_dir.to_path_buf()];
    candidates.extend(SUBDIRS.iter().map(|d| models_dir.join(d)));

    for dir in &candidates {
        if dir.join(ENCODER).is_file() && dir.join(DECODER).is_file() && dir.join(TOKENS).is_file()
        {
            return Ok(dir.clone());
        }
    }
    Err(EngineError::Model(format!(
        "whisper-tiny.en int8 model not found under {} (looked in: {}; expected {}, {}, {}) — run `oris models download sherpa-whisper-tiny-en`",
        models_dir.display(),
        candidates
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", "),
        ENCODER,
        DECODER,
        TOKENS
    )))
}

impl SherpaStt {
    /// Load the STT recognizer once. `threads` is passed explicitly to
    /// sherpa-onnx and must be positive (never 0/auto).
    pub fn load(models_dir: &Path, threads: i32) -> Result<Self, EngineError> {
        if threads <= 0 {
            return Err(EngineError::Model(format!(
                "invalid thread count {threads}: must be a positive explicit value (never 0)"
            )));
        }
        let dir = resolve_whisper_dir(models_dir)?;
        let p = |name: &str| path_string(&dir.join(name));
        let config = OfflineRecognizerConfig {
            model_config: OfflineModelConfig {
                whisper: OfflineWhisperModelConfig {
                    encoder: Some(p(ENCODER)?),
                    decoder: Some(p(DECODER)?),
                    language: Some("en".into()),
                    task: Some("transcribe".into()),
                    ..Default::default()
                },
                tokens: Some(p(TOKENS)?),
                num_threads: threads,
                ..Default::default()
            },
            ..Default::default()
        };
        let recognizer = OfflineRecognizer::create(&config).ok_or_else(|| {
            EngineError::Model(format!(
                "failed to create OfflineRecognizer from {} at {threads} threads",
                dir.display()
            ))
        })?;
        Ok(Self { recognizer })
    }
}

impl Engine for SherpaStt {
    fn name(&self) -> &str {
        "sherpa"
    }

    fn info(&self) -> EngineInfo {
        EngineInfo {
            stt_sample_rate: 16000,
            tts_sample_rate: None,
            streaming_stt: false,
        }
    }

    fn voices(&self) -> Vec<VoiceInfo> {
        Vec::new()
    }

    fn transcribe(
        &self,
        audio: &Audio16kMono,
        opts: &TranscribeOpts,
    ) -> Result<Transcript, EngineError> {
        if audio.samples.is_empty() {
            return Err(EngineError::InvalidAudio("empty audio".into()));
        }
        if let Some(lang) = &opts.language
            && !lang.is_empty()
            && lang != "en"
        {
            return Err(EngineError::Unsupported(format!(
                "whisper-tiny.en is English-only, got language {lang:?}"
            )));
        }
        let start = Instant::now();
        let stream = self.recognizer.create_stream();
        stream.accept_waveform(16000, &audio.samples);
        self.recognizer.decode(&stream);
        let text = stream
            .get_result()
            .map(|r| r.text.trim().to_string())
            .ok_or_else(|| EngineError::Inference("recognizer returned no result".into()))?;
        Ok(Transcript {
            text,
            engine_ms: start.elapsed().as_millis() as u64,
        })
    }

    fn synthesize(
        &self,
        _text: &str,
        _voice: &str,
        _opts: &SynthOpts,
    ) -> Result<SynthAudio, EngineError> {
        Err(EngineError::Unsupported(
            "SherpaStt is STT-only; use SherpaEngine with TTS loaded for synthesis".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_model_dir_is_model_error_naming_path() {
        let missing = Path::new("/nonexistent/oris-test-models");
        let err = SherpaStt::load(missing, 4).err().expect("must fail");
        let msg = err.to_string();
        assert!(matches!(err, EngineError::Model(_)), "{msg}");
        assert!(msg.contains("/nonexistent/oris-test-models"), "{msg}");
    }

    #[test]
    fn zero_threads_rejected_even_with_missing_model() {
        let err = SherpaStt::load(Path::new("/nonexistent/oris-test-models"), 0)
            .err()
            .expect("must fail");
        assert!(matches!(err, EngineError::Model(_)), "{err}");
    }
}
