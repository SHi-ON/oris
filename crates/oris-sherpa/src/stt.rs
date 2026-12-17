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
//!    the layout produced by extracting the tarball);
//! 4. Hugging Face hub cache snapshots
//!    (`models_dir/models--*/snapshots/*/`, see
//!    [`crate::engine::hf_snapshot_dirs`]).
//!
//! Required files: `tiny.en-encoder.int8.onnx`,
//! `tiny.en-decoder.int8.onnx`, `tiny.en-tokens.txt`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use oris_core::{
    Audio16kMono, Engine, EngineError, EngineInfo, SynthAudio, SynthOpts, TranscribeOpts,
    Transcript, VoiceInfo, WordTiming,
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

fn sec_to_ms(sec: f32, cap_ms: u64) -> u64 {
    if !sec.is_finite() || sec <= 0.0 {
        return 0;
    }
    ((sec as f64 * 1_000.0).round() as u64).min(cap_ms)
}

fn is_special_token(token: &str) -> bool {
    let t = token.trim();
    t.starts_with("<|") && t.ends_with("|>")
}

/// Group sherpa token timings (seconds, aligned with `tokens`) into
/// word timings (ms): a new word starts at a token beginning with
/// whitespace (or the first token); subword continuations append.
/// A word's end is its last token's start+duration when durations
/// are aligned, else the next token's start, else the audio end.
/// Special tokens (`<|...|>`) are dropped but still bound the
/// previous word's end. All times clamp to `[0, audio_ms]`.
fn word_timings_from_tokens(
    tokens: &[String],
    timestamps: &[f32],
    durations: Option<&[f32]>,
    audio_ms: u64,
) -> Vec<WordTiming> {
    let durations = durations.filter(|d| d.len() == tokens.len());
    // Token end (ms) before clamping to word boundaries.
    let token_end = |i: usize| -> u64 {
        let start = sec_to_ms(timestamps.get(i).copied().unwrap_or(0.0), audio_ms);
        match durations {
            Some(d) if d[i].is_finite() && d[i] > 0.0 => {
                let end = (timestamps[i] as f64 + d[i] as f64) * 1_000.0;
                (end.round() as u64).min(audio_ms).max(start)
            }
            _ => match timestamps.get(i + 1) {
                Some(next) => sec_to_ms(*next, audio_ms).max(start),
                None => audio_ms.max(start),
            },
        }
    };
    let mut words: Vec<WordTiming> = Vec::new();
    for (i, token) in tokens.iter().enumerate() {
        if i >= timestamps.len() || is_special_token(token) {
            continue;
        }
        let start_ms = sec_to_ms(timestamps[i], audio_ms);
        let starts_new = token.starts_with(|c: char| c.is_whitespace()) || words.is_empty();
        if starts_new {
            words.push(WordTiming {
                word: token.trim_start().to_string(),
                start_ms,
                end_ms: token_end(i),
            });
        } else {
            let w = words.last_mut().expect("non-empty checked above");
            w.word.push_str(token);
            w.end_ms = token_end(i);
        }
    }
    words.retain(|w| !w.word.trim().is_empty() && !is_special_token(&w.word));
    for w in &mut words {
        w.word = w.word.trim().to_string();
        if w.end_ms < w.start_ms {
            w.end_ms = w.start_ms;
        }
    }
    words
}

fn path_string(path: &Path) -> Result<String, EngineError> {
    path.to_str()
        .map(str::to_string)
        .ok_or_else(|| EngineError::Model(format!("non-UTF-8 model path: {}", path.display())))
}

fn resolve_whisper_dir(models_dir: &Path) -> Result<PathBuf, EngineError> {
    let mut candidates = vec![models_dir.to_path_buf()];
    candidates.extend(SUBDIRS.iter().map(|d| models_dir.join(d)));
    candidates.extend(crate::engine::hf_snapshot_dirs(models_dir));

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
    /// Whether a complete whisper model set resolves under
    /// `models_dir` (every required file present in one candidate
    /// dir). A partial or corrupt set reports `false` here only when
    /// files are missing; a complete-but-corrupt set reports `true`
    /// so [`SherpaStt::load`] failures stay hard errors.
    pub fn model_present(models_dir: &Path) -> bool {
        resolve_whisper_dir(models_dir).is_ok()
    }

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
                    // Token timestamps populate
                    // `OfflineRecognizerResult::timestamps` (seconds,
                    // aligned with `tokens`); segment timestamps stay
                    // off. NOTE: the shipped tiny.en int8 export has
                    // no cross-attention outputs, so sherpa warns and
                    // returns empty timestamps for it (verified live
                    // on 0.wav); words then stay empty and subtitle
                    // callers use the streaming fallback or fail
                    // honestly. An attention-exported whisper model
                    // would populate these with no code change.
                    enable_token_timestamps: true,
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
            stt_available: true,
            tts_available: false,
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
        let result = stream
            .get_result()
            .ok_or_else(|| EngineError::Inference("recognizer returned no result".into()))?;
        let text = result.text.trim().to_string();
        let audio_ms = (audio.samples.len() as u64 * 1_000) / 16_000;
        let words = match &result.timestamps {
            Some(ts) if !result.tokens.is_empty() && !ts.is_empty() => {
                word_timings_from_tokens(&result.tokens, ts, result.durations.as_deref(), audio_ms)
            }
            _ => Vec::new(),
        };
        Ok(Transcript {
            text,
            engine_ms: start.elapsed().as_millis() as u64,
            words,
            segments: Vec::new(),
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
    fn word_timings_group_subwords_and_use_next_start_as_end() {
        let tokens: Vec<String> = [" After", " early", " night", "fall", ","]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let ts = [0.24, 0.50, 0.90, 1.10, 1.30];
        let words = word_timings_from_tokens(&tokens, &ts, None, 2_000);
        assert_eq!(words.len(), 3, "{words:?}");
        assert_eq!(words[0].word, "After");
        assert_eq!((words[0].start_ms, words[0].end_ms), (240, 500));
        // "," is a subword continuation of "nightfall".
        assert_eq!(words[2].word, "nightfall,");
        assert_eq!((words[2].start_ms, words[2].end_ms), (900, 2_000));
    }

    #[test]
    fn word_timings_prefer_durations_and_drop_special_tokens() {
        let tokens: Vec<String> = ["<|startoftranscript|>", " Hello", "<|endoftext|>"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let ts = [0.0, 0.10, 0.90];
        let durations = [0.0, 0.40, 0.0];
        let words = word_timings_from_tokens(&tokens, &ts, Some(&durations), 1_000);
        assert_eq!(words.len(), 1, "{words:?}");
        assert_eq!(words[0].word, "Hello");
        assert_eq!((words[0].start_ms, words[0].end_ms), (100, 500));
    }

    #[test]
    fn word_timings_empty_without_timestamps() {
        let tokens = vec![" Hello".to_string()];
        assert!(word_timings_from_tokens(&tokens, &[], None, 1_000).is_empty());
    }

    #[test]
    fn resolve_whisper_dir_finds_hf_snapshot() {
        let root = std::env::temp_dir().join(format!("oris-stt-hf-resolve-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let snap = root.join("models--openai--whisper-tiny.en/snapshots/abc123");
        std::fs::create_dir_all(&snap).unwrap();
        for f in [ENCODER, DECODER, TOKENS] {
            std::fs::write(snap.join(f), b"x").unwrap();
        }
        assert_eq!(
            resolve_whisper_dir(&root).expect("HF snapshot resolves"),
            snap
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn zero_threads_rejected_even_with_missing_model() {
        let err = SherpaStt::load(Path::new("/nonexistent/oris-test-models"), 0)
            .err()
            .expect("must fail");
        assert!(matches!(err, EngineError::Model(_)), "{err}");
    }
}
