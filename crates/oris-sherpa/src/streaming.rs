//! Sherpa streaming STT adapter: online Zipformer transducer via
//! `OnlineRecognizer` (streaming design, section 8).
//!
//! The online recognizer is created once at load and shared; each
//! session owns one `OnlineStream`. Endpointing inside the recognizer
//! segments the audio (`is_endpoint` + `reset` is the primary signal;
//! `RecognizerResult::segment` is not assumed). Per-session
//! `endpoint_silence_ms` is ignored on this backend because rule 2 is
//! recognizer-level config fixed at load (1.2 s, the sherpa default);
//! `max_segment_ms` is likewise governed by rule 3 (20 s).
//!
//! Model layout resolution under `models_dir`, tried in order:
//! 1. flat: `models_dir` itself contains the files;
//! 2. `models_dir/sherpa-onnx-streaming-zipformer-en-2023-06-26/`
//!    (extracted tarball name);
//! 3. `models_dir/sherpa-streaming-zipformer-en-2023-06-26/`
//!    (registry-style name, mirroring the whisper layout fallbacks);
//! 4. `models_dir/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/`
//!    (extracted tarball name of the registered 20M model);
//! 5. `models_dir/sherpa-streaming-zipformer-en-20M-2023-02-17/`
//!    (its registry name).
//!
//! Required files, tried in order per component: the chunk-16-left-128
//! int8 name first (preserving the 2023-06-26 exact-match priority),
//! then chunk float, then the short `epoch-99-avg-1` int8 and float
//! names used by the 20M tarball. Plus `tokens.txt`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use oris_core::{EngineError, StreamEvent, StreamSttOpts, StreamingSttSession};
use sherpa_onnx::{
    OnlineModelConfig, OnlineRecognizer, OnlineRecognizerConfig, OnlineStream,
    OnlineTransducerModelConfig,
};

const ENCODER_CANDIDATES: [&str; 4] = [
    "encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
    "encoder-epoch-99-avg-1-chunk-16-left-128.onnx",
    "encoder-epoch-99-avg-1.int8.onnx",
    "encoder-epoch-99-avg-1.onnx",
];
const DECODER_CANDIDATES: [&str; 4] = [
    "decoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
    "decoder-epoch-99-avg-1-chunk-16-left-128.onnx",
    "decoder-epoch-99-avg-1.int8.onnx",
    "decoder-epoch-99-avg-1.onnx",
];
const JOINER_CANDIDATES: [&str; 4] = [
    "joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
    "joiner-epoch-99-avg-1-chunk-16-left-128.onnx",
    "joiner-epoch-99-avg-1.int8.onnx",
    "joiner-epoch-99-avg-1.onnx",
];
const TOKENS: &str = "tokens.txt";
const SUBDIRS: [&str; 4] = [
    "sherpa-onnx-streaming-zipformer-en-2023-06-26",
    "sherpa-streaming-zipformer-en-2023-06-26",
    "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17",
    "sherpa-streaming-zipformer-en-20M-2023-02-17",
];

const RULE1_MIN_TRAILING_SILENCE: f32 = 2.4;
const RULE2_MIN_TRAILING_SILENCE: f32 = 1.2;
const RULE3_MIN_UTTERANCE_LENGTH: f32 = 20.0;

/// Minimum samples fed to `accept_waveform` per decode batch (100 ms).
const BATCH_SAMPLES: usize = 1600;
/// Minimum audio between partial emissions (250 ms). Caps decode and
/// result-serialization cost per push.
const PARTIAL_MIN_INTERVAL_SAMPLES: u64 = 4000;
/// Silence fed in `finish` before `input_finished` (480 ms): gives the
/// encoder frames after the last speech frame so the decoder emits
/// final token pieces (without it, `brothels` truncates to `brothel`
/// and `country` to `count` on the 2023-06-26 model). 320 ms sufficed
/// on the measured fixtures; 480 ms leaves margin and stays below the
/// 1.2 s endpoint rule, so the final normally comes from `finish`.
const FLUSH_PAD_SAMPLES: usize = 7680;

struct ModelPaths {
    encoder: PathBuf,
    decoder: PathBuf,
    joiner: PathBuf,
    tokens: PathBuf,
}

fn path_string(path: &Path) -> Result<String, EngineError> {
    path.to_str()
        .map(str::to_string)
        .ok_or_else(|| EngineError::Model(format!("non-UTF-8 model path: {}", path.display())))
}

fn candidate_dirs(models_dir: &Path) -> Vec<PathBuf> {
    let mut candidates = vec![models_dir.to_path_buf()];
    candidates.extend(SUBDIRS.iter().map(|d| models_dir.join(d)));
    // Hugging Face hub cache snapshots (models--*/snapshots/*/).
    candidates.extend(crate::engine::hf_snapshot_dirs(models_dir));
    candidates
}

fn select_candidate<'a>(
    candidates: &'a [&'static str],
    mut exists: impl FnMut(&str) -> bool,
) -> Option<&'a str> {
    candidates.iter().copied().find(|name| exists(name))
}

fn pick(dir: &Path, candidates: &[&'static str]) -> Option<PathBuf> {
    let name = select_candidate(candidates, |name| dir.join(name).is_file())?;
    Some(dir.join(name))
}

fn resolve_in(dir: &Path) -> Option<ModelPaths> {
    Some(ModelPaths {
        encoder: pick(dir, &ENCODER_CANDIDATES)?,
        decoder: pick(dir, &DECODER_CANDIDATES)?,
        joiner: pick(dir, &JOINER_CANDIDATES)?,
        tokens: dir.join(TOKENS).is_file().then(|| dir.join(TOKENS))?,
    })
}

fn discover(models_dir: &Path) -> Option<ModelPaths> {
    candidate_dirs(models_dir)
        .iter()
        .find_map(|d| resolve_in(d))
}

fn resolve(models_dir: &Path) -> Result<ModelPaths, EngineError> {
    discover(models_dir).ok_or_else(|| {
        let candidates = candidate_dirs(models_dir);
        EngineError::Model(format!(
            "streaming Zipformer model not found under {} (looked in: {}; expected {}, {}, {}, {}) \u{2014} run `oris models download sherpa-streaming-zipformer-en-20M-2023-02-17`",
            models_dir.display(),
            candidates
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(", "),
            ENCODER_CANDIDATES[0],
            DECODER_CANDIDATES[0],
            JOINER_CANDIDATES[0],
            TOKENS,
        ))
    })
}

fn online_config(paths: &ModelPaths, threads: i32) -> Result<OnlineRecognizerConfig, EngineError> {
    Ok(OnlineRecognizerConfig {
        enable_endpoint: true,
        rule1_min_trailing_silence: RULE1_MIN_TRAILING_SILENCE,
        rule2_min_trailing_silence: RULE2_MIN_TRAILING_SILENCE,
        rule3_min_utterance_length: RULE3_MIN_UTTERANCE_LENGTH,
        decoding_method: Some("greedy_search".into()),
        model_config: OnlineModelConfig {
            transducer: OnlineTransducerModelConfig {
                encoder: Some(path_string(&paths.encoder)?),
                decoder: Some(path_string(&paths.decoder)?),
                joiner: Some(path_string(&paths.joiner)?),
            },
            tokens: Some(path_string(&paths.tokens)?),
            num_threads: threads,
            provider: Some("cpu".into()),
            ..Default::default()
        },
        ..Default::default()
    })
}

/// Streaming Zipformer recognizer, created once at load and shared by
/// all sessions. `Send + Sync` via the sherpa-onnx unsafe impls.
pub struct SherpaStreamingStt {
    recognizer: Arc<OnlineRecognizer>,
}

impl SherpaStreamingStt {
    /// Load the online recognizer from `models_dir`. `threads` must be
    /// positive (never 0/auto).
    pub fn load(models_dir: &Path, threads: i32) -> Result<Self, EngineError> {
        if threads <= 0 {
            return Err(EngineError::Model(format!(
                "invalid thread count {threads}: must be a positive explicit value (never 0)"
            )));
        }
        let paths = resolve(models_dir)?;
        let config = online_config(&paths, threads)?;
        let recognizer = OnlineRecognizer::create(&config).ok_or_else(|| {
            EngineError::Model(format!(
                "failed to create OnlineRecognizer from {} at {threads} threads",
                paths.encoder.display()
            ))
        })?;
        Ok(Self {
            recognizer: Arc::new(recognizer),
        })
    }

    /// Load only when a complete streaming model is present under
    /// `models_dir`; absent files yield `Ok(None)` so existing engine
    /// loads keep working without the streaming model. A present but
    /// unloadable model degrades the same way (warning on stderr,
    /// `Ok(None)`): streaming is optional next to batch STT, so a
    /// broken streaming download must not take the whole engine down
    /// with it. Invalid `threads` stays a hard error.
    pub(crate) fn load_optional(
        models_dir: &Path,
        threads: i32,
    ) -> Result<Option<Self>, EngineError> {
        if threads <= 0 {
            return Err(EngineError::Model(format!(
                "invalid thread count {threads}: must be a positive explicit value (never 0)"
            )));
        }
        if discover(models_dir).is_none() {
            return Ok(None);
        }
        match Self::load(models_dir, threads) {
            Ok(streaming) => Ok(Some(streaming)),
            Err(err) => {
                eprintln!(
                    "WARNING: sherpa streaming STT model is present under {} but failed to \
                     load ({err}); continuing without streaming STT \
                     (batch transcription remains available; reinstall with \
                     `oris models download sherpa-streaming-zipformer-en-20M-2023-02-17` \
                     to fix it)",
                    models_dir.display()
                );
                Ok(None)
            }
        }
    }

    /// Start one session. The English-only model rejects other
    /// languages, mirroring batch transcription.
    pub fn start_session(
        &self,
        opts: &StreamSttOpts,
    ) -> Result<SherpaStreamingSession, EngineError> {
        if let Some(lang) = &opts.language
            && !lang.is_empty()
            && lang != "en"
        {
            return Err(EngineError::Unsupported(format!(
                "streaming Zipformer en model is English-only, got language {lang:?}"
            )));
        }
        Ok(SherpaStreamingSession {
            recognizer: Arc::clone(&self.recognizer),
            stream: self.recognizer.create_stream(),
            buffer: Vec::new(),
            segment: 1,
            segment_start_ms: 0,
            total_samples: 0,
            last_partial_text: String::new(),
            samples_since_partial: 0,
            finished: false,
        })
    }
}

/// One streaming session: owns its `OnlineStream` and buffers pushed
/// audio down to 100 ms decode batches.
pub struct SherpaStreamingSession {
    recognizer: Arc<OnlineRecognizer>,
    stream: OnlineStream,
    buffer: Vec<f32>,
    segment: u32,
    segment_start_ms: u64,
    total_samples: u64,
    last_partial_text: String,
    samples_since_partial: u64,
    finished: bool,
}

impl SherpaStreamingSession {
    fn end_ms(&self) -> u64 {
        self.total_samples / 16
    }

    fn current_text(&self) -> String {
        self.recognizer
            .get_result(&self.stream)
            .map(|r| r.text.trim().to_string())
            .unwrap_or_default()
    }

    fn harvest(&mut self) -> Vec<StreamEvent> {
        if self.recognizer.is_endpoint(&self.stream) {
            let text = self.current_text();
            let mut events = Vec::new();
            if !text.is_empty() {
                events.push(StreamEvent::Final {
                    text,
                    segment: self.segment,
                    start_ms: self.segment_start_ms,
                    end_ms: self.end_ms(),
                });
            }
            self.recognizer.reset(&self.stream);
            self.segment += 1;
            self.segment_start_ms = self.end_ms();
            self.last_partial_text.clear();
            self.samples_since_partial = 0;
            return events;
        }
        if self.samples_since_partial < PARTIAL_MIN_INTERVAL_SAMPLES {
            return Vec::new();
        }
        let text = self.current_text();
        if text.is_empty() || text == self.last_partial_text {
            return Vec::new();
        }
        self.last_partial_text = text.clone();
        self.samples_since_partial = 0;
        vec![StreamEvent::Partial {
            text,
            segment: self.segment,
            start_ms: self.segment_start_ms,
            end_ms: self.end_ms(),
        }]
    }

    fn decode_ready(&mut self) {
        while self.recognizer.is_ready(&self.stream) {
            self.recognizer.decode(&self.stream);
        }
    }
}

impl StreamingSttSession for SherpaStreamingSession {
    fn push(&mut self, samples: &[f32]) -> Result<Vec<StreamEvent>, EngineError> {
        if self.finished {
            return Err(EngineError::Inference(
                "push after finish on streaming session".into(),
            ));
        }
        self.buffer.extend_from_slice(samples);
        self.total_samples += samples.len() as u64;
        self.samples_since_partial += samples.len() as u64;

        let mut events = Vec::new();
        while self.buffer.len() >= BATCH_SAMPLES {
            let batch: Vec<f32> = self.buffer.drain(..BATCH_SAMPLES).collect();
            self.stream.accept_waveform(16000, &batch);
            self.decode_ready();
            events.extend(self.harvest());
        }
        Ok(events)
    }

    fn finish(&mut self) -> Result<Vec<StreamEvent>, EngineError> {
        if self.finished {
            return Ok(Vec::new());
        }
        self.finished = true;
        if !self.buffer.is_empty() {
            let batch = std::mem::take(&mut self.buffer);
            self.stream.accept_waveform(16000, &batch);
            self.decode_ready();
        }
        // Flush trailing token pieces: `input_finished` alone does not
        // give the encoder frames after the final speech frame, so the
        // last token piece(s) stay undecoded. Feeding silence through
        // the normal decode+harvest path emits them; if the pad crosses
        // the endpoint rule the endpoint final is collected here and
        // the post-pad text is then empty. Synthetic pad is not counted
        // in `total_samples`, so event timestamps stay on real audio.
        let mut events = Vec::new();
        let mut remaining = FLUSH_PAD_SAMPLES;
        while remaining > 0 {
            let n = remaining.min(BATCH_SAMPLES);
            self.stream.accept_waveform(16000, &vec![0.0f32; n]);
            remaining -= n;
            self.decode_ready();
            events.extend(self.harvest());
        }
        self.stream.input_finished();
        self.decode_ready();

        let text = self.current_text();
        if text.is_empty() {
            return Ok(events);
        }
        events.push(StreamEvent::Final {
            text,
            segment: self.segment,
            start_ms: self.segment_start_ms,
            end_ms: self.end_ms(),
        });
        Ok(events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_paths() -> ModelPaths {
        let dir = Path::new("/models/streaming");
        ModelPaths {
            encoder: dir.join(ENCODER_CANDIDATES[0]),
            decoder: dir.join(DECODER_CANDIDATES[0]),
            joiner: dir.join(JOINER_CANDIDATES[0]),
            tokens: dir.join(TOKENS),
        }
    }

    fn temp_model_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "oris-sherpa-streaming-test-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn touch(dir: &Path, name: &str) {
        std::fs::write(dir.join(name), b"").unwrap();
    }

    #[test]
    fn config_enables_endpointing_with_documented_rules() {
        let config = online_config(&fake_paths(), 4).expect("config");
        assert!(config.enable_endpoint);
        assert_eq!(config.rule1_min_trailing_silence, 2.4);
        assert_eq!(config.rule2_min_trailing_silence, 1.2);
        assert_eq!(config.rule3_min_utterance_length, 20.0);
        assert_eq!(config.decoding_method.as_deref(), Some("greedy_search"));
        assert_eq!(config.model_config.num_threads, 4);
        assert_eq!(config.model_config.provider.as_deref(), Some("cpu"));
        assert_eq!(
            config.model_config.transducer.encoder.as_deref(),
            Some("/models/streaming/encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx")
        );
        assert_eq!(
            config.model_config.transducer.joiner.as_deref(),
            Some("/models/streaming/joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx")
        );
        assert_eq!(
            config.model_config.tokens.as_deref(),
            Some("/models/streaming/tokens.txt")
        );
    }

    #[test]
    fn missing_model_is_model_error_naming_path() {
        let missing = Path::new("/nonexistent/oris-test-models");
        let err = SherpaStreamingStt::load(missing, 4)
            .err()
            .expect("must fail");
        let msg = err.to_string();
        assert!(matches!(err, EngineError::Model(_)), "{msg}");
        assert!(msg.contains("/nonexistent/oris-test-models"), "{msg}");
        assert!(msg.contains(ENCODER_CANDIDATES[0]), "{msg}");
        assert!(
            msg.contains("oris models download sherpa-streaming-zipformer-en-20M-2023-02-17"),
            "{msg}"
        );
    }

    #[test]
    fn zero_threads_rejected_even_with_missing_model() {
        let err = SherpaStreamingStt::load(Path::new("/nonexistent/oris-test-models"), 0)
            .err()
            .expect("must fail");
        assert!(matches!(err, EngineError::Model(_)), "{err}");
    }

    #[test]
    fn load_optional_missing_model_is_none_not_error() {
        let loaded =
            SherpaStreamingStt::load_optional(Path::new("/nonexistent/oris-test-models"), 4)
                .expect("absent model must not error optional load");
        assert!(loaded.is_none());
    }

    #[test]
    fn candidate_selection_prefers_chunk_names_then_short_names() {
        use std::collections::HashSet;
        for candidates in [
            &ENCODER_CANDIDATES[..],
            &DECODER_CANDIDATES[..],
            &JOINER_CANDIDATES[..],
        ] {
            let all: HashSet<&str> = candidates.iter().copied().collect();
            assert_eq!(
                select_candidate(candidates, |name| all.contains(name)),
                Some(candidates[0]),
                "all present: {candidates:?}"
            );
            for absent in 0..candidates.len() {
                let present: HashSet<&str> = candidates
                    .iter()
                    .copied()
                    .filter(|name| candidates[absent] != *name)
                    .collect();
                let expected = candidates
                    .iter()
                    .copied()
                    .find(|name| present.contains(name));
                assert_eq!(
                    select_candidate(candidates, |name| present.contains(name)),
                    expected,
                    "absent index {absent}: {candidates:?}"
                );
            }
            assert_eq!(
                select_candidate(candidates, |_| false),
                None,
                "none present: {candidates:?}"
            );
        }
    }

    #[test]
    fn candidate_dirs_keep_2023_first_and_include_20m() {
        let root = Path::new("/models");
        assert_eq!(
            candidate_dirs(root),
            vec![
                root.to_path_buf(),
                root.join("sherpa-onnx-streaming-zipformer-en-2023-06-26"),
                root.join("sherpa-streaming-zipformer-en-2023-06-26"),
                root.join("sherpa-onnx-streaming-zipformer-en-20M-2023-02-17"),
                root.join("sherpa-streaming-zipformer-en-20M-2023-02-17"),
            ]
        );
    }

    #[test]
    fn resolve_in_picks_20m_short_int8_names() {
        let dir = temp_model_dir("short-int8");
        for candidates in [
            &ENCODER_CANDIDATES[..],
            &DECODER_CANDIDATES[..],
            &JOINER_CANDIDATES[..],
        ] {
            touch(&dir, candidates[2]);
            touch(&dir, candidates[3]);
        }
        touch(&dir, TOKENS);
        let paths = resolve_in(&dir).expect("20M short int8 layout must resolve");
        assert_eq!(paths.encoder, dir.join(ENCODER_CANDIDATES[2]));
        assert_eq!(paths.decoder, dir.join(DECODER_CANDIDATES[2]));
        assert_eq!(paths.joiner, dir.join(JOINER_CANDIDATES[2]));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_in_chunk_float_beats_short_int8() {
        let dir = temp_model_dir("chunk-float");
        for candidates in [
            &ENCODER_CANDIDATES[..],
            &DECODER_CANDIDATES[..],
            &JOINER_CANDIDATES[..],
        ] {
            touch(&dir, candidates[1]);
            touch(&dir, candidates[2]);
        }
        touch(&dir, TOKENS);
        let paths = resolve_in(&dir).expect("chunk float layout must resolve");
        assert_eq!(paths.encoder, dir.join(ENCODER_CANDIDATES[1]));
        assert_eq!(paths.decoder, dir.join(DECODER_CANDIDATES[1]));
        assert_eq!(paths.joiner, dir.join(JOINER_CANDIDATES[1]));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Plumbing smoke against a real downloaded model. Run explicitly
    /// with `ORIS_TEST_STREAMING_MODEL_DIR` pointing at the extracted
    /// 20M tarball directory (`sherpa-streaming-zipformer-en-20M-2023-02-17`);
    /// pushes one second of silence, which must not panic and must
    /// produce no final text.
    #[test]
    #[ignore = "needs streaming Zipformer model dir; set ORIS_TEST_STREAMING_MODEL_DIR"]
    fn streaming_session_silence_smoke() {
        let Ok(dir) = std::env::var("ORIS_TEST_STREAMING_MODEL_DIR") else {
            eprintln!("ORIS_TEST_STREAMING_MODEL_DIR unset; skipping");
            return;
        };
        let streaming = SherpaStreamingStt::load(Path::new(&dir), 1).expect("load recognizer");
        let mut session = streaming
            .start_session(&StreamSttOpts::default())
            .expect("start session");
        let events = session.push(&vec![0.0f32; 16000]).expect("push silence");
        assert!(
            events.is_empty(),
            "silence must not produce events: {events:?}"
        );
        let finals = session.finish().expect("finish");
        assert!(
            finals.is_empty(),
            "silence must not produce finals: {finals:?}"
        );
    }
}
