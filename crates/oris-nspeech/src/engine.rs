//! NSpeech engine: Moonshine V2 STT + Kokoro TTS behind one
//! `oris_core::Engine`.
//!
//! Assets resolve under `<models_dir>/nspeech/` (registry layout); the
//! required files are listed in `REQUIRED_FILES` below. A missing file
//! is a [`EngineError::Model`] naming the file and the exact
//! `oris models download <registry-name>` command.
//!
//! Transcription path choice (deliberate, proven in testing): batch
//! requests use the upstream plain `MoonshineModel::transcribe` (the
//! `bench_moonshine` path), which produced the exact fixture
//! transcript. The VAD-streaming `stream_try_update`/`stream_finalize`
//! path is *not* used for batch: testing showed it split mid-sentence
//! ("Ask not." as its own segment, a dropped word at the join).
//! [`EngineInfo::streaming_stt`] still reports `true` because the
//! upstream model is streaming-capable; the HTTP batch route simply
//! does not segment. Known upstream limitation carried over: audio
//! over 60 s makes `transcribe` fall back to its internal VAD split,
//! which loads the VAD from a hardcoded relative `assets` directory;
//! utterances up to 60 s (the MVP batch contract) are unaffected.
//!
//! Threading: NSpeech parallelises via rayon's global pool. The
//! first [`NspeechEngine::load`] in the process builds that pool
//! exactly once (via `rayon::ThreadPoolBuilder::build_global`)
//! with its `threads` argument, before loading any model and before
//! any env-based pool sizing can happen; no environment variable is
//! mutated. Rayon's global pool is once-per-process, so a later
//! `load` with a different thread count fails, naming the count the
//! pool was first built with.
//!
//! Device: the candle device is chosen once in
//! [`NspeechEngine::load`] via upstream
//! `speech::parakeet::get_device()` and stored on the engine, and
//! every operation reuses that same device. Upstream's
//! `get_device()` mints a fresh Metal device instance per call on
//! macOS, and candle rejects binary ops mixing tensors from two
//! Metal instances even on the same GPU, so re-resolving the device
//! per operation failed with a device-mismatch error. On Linux and
//! with `PARAKEET_DEVICE=cpu` upstream returns the CPU device, where
//! re-resolution happened to be harmless.

use std::path::Path;
#[cfg(feature = "nspeech")]
use std::path::PathBuf;
#[cfg(feature = "nspeech")]
use std::sync::{Arc, Once, OnceLock};
#[cfg(feature = "nspeech")]
use std::time::Instant;

use oris_core::{
    Audio16kMono, Engine, EngineError, EngineInfo, StreamSttOpts, StreamingSttSession, SynthAudio,
    SynthOpts, TranscribeOpts, Transcript, VoiceInfo,
};

#[cfg(feature = "nspeech")]
use speech::kokoro::{KokoroConfig, KokoroModel, Phonemizer};
#[cfg(feature = "nspeech")]
use speech::moonshine::MoonshineModel;

/// The single TTS voice this engine offers.
pub const VOICE_AF_HEART: &str = "af_heart";

/// Required asset files under `<models_dir>/nspeech/`, paired with the
/// registry entry that provides each one (for the download hint).
#[cfg(feature = "nspeech")]
const REQUIRED_FILES: [(&str, &str); 10] = [
    ("moonshine_q8_0.gguf", "nspeech-moonshine"),
    ("moonshine-config.json", "nspeech-moonshine-config"),
    ("moonshine-tokenizer.json", "nspeech-moonshine-tokenizer"),
    ("kokoro_q8_0.gguf", "nspeech-kokoro"),
    ("kokoro-config.json", "nspeech-kokoro-config"),
    (
        "kokoro-af_heart.safetensors",
        "nspeech-kokoro-voice-af-heart",
    ),
    ("us_gold.json", "nspeech-us-gold"),
    ("us_silver.json", "nspeech-us-silver"),
    ("vad16_q8_0.gguf", "nspeech-silero-vad"),
    ("vad16.config.json.zst", "nspeech-silero-vad-config"),
];

/// Resolve `<models_dir>/nspeech/`, erroring on the first missing file.
#[cfg(feature = "nspeech")]
fn resolve_assets(models_dir: &Path) -> Result<PathBuf, EngineError> {
    let dir = models_dir.join("nspeech");
    for (file, registry_name) in REQUIRED_FILES {
        let path = dir.join(file);
        if !path.is_file() {
            return Err(EngineError::Model(format!(
                "missing NSpeech model file {}: run `oris models download {}`",
                path.display(),
                registry_name
            )));
        }
    }
    Ok(dir)
}

/// Thread count the rayon global pool was built with, when this
/// crate's first `load` built it.
#[cfg(feature = "nspeech")]
static RAYON_POOL_THREADS: OnceLock<i32> = OnceLock::new();
/// Why building the global pool failed (already built by someone
/// else before the first `load`).
#[cfg(feature = "nspeech")]
static RAYON_POOL_ERROR: OnceLock<String> = OnceLock::new();
#[cfg(feature = "nspeech")]
static RAYON_POOL_INIT: Once = Once::new();

#[cfg(any(feature = "nspeech", test))]
fn check_rayon_threads(first: i32, requested: i32) -> Result<(), EngineError> {
    if first == requested {
        Ok(())
    } else {
        Err(EngineError::Model(format!(
            "rayon thread pool already initialized with {first} threads; \
             cannot load the nspeech engine with {requested} threads in the same process"
        )))
    }
}

/// Build rayon's global pool exactly once with `threads` (the first
/// call wins). Later calls with the same count are fine; a different
/// count errors, naming the first-set value.
#[cfg(feature = "nspeech")]
fn init_rayon_pool(threads: i32) -> Result<(), EngineError> {
    RAYON_POOL_INIT.call_once(|| {
        match rayon::ThreadPoolBuilder::new()
            .num_threads(threads as usize)
            .build_global()
        {
            Ok(()) => {
                let _ = RAYON_POOL_THREADS.set(threads);
            }
            Err(e) => {
                let _ = RAYON_POOL_ERROR.set(format!(
                    "rayon global thread pool was already initialized before \
                     the nspeech engine loaded: {e}"
                ));
            }
        }
    });
    if let Some(first) = RAYON_POOL_THREADS.get() {
        return check_rayon_threads(*first, threads);
    }
    Err(EngineError::Model(
        RAYON_POOL_ERROR
            .get()
            .cloned()
            .unwrap_or_else(|| "rayon global thread pool was already initialized".to_string()),
    ))
}

/// Moonshine is English-only: a non-English `language` option is
/// rejected (mirroring the sherpa whisper-tiny.en wording); empty or
/// whitespace-only values count as unset.
pub(crate) fn check_language(language: Option<&str>) -> Result<(), EngineError> {
    let Some(language) = language else {
        return Ok(());
    };
    let normalized = language.trim().to_ascii_lowercase();
    if normalized.is_empty() || matches!(normalized.as_str(), "en" | "en-us" | "english") {
        Ok(())
    } else {
        Err(EngineError::Unsupported(format!(
            "nspeech moonshine is English-only, got language {language:?}"
        )))
    }
}

/// Resolve a requested voice to the single canonical voice.
/// OpenAI-style aliases ([`oris_core::OPENAI_VOICE_ALIASES`]) all map
/// to `af_heart`, the only voice this engine offers; the voices list
/// stays canonical-only.
#[cfg(any(feature = "nspeech", test))]
fn resolve_voice(voice: &str) -> Result<&'static str, EngineError> {
    if voice == VOICE_AF_HEART || oris_core::is_openai_voice_alias(voice) {
        Ok(VOICE_AF_HEART)
    } else {
        Err(EngineError::UnknownVoice(format!(
            "unknown voice {voice:?}: nspeech engine offers [{VOICE_AF_HEART}]; \
             OpenAI voice aliases also accepted: {} (mapped to {VOICE_AF_HEART})",
            oris_core::OPENAI_VOICE_ALIASES.join(", ")
        )))
    }
}

#[cfg(any(feature = "nspeech", test))]
fn check_voice(voice: &str) -> Result<(), EngineError> {
    resolve_voice(voice).map(|_| ())
}

/// NSpeech engine (Moonshine STT + Kokoro TTS). Without the `nspeech`
/// feature this is a stub: [`NspeechEngine::load`] always fails and
/// the trait methods return [`EngineError::Unsupported`].
pub struct NspeechEngine {
    /// `Arc` so a streaming session can own a clone and outlive the
    /// borrow `start_stt_stream` is handed (`Box<dyn ...>` has no
    /// lifetime tie to `&self`); batch paths deref through it.
    #[cfg(feature = "nspeech")]
    moonshine: Arc<MoonshineModel>,
    #[cfg(feature = "nspeech")]
    kokoro: KokoroModel,
    #[cfg(feature = "nspeech")]
    phonemizer: Phonemizer,
    #[cfg(feature = "nspeech")]
    voice_path: PathBuf,
    #[cfg(feature = "nspeech")]
    assets_dir: PathBuf,
    /// Device chosen once at load; all operations run on it (see the
    /// module docs on why it must not be re-resolved per operation).
    #[cfg(feature = "nspeech")]
    device: candle_core::Device,
}

#[cfg(feature = "nspeech")]
impl NspeechEngine {
    pub(crate) fn moonshine(&self) -> &MoonshineModel {
        &self.moonshine
    }

    pub(crate) fn moonshine_arc(&self) -> Arc<MoonshineModel> {
        Arc::clone(&self.moonshine)
    }

    pub(crate) fn assets_dir(&self) -> &Path {
        &self.assets_dir
    }

    pub(crate) fn device(&self) -> &candle_core::Device {
        &self.device
    }
}

impl NspeechEngine {
    /// Load Moonshine + Kokoro from `<models_dir>/nspeech/`.
    /// `threads` must be positive; the first load in the process
    /// builds rayon's global pool with it before anything else
    /// rayon-backed runs (see the module docs).
    pub fn load(models_dir: &Path, threads: i32) -> Result<Self, EngineError> {
        if threads <= 0 {
            return Err(EngineError::Model(format!(
                "threads must be positive, got {threads}"
            )));
        }
        #[cfg(not(feature = "nspeech"))]
        {
            let _ = models_dir;
            Err(EngineError::Model(
                "nspeech engine requires the `nspeech` Cargo feature; \
                 rebuild with `--features nspeech`"
                    .into(),
            ))
        }
        #[cfg(feature = "nspeech")]
        {
            init_rayon_pool(threads)?;

            let assets = resolve_assets(models_dir)?;
            let device =
                speech::parakeet::get_device().map_err(|e| EngineError::Model(e.to_string()))?;

            let moonshine = MoonshineModel::load_from_gguf_mmap(&assets, &device)
                .map_err(|e| EngineError::Model(e.to_string()))?;

            let config_json = std::fs::read_to_string(assets.join("kokoro-config.json"))
                .map_err(|e| EngineError::Model(e.to_string()))?;
            let config = KokoroConfig::from_json(&config_json)
                .map_err(|e| EngineError::Model(e.to_string()))?;
            let kokoro =
                KokoroModel::load_gguf(&assets.join("kokoro_q8_0.gguf"), config.clone(), &device)
                    .map_err(|e| EngineError::Model(e.to_string()))?;

            let gold_json = std::fs::read_to_string(assets.join("us_gold.json"))
                .map_err(|e| EngineError::Model(e.to_string()))?;
            let silver_json = std::fs::read_to_string(assets.join("us_silver.json"))
                .map_err(|e| EngineError::Model(e.to_string()))?;
            let phonemizer = Phonemizer::new(&gold_json, &silver_json, &config.vocab)
                .map_err(|e| EngineError::Model(e.to_string()))?;

            Ok(Self {
                moonshine: Arc::new(moonshine),
                kokoro,
                phonemizer,
                voice_path: assets.join("kokoro-af_heart.safetensors"),
                assets_dir: assets,
                device,
            })
        }
    }
}

impl Engine for NspeechEngine {
    fn name(&self) -> &str {
        "nspeech"
    }

    fn info(&self) -> EngineInfo {
        EngineInfo {
            stt_sample_rate: 16_000,
            tts_sample_rate: Some(24_000),
            streaming_stt: true,
            stt_available: true,
            tts_available: true,
        }
    }

    fn voices(&self) -> Vec<VoiceInfo> {
        vec![VoiceInfo {
            id: VOICE_AF_HEART.into(),
            name: VOICE_AF_HEART.into(),
        }]
    }

    fn transcribe(
        &self,
        audio: &Audio16kMono,
        opts: &TranscribeOpts,
    ) -> Result<Transcript, EngineError> {
        check_language(opts.language.as_deref())?;
        #[cfg(not(feature = "nspeech"))]
        {
            let _ = audio;
            Err(EngineError::Unsupported(
                "nspeech feature not enabled".into(),
            ))
        }
        #[cfg(feature = "nspeech")]
        {
            if audio.samples.is_empty() {
                return Err(EngineError::InvalidAudio("empty audio".into()));
            }
            let start = Instant::now();
            let text = self
                .moonshine
                .transcribe(&audio.samples, &self.device)
                .map_err(|e| EngineError::Inference(e.to_string()))?;
            // Batch `MoonshineModel::transcribe` returns bare text:
            // no word/segment timestamps exist on this path, so both
            // vecs stay empty (subtitle callers fall back to the
            // streaming session's segment finals, or fail honestly).
            Ok(Transcript {
                text,
                engine_ms: start.elapsed().as_millis() as u64,
                words: Vec::new(),
                segments: Vec::new(),
            })
        }
    }

    fn synthesize(
        &self,
        text: &str,
        voice: &str,
        opts: &SynthOpts,
    ) -> Result<SynthAudio, EngineError> {
        #[cfg(not(feature = "nspeech"))]
        {
            let _ = (text, voice, opts);
            Err(EngineError::Unsupported(
                "nspeech feature not enabled".into(),
            ))
        }
        #[cfg(feature = "nspeech")]
        {
            check_voice(voice)?;
            if text.trim().is_empty() {
                return Err(EngineError::Inference("empty text".into()));
            }
            if !opts.speed.is_finite() || opts.speed <= 0.0 {
                return Err(EngineError::Inference(format!(
                    "invalid speed {}",
                    opts.speed
                )));
            }
            let tokens = self.phonemizer.phonemize(text);
            if tokens.is_empty() {
                return Err(EngineError::Inference(
                    "no valid tokens produced from text".into(),
                ));
            }
            let style = KokoroModel::load_voice(&self.voice_path, tokens.len() + 2, &self.device)
                .map_err(|e| EngineError::Inference(e.to_string()))?;
            let samples = self
                .kokoro
                .synthesize(&tokens, &style, opts.speed)
                .map_err(|e| EngineError::Inference(e.to_string()))?;
            if samples.is_empty() {
                return Err(EngineError::Inference("synthesis produced no audio".into()));
            }
            Ok(SynthAudio {
                samples,
                sample_rate: 24_000,
            })
        }
    }

    fn start_stt_stream(
        &self,
        opts: &StreamSttOpts,
    ) -> Result<Box<dyn StreamingSttSession>, EngineError> {
        crate::stream::start_stt_stream(self, opts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_rejects_non_positive_threads() {
        for threads in [0, -1] {
            let err = NspeechEngine::load(Path::new("/nonexistent/oris-test-models"), threads)
                .err()
                .expect("must fail");
            assert!(matches!(err, EngineError::Model(_)), "{err}");
        }
    }

    #[test]
    fn rayon_thread_count_change_after_first_init_is_rejected() {
        assert!(check_rayon_threads(4, 4).is_ok());
        let err = check_rayon_threads(4, 2).unwrap_err();
        let EngineError::Model(msg) = &err else {
            panic!("expected Model error, got {err}");
        };
        assert!(
            msg.contains("already initialized with 4 threads"),
            "error must name the first-set count: {msg}"
        );
        assert!(msg.contains("2 threads"), "{msg}");
    }

    #[test]
    fn english_and_unset_languages_are_accepted() {
        for language in [
            None,
            Some(""),
            Some("  "),
            Some("en"),
            Some("EN"),
            Some("en-US"),
            Some("English"),
        ] {
            assert!(
                check_language(language).is_ok(),
                "language {language:?} must be accepted"
            );
        }
    }

    #[test]
    fn non_english_language_is_rejected() {
        for language in ["fr", "de-DE", "spanish"] {
            let err = check_language(Some(language)).expect_err("must fail");
            assert!(matches!(err, EngineError::Unsupported(_)), "{err}");
            assert!(err.to_string().contains("English-only"), "{err}");
        }
    }

    #[test]
    fn only_af_heart_and_openai_aliases_are_accepted() {
        assert!(check_voice(VOICE_AF_HEART).is_ok());
        for alias in oris_core::OPENAI_VOICE_ALIASES {
            assert_eq!(resolve_voice(alias).unwrap(), VOICE_AF_HEART, "{alias}");
        }
        for voice in ["", "af_bella", "AF_HEART", "ALLOY", "no-such-voice"] {
            let err = check_voice(voice).expect_err("must fail");
            assert!(matches!(err, EngineError::UnknownVoice(_)), "{err}");
            let msg = err.to_string();
            assert!(msg.contains(VOICE_AF_HEART), "{msg}");
            assert!(msg.contains("alloy"), "{msg}");
            assert!(msg.contains("af_alloy"), "{msg}");
        }
    }

    #[cfg(feature = "nspeech")]
    #[test]
    fn load_missing_models_names_file_and_download_hint() {
        let err = NspeechEngine::load(Path::new("/nonexistent/oris-test-models"), 4)
            .err()
            .expect("must fail");
        let EngineError::Model(msg) = err else {
            panic!("expected Model error, got {err}");
        };
        assert!(msg.contains("moonshine_q8_0.gguf"), "{msg}");
        assert!(
            msg.contains("oris models download nspeech-moonshine"),
            "{msg}"
        );
    }

    #[cfg(not(feature = "nspeech"))]
    #[test]
    fn load_without_feature_fails_with_rebuild_hint() {
        let err = NspeechEngine::load(Path::new("/nonexistent/oris-test-models"), 4)
            .err()
            .expect("must fail");
        let EngineError::Model(msg) = err else {
            panic!("expected Model error, got {err}");
        };
        assert!(msg.contains("--features nspeech"), "{msg}");
    }

    #[cfg(not(feature = "nspeech"))]
    #[test]
    fn stub_engine_reports_unsupported() {
        let engine = NspeechEngine {};
        assert_eq!(engine.name(), "nspeech");
        let err = engine
            .transcribe(
                &Audio16kMono { samples: vec![0.0] },
                &TranscribeOpts::default(),
            )
            .expect_err("must fail");
        assert!(matches!(err, EngineError::Unsupported(_)), "{err}");
        let err = engine
            .synthesize("hello", VOICE_AF_HEART, &SynthOpts::default())
            .expect_err("must fail");
        assert!(matches!(err, EngineError::Unsupported(_)), "{err}");
    }
}
