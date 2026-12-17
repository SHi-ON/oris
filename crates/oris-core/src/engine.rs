//! Engine trait and shared audio types.
//!
//! Frozen for Wave 1: every backend adapter (`oris-sherpa`, `oris-nspeech`)
//! implements [`Engine`] exactly as defined here. Audio contract: STT input
//! is f32 mono at 16 kHz (enforced at the HTTP layer, not here); TTS output
//! is f32 at the engine's native rate ([`EngineInfo::tts_sample_rate`]).

use thiserror::Error;

/// Errors an engine (or the model registry in [`crate::models`]) can return.
#[derive(Debug, Error)]
pub enum EngineError {
    #[error("invalid audio: {0}")]
    InvalidAudio(String),
    #[error("model error: {0}")]
    Model(String),
    #[error("inference failed: {0}")]
    Inference(String),
    #[error("unknown voice: {0}")]
    UnknownVoice(String),
    #[error("unsupported: {0}")]
    Unsupported(String),
}

/// Mono f32 audio at 16 kHz, the STT input contract.
#[derive(Debug, Clone, PartialEq)]
pub struct Audio16kMono {
    pub samples: Vec<f32>,
}

/// Options for one transcription request.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TranscribeOpts {
    pub language: Option<String>,
}

/// One word with audio-clock timings (milliseconds). Engines that
/// cannot supply timings (e.g. nspeech batch) leave
/// [`Transcript::words`] empty rather than fabricating times.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordTiming {
    pub word: String,
    pub start_ms: u64,
    pub end_ms: u64,
}

/// One segment with audio-clock timings (milliseconds). See
/// [`WordTiming`] for the empty-means-unavailable contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentTiming {
    pub text: String,
    pub start_ms: u64,
    pub end_ms: u64,
}

/// Result of one transcription. `words`/`segments` are empty when
/// the engine provides no timings for this request; they are never
/// synthesized from the text alone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Transcript {
    pub text: String,
    pub engine_ms: u64,
    pub words: Vec<WordTiming>,
    pub segments: Vec<SegmentTiming>,
}

/// Synthesized f32 audio at [`SynthAudio::sample_rate`].
#[derive(Debug, Clone, PartialEq)]
pub struct SynthAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

/// Options for one synthesis request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SynthOpts {
    pub speed: f32,
}

impl Default for SynthOpts {
    fn default() -> Self {
        Self { speed: 1.0 }
    }
}

/// Static capabilities of an engine instance.
///
/// `stt_available` / `tts_available` report which directions this
/// instance actually loaded a model for: an engine serving a partial
/// install (STT-only or TTS-only) reports the missing direction
/// `false`, and calls in that direction return
/// [`EngineError::Unsupported`] naming the missing model instead of
/// failing as a model error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineInfo {
    pub stt_sample_rate: u32,
    pub tts_sample_rate: Option<u32>,
    pub streaming_stt: bool,
    pub stt_available: bool,
    pub tts_available: bool,
}

/// A named TTS voice offered by an engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoiceInfo {
    pub id: String,
    pub name: String,
}

/// OpenAI-style voice names accepted as aliases by every TTS engine
/// at synthesis time, in addition to the engine's canonical voices.
/// `af_alloy` is the speech-to-speech default name clients send.
/// Each backend maps these to its own canonical voice(s); the voices
/// list endpoint stays canonical-only, so clients asking for an
/// OpenAI name get audio instead of an unknown-voice error.
pub const OPENAI_VOICE_ALIASES: [&str; 7] = [
    "alloy", "echo", "fable", "onyx", "nova", "shimmer", "af_alloy",
];

/// Whether `voice` is an OpenAI-style alias (see
/// [`OPENAI_VOICE_ALIASES`]).
pub fn is_openai_voice_alias(voice: &str) -> bool {
    OPENAI_VOICE_ALIASES.contains(&voice)
}

/// Options for one streaming STT session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamSttOpts {
    pub language: Option<String>,
    /// Backend-mapped silence before a segment is finalized (ms).
    pub endpoint_silence_ms: u32,
    /// Cap on one segment's duration (ms); adapters that cannot honor
    /// it ignore it rather than error.
    pub max_segment_ms: u32,
}

impl Default for StreamSttOpts {
    fn default() -> Self {
        Self {
            language: None,
            endpoint_silence_ms: 1200,
            max_segment_ms: 55_000,
        }
    }
}

/// One event from a streaming STT session. `text` is always the full
/// current text of the segment, never a delta. `segment` is 1-based;
/// `start_ms`/`end_ms` are session-relative audio-clock times.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    Partial {
        text: String,
        segment: u32,
        start_ms: u64,
        end_ms: u64,
    },
    Final {
        text: String,
        segment: u32,
        start_ms: u64,
        end_ms: u64,
    },
}

/// One live streaming STT session. Owns all per-session recognizer
/// state and is driven from a single blocking thread. `push` takes
/// f32 mono 16 kHz samples (the wire conversion is the caller's job)
/// and returns any events the chunk produced; `finish` flushes the
/// current segment and is called exactly once on stop.
pub trait StreamingSttSession: Send {
    fn push(&mut self, samples: &[f32]) -> Result<Vec<StreamEvent>, EngineError>;
    fn finish(&mut self) -> Result<Vec<StreamEvent>, EngineError>;

    /// Apply client session options that arrived after construction
    /// (the serve layer constructs eagerly so it can emit `ready`
    /// before the client's optional config frame). Called at most
    /// once, before the first `push`; the default ignores the
    /// options, for backends whose knobs are fixed at construction
    /// (e.g. a recognizer-level endpointing rule).
    fn configure(&mut self, _opts: &StreamSttOpts) {}
}

/// Speech-to-text / text-to-speech engine.
///
/// Implementations are shared across request threads (created once at
/// startup); each call is self-contained and any per-request state lives
/// inside the call. Implementations must be `Send + Sync`.
///
/// Streaming STT is additive: [`Engine::start_stt_stream`] has a default
/// that returns [`EngineError::Unsupported`], so existing implementations
/// and test stubs compile unchanged until their backend implements it.
pub trait Engine: Send + Sync {
    fn name(&self) -> &str;
    fn info(&self) -> EngineInfo;
    fn voices(&self) -> Vec<VoiceInfo>;
    fn transcribe(
        &self,
        audio: &Audio16kMono,
        opts: &TranscribeOpts,
    ) -> Result<Transcript, EngineError>;
    fn synthesize(
        &self,
        text: &str,
        voice: &str,
        opts: &SynthOpts,
    ) -> Result<SynthAudio, EngineError>;

    /// Synthesize `text` sentence by sentence (see
    /// [`crate::split_sentences`]), returning one [`SynthAudio`] per
    /// chunk in order. The default implementation is exactly a loop
    /// over [`Engine::synthesize`]; backends need no streaming TTS
    /// support of their own. Concatenating the returned samples
    /// yields the chunked-stream audio. Errors when the text holds
    /// no sentence (empty input) or when a later chunk reports a
    /// different sample rate than the first, which would corrupt a
    /// concatenated PCM stream.
    fn synthesize_chunked(
        &self,
        text: &str,
        voice: &str,
        opts: &SynthOpts,
    ) -> Result<Vec<SynthAudio>, EngineError> {
        let chunks = crate::split_sentences(text);
        if chunks.is_empty() {
            return Err(EngineError::InvalidAudio(
                "empty text: no sentences to synthesize".into(),
            ));
        }
        let mut out: Vec<SynthAudio> = Vec::with_capacity(chunks.len());
        for chunk in &chunks {
            let audio = self.synthesize(chunk, voice, opts)?;
            if let Some(first) = out.first()
                && audio.sample_rate != first.sample_rate
            {
                return Err(EngineError::Inference(format!(
                    "chunked synthesis sample rate changed: {} Hz then {} Hz",
                    first.sample_rate, audio.sample_rate
                )));
            }
            out.push(audio);
        }
        Ok(out)
    }

    /// Start one streaming STT session. Backends without a streaming
    /// model keep this default and report
    /// [`EngineError::Unsupported`].
    fn start_stt_stream(
        &self,
        _opts: &StreamSttOpts,
    ) -> Result<Box<dyn StreamingSttSession>, EngineError> {
        Err(EngineError::Unsupported(
            "streaming STT is not available on this engine".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Stub;

    impl Engine for Stub {
        fn name(&self) -> &str {
            "stub"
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
            _audio: &Audio16kMono,
            _opts: &TranscribeOpts,
        ) -> Result<Transcript, EngineError> {
            Err(EngineError::Unsupported("stub".into()))
        }
        fn synthesize(
            &self,
            _text: &str,
            _voice: &str,
            _opts: &SynthOpts,
        ) -> Result<SynthAudio, EngineError> {
            Err(EngineError::Unsupported("stub".into()))
        }
    }

    #[test]
    fn start_stt_stream_defaults_to_unsupported() {
        let engine: Box<dyn Engine> = Box::new(Stub);
        let err = engine
            .start_stt_stream(&StreamSttOpts::default())
            .err()
            .expect("default streaming must be unsupported");
        assert!(matches!(err, EngineError::Unsupported(_)), "{err}");

        let opts = StreamSttOpts::default();
        assert_eq!(opts.language, None);
        assert_eq!(opts.endpoint_silence_ms, 1200);
        assert_eq!(opts.max_segment_ms, 55_000);
    }

    /// Word-at-a-time synthesizer: one sample per word carrying the
    /// word length, independent of chunking. Records every text it
    /// was asked to synthesize.
    struct WordStub(std::sync::Mutex<Vec<String>>);

    impl Engine for WordStub {
        fn name(&self) -> &str {
            "word-stub"
        }
        fn info(&self) -> EngineInfo {
            EngineInfo {
                stt_sample_rate: 16000,
                tts_sample_rate: Some(24000),
                streaming_stt: false,
                stt_available: false,
                tts_available: true,
            }
        }
        fn voices(&self) -> Vec<VoiceInfo> {
            vec![VoiceInfo {
                id: "v".into(),
                name: "V".into(),
            }]
        }
        fn transcribe(
            &self,
            _audio: &Audio16kMono,
            _opts: &TranscribeOpts,
        ) -> Result<Transcript, EngineError> {
            Err(EngineError::Unsupported("stub".into()))
        }
        fn synthesize(
            &self,
            text: &str,
            _voice: &str,
            _opts: &SynthOpts,
        ) -> Result<SynthAudio, EngineError> {
            self.0.lock().unwrap().push(text.to_string());
            Ok(SynthAudio {
                samples: text
                    .split_whitespace()
                    .map(|w| w.chars().count() as f32)
                    .collect(),
                sample_rate: if text.contains("Second") {
                    16000
                } else {
                    24000
                },
            })
        }
    }

    #[test]
    fn synthesize_chunked_concatenation_equals_one_shot_words() {
        let engine = WordStub(std::sync::Mutex::new(Vec::new()));
        let text = "Dr. Smith paid 3.50 dollars. Then he left the shop.";
        let chunks = engine
            .synthesize_chunked(text, "v", &SynthOpts::default())
            .unwrap();
        assert_eq!(chunks.len(), 2);
        let recorded = engine.0.lock().unwrap().clone();
        assert_eq!(recorded, crate::split_sentences(text));
        let one_shot = engine.synthesize(text, "v", &SynthOpts::default()).unwrap();
        let joined: Vec<f32> = chunks.iter().flat_map(|c| c.samples.clone()).collect();
        assert_eq!(joined, one_shot.samples);
        assert_eq!(
            recorded
                .iter()
                .flat_map(|c| c.split_whitespace().map(str::to_string))
                .collect::<Vec<_>>(),
            text.split_whitespace()
                .map(str::to_string)
                .collect::<Vec<_>>()
        );

        let err = engine
            .synthesize_chunked("  ", "v", &SynthOpts::default())
            .expect_err("empty text must error");
        assert!(matches!(err, EngineError::InvalidAudio(_)), "{err}");

        let err = engine
            .synthesize_chunked(
                "First sentence is here. Second one follows it.",
                "v",
                &SynthOpts::default(),
            )
            .expect_err("sample-rate change must error");
        assert!(matches!(err, EngineError::Inference(_)), "{err}");
    }

    #[test]
    fn engine_is_send_sync_and_object_safe() {
        fn assert_engine<T: Engine + Send + Sync>() {}
        assert_engine::<Stub>();
        let engine: Box<dyn Engine> = Box::new(Stub);
        assert_eq!(engine.name(), "stub");
        assert_eq!(engine.info().stt_sample_rate, 16000);
    }
}
