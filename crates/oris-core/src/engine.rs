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

/// Result of one transcription.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Transcript {
    pub text: String,
    pub engine_ms: u64,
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
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineInfo {
    pub stt_sample_rate: u32,
    pub tts_sample_rate: Option<u32>,
    pub streaming_stt: bool,
}

/// A named TTS voice offered by an engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoiceInfo {
    pub id: String,
    pub name: String,
}

/// Speech-to-text / text-to-speech engine.
///
/// Implementations are shared across request threads (created once at
/// startup); each call is self-contained and any per-request state lives
/// inside the call. Implementations must be `Send + Sync`.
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
    fn engine_is_send_sync_and_object_safe() {
        fn assert_engine<T: Engine + Send + Sync>() {}
        assert_engine::<Stub>();
        let engine: Box<dyn Engine> = Box::new(Stub);
        assert_eq!(engine.name(), "stub");
        assert_eq!(engine.info().stt_sample_rate, 16000);
    }
}
