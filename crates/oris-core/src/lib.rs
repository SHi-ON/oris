//! Shared core types for Oris: the engine trait, audio types, and the
//! model registry.

pub mod engine;
pub mod models;
pub mod subtitles;
pub mod text;

pub use engine::{
    Audio16kMono, Engine, EngineError, EngineInfo, OPENAI_VOICE_ALIASES, SegmentTiming,
    StreamEvent, StreamSttOpts, StreamingSttSession, SynthAudio, SynthOpts, TranscribeOpts,
    Transcript, VoiceInfo, WordTiming, is_openai_voice_alias,
};
pub use models::{ModelError, ModelFile, ModelInfo, ModelKind};
pub use text::{MAX_CHUNK_CHARS, MIN_TRAILING_CHARS, SentenceSplitter, split_sentences};
