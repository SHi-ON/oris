//! Shared core types for Oris: the engine trait, audio types, and the
//! model registry.

pub mod engine;
pub mod models;
pub mod subtitles;
pub mod text;

pub use engine::{
    Audio16kMono, Engine, EngineError, EngineInfo, SegmentTiming, StreamEvent, StreamSttOpts,
    StreamingSttSession, SynthAudio, SynthOpts, TranscribeOpts, Transcript, VoiceInfo, WordTiming,
};
pub use models::{ModelError, ModelFile, ModelInfo, ModelKind};
pub use text::{MAX_CHUNK_CHARS, MIN_TRAILING_CHARS, SentenceSplitter, split_sentences};
