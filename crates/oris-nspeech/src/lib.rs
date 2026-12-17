//! NSpeech adapter for Oris.
//!
//! [`NspeechEngine`] implements both halves of the `oris_core::Engine`
//! trait on top of the upstream `speech` crate (Moonshine V2 STT,
//! Kokoro TTS), built only behind the `nspeech` feature. Without the
//! feature the crate still compiles and [`NspeechEngine::load`] fails
//! with a rebuild hint, so default-feature builds stay green.

pub mod engine;
pub mod stream;

pub use engine::NspeechEngine;
pub use stream::{StreamConfig, StreamEvent, StreamSession};

/// Name of the engine this adapter provides.
pub const ENGINE: &str = "nspeech";
