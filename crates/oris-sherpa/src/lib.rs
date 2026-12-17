//! Sherpa adapter for Oris.
//!
//! [`SherpaEngine`] is the integrated engine (STT + TTS behind one
//! `oris_core::Engine`); [`SherpaStt`] and [`SherpaTts`] are its
//! one-sided halves, kept for partial loads and tests.

pub mod engine;
pub mod streaming;
pub mod stt;
pub mod tts;

pub use engine::SherpaEngine;
pub use streaming::{SherpaStreamingSession, SherpaStreamingStt};
pub use stt::SherpaStt;
pub use tts::SherpaTts;

/// Name of the engine this adapter provides.
pub const ENGINE: &str = "sherpa";
