//! Sherpa adapter for Oris.
//!
//! [`SherpaStt`] is the STT half of the Sherpa engine; the TTS half and
//! the unified [`SherpaEngine`] land in the next commit.

pub mod stt;

pub use stt::SherpaStt;

/// Name of the engine this adapter provides.
pub const ENGINE: &str = "sherpa";
