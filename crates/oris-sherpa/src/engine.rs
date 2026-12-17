//! Integrated Sherpa engine: one `Engine` owning the STT recognizer
//! (`stt::SherpaStt`) and the TTS model (`tts::SherpaTts`).
//!
//! `load` requires both halves under one `models_dir` (each half keeps
//! its layout fallbacks: flat dir, registry dir names, and extracted
//! tarball dir names). `load_stt` / `load_tts` build a one-sided engine
//! whose other direction returns [`EngineError::Unsupported`]; the
//! smoke example and one-sided callers use those.

use std::path::Path;

use oris_core::{
    Audio16kMono, Engine, EngineError, EngineInfo, StreamSttOpts, StreamingSttSession, SynthAudio,
    SynthOpts, TranscribeOpts, Transcript, VoiceInfo,
};

use crate::streaming::SherpaStreamingStt;
use crate::stt::SherpaStt;
use crate::tts::SherpaTts;

pub struct SherpaEngine {
    stt: Option<SherpaStt>,
    tts: Option<SherpaTts>,
    streaming: Option<SherpaStreamingStt>,
}

impl SherpaEngine {
    /// Load both Sherpa halves from `models_dir`; fails if either is
    /// missing. `threads` must be positive (checked by each half).
    pub fn load(models_dir: &Path, threads: i32) -> Result<Self, EngineError> {
        Ok(Self {
            stt: Some(SherpaStt::load(models_dir, threads)?),
            tts: Some(SherpaTts::load(models_dir, threads)?),
            streaming: SherpaStreamingStt::load_optional(models_dir, threads)?,
        })
    }

    /// Load only the STT recognizer.
    pub fn load_stt(models_dir: &Path, threads: i32) -> Result<Self, EngineError> {
        Ok(Self {
            stt: Some(SherpaStt::load(models_dir, threads)?),
            tts: None,
            streaming: SherpaStreamingStt::load_optional(models_dir, threads)?,
        })
    }

    /// Load only the TTS model.
    pub fn load_tts(models_dir: &Path, threads: i32) -> Result<Self, EngineError> {
        Ok(Self {
            stt: None,
            tts: Some(SherpaTts::load(models_dir, threads)?),
            streaming: None,
        })
    }
}

impl Engine for SherpaEngine {
    fn name(&self) -> &str {
        "sherpa"
    }

    fn info(&self) -> EngineInfo {
        let mut info = EngineInfo {
            stt_sample_rate: 16_000,
            tts_sample_rate: None,
            streaming_stt: self.streaming.is_some(),
        };
        if let Some(tts) = &self.tts {
            info.tts_sample_rate = tts.info().tts_sample_rate;
        }
        info
    }

    fn voices(&self) -> Vec<VoiceInfo> {
        self.tts.as_ref().map_or_else(Vec::new, Engine::voices)
    }

    fn transcribe(
        &self,
        audio: &Audio16kMono,
        opts: &TranscribeOpts,
    ) -> Result<Transcript, EngineError> {
        match &self.stt {
            Some(stt) => stt.transcribe(audio, opts),
            None => Err(EngineError::Unsupported(
                "SherpaEngine has no STT model loaded".into(),
            )),
        }
    }

    fn synthesize(
        &self,
        text: &str,
        voice: &str,
        opts: &SynthOpts,
    ) -> Result<SynthAudio, EngineError> {
        match &self.tts {
            Some(tts) => tts.synthesize(text, voice, opts),
            None => Err(EngineError::Unsupported(
                "SherpaEngine has no TTS model loaded".into(),
            )),
        }
    }

    fn start_stt_stream(
        &self,
        opts: &StreamSttOpts,
    ) -> Result<Box<dyn StreamingSttSession>, EngineError> {
        match &self.streaming {
            Some(streaming) => Ok(Box::new(streaming.start_session(opts)?)),
            None => Err(EngineError::Unsupported(
                "sherpa streaming STT model is not loaded \
                 (sherpa-onnx-streaming-zipformer-en-2023-06-26); \
                 batch whisper STT remains available"
                    .into(),
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn load_missing_models_is_model_error() {
        let err = SherpaEngine::load(Path::new("/nonexistent/oris-test-models"), 4)
            .err()
            .expect("must fail");
        assert!(matches!(err, EngineError::Model(_)), "{err}");
    }

    #[test]
    fn load_rejects_non_positive_threads() {
        for load in [
            SherpaEngine::load as fn(&Path, i32) -> Result<SherpaEngine, EngineError>,
            SherpaEngine::load_stt,
            SherpaEngine::load_tts,
        ] {
            let err = load(Path::new("/nonexistent"), 0).err().expect("must fail");
            assert!(matches!(err, EngineError::Model(_)), "{err}");
        }
    }
}
