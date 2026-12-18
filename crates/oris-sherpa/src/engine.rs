//! Integrated Sherpa engine: one `Engine` owning the STT recognizer
//! (`stt::SherpaStt`) and the TTS model (`tts::SherpaTts`).
//!
//! `load` requires both halves under one `models_dir` (each half keeps
//! its layout fallbacks: flat dir, registry dir names, extracted
//! tarball dir names, and Hugging Face hub cache snapshots, see
//! [`hf_snapshot_dirs`]). `load_stt` / `load_tts` build a one-sided engine
//! whose other direction returns [`EngineError::Unsupported`]; the
//! smoke example and one-sided callers use those.

use std::path::{Path, PathBuf};

use oris_core::{
    Audio16kMono, Engine, EngineError, EngineInfo, StreamSttOpts, StreamingSttSession, SynthAudio,
    SynthOpts, TranscribeOpts, Transcript, VoiceInfo,
};

use crate::streaming::SherpaStreamingStt;
use crate::stt::SherpaStt;
use crate::tts::SherpaTts;

/// Hugging Face hub cache snapshot dirs under `models_dir`:
/// `models_dir/models--<org>--<model>/snapshots/<rev>/` for every
/// `models--*` entry, sorted by path. These are appended after the
/// flat/registry/tarball candidates by each loader, so existing
/// layouts keep winning; a loader then matches by required file
/// names inside a snapshot, whatever org/model/rev named it. A
/// missing or unreadable `models_dir` yields no snapshots.
pub(crate) fn hf_snapshot_dirs(models_dir: &Path) -> Vec<PathBuf> {
    fn subdirs(dir: &Path) -> Vec<PathBuf> {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return Vec::new();
        };
        let mut dirs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        dirs.sort();
        dirs
    }
    let mut out = Vec::new();
    for model_root in subdirs(models_dir).into_iter().filter(|p| {
        p.file_name()
            .is_some_and(|n| n.to_string_lossy().starts_with("models--"))
    }) {
        out.extend(subdirs(&model_root.join("snapshots")));
    }
    out
}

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

    /// Load whichever halves are installed under `models_dir`, for
    /// the serve path: a half whose model files are missing degrades
    /// to `None` (with a stderr warning naming the download command)
    /// while the other half keeps serving; a half that is present
    /// but unloadable (corrupt files) is a hard error. Having no
    /// half at all also degrades: this returns an empty engine
    /// (both halves `None`, so both directions answer
    /// [`EngineError::Unsupported`]) instead of failing, so serve
    /// stays up and reports not-ready halves rather than exiting.
    /// Absent degrades, broken fails. The optional streaming model
    /// follows [`SherpaStreamingStt::load_optional`] (absent or
    /// broken both degrade to no streaming).
    pub fn load_partial(models_dir: &Path, threads: i32) -> Result<Self, EngineError> {
        if threads <= 0 {
            return Err(EngineError::Model(format!(
                "invalid thread count {threads}: must be a positive explicit value (never 0)"
            )));
        }
        let stt = if SherpaStt::model_present(models_dir) {
            Some(SherpaStt::load(models_dir, threads)?)
        } else {
            eprintln!(
                "WARNING: sherpa STT model not found under {}; transcriptions will \
                 return 501 until it is installed: \
                 `oris models download sherpa-whisper-tiny-en`",
                models_dir.display()
            );
            None
        };
        let tts = if SherpaTts::model_present(models_dir) {
            Some(SherpaTts::load(models_dir, threads)?)
        } else {
            eprintln!(
                "WARNING: sherpa TTS model not found under {}; speech synthesis will \
                 return 501 until it is installed: \
                 `oris models download sherpa-kokoro-int8-en sherpa-lexicon-en-us`",
                models_dir.display()
            );
            None
        };
        Ok(Self {
            stt,
            tts,
            streaming: SherpaStreamingStt::load_optional(models_dir, threads)?,
        })
    }
}

impl Engine for SherpaEngine {
    fn name(&self) -> &str {
        "sherpa"
    }

    fn info(&self) -> EngineInfo {
        EngineInfo {
            stt_sample_rate: if self.stt.is_some() { 16_000 } else { 0 },
            tts_sample_rate: self.tts.as_ref().and_then(|tts| tts.info().tts_sample_rate),
            streaming_stt: self.streaming.is_some(),
            stt_available: self.stt.is_some(),
            tts_available: self.tts.is_some(),
        }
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
                "sherpa STT is not available: no STT model is loaded \
                 (sherpa-whisper-tiny-en); run `oris models download \
                 sherpa-whisper-tiny-en` and restart"
                    .into(),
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
                "sherpa TTS is not available: no TTS model is loaded \
                 (sherpa-kokoro-int8-en); run `oris models download \
                 sherpa-kokoro-int8-en sherpa-lexicon-en-us` and restart"
                    .into(),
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
                 (sherpa-streaming-zipformer-en-20M-2023-02-17); \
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
    fn hf_snapshot_dirs_finds_models_dash_dash_snapshots_sorted() {
        let root = std::env::temp_dir().join(format!("oris-hf-snapshots-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let snap = |rel: &str| {
            let dir = root.join(rel);
            std::fs::create_dir_all(&dir).unwrap();
            dir
        };
        let b = snap("models--org--b/snapshots/rev2");
        let a = snap("models--org--a/snapshots/rev1");
        snap("models--org--a/snapshots/rev0");
        snap("other--x/snapshots/rev9");
        snap("models--org--c"); // no snapshots/ dir
        std::fs::write(root.join("models--org--file"), b"x").unwrap();
        assert_eq!(
            hf_snapshot_dirs(&root),
            vec![root.join("models--org--a/snapshots/rev0"), a, b,]
        );
        assert!(hf_snapshot_dirs(&root.join("missing")).is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn load_rejects_non_positive_threads() {
        for load in [
            SherpaEngine::load as fn(&Path, i32) -> Result<SherpaEngine, EngineError>,
            SherpaEngine::load_stt,
            SherpaEngine::load_tts,
            SherpaEngine::load_partial,
        ] {
            let err = load(Path::new("/nonexistent"), 0).err().expect("must fail");
            assert!(matches!(err, EngineError::Model(_)), "{err}");
        }
    }

    #[test]
    fn load_partial_empty_models_dir_is_empty_engine() {
        let root =
            std::env::temp_dir().join(format!("oris-load-partial-empty-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let engine = SherpaEngine::load_partial(&root, 4)
            .expect("both halves absent must degrade to an empty engine");
        assert!(engine.stt.is_none(), "stt half must be None");
        assert!(engine.tts.is_none(), "tts half must be None");
        assert!(engine.streaming.is_none(), "streaming must be None");
        let info = engine.info();
        assert!(!info.stt_available);
        assert!(!info.tts_available);
        assert_eq!(info.stt_sample_rate, 0);
        assert_eq!(info.tts_sample_rate, None);
        let audio = Audio16kMono {
            samples: vec![0.0; 1_600],
        };
        let err = engine
            .transcribe(&audio, &TranscribeOpts::default())
            .expect_err("empty STT half must not transcribe");
        assert!(matches!(err, EngineError::Unsupported(_)), "{err}");
        let err = engine
            .synthesize("hello", "en_US-lessac-medium", &SynthOpts::default())
            .expect_err("empty TTS half must not synthesize");
        assert!(matches!(err, EngineError::Unsupported(_)), "{err}");
        let _ = std::fs::remove_dir_all(&root);
    }
}
