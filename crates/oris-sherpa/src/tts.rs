//! Sherpa TTS adapter: Kokoro int8 (en) via sherpa-onnx, lexicon path.
//!
//! Expected models layout under `models_dir` (registry names in
//! parentheses):
//!
//! - `sherpa-kokoro-int8-en/` (`sherpa-kokoro-int8-en`): `model.int8.onnx`,
//!   `voices.bin`, `tokens.txt`. The upstream extracted dir
//!   name `kokoro-int8-en-v0_19/` is also accepted, as is `models_dir`
//!   itself when it directly contains those files.
//! - `lexicon-en-us.txt` (`sherpa-lexicon-en-us`): either inside the
//!   Kokoro dir or at `models_dir` root. Required — sherpa-onnx 2.0.4
//!   uses the lexicon config path (`data_dir` is deprecated/ignored).
//!
//! Voice ids: the sherpa-onnx crate exposes only `num_speakers()`, not
//! speaker names, so ids use the pinned Kokoro v0.19 en speaker table
//! proven in testing (`af_bella` = sid 1, 24 kHz, 11 speakers)
//! for sids 0..=10, and stable generated ids `voice-<sid>` beyond
//! that. `voice-<sid>` is also accepted as an alias for any sid in
//! `synthesize`, as are OpenAI-style voice names (`alloy`, `echo`,
//! `fable`, `onyx`, `nova`, `shimmer`, `af_alloy`) mapped to
//! canonical voices (see `OPENAI_ALIASES`); the voices list stays
//! canonical-only. Unknown voices return
//! [`EngineError::UnknownVoice`] listing canonical voices and aliases.
//!
//! This is the TTS half only: `transcribe` returns
//! [`EngineError::Unsupported`]. The integrated
//! [`crate::SherpaEngine`] delegates synthesis here.
//! Repeated synthesis is not bit-deterministic (proven in testing), so
//! callers must not rely on byte-identical output.

use std::path::{Path, PathBuf};

use oris_core::{
    Audio16kMono, Engine, EngineError, EngineInfo, OPENAI_VOICE_ALIASES, SynthAudio, SynthOpts,
    TranscribeOpts, Transcript, VoiceInfo,
};
use sherpa_onnx::{
    GenerationConfig, OfflineTts, OfflineTtsConfig, OfflineTtsKokoroModelConfig,
    OfflineTtsModelConfig,
};

/// Kokoro v0.19 en speaker table (sid order), proven in testing.
const KNOWN_VOICES: [&str; 11] = [
    "af",
    "af_bella",
    "af_nicole",
    "af_sarah",
    "af_sky",
    "am_adam",
    "am_michael",
    "bf_emma",
    "bf_isabella",
    "bm_george",
    "bm_lewis",
];

/// Kokoro dir candidates under `models_dir`, in preference order.
const KOKORO_DIR_CANDIDATES: [&str; 4] = [
    "sherpa-kokoro-int8-en",
    "kokoro-int8-en-v0_19",
    "kokoro-int8-en",
    "sherpa-kokoro-int8-en-v0_19",
];

/// OpenAI-style aliases mapped to canonical Kokoro v0.19 voices.
/// `alloy`/`af_alloy` are handled dynamically in
/// [`openai_alias_canonical`]; the rest use this fixed table
/// (gender/region closest matches in the 11-voice list):
/// echo (US male) -> am_michael, fable (British) -> bm_george,
/// onyx (deep US male) -> am_adam, nova (US female) -> af_sarah,
/// shimmer (US female) -> af_sky.
const OPENAI_ALIASES: [(&str, &str); 5] = [
    ("echo", "am_michael"),
    ("fable", "bm_george"),
    ("onyx", "am_adam"),
    ("nova", "af_sarah"),
    ("shimmer", "af_sky"),
];

const KOKORO_FILES: [&str; 3] = ["model.int8.onnx", "voices.bin", "tokens.txt"];
const LEXICON_FILE: &str = "lexicon-en-us.txt";

/// TTS-only Sherpa engine (Kokoro int8). One instance is created at
/// startup and shared; `OfflineTts` is `Send + Sync` and each request
/// generates independently (proven under concurrency in testing).
pub struct SherpaTts {
    tts: OfflineTts,
    num_speakers: i32,
    sample_rate: u32,
}

impl SherpaTts {
    /// Whether a complete Kokoro set (model files plus lexicon)
    /// resolves under `models_dir`. A complete-but-corrupt set
    /// reports `true` so [`SherpaTts::load`] failures stay hard
    /// errors; missing files (including a missing lexicon) report
    /// `false`.
    pub fn model_present(models_dir: &Path) -> bool {
        resolve_kokoro(models_dir).is_ok()
    }

    /// Load Kokoro int8 from `models_dir` (see module docs for the
    /// expected layout). `threads` is sherpa's explicit `num_threads`
    /// and must be positive.
    pub fn load(models_dir: &Path, threads: i32) -> Result<Self, EngineError> {
        if threads <= 0 {
            return Err(EngineError::Model(format!(
                "threads must be positive, got {threads}"
            )));
        }
        let (kokoro_dir, lexicon) = resolve_kokoro(models_dir)?;
        let p = |name: &str| -> Result<String, EngineError> { path_str(&kokoro_dir.join(name)) };
        let config = OfflineTtsConfig {
            model: OfflineTtsModelConfig {
                kokoro: OfflineTtsKokoroModelConfig {
                    model: Some(p("model.int8.onnx")?),
                    voices: Some(p("voices.bin")?),
                    tokens: Some(p("tokens.txt")?),
                    lexicon: Some(path_str(&lexicon)?),
                    length_scale: 1.0,
                    ..Default::default()
                },
                num_threads: threads,
                ..Default::default()
            },
            ..Default::default()
        };
        let tts = OfflineTts::create(&config).ok_or_else(|| {
            EngineError::Model(format!(
                "failed to create sherpa Kokoro TTS from {} (lexicon {}); \
                 run `oris models download sherpa-kokoro-int8-en sherpa-lexicon-en-us`",
                kokoro_dir.display(),
                lexicon.display()
            ))
        })?;
        let num_speakers = tts.num_speakers();
        if num_speakers <= 0 {
            return Err(EngineError::Model(format!(
                "Kokoro model at {} reports {num_speakers} speakers",
                kokoro_dir.display()
            )));
        }
        let sample_rate = u32::try_from(tts.sample_rate()).map_err(|_| {
            EngineError::Model(format!(
                "Kokoro model reports invalid sample rate {}",
                tts.sample_rate()
            ))
        })?;
        Ok(Self {
            tts,
            num_speakers,
            sample_rate,
        })
    }
}

impl Engine for SherpaTts {
    fn name(&self) -> &str {
        "sherpa"
    }

    fn info(&self) -> EngineInfo {
        EngineInfo {
            stt_sample_rate: 16_000,
            tts_sample_rate: Some(self.sample_rate),
            streaming_stt: false,
            stt_available: false,
            tts_available: true,
        }
    }

    fn voices(&self) -> Vec<VoiceInfo> {
        voice_infos(self.num_speakers)
    }

    fn transcribe(
        &self,
        _audio: &Audio16kMono,
        _opts: &TranscribeOpts,
    ) -> Result<Transcript, EngineError> {
        Err(EngineError::Unsupported(
            "SherpaTts is TTS-only; use the Sherpa STT adapter for transcription".into(),
        ))
    }

    fn synthesize(
        &self,
        text: &str,
        voice: &str,
        opts: &SynthOpts,
    ) -> Result<SynthAudio, EngineError> {
        if text.trim().is_empty() {
            return Err(EngineError::Inference("empty text".into()));
        }
        if !opts.speed.is_finite() || opts.speed <= 0.0 {
            return Err(EngineError::Inference(format!(
                "invalid speed {}: must be finite and positive",
                opts.speed
            )));
        }
        let sid = voice_id_to_sid(voice, self.num_speakers)?;
        let gen_config = GenerationConfig {
            sid,
            speed: opts.speed,
            ..Default::default()
        };
        let audio = self
            .tts
            .generate_with_config(
                text,
                &gen_config,
                Some(|_samples: &[f32], _progress: f32| true),
            )
            .ok_or_else(|| {
                EngineError::Inference(format!(
                    "Kokoro generation returned None for voice {voice:?}"
                ))
            })?;
        let sample_rate = u32::try_from(audio.sample_rate()).map_err(|_| {
            EngineError::Inference(format!(
                "Kokoro returned invalid sample rate {}",
                audio.sample_rate()
            ))
        })?;
        let samples = audio.samples().to_vec();
        if samples.is_empty() {
            return Err(EngineError::Inference(
                "Kokoro generation produced no samples".into(),
            ));
        }
        Ok(SynthAudio {
            samples,
            sample_rate,
        })
    }
}

/// Locate the Kokoro model dir and lexicon under `models_dir`.
fn resolve_kokoro(models_dir: &Path) -> Result<(PathBuf, PathBuf), EngineError> {
    let mut candidates: Vec<PathBuf> = vec![models_dir.to_path_buf()];
    candidates.extend(KOKORO_DIR_CANDIDATES.iter().map(|d| models_dir.join(d)));
    // Hugging Face hub cache snapshots (models--*/snapshots/*/).
    candidates.extend(crate::engine::hf_snapshot_dirs(models_dir));

    let mut lexicon_error: Option<EngineError> = None;
    for dir in &candidates {
        if !KOKORO_FILES.iter().all(|f| dir.join(f).is_file()) {
            continue;
        }
        let mut lexicon_candidates = vec![
            dir.join(LEXICON_FILE),
            models_dir.join(LEXICON_FILE),
            models_dir.join("sherpa-lexicon-en-us").join(LEXICON_FILE),
            models_dir.join("sherpa-lexicon-en-us"),
        ];
        lexicon_candidates.extend(
            crate::engine::hf_snapshot_dirs(models_dir)
                .iter()
                .map(|d| d.join(LEXICON_FILE)),
        );
        if let Some(lexicon) = lexicon_candidates.iter().find(|p| p.is_file()) {
            return Ok((dir.clone(), lexicon.clone()));
        }
        // A later candidate may still have its lexicon alongside it:
        // record this miss and keep looking.
        if lexicon_error.is_none() {
            lexicon_error = Some(EngineError::Model(format!(
                "Kokoro model found at {} but lexicon {LEXICON_FILE} is missing \
                 (expected inside the Kokoro dir or at {}); \
                 run `oris models download sherpa-lexicon-en-us`",
                dir.display(),
                models_dir.display()
            )));
        }
    }

    if let Some(err) = lexicon_error {
        return Err(err);
    }

    Err(EngineError::Model(format!(
        "no Kokoro int8 model under {} (expected sherpa-kokoro-int8-en/ with {}) \
         plus {LEXICON_FILE} (registry sherpa-lexicon-en-us); \
         run `oris models download sherpa-kokoro-int8-en sherpa-lexicon-en-us`",
        models_dir.display(),
        KOKORO_FILES.join(", ")
    )))
}

fn path_str(path: &Path) -> Result<String, EngineError> {
    path.to_str()
        .map(str::to_string)
        .ok_or_else(|| EngineError::Model(format!("non-UTF8 path: {}", path.display())))
}

/// Voice list for `num_speakers` speakers: pinned v0.19 names for
/// sids 0..=10, generated `voice-<sid>` ids beyond that.
fn voice_infos(num_speakers: i32) -> Vec<VoiceInfo> {
    (0..num_speakers.max(0))
        .map(|sid| {
            let id = KNOWN_VOICES
                .get(sid as usize)
                .map_or_else(|| format!("voice-{sid}"), |name| (*name).to_string());
            VoiceInfo {
                name: id.clone(),
                id,
            }
        })
        .collect()
}

/// Canonical voice for an OpenAI-style alias, if `voice` is one
/// (`alloy`/`af_alloy` -> `af_alloy` when the model offers it, else
/// the first `af_*` voice in range).
fn openai_alias_canonical(voice: &str, num_speakers: i32) -> Option<String> {
    if matches!(voice, "alloy" | "af_alloy") {
        let infos = voice_infos(num_speakers);
        return infos
            .iter()
            .find(|v| v.id == "af_alloy")
            .or_else(|| infos.iter().find(|v| v.id.starts_with("af_")))
            .map(|v| v.id.clone());
    }
    OPENAI_ALIASES
        .iter()
        .find(|(alias, _)| *alias == voice)
        .map(|(_, canonical)| (*canonical).to_string())
}

/// Map a voice id to a sherpa speaker id. Accepts the pinned v0.19
/// names, `voice-<sid>` for any sid in range, and OpenAI-style
/// aliases ([`OPENAI_VOICE_ALIASES`]) resolved via
/// [`openai_alias_canonical`].
fn voice_id_to_sid(voice: &str, num_speakers: i32) -> Result<i32, EngineError> {
    let unknown = || {
        EngineError::UnknownVoice(format!(
            "{voice:?}; available: {}; OpenAI voice aliases also accepted: {} \
             (mapped to a canonical voice)",
            voice_infos(num_speakers)
                .iter()
                .map(|v| v.id.as_str())
                .collect::<Vec<_>>()
                .join(", "),
            OPENAI_VOICE_ALIASES.join(", ")
        ))
    };
    let canonical;
    let voice = match openai_alias_canonical(voice, num_speakers) {
        Some(mapped) => {
            canonical = mapped;
            canonical.as_str()
        }
        None => voice,
    };
    if let Some(rest) = voice.strip_prefix("voice-") {
        return match rest.parse::<i32>() {
            Ok(sid) if (0..num_speakers).contains(&sid) => Ok(sid),
            _ => Err(unknown()),
        };
    }
    match KNOWN_VOICES.iter().position(|name| *name == voice) {
        Some(sid) if (sid as i32) < num_speakers => Ok(sid as i32),
        _ => Err(unknown()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_kokoro_finds_hf_snapshots_for_model_and_lexicon() {
        let root = std::env::temp_dir().join(format!("oris-tts-hf-resolve-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let kokoro_snap = root.join("models--hexgrad--Kokoro-82M/snapshots/def456");
        let lexicon_snap = root.join("models--org--lexicon/snapshots/lexrev");
        std::fs::create_dir_all(&kokoro_snap).unwrap();
        std::fs::create_dir_all(&lexicon_snap).unwrap();
        for f in KOKORO_FILES {
            std::fs::write(kokoro_snap.join(f), b"x").unwrap();
        }
        std::fs::write(lexicon_snap.join(LEXICON_FILE), b"x").unwrap();
        let (dir, lexicon) = resolve_kokoro(&root).expect("HF snapshot model + lexicon resolve");
        assert_eq!(dir, kokoro_snap);
        assert_eq!(lexicon, lexicon_snap.join(LEXICON_FILE));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn resolve_kokoro_skips_dir_without_lexicon_to_later_candidate() {
        let root = std::env::temp_dir().join(format!("oris-tts-resolve-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let write_kokoro = |dir: &Path, with_lexicon: bool| {
            std::fs::create_dir_all(dir).unwrap();
            for f in KOKORO_FILES {
                std::fs::write(dir.join(f), b"x").unwrap();
            }
            if with_lexicon {
                std::fs::write(dir.join(LEXICON_FILE), b"x").unwrap();
            }
        };
        // First candidate with model files has no lexicon anywhere;
        // a later candidate carries its own lexicon and must win.
        write_kokoro(&root.join("sherpa-kokoro-int8-en"), false);
        write_kokoro(&root.join("kokoro-int8-en-v0_19"), true);
        let (dir, lexicon) = resolve_kokoro(&root).expect("later candidate with lexicon resolves");
        assert_eq!(dir, root.join("kokoro-int8-en-v0_19"));
        assert_eq!(
            lexicon,
            root.join("kokoro-int8-en-v0_19").join(LEXICON_FILE)
        );

        // With no lexicon beside any candidate, the recorded
        // missing-lexicon error (not the generic no-model one) wins.
        let root2 = std::env::temp_dir().join(format!("oris-tts-resolve2-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root2);
        write_kokoro(&root2.join("kokoro-int8-en-v0_19"), false);
        let Err(err) = resolve_kokoro(&root2) else {
            panic!("missing lexicon must fail");
        };
        match err {
            EngineError::Model(msg) => {
                assert!(
                    msg.contains("lexicon"),
                    "missing-lexicon error expected: {msg}"
                );
                assert!(
                    msg.contains("sherpa-lexicon-en-us"),
                    "download hint expected: {msg}"
                );
            }
            other => panic!("expected Model error, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&root2);
    }

    #[test]
    fn load_missing_models_errors_with_layout_hint() {
        let dir =
            std::env::temp_dir().join(format!("oris-tts-missing-models-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let Err(err) = SherpaTts::load(&dir, 4) else {
            panic!("load from missing dir must fail");
        };
        match err {
            EngineError::Model(msg) => {
                assert!(msg.contains("sherpa-kokoro-int8-en"), "hint missing: {msg}");
                assert!(msg.contains("lexicon-en-us.txt"), "hint missing: {msg}");
            }
            other => panic!("expected Model error, got {other:?}"),
        }
    }

    #[test]
    fn load_rejects_non_positive_threads() {
        let Err(err) = SherpaTts::load(Path::new("/nonexistent"), 0) else {
            panic!("zero threads must fail");
        };
        assert!(matches!(err, EngineError::Model(_)), "got {err:?}");
    }

    #[test]
    fn voice_id_resolution() {
        assert_eq!(voice_id_to_sid("af_bella", 11).unwrap(), 1);
        assert_eq!(voice_id_to_sid("af", 11).unwrap(), 0);
        assert_eq!(voice_id_to_sid("bm_lewis", 11).unwrap(), 10);
        assert_eq!(voice_id_to_sid("voice-1", 11).unwrap(), 1);
        assert_eq!(voice_id_to_sid("voice-10", 11).unwrap(), 10);
        for bad in ["no-such-voice", "voice-11", "voice--1", "voice-x", ""] {
            let err = voice_id_to_sid(bad, 11)
                .err()
                .unwrap_or_else(|| panic!("{bad:?} must be unknown"));
            assert!(
                matches!(err, EngineError::UnknownVoice(_)),
                "{bad:?}: got {err:?}"
            );
        }
        // Known name beyond the model's speaker count is still unknown.
        let err = voice_id_to_sid("af_bella", 1).unwrap_err();
        assert!(matches!(err, EngineError::UnknownVoice(_)), "got {err:?}");
    }

    #[test]
    fn openai_aliases_resolve_to_canonical_sids() {
        // af_alloy is absent from the v0.19 list, so alloy/af_alloy
        // take the first af_* voice (af_bella, sid 1).
        assert_eq!(voice_id_to_sid("alloy", 11).unwrap(), 1);
        assert_eq!(voice_id_to_sid("af_alloy", 11).unwrap(), 1);
        assert_eq!(voice_id_to_sid("echo", 11).unwrap(), 6); // am_michael
        assert_eq!(voice_id_to_sid("fable", 11).unwrap(), 9); // bm_george
        assert_eq!(voice_id_to_sid("onyx", 11).unwrap(), 5); // am_adam
        assert_eq!(voice_id_to_sid("nova", 11).unwrap(), 3); // af_sarah
        assert_eq!(voice_id_to_sid("shimmer", 11).unwrap(), 4); // af_sky
        // Alias whose canonical target is out of range stays unknown,
        // and the error names canonical voices plus the aliases.
        let err = voice_id_to_sid("echo", 2).unwrap_err();
        let EngineError::UnknownVoice(msg) = &err else {
            panic!("expected UnknownVoice, got {err:?}");
        };
        assert!(msg.contains("available:"), "{msg}");
        assert!(msg.contains("alloy"), "{msg}");
        assert!(msg.contains("af_alloy"), "{msg}");
        let err = voice_id_to_sid("no-such-voice", 11).unwrap_err();
        let EngineError::UnknownVoice(msg) = &err else {
            panic!("expected UnknownVoice, got {err:?}");
        };
        assert!(msg.contains("af_bella"), "{msg}");
        assert!(msg.contains("shimmer"), "{msg}");
    }

    #[test]
    fn voice_list_scheme() {
        let voices = voice_infos(11);
        assert_eq!(voices.len(), 11);
        assert_eq!(voices[0].id, "af");
        assert_eq!(voices[1].id, "af_bella");
        assert_eq!(voices[10].id, "bm_lewis");
        let voices = voice_infos(13);
        assert_eq!(voices[11].id, "voice-11");
        assert_eq!(voices[12].id, "voice-12");
    }

    /// Smoke test, env-gated like the STT smoke: set
    /// `ORIS_SMOKE_TTS_MODELS_DIR` (or `ORIS_MODELS_DIR`) to a models
    /// dir containing the Kokoro int8 layout, run with `--ignored`.
    /// Synthesizes the voxline, writes a WAV to
    /// `ORIS_SMOKE_TTS_OUT` (default: temp dir) for external checks.
    /// Output is not bit-deterministic (proven in testing), so only loose
    /// duration/nonzero assertions are made.
    #[test]
    #[ignore = "needs Kokoro models; set ORIS_SMOKE_TTS_MODELS_DIR"]
    fn smoke_synthesize_voxline() {
        let models_dir = std::env::var("ORIS_SMOKE_TTS_MODELS_DIR")
            .or_else(|_| std::env::var("ORIS_MODELS_DIR"));
        let Ok(models_dir) = models_dir else {
            eprintln!("skipping smoke: ORIS_SMOKE_TTS_MODELS_DIR not set");
            return;
        };
        let tts = SherpaTts::load(Path::new(&models_dir), 4).expect("load Kokoro");
        assert_eq!(tts.info().tts_sample_rate, Some(24_000));
        assert!(
            tts.voices().iter().any(|v| v.id == "af_bella"),
            "af_bella must be listed"
        );

        let err = tts
            .synthesize("hello", "no-such-voice", &SynthOpts { speed: 1.0 })
            .expect_err("unknown voice must fail");
        assert!(matches!(err, EngineError::UnknownVoice(_)), "got {err:?}");

        let err = tts
            .transcribe(
                &Audio16kMono { samples: vec![] },
                &TranscribeOpts { language: None },
            )
            .expect_err("transcribe on TTS-only adapter must fail");
        assert!(matches!(err, EngineError::Unsupported(_)), "got {err:?}");

        let audio = tts
            .synthesize(
                "The quick brown fox jumps over the lazy dog.",
                "af_bella",
                &SynthOpts { speed: 1.0 },
            )
            .expect("synthesize voxline");
        assert_eq!(audio.sample_rate, 24_000);
        let duration_s = audio.samples.len() as f64 / audio.sample_rate as f64;
        let nonzero = audio.samples.iter().filter(|s| **s != 0.0).count();
        eprintln!(
            "SMOKE_TTS samples={} sample_rate={} duration_s={duration_s:.3} nonzero={nonzero}",
            audio.samples.len(),
            audio.sample_rate
        );
        assert!(
            (1.5..=5.0).contains(&duration_s),
            "duration {duration_s:.3}s outside expected 1.5..=5.0s"
        );
        assert!(
            nonzero * 2 > audio.samples.len(),
            "expected mostly nonzero samples, got {nonzero}/{}",
            audio.samples.len()
        );

        let out = std::env::var_os("ORIS_SMOKE_TTS_OUT")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("oris-tts-smoke.wav"));
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: audio.sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(&out, spec).expect("create WAV");
        for s in &audio.samples {
            writer
                .write_sample((s.clamp(-1.0, 1.0) * 32_767.0) as i16)
                .expect("write WAV sample");
        }
        writer.finalize().expect("finalize WAV");
        eprintln!(
            "SMOKE_TTS_WAV path={} duration_s={duration_s:.3}",
            out.display()
        );
    }

    /// Chunked-synthesis smoke, same env gate: the voxline plus a
    /// decimal/abbreviation sentence through
    /// [`Engine::synthesize_chunked`]. Asserts the splitter yields
    /// two chunks and the concatenation is sane-duration, mostly
    /// nonzero 24 kHz audio. No bit-equality with one-shot output is
    /// asserted: sherpa output is not bit-deterministic and
    /// per-chunk calls reset prosody at boundaries.
    #[test]
    #[ignore = "needs Kokoro models; set ORIS_SMOKE_TTS_MODELS_DIR"]
    fn smoke_synthesize_chunked_voxline() {
        let models_dir = std::env::var("ORIS_SMOKE_TTS_MODELS_DIR")
            .or_else(|_| std::env::var("ORIS_MODELS_DIR"));
        let Ok(models_dir) = models_dir else {
            eprintln!("skipping smoke: ORIS_SMOKE_TTS_MODELS_DIR not set");
            return;
        };
        let tts = SherpaTts::load(Path::new(&models_dir), 4).expect("load Kokoro");
        let text = "The quick brown fox jumps over the lazy dog. \
                    Dr. Smith paid 3.50 dollars for it.";
        let chunks = tts
            .synthesize_chunked(text, "af_bella", &SynthOpts { speed: 1.0 })
            .expect("chunked synthesize");
        assert_eq!(chunks.len(), 2, "expected one chunk per sentence");
        assert!(chunks.iter().all(|c| c.sample_rate == 24_000));
        let total: usize = chunks.iter().map(|c| c.samples.len()).sum();
        let nonzero: usize = chunks
            .iter()
            .flat_map(|c| c.samples.iter())
            .filter(|s| **s != 0.0)
            .count();
        let duration_s = total as f64 / 24_000.0;
        eprintln!(
            "SMOKE_TTS_CHUNKED chunks={} samples={total} duration_s={duration_s:.3} nonzero={nonzero}",
            chunks.len()
        );
        assert!(
            (2.0..=10.0).contains(&duration_s),
            "duration {duration_s:.3}s outside expected 2.0..=10.0s"
        );
        assert!(
            nonzero * 2 > total,
            "expected mostly nonzero samples, got {nonzero}/{total}"
        );
    }
}
