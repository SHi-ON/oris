//! Integration smoke for `NspeechEngine`: both directions through the
//! single `Engine` impl. Ignored by default (CI has no models);
//! run on a host with models via:
//! `ORIS_TEST_MODELS=<models-dir> cargo test -p oris-nspeech --features nspeech --test engine -- --ignored --nocapture`
//! `ORIS_TEST_MODELS` names the models root (assets under
//! `<root>/nspeech/`); `ORIS_MODELS_DIR` is also accepted.
//! `ORIS_TEST_WAV` overrides the STT fixture (default: `jfk.wav`
//! under the models root, else `benches/fixtures/stt/0.wav`).
//! `ORIS_TEST_THREADS` sets the load thread count (default 4).

use std::path::Path;
#[cfg(feature = "nspeech")]
use std::path::PathBuf;
#[cfg(feature = "nspeech")]
use std::time::Instant;

use oris_core::EngineError;
#[cfg(feature = "nspeech")]
use oris_core::{Audio16kMono, Engine, SynthOpts, TranscribeOpts};
use oris_nspeech::NspeechEngine;

#[cfg(feature = "nspeech")]
fn models_root() -> Option<PathBuf> {
    ["ORIS_TEST_MODELS", "ORIS_MODELS_DIR"]
        .iter()
        .find_map(|k| std::env::var(k).ok())
        .map(PathBuf::from)
}

#[cfg(feature = "nspeech")]
fn threads() -> i32 {
    std::env::var("ORIS_TEST_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|t: &i32| *t > 0)
        .unwrap_or(4)
}

#[cfg(feature = "nspeech")]
fn read_wav_16k(path: &Path) -> Audio16kMono {
    let mut reader =
        hound::WavReader::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let spec = reader.spec();
    assert_eq!(spec.sample_rate, 16000, "fixture must be 16 kHz: {path:?}");
    assert_eq!(spec.channels, 1, "fixture must be mono: {path:?}");
    let samples: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Int, 8) => reader
            .samples::<i32>()
            .map(|s| s.expect("sample") as f32 / 128.0)
            .collect(),
        (hound::SampleFormat::Int, 16) => reader
            .samples::<i32>()
            .map(|s| s.expect("sample") as f32 / 32_768.0)
            .collect(),
        (hound::SampleFormat::Int, 24) => reader
            .samples::<i32>()
            .map(|s| s.expect("sample") as f32 / 8_388_608.0)
            .collect(),
        (hound::SampleFormat::Int, 32) => reader
            .samples::<i32>()
            .map(|s| s.expect("sample") as f32 / 2_147_483_648.0)
            .collect(),
        (hound::SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .map(|s| s.expect("sample"))
            .collect(),
        (format, bits) => panic!(
            "unsupported WAV format {format:?} with {bits} bits per sample in {path:?}: \
             only 8/16/24/32-bit integer and 32-bit float WAV are supported \
             (float64 WAV is rejected)"
        ),
    };
    Audio16kMono { samples }
}

#[test]
#[ignore = "requires models: set ORIS_TEST_MODELS and run with --ignored"]
fn nspeech_engine_transcribes_and_synthesizes() {
    #[cfg(not(feature = "nspeech"))]
    {
        // Default-feature build: no upstream models are linked, so
        // load must fail with the feature hint instead of panicking.
        let err = NspeechEngine::load(Path::new("/nonexistent/oris-test-models"), 4)
            .err()
            .expect("must fail without the nspeech feature");
        assert!(
            matches!(err, EngineError::Model(_) | EngineError::Unsupported(_)),
            "{err}"
        );
    }

    #[cfg(feature = "nspeech")]
    {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<NspeechEngine>();

        let Some(root) = models_root() else {
            eprintln!("no models env set; skipping");
            return;
        };
        let load_threads = threads();
        let started = Instant::now();
        let engine = NspeechEngine::load(&root, load_threads)
            .unwrap_or_else(|e| panic!("load from {}: {e}", root.display()));
        eprintln!(
            "SMOKE_LOAD threads={load_threads} load_ms={}",
            started.elapsed().as_millis()
        );

        let info = engine.info();
        assert_eq!(info.stt_sample_rate, 16000);
        assert_eq!(info.tts_sample_rate, Some(24_000));
        assert!(info.streaming_stt);
        assert_eq!(engine.name(), "nspeech");
        assert!(
            engine.voices().iter().any(|v| v.id == "af_heart"),
            "af_heart must be listed"
        );

        // STT half.
        let wav_candidates: Vec<PathBuf> = [
            std::env::var("ORIS_TEST_WAV").ok().map(PathBuf::from),
            Some(root.join("jfk.wav")),
            Some(
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../benches/fixtures/stt/0.wav"),
            ),
        ]
        .into_iter()
        .flatten()
        .collect();
        if let Some(wav) = wav_candidates.iter().find(|p| p.is_file()) {
            let audio = read_wav_16k(wav);
            let duration_s = audio.samples.len() as f64 / 16_000.0;
            let transcript = engine
                .transcribe(&audio, &TranscribeOpts::default())
                .expect("transcribe");
            let rtf = transcript.engine_ms as f64 / 1000.0 / duration_s;
            println!(
                "SMOKE_STT wav={:?} audio_s={duration_s:.2} engine_ms={} rtf={rtf:.3} transcript={:?}",
                wav.file_name().unwrap_or_default(),
                transcript.engine_ms,
                transcript.text
            );
            assert!(
                !transcript.text.trim().is_empty(),
                "transcript must be non-empty"
            );
            if wav
                .file_name()
                .is_some_and(|n| n.to_string_lossy().contains("jfk"))
            {
                assert!(
                    transcript.text.to_lowercase().contains("fellow americans"),
                    "expected JFK transcript, got: {}",
                    transcript.text
                );
            }
        } else {
            eprintln!("no STT wav found (set ORIS_TEST_WAV); skipping STT half");
        }

        // TTS half.
        let err = engine
            .synthesize("hello", "no-such-voice", &SynthOpts::default())
            .expect_err("unknown voice must fail");
        assert!(matches!(err, EngineError::UnknownVoice(_)), "{err}");

        let started = Instant::now();
        let audio = engine
            .synthesize(
                "The quick brown fox jumps over the lazy dog.",
                "af_heart",
                &SynthOpts::default(),
            )
            .expect("synthesize voxline");
        let synth_ms = started.elapsed().as_millis();
        assert_eq!(audio.sample_rate, 24_000);
        let duration_s = audio.samples.len() as f64 / audio.sample_rate as f64;
        let rtf = synth_ms as f64 / 1000.0 / duration_s;
        let peak = audio.samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        eprintln!(
            "SMOKE_TTS samples={} duration_s={duration_s:.3} synth_ms={synth_ms} rtf={rtf:.3} peak={peak:.3}",
            audio.samples.len()
        );
        assert!(
            (0.5..=10.0).contains(&duration_s),
            "duration {duration_s:.3}s outside expected 0.5..=10.0s"
        );
        assert!(peak > 0.01, "synthesized audio must not be silent");
    }
}
