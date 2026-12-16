//! Integration test for the Sherpa STT adapter. Ignored by default (CI has
//! no models); run on a host with models via:
//! `ORIS_TEST_MODELS=<models-dir> cargo test -p oris-sherpa -- --ignored`
//! `ORIS_TEST_MODELS` may point at the models root, a whisper model dir, or
//! a `test_wavs` dir.

use std::path::{Path, PathBuf};

use oris_core::{Audio16kMono, Engine, EngineError, SynthOpts, TranscribeOpts};
use oris_sherpa::SherpaEngine;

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
fn transcribes_fixture_wav() {
    let Ok(env) = std::env::var("ORIS_TEST_MODELS") else {
        eprintln!("ORIS_TEST_MODELS unset; skipping");
        return;
    };
    let root = PathBuf::from(env);
    let wav_candidates = [
        root.join("test_wavs/0.wav"),
        root.join("sherpa-onnx-whisper-tiny.en/test_wavs/0.wav"),
        root.join("sherpa-whisper-tiny-en/test_wavs/0.wav"),
        root.parent().map(|p| p.join("0.wav")).unwrap_or_default(),
    ];
    let wav = wav_candidates
        .iter()
        .find(|p| p.is_file())
        .unwrap_or_else(|| {
            panic!(
                "0.wav not found under {}; tried: {:?}",
                root.display(),
                wav_candidates
            )
        });

    // `load_stt` accepts the models root or a whisper dir directly; if
    // the env points at test_wavs, its parent's parent is the whisper dir.
    let engine = SherpaEngine::load_stt(&root, 4)
        .or_else(|_| {
            root.parent()
                .and_then(|p| p.parent())
                .map(|p| SherpaEngine::load_stt(p, 4))
                .unwrap_or_else(|| Err(EngineError::Model("no parent".into())))
        })
        .expect("load whisper-tiny.en");

    let audio = read_wav_16k(wav);
    let transcript = engine
        .transcribe(&audio, &TranscribeOpts::default())
        .expect("transcribe");
    println!(
        "transcript ({:?}, {} ms): {}",
        wav, transcript.engine_ms, transcript.text
    );
    assert!(!transcript.text.is_empty(), "empty transcript");
    assert!(
        transcript.text.to_lowercase().contains("nightfall"),
        "expected modal transcript (contains 'nightfall'), got: {}",
        transcript.text
    );
    assert!(transcript.engine_ms > 0);

    // STT-only load: synthesize must be an honest Unsupported (no TTS
    // model loaded), not a stub result. The both-directions path is
    // covered by tests/engine.rs.
    let err = engine
        .synthesize("hello", "af_bella", &SynthOpts::default())
        .expect_err("synthesize must fail without a TTS model");
    assert!(matches!(err, EngineError::Unsupported(_)), "{err}");

    assert!(engine.voices().is_empty());
    let info = engine.info();
    assert_eq!(info.stt_sample_rate, 16000);
    assert_eq!(info.tts_sample_rate, None);
    assert!(!info.streaming_stt);
}
