//! Integration smoke for the unified SherpaEngine: STT and TTS through
//! the single `Engine` impl. Ignored by default (CI has no models);
//! run on a host with models via:
//! `ORIS_TEST_MODELS=<models-dir> cargo test -p oris-sherpa --test engine -- --ignored`
//! `ORIS_SMOKE_TTS_MODELS_DIR` (or `ORIS_MODELS_DIR`) is also accepted
//! as the models root.

use std::path::{Path, PathBuf};

use oris_core::{Audio16kMono, Engine, EngineError, SynthOpts, TranscribeOpts};
use oris_sherpa::SherpaEngine;

fn models_root() -> Option<PathBuf> {
    [
        "ORIS_TEST_MODELS",
        "ORIS_SMOKE_TTS_MODELS_DIR",
        "ORIS_MODELS_DIR",
    ]
    .iter()
    .find_map(|k| std::env::var(k).ok())
    .map(PathBuf::from)
}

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
fn unified_engine_transcribes_and_synthesizes() {
    let Some(root) = models_root() else {
        eprintln!("no models env set; skipping");
        return;
    };
    let engine = SherpaEngine::load(&root, 4)
        .unwrap_or_else(|e| panic!("load both halves from {}: {e}", root.display()));

    let info = engine.info();
    assert_eq!(info.stt_sample_rate, 16000);
    assert_eq!(info.tts_sample_rate, Some(24_000));
    assert!(!info.streaming_stt);
    assert!(
        engine.voices().iter().any(|v| v.id == "af_bella"),
        "af_bella must be listed"
    );

    // STT half.
    let wav_candidates = [
        root.join("test_wavs/0.wav"),
        root.join("sherpa-onnx-whisper-tiny.en/test_wavs/0.wav"),
        root.join("sherpa-whisper-tiny-en/test_wavs/0.wav"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../benches/fixtures/stt/0.wav"),
    ];
    if let Some(wav) = wav_candidates.iter().find(|p| p.is_file()) {
        let transcript = engine
            .transcribe(&read_wav_16k(wav), &TranscribeOpts::default())
            .expect("transcribe");
        println!(
            "transcript ({:?}, {} ms): {}",
            wav, transcript.engine_ms, transcript.text
        );
        assert!(
            transcript.text.to_lowercase().contains("nightfall"),
            "expected modal transcript containing 'nightfall', got: {}",
            transcript.text
        );
    } else {
        eprintln!(
            "0.wav not found under {}; skipping STT half",
            root.display()
        );
    }

    // TTS half.
    let err = engine
        .synthesize("hello", "no-such-voice", &SynthOpts::default())
        .expect_err("unknown voice must fail");
    assert!(matches!(err, EngineError::UnknownVoice(_)), "{err}");

    let audio = engine
        .synthesize(
            "The quick brown fox jumps over the lazy dog.",
            "af_bella",
            &SynthOpts::default(),
        )
        .expect("synthesize voxline");
    assert_eq!(audio.sample_rate, 24_000);
    let duration_s = audio.samples.len() as f64 / audio.sample_rate as f64;
    eprintln!(
        "SMOKE_TTS samples={} duration_s={duration_s:.3}",
        audio.samples.len()
    );
    assert!(
        (1.5..=5.0).contains(&duration_s),
        "duration {duration_s:.3}s outside expected 1.5..=5.0s"
    );
}
