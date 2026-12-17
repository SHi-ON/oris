//! Ignored smoke for `StreamSession`: feed the fixture WAV in
//! 200 ms chunks through VAD segmentation + Moonshine streaming,
//! collect partial/final events, and compare the merged final
//! transcript against the batch `transcribe` transcript.
//!
//! Run on a host with models via:
//! `ORIS_TEST_MODELS=<models-dir> cargo test -p oris-nspeech --features nspeech --test streaming -- --ignored --nocapture`
//! `ORIS_TEST_WAV` overrides the fixture (default: `jfk.wav` under
//! the models root, else `benches/fixtures/stt/0.wav`).
//! `ORIS_TEST_THREADS` sets the load thread count (default 4).
//!
//! Comparison is word-normalized (case/punctuation-insensitive):
//! per-segment streaming finals legitimately differ from batch text
//! in casing/punctuation at segment joins, which word equality is
//! the meaningful check for. Raw equality is printed for evidence.

use std::path::Path;
#[cfg(feature = "nspeech")]
use std::path::PathBuf;
#[cfg(feature = "nspeech")]
use std::time::Instant;

#[cfg(feature = "nspeech")]
use oris_core::{Audio16kMono, Engine, TranscribeOpts};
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
        (hound::SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .map(|s| s.map(|v| (v as f32) / (i16::MAX as f32)))
            .collect::<Result<Vec<f32>, _>>()
            .unwrap(),
        (hound::SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .collect::<Result<Vec<f32>, _>>()
            .unwrap(),
        _ => panic!("unsupported WAV format {spec:?}"),
    };
    Audio16kMono { samples }
}

#[test]
#[ignore = "requires models: set ORIS_TEST_MODELS and run with --ignored"]
fn stream_session_matches_batch_on_jfk() {
    #[cfg(not(feature = "nspeech"))]
    {
        let err = NspeechEngine::load(Path::new("/nonexistent/oris-test-models"), 4)
            .err()
            .expect("must fail without the nspeech feature");
        eprintln!("no-feature load correctly failed: {err}");
    }

    #[cfg(feature = "nspeech")]
    {
        use oris_nspeech::StreamEvent;
        use oris_nspeech::stream::normalized_words;

        let Some(root) = models_root() else {
            eprintln!("no models env set; skipping");
            return;
        };
        let engine = NspeechEngine::load(&root, threads())
            .unwrap_or_else(|e| panic!("load from {}: {e}", root.display()));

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
        let wav = wav_candidates
            .iter()
            .find(|p| p.is_file())
            .unwrap_or_else(|| panic!("no fixture wav found; set ORIS_TEST_WAV"));
        let audio = read_wav_16k(wav);

        let batch = engine
            .transcribe(&audio, &TranscribeOpts::default())
            .expect("batch transcribe");
        eprintln!("BATCH text={:?} engine_ms={}", batch.text, batch.engine_ms);

        let started = Instant::now();
        let mut session = engine.stream_session().expect("stream session");
        eprintln!("SESSION config={:?}", session.config());

        const CHUNK: usize = 3200; // 200 ms at 16 kHz
        let mut finals: Vec<String> = Vec::new();
        let mut partials = 0usize;
        let mut fed = 0usize;
        let mut print_event = |ev: &StreamEvent,
                               fed: usize,
                               finals: &mut Vec<String>,
                               partials: &mut usize| {
            match ev {
                StreamEvent::Partial {
                    text,
                    stable_text,
                    segment_index,
                    start_sec,
                    end_sec,
                } => {
                    *partials += 1;
                    eprintln!(
                        "EVENT at_audio_s={:.2} wall_ms={} partial seg={} [{:.2}-{:.2}] stable={:?} text={:?}",
                        fed as f64 / 16_000.0,
                        started.elapsed().as_millis(),
                        segment_index,
                        start_sec,
                        end_sec,
                        stable_text,
                        text
                    );
                }
                StreamEvent::Final {
                    text,
                    committed_text,
                    segment_index,
                    start_sec,
                    end_sec,
                } => {
                    eprintln!(
                        "EVENT at_audio_s={:.2} wall_ms={} final seg={} [{:.2}-{:.2}] text={:?} committed={:?}",
                        fed as f64 / 16_000.0,
                        started.elapsed().as_millis(),
                        segment_index,
                        start_sec,
                        end_sec,
                        text,
                        committed_text
                    );
                    finals.push(text.clone());
                }
            }
        };

        for chunk in audio.samples.chunks(CHUNK) {
            fed += chunk.len();
            for ev in session.push(chunk).expect("push") {
                print_event(&ev, fed, &mut finals, &mut partials);
            }
        }
        for ev in session.finish().expect("finish") {
            print_event(&ev, fed, &mut finals, &mut partials);
        }
        let wall_ms = started.elapsed().as_millis();
        let audio_s = audio.samples.len() as f64 / 16_000.0;

        let streamed = finals.join(" ");
        let raw_equal = streamed.trim() == batch.text.trim();
        let words_equal = normalized_words(&streamed) == normalized_words(&batch.text);
        let committed_equal =
            normalized_words(session.transcript()) == normalized_words(&batch.text);
        eprintln!(
            "STREAM_SUMMARY wav={:?} audio_s={audio_s:.2} wall_ms={wall_ms} partials={partials} finals={} raw_equal={raw_equal} words_equal={words_equal} committed_equal={committed_equal}",
            wav.file_name().unwrap_or_default(),
            finals.len()
        );
        eprintln!("STREAMED_FINAL text={streamed:?}");
        eprintln!("SESSION_TRANSCRIPT text={:?}", session.transcript());
        eprintln!("BATCH text={:?}", batch.text);

        assert!(
            partials >= 1,
            "expected at least one partial, got {partials}"
        );
        assert!(!finals.is_empty(), "expected at least one final");
        assert!(
            words_equal && committed_equal,
            "streamed final must word-match batch transcript\n streamed: {:?}\n committed: {:?}\n batch: {:?}",
            streamed,
            session.transcript(),
            batch.text
        );
    }
}
