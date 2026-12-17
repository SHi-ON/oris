//! Ignored G1 smoke for the sherpa streaming Zipformer session: feed
//! the STT fixture WAV in 200 ms chunks through a streaming session,
//! join the `Final` texts, and word-compare against the batch
//! whisper-tiny.en transcript of the same audio.
//!
//! Run on a host with models via:
//! `ORIS_TEST_STREAMING_MODEL_DIR=<extracted 20M dir or models root> ORIS_TEST_MODELS=<whisper models root> cargo test -p oris-sherpa --test streaming -- --ignored --nocapture`
//! `ORIS_TEST_WAV` overrides the fixture (default: `test_wavs/0.wav`
//! under the streaming model dir, else `benches/fixtures/stt/0.wav`).
//! `ORIS_TEST_THREADS` sets the load thread count (default 4).
//!
//! Comparison is word-normalized (case/punctuation-insensitive):
//! streaming finals legitimately differ from batch text in casing or
//! punctuation, which word equality is the meaningful check for.
//!
//! Known gap measured on VVPS with the registered 20M int8 model
//! (2026-12-17): the streamed final drops the leading words
//! "After early nightfall" and renders the last word as "BRAFFLELS"
//! against batch "brothels" (the trailing "S" is restored by the
//! `finish` flush pad; the mid-word garble and leading drop are
//! 20M-model behavior). With the 2023-06-26 model the same fixture
//! reaches word-normalized parity with batch. The smoke therefore
//! asserts the stable body words and prints the word diff.

use std::path::{Path, PathBuf};

use oris_core::{
    Audio16kMono, Engine, StreamEvent, StreamSttOpts, StreamingSttSession, TranscribeOpts,
};
use oris_sherpa::{SherpaStreamingStt, SherpaStt};

fn threads() -> i32 {
    std::env::var("ORIS_TEST_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|t: &i32| *t > 0)
        .unwrap_or(4)
}

fn read_wav_16k(path: &Path) -> Audio16kMono {
    let mut reader =
        hound::WavReader::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let spec = reader.spec();
    assert_eq!(spec.sample_rate, 16000, "fixture must be 16 kHz: {path:?}");
    assert_eq!(spec.channels, 1, "fixture must be mono: {path:?}");
    let samples: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Int, 16) => reader
            .samples::<i32>()
            .map(|s| s.expect("sample") as f32 / 32_768.0)
            .collect(),
        (hound::SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .map(|s| s.expect("sample"))
            .collect(),
        (format, bits) => {
            panic!("unsupported WAV format {format:?} with {bits} bits per sample in {path:?}")
        }
    };
    Audio16kMono { samples }
}

fn normalized_words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { ' ' })
        .collect::<String>()
        .split_whitespace()
        .map(str::to_string)
        .collect()
}

fn fixture_wav(streaming_dir: &Path) -> PathBuf {
    let candidates = [
        std::env::var("ORIS_TEST_WAV").ok().map(PathBuf::from),
        Some(streaming_dir.join("test_wavs/0.wav")),
        Some(
            streaming_dir.join("sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/test_wavs/0.wav"),
        ),
        Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../benches/fixtures/stt/0.wav")),
    ];
    candidates
        .into_iter()
        .flatten()
        .find(|p| p.is_file())
        .unwrap_or_else(|| panic!("0.wav not found; set ORIS_TEST_WAV"))
}

#[test]
#[ignore = "requires models: set ORIS_TEST_STREAMING_MODEL_DIR and ORIS_TEST_MODELS, run with --ignored"]
fn streaming_session_transcribes_fixture_body_against_batch() {
    let (Ok(streaming_env), Ok(models_env)) = (
        std::env::var("ORIS_TEST_STREAMING_MODEL_DIR"),
        std::env::var("ORIS_TEST_MODELS"),
    ) else {
        eprintln!("ORIS_TEST_STREAMING_MODEL_DIR/ORIS_TEST_MODELS unset; skipping");
        return;
    };
    let streaming_dir = PathBuf::from(streaming_env);
    let whisper_root = PathBuf::from(models_env);
    let wav = fixture_wav(&streaming_dir);
    let audio = read_wav_16k(&wav);
    eprintln!(
        "FIXTURE {} ({} samples, {:.2} s)",
        wav.display(),
        audio.samples.len(),
        audio.samples.len() as f64 / 16_000.0
    );

    let batch_engine = SherpaStt::load(&whisper_root, threads()).expect("load whisper batch");
    let batch = batch_engine
        .transcribe(&audio, &TranscribeOpts::default())
        .expect("batch transcribe");
    eprintln!("BATCH text={:?} engine_ms={}", batch.text, batch.engine_ms);

    let streaming =
        SherpaStreamingStt::load(&streaming_dir, threads()).expect("load streaming Zipformer");
    let mut session = streaming
        .start_session(&StreamSttOpts::default())
        .expect("start streaming session");

    const CHUNK: usize = 3200;
    let mut finals: Vec<String> = Vec::new();
    let mut partials = 0usize;
    let collect = |events: &[StreamEvent], finals: &mut Vec<String>, partials: &mut usize| {
        for event in events {
            match event {
                StreamEvent::Final {
                    text,
                    segment,
                    start_ms,
                    end_ms,
                } => {
                    eprintln!("FINAL segment={segment} [{start_ms}-{end_ms} ms] {text:?}");
                    finals.push(text.clone());
                }
                StreamEvent::Partial { text, .. } => {
                    *partials += 1;
                    eprintln!("PARTIAL {text:?}");
                }
            }
        }
    };
    for chunk in audio.samples.chunks(CHUNK) {
        let events = session.push(chunk).expect("push chunk");
        collect(&events, &mut finals, &mut partials);
    }
    let tail = session.finish().expect("finish session");
    collect(&tail, &mut finals, &mut partials);

    let streamed_text = finals.join(" ");
    eprintln!(
        "STREAMED finals={} partials={partials} joined={streamed_text:?}",
        finals.len()
    );
    let batch_words = normalized_words(&batch.text);
    let streamed_words = normalized_words(&streamed_text);
    eprintln!("BATCH_WORDS {batch_words:?}");
    eprintln!("STREAMED_WORDS {streamed_words:?}");
    if streamed_words != batch_words {
        let mut missing: Vec<&String> = Vec::new();
        let mut pool: Vec<&String> = streamed_words.iter().collect();
        for word in &batch_words {
            match pool.iter().position(|w| *w == word) {
                Some(i) => {
                    pool.remove(i);
                }
                None => missing.push(word),
            }
        }
        eprintln!("WORDS_IN_BATCH_NOT_STREAMED {missing:?}");
        eprintln!("WORDS_IN_STREAMED_NOT_BATCH {pool:?}");
    }
    assert!(
        batch_words.iter().any(|w| w == "nightfall"),
        "batch sanity: expected 'nightfall' in {:?}",
        batch.text
    );
    assert!(
        !finals.is_empty(),
        "streaming session must produce at least one final"
    );
    for word in ["yellow", "lamps", "squalid", "quarter"] {
        assert!(
            streamed_words.iter().any(|w| w == word),
            "streamed finals must contain body word {word:?}, got: {streamed_text:?}"
        );
    }
    if streamed_words == batch_words {
        eprintln!("G1_VERDICT parity (word-normalized) streamed={streamed_text:?}");
    } else {
        eprintln!(
            "G1_VERDICT gaps streamed={streamed_text:?} batch={:?}",
            batch.text
        );
    }
}

#[test]
#[ignore = "requires models: set ORIS_TEST_STREAMING_MODEL_DIR, run with --ignored"]
fn streaming_silence_produces_no_final() {
    let Ok(streaming_env) = std::env::var("ORIS_TEST_STREAMING_MODEL_DIR") else {
        eprintln!("ORIS_TEST_STREAMING_MODEL_DIR unset; skipping");
        return;
    };
    let streaming = SherpaStreamingStt::load(Path::new(&streaming_env), threads())
        .expect("load streaming Zipformer");
    let mut session = streaming
        .start_session(&StreamSttOpts::default())
        .expect("start streaming session");
    let events = session.push(&vec![0.0f32; 16000]).expect("push silence");
    assert!(
        events.is_empty(),
        "silence must not produce events: {events:?}"
    );
    let finals = session.finish().expect("finish silence session");
    assert!(
        finals.is_empty(),
        "silence must not produce finals: {finals:?}"
    );
}
