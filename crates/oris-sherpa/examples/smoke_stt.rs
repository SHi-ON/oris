//! Smoke: transcribe a 16 kHz mono WAV and print text + RTF.
//! Usage: `smoke_stt <models-dir> <wav> [threads]` (threads default 4).

use std::path::Path;
use std::process::ExitCode;

use oris_core::{Audio16kMono, Engine, TranscribeOpts};
use oris_sherpa::SherpaEngine;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: {} <models-dir> <wav> [threads]", args[0]);
        return ExitCode::from(2);
    }
    let threads: i32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4);

    let mut reader = match hound::WavReader::open(&args[2]) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("open {}: {e}", args[2]);
            return ExitCode::from(1);
        }
    };
    let spec = reader.spec();
    if spec.sample_rate != 16000 || spec.channels != 1 {
        eprintln!(
            "expected 16 kHz mono WAV, got {} Hz x{} ch",
            spec.sample_rate, spec.channels
        );
        return ExitCode::from(1);
    }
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
        (format, bits) => {
            eprintln!(
                "unsupported WAV format {format:?} with {bits} bits per sample: \
                 only 8/16/24/32-bit integer and 32-bit float WAV are supported \
                 (float64 WAV is rejected)"
            );
            return ExitCode::from(1);
        }
    };
    let audio_s = samples.len() as f64 / 16000.0;

    let engine = match SherpaEngine::load_stt(Path::new(&args[1]), threads) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("load: {e}");
            return ExitCode::from(1);
        }
    };
    // One warmup discard (bench protocol), then the timed rep printed below.
    let _ = engine.transcribe(
        &Audio16kMono {
            samples: samples.clone(),
        },
        &TranscribeOpts::default(),
    );
    match engine.transcribe(&Audio16kMono { samples }, &TranscribeOpts::default()) {
        Ok(t) => {
            let rtf = t.engine_ms as f64 / 1000.0 / audio_s;
            println!("text: {}", t.text);
            println!("engine_ms: {}", t.engine_ms);
            println!("audio_s: {audio_s:.3}");
            println!("rtf: {rtf:.4}");
            println!("threads: {threads}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("transcribe: {e}");
            ExitCode::from(1)
        }
    }
}
