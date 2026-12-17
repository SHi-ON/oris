//! `oris bench`: in-process engine benchmark and loopback server benchmark.
//!
//! Both modes share one timing core: sequential cells (fresh engine load or
//! fresh spawned `oris serve` child per cell, discarded warmups, measured
//! reps) feed the same cell finalisation (modal/median validity, nearest-rank
//! aggregates, RTF, throughput) and the same schema-v1 JSON report plus
//! human table. Server mode additionally runs paired in-process engine cells
//! (same fixtures/threads, unreported as cells) so `http_overhead_ms` is the
//! server-minus-engine latency difference, never merged into engine numbers,
//! and concurrency window cells (fixed pool of HTTP client threads over a
//! wall-clock window).

use std::collections::HashSet;
use std::fs;
use std::io::Cursor;
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use clap::{Args, Subcommand, ValueEnum};
use oris_core::{
    Audio16kMono, Engine, SynthOpts, TranscribeOpts,
    models::{self, hash_file},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::serve::EngineArg;

/// SHA-256 of the pinned STT fixture (`benches/fixtures/stt/0.wav`, see
/// `benches/fixtures/stt/PROVENANCE.md`). The file is fetched at bench time,
/// never committed.
pub const STT_FIXTURE_SHA256: &str =
    "6bc58a4efdf20daac252b6b1502632601a71efe0308f6757dc1eda34891a7e4f";
const STT_TARBALL_INNER: &str = "sherpa-onnx-whisper-tiny.en/test_wavs/0.wav";
const HOST_POLLUTED_LOAD1: f64 = 6.0;
const CHILD_READY_TIMEOUT: Duration = Duration::from_secs(300);
const CHILD_SHUTDOWN_GRACE: Duration = Duration::from_secs(2);
const HTTP_TIMEOUT: Duration = Duration::from_secs(300);

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum KindArg {
    Stt,
    Tts,
    Both,
}

#[derive(Debug, Args)]
pub struct BenchArgs {
    #[command(subcommand)]
    pub command: Option<BenchCommand>,
}

#[derive(Debug, Subcommand)]
pub enum BenchCommand {
    /// In-process benchmark: fresh engine per cell, no HTTP.
    Engine(EngineBenchArgs),
    /// Loopback HTTP benchmark against a spawned `oris serve` child.
    Server(ServerBenchArgs),
}

#[derive(Debug, Args)]
struct CommonBenchArgs {
    /// Inference backend.
    #[cfg_attr(
        feature = "nspeech",
        arg(long, value_enum, default_value_t = EngineArg::Sherpa)
    )]
    #[cfg_attr(
        not(feature = "nspeech"),
        arg(
            long,
            value_enum,
            default_value_t = EngineArg::Sherpa,
            help = "Inference backend. (nspeech requires a build with --features nspeech)"
        )
    )]
    engine: EngineArg,
    /// Which directions to measure.
    #[arg(long, value_enum, default_value_t = KindArg::Both)]
    kind: KindArg,
    /// Measured reps per cell (after warmups).
    #[arg(long, default_value_t = 20)]
    reps: u32,
    /// Discarded warmup reps per cell.
    #[arg(long, default_value_t = 3)]
    warmup: u32,
    /// Fixtures directory (STT wav under `stt/`, TTS texts in `tts.json`).
    #[arg(long, default_value = "benches/fixtures")]
    fixtures_dir: PathBuf,
    /// JSON report path (default: `oris-bench-<UTC>.json` in the cwd).
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub struct EngineBenchArgs {
    #[command(flatten)]
    common: CommonBenchArgs,
    /// Engine thread counts, comma-separated, each clamped with a
    /// warning to the usable CPU count. With the nspeech engine,
    /// the rayon pool is built once per process at the first load's
    /// thread count, so use one threads value per invocation.
    #[arg(long, default_value = "1,2,4,6,12")]
    threads: String,
}

#[derive(Debug, Args)]
pub struct ServerBenchArgs {
    #[command(flatten)]
    common: CommonBenchArgs,
    /// Server engine thread count(s), comma-separated, each clamped
    /// with a warning to the usable CPU count (engine threads run
    /// alongside tokio's worker pool; on a 6-core host 4 was the
    /// benchmarked sweet spot).
    #[arg(long, default_value = "4")]
    threads: String,
    /// Client concurrency levels for the window cells, comma-separated.
    #[arg(long, default_value = "1,2,4,6")]
    concurrency: String,
    /// Duration of each concurrency window, in seconds.
    #[arg(long, default_value_t = 30)]
    window_secs: u64,
    /// TCP port to listen on (1-65535) for the spawned `oris serve` child.
    #[arg(
        long,
        default_value_t = 18080,
        value_parser = clap::value_parser!(u16).range(1..=65535)
    )]
    port: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BenchKind {
    Stt,
    Tts,
}

impl BenchKind {
    fn as_str(self) -> &'static str {
        match self {
            BenchKind::Stt => "stt",
            BenchKind::Tts => "tts",
        }
    }
}

struct BenchParams {
    engine: EngineArg,
    want_stt: bool,
    want_tts: bool,
    threads: Vec<u32>,
    reps: u32,
    warmup: u32,
    fixtures_dir: PathBuf,
    out: Option<PathBuf>,
    concurrency: Vec<u32>,
    window_secs: u64,
    port: u16,
}

pub fn run(args: BenchArgs, models_dir: Option<PathBuf>) -> Result<(), String> {
    let models_dir = resolve_models_dir(models_dir);
    let (report, out) = match args.command {
        None => {
            print_bench_help();
            return Ok(());
        }
        Some(BenchCommand::Engine(args)) => {
            let params = params_from(args.common, &args.threads, Vec::new(), 0, 0)?;
            let out = params.out.clone();
            (run_engine(&params, &models_dir)?, out)
        }
        Some(BenchCommand::Server(args)) => {
            let concurrency = parse_u32_list(&args.concurrency, "--concurrency")?;
            let params = params_from(
                args.common,
                &args.threads,
                concurrency,
                args.window_secs,
                args.port,
            )?;
            let out = params.out.clone();
            (run_server(&params, &models_dir)?, out)
        }
    };
    finish_named(&report, out)
}

fn print_bench_help() {
    let mut cmd = <BenchArgs as clap::Args>::augment_args(clap::Command::new("bench"));
    let _ = cmd.print_help();
    println!();
}

fn params_from(
    common: CommonBenchArgs,
    threads: &str,
    concurrency: Vec<u32>,
    window_secs: u64,
    port: u16,
) -> Result<BenchParams, String> {
    if common.reps == 0 {
        return Err("--reps must be positive, got 0".to_string());
    }
    if window_secs == 0 && !concurrency.is_empty() {
        return Err("--window-secs must be positive, got 0".to_string());
    }
    // Clamp each requested count once here (warning per clamped
    // value) so cells, reports, and the spawned serve child all
    // record the effective count; dedupe after clamping (e.g.
    // 6 and 99 on a 6-core host collapse to one 6 cell).
    let mut clamped_threads: Vec<u32> = Vec::new();
    for requested in parse_u32_list(threads, "--threads")? {
        let effective = crate::serve::effective_threads(requested);
        if !clamped_threads.contains(&effective) {
            clamped_threads.push(effective);
        }
    }
    Ok(BenchParams {
        engine: common.engine,
        want_stt: common.kind != KindArg::Tts,
        want_tts: common.kind != KindArg::Stt,
        threads: clamped_threads,
        reps: common.reps,
        warmup: common.warmup,
        fixtures_dir: common.fixtures_dir,
        out: common.out,
        concurrency,
        window_secs,
        port,
    })
}

fn resolve_models_dir(explicit: Option<PathBuf>) -> PathBuf {
    if let Some(dir) = explicit {
        return dir;
    }
    if let Some(dir) = std::env::var_os("ORIS_MODELS_DIR").filter(|v| !v.is_empty()) {
        return PathBuf::from(dir);
    }
    PathBuf::from("./models")
}

fn parse_u32_list(input: &str, flag: &str) -> Result<Vec<u32>, String> {
    let mut out: Vec<u32> = Vec::new();
    for part in input.split(',') {
        let part = part.trim();
        if part.is_empty() {
            return Err(format!(
                "{flag} has an empty entry in {input:?}; expected e.g. \"1,2,4\""
            ));
        }
        let value: u32 = part
            .parse()
            .map_err(|_| format!("{flag} entry {part:?} is not a positive integer"))?;
        if value == 0 {
            return Err(format!("{flag} entries must be positive, got 0"));
        }
        if !out.contains(&value) {
            out.push(value);
        }
    }
    if out.is_empty() {
        return Err(format!("{flag} must list at least one value"));
    }
    Ok(out)
}

fn backend_name(engine: EngineArg) -> &'static str {
    match engine {
        EngineArg::Sherpa => "sherpa",
        EngineArg::Nspeech => "nspeech",
    }
}

/// Registry (name, sha256) of the primary model file for a backend/kind
/// cell: the registry artifact sha for the corresponding entry.
fn primary_model(engine: EngineArg, kind: BenchKind) -> (&'static str, &'static str) {
    let name = match (engine, kind) {
        (EngineArg::Sherpa, BenchKind::Stt) => "sherpa-whisper-tiny-en",
        (EngineArg::Sherpa, BenchKind::Tts) => "sherpa-kokoro-int8-en",
        (EngineArg::Nspeech, BenchKind::Stt) => "nspeech-moonshine",
        (EngineArg::Nspeech, BenchKind::Tts) => "nspeech-kokoro",
    };
    let sha256 = models::find(name).map_or("", |info| info.sha256);
    (name, sha256)
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

struct SttFixture {
    id: String,
    bytes: Vec<u8>,
    audio: Audio16kMono,
    duration_s: f64,
    sha256: String,
}

struct TtsFixture {
    id: String,
    text: String,
    chars: usize,
    words: usize,
    sha256: String,
}

struct Fixtures {
    stt: Option<SttFixture>,
    tts: Vec<TtsFixture>,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn load_fixtures(params: &BenchParams, models_dir: &Path) -> Result<Fixtures, String> {
    let stt = if params.want_stt {
        let path = ensure_stt_fixture(&params.fixtures_dir, models_dir)?;
        Some(load_stt_fixture(&path)?)
    } else {
        None
    };
    let tts = if params.want_tts {
        load_tts_fixtures(&params.fixtures_dir.join("tts.json"))?
    } else {
        Vec::new()
    };
    Ok(Fixtures { stt, tts })
}

fn fixture_infos(fixtures: &Fixtures) -> Vec<FixtureInfo> {
    let mut infos = Vec::new();
    if let Some(stt) = &fixtures.stt {
        infos.push(FixtureInfo {
            id: stt.id.clone(),
            sha256: stt.sha256.clone(),
            duration_s: stt.duration_s,
            sample_rate: 16_000,
            channels: 1,
        });
    }
    for tts in &fixtures.tts {
        infos.push(FixtureInfo {
            id: tts.id.clone(),
            sha256: tts.sha256.clone(),
            duration_s: 0.0,
            sample_rate: 0,
            channels: 0,
        });
    }
    infos
}

fn load_stt_fixture(path: &Path) -> Result<SttFixture, String> {
    let bytes =
        fs::read(path).map_err(|e| format!("reading STT fixture {}: {e}", path.display()))?;
    let mut reader = hound::WavReader::new(Cursor::new(&bytes))
        .map_err(|e| format!("decoding STT fixture {}: {e}", path.display()))?;
    let spec = reader.spec();
    if spec.sample_rate != 16_000 || spec.channels != 1 {
        return Err(format!(
            "STT fixture {} must be 16000 Hz mono, got {} Hz, {} channel(s)",
            path.display(),
            spec.sample_rate,
            spec.channels
        ));
    }
    if spec.sample_format != hound::SampleFormat::Int || spec.bits_per_sample != 16 {
        return Err(format!(
            "STT fixture {} must be 16-bit integer WAV, got {:?} {}-bit",
            path.display(),
            spec.sample_format,
            spec.bits_per_sample
        ));
    }
    let samples: Vec<f32> = reader
        .samples::<i16>()
        .map(|s| s.map(|v| f32::from(v) / 32_768.0))
        .collect::<Result<_, _>>()
        .map_err(|e| format!("reading STT fixture samples: {e}"))?;
    if samples.is_empty() {
        return Err(format!(
            "STT fixture {} contains no samples",
            path.display()
        ));
    }
    let duration_s = samples.len() as f64 / f64::from(spec.sample_rate);
    let sha256 =
        hash_file(path).map_err(|e| format!("hashing STT fixture {}: {e}", path.display()))?;
    Ok(SttFixture {
        id: "0".to_string(),
        bytes,
        audio: Audio16kMono { samples },
        duration_s,
        sha256,
    })
}

#[derive(Debug, Deserialize)]
struct RawTtsFixture {
    id: String,
    text: String,
}

fn parse_tts_fixtures(contents: &str) -> Result<Vec<TtsFixture>, String> {
    let raw: Vec<RawTtsFixture> =
        serde_json::from_str(contents).map_err(|e| format!("parsing tts.json: {e}"))?;
    if raw.is_empty() {
        return Err("tts.json lists no fixtures".to_string());
    }
    let mut seen: HashSet<String> = HashSet::new();
    let mut out = Vec::with_capacity(raw.len());
    for entry in raw {
        if entry.text.trim().is_empty() {
            return Err(format!("tts fixture {:?} has empty text", entry.id));
        }
        if !seen.insert(entry.id.clone()) {
            return Err(format!("duplicate tts fixture id {:?}", entry.id));
        }
        out.push(TtsFixture {
            chars: entry.text.chars().count(),
            words: entry.text.split_whitespace().count(),
            sha256: sha256_hex(entry.text.as_bytes()),
            id: entry.id,
            text: entry.text,
        });
    }
    Ok(out)
}

fn load_tts_fixtures(path: &Path) -> Result<Vec<TtsFixture>, String> {
    let contents = fs::read_to_string(path).map_err(|e| {
        format!(
            "reading TTS fixtures {}: {e} (run from the repo root or pass --fixtures-dir)",
            path.display()
        )
    })?;
    parse_tts_fixtures(&contents)
}

/// Ensure `fixtures_dir/stt/0.wav` exists with the pinned sha256, fetching it
/// from the first source that yields a matching file:
///
/// 1. the same inner path under the resolved `--models-dir`,
/// 2. extraction from a locally cached registry tarball under `--models-dir`,
/// 3. download of the registry tarball (sha-verified) and extraction.
fn ensure_stt_fixture(fixtures_dir: &Path, models_dir: &Path) -> Result<PathBuf, String> {
    let dest = fixtures_dir.join("stt").join("0.wav");
    if dest.is_file() {
        let actual = hash_file(&dest).map_err(|e| e.to_string())?;
        if actual == STT_FIXTURE_SHA256 {
            return Ok(dest);
        }
        return Err(format!(
            "STT fixture {} has sha256 {actual}, expected {STT_FIXTURE_SHA256}; \
             refusing to use it (see benches/fixtures/stt/PROVENANCE.md)",
            dest.display()
        ));
    }
    fs::create_dir_all(dest.parent().expect("stt fixture parent"))
        .map_err(|e| format!("creating {}: {e}", dest.parent().unwrap().display()))?;

    let mut notes: Vec<String> = Vec::new();
    let candidates: Vec<PathBuf> = vec![
        models_dir.join("sherpa-onnx-whisper-tiny.en/test_wavs/0.wav"),
        models_dir.join("sherpa-whisper-tiny-en/test_wavs/0.wav"),
    ];

    for candidate in &candidates {
        if !candidate.is_file() {
            continue;
        }
        match copy_verified(candidate, &dest) {
            Ok(()) => return Ok(dest),
            Err(e) => notes.push(e),
        }
    }

    for tarball_name in [
        "sherpa-onnx-whisper-tiny.en.tar.bz2",
        "sherpa-whisper-tiny-en.tar.bz2",
    ] {
        let tarball = models_dir.join(tarball_name);
        if !tarball.is_file() {
            continue;
        }
        match extract_fixture_from_tarball(&tarball, &dest) {
            Ok(()) => return Ok(dest),
            Err(e) => notes.push(e),
        }
    }

    match download_fixture_tarball(&dest) {
        Ok(()) => Ok(dest),
        Err(e) => {
            notes.push(e);
            Err(format!(
                "could not obtain the STT fixture (expected sha256 {STT_FIXTURE_SHA256} \
                 at {}); tried: {}; see benches/fixtures/stt/PROVENANCE.md for the \
                 manual fetch commands",
                dest.display(),
                notes.join("; ")
            ))
        }
    }
}

fn copy_verified(source: &Path, dest: &Path) -> Result<(), String> {
    let actual = hash_file(source).map_err(|e| format!("hashing {}: {e}", source.display()))?;
    if actual != STT_FIXTURE_SHA256 {
        return Err(format!(
            "source {} has sha256 {actual}, expected {STT_FIXTURE_SHA256}",
            source.display()
        ));
    }
    fs::copy(source, dest)
        .map_err(|e| format!("copying {} to {}: {e}", source.display(), dest.display()))?;
    Ok(())
}

fn extract_fixture_from_tarball(tarball: &Path, dest: &Path) -> Result<(), String> {
    let tmp = std::env::temp_dir().join(format!("oris-bench-stt-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| format!("creating {}: {e}", tmp.display()))?;
    let result = (|| -> Result<(), String> {
        let status = Command::new("tar")
            .args([
                "-xjf",
                &tarball.to_string_lossy(),
                "-C",
                &tmp.to_string_lossy(),
                STT_TARBALL_INNER,
            ])
            .status()
            .map_err(|e| format!("running tar: {e}"))?;
        if !status.success() {
            return Err(format!(
                "tar extraction of {STT_TARBALL_INNER} from {} failed ({status})",
                tarball.display()
            ));
        }
        copy_verified(&tmp.join(STT_TARBALL_INNER), dest)
    })();
    let _ = fs::remove_dir_all(&tmp);
    result
}

fn download_fixture_tarball(dest: &Path) -> Result<(), String> {
    let info = models::find("sherpa-whisper-tiny-en")
        .ok_or_else(|| "registry entry sherpa-whisper-tiny-en missing".to_string())?;
    let tmp = std::env::temp_dir().join(format!("oris-bench-fixture-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| format!("creating {}: {e}", tmp.display()))?;
    let result = (|| -> Result<(), String> {
        let tarball = tmp.join("sherpa-onnx-whisper-tiny.en.tar.bz2");
        let agent = http_agent(Duration::from_secs(600));
        let mut response = agent
            .get(info.url)
            .call()
            .map_err(|e| format!("downloading {}: {e}", info.url))?;
        let reader = response.body_mut().as_reader();
        let mut out = fs::File::create(&tarball)
            .map_err(|e| format!("creating {}: {e}", tarball.display()))?;
        let copied = {
            use std::io::Read as _;
            let mut limited = reader.take(info.bytes.saturating_add(1));
            std::io::copy(&mut limited, &mut out)
                .map_err(|e| format!("writing {}: {e}", tarball.display()))?
        };
        if copied > info.bytes {
            return Err(format!(
                "downloaded tarball exceeds registry size of {} bytes (got {copied})",
                info.bytes
            ));
        }
        drop(out);
        models::verify_file(&tarball, info.sha256, Some(info.bytes))
            .map_err(|e| format!("verifying downloaded tarball: {e}"))?;
        extract_fixture_from_tarball(&tarball, dest)
    })();
    let _ = fs::remove_dir_all(&tmp);
    result
}

// ---------------------------------------------------------------------------
// Statistics helpers
// ---------------------------------------------------------------------------

/// Nearest-rank percentile over ascending-sorted values: rank
/// `ceil(p/100 * n)`, 1-based, clamped to `[1, n]`. Empty input yields 0.0.
fn percentile_nearest_rank(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = (p / 100.0 * sorted.len() as f64).ceil() as usize;
    let rank = rank.clamp(1, sorted.len());
    sorted[rank - 1]
}

fn stats_from(values: &[f64]) -> Stats {
    if values.is_empty() {
        return Stats {
            mean: 0.0,
            p50: 0.0,
            p95: 0.0,
            min: 0.0,
            max: 0.0,
        };
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Stats {
        mean: values.iter().sum::<f64>() / values.len() as f64,
        p50: percentile_nearest_rank(&sorted, 50.0),
        p95: percentile_nearest_rank(&sorted, 95.0),
        min: sorted[0],
        max: sorted[sorted.len() - 1],
    }
}

/// Most frequent text; ties resolve to the earliest first occurrence.
fn modal_text(texts: &[&str]) -> Option<String> {
    let mut counts: Vec<(&str, usize)> = Vec::new();
    for text in texts {
        if let Some(entry) = counts.iter_mut().find(|(t, _)| t == text) {
            entry.1 += 1;
        } else {
            counts.push((text, 1));
        }
    }
    let mut best: Option<(&str, usize)> = None;
    for &entry in &counts {
        if best.is_none_or(|(_, best_count)| entry.1 > best_count) {
            best = Some(entry);
        }
    }
    best.map(|(text, _)| text.to_string())
}

/// Duration of a WAV byte body from its header (frames / sample rate).
fn wav_duration_s(bytes: &[u8]) -> Option<f64> {
    let reader = hound::WavReader::new(Cursor::new(bytes)).ok()?;
    let spec = reader.spec();
    if spec.sample_rate == 0 {
        return None;
    }
    Some(f64::from(reader.duration()) / f64::from(spec.sample_rate))
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

// ---------------------------------------------------------------------------
// Host / process context
// ---------------------------------------------------------------------------

fn parse_first_float(text: &str) -> Option<f64> {
    text.split_whitespace()
        .map(|token| token.trim_matches(|c| c == '{' || c == '}'))
        .find_map(|token| token.parse::<f64>().ok())
}

fn parse_status_kib(text: &str, key: &str) -> Option<u64> {
    text.lines().find_map(|line| {
        let rest = line.strip_prefix(key)?;
        rest.split_whitespace().next()?.parse::<u64>().ok()
    })
}

fn proc_status(pid: u32) -> Option<String> {
    fs::read_to_string(format!("/proc/{pid}/status")).ok()
}

/// (RSS, VmHWM peak) in KiB for `pid` (`None` = this process); zeros off Linux.
fn rss_kib_for_pid(pid: Option<u32>) -> (u64, u64) {
    let pid = pid.unwrap_or_else(std::process::id);
    let Some(text) = proc_status(pid) else {
        return (0, 0);
    };
    let rss = parse_status_kib(&text, "VmRSS:");
    let peak = parse_status_kib(&text, "VmHWM:");
    (rss.unwrap_or(0), peak.unwrap_or(0))
}

fn rss_mib_for_pid(pid: Option<u32>) -> (f64, f64) {
    let (rss, peak) = rss_kib_for_pid(pid);
    (rss as f64 / 1024.0, peak as f64 / 1024.0)
}

fn read_loadavg1() -> f64 {
    if let Ok(text) = fs::read_to_string("/proc/loadavg")
        && let Some(value) = parse_first_float(&text)
    {
        return value;
    }
    // macOS fallback (bench hosts are Linux; this only keeps local runs sane).
    if let Ok(output) = Command::new("sysctl").args(["-n", "vm.loadavg"]).output()
        && output.status.success()
        && let Ok(text) = String::from_utf8(output.stdout)
        && let Some(value) = parse_first_float(&text)
    {
        return value;
    }
    0.0
}

fn host_cpu_model() -> String {
    if let Ok(text) = fs::read_to_string("/proc/cpuinfo") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("model name") {
                let model = rest.trim().trim_start_matches(':').trim();
                if !model.is_empty() {
                    return model.to_string();
                }
            }
        }
    }
    if let Ok(output) = Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        && output.status.success()
    {
        let model = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if !model.is_empty() {
            return model;
        }
    }
    "unknown".to_string()
}

fn host_ram_gib() -> f64 {
    if let Ok(text) = fs::read_to_string("/proc/meminfo")
        && let Some(kib) = parse_status_kib(&text, "MemTotal:")
    {
        return kib as f64 / 1024.0 / 1024.0;
    }
    if let Ok(output) = Command::new("sysctl").args(["-n", "hw.memsize"]).output()
        && output.status.success()
        && let Ok(bytes) = String::from_utf8_lossy(&output.stdout)
            .trim()
            .parse::<f64>()
    {
        return bytes / 1024.0 / 1024.0 / 1024.0;
    }
    0.0
}

fn git_sha() -> &'static str {
    static SHA: LazyLock<String> = LazyLock::new(|| {
        if let Ok(sha) = std::env::var("ORIS_GIT_SHA")
            && !sha.trim().is_empty()
        {
            return sha.trim().to_string();
        }
        if let Ok(output) = Command::new("git").args(["rev-parse", "HEAD"]).output()
            && output.status.success()
        {
            let sha = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if !sha.is_empty() {
                return sha;
            }
        }
        "unknown".to_string()
    });
    SHA.as_str()
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Civil (year, month, day, hour, minute, second) from Unix seconds (UTC).
fn civil_from_unix(secs: u64) -> (i64, u32, u32, u32, u32, u32) {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let (hour, minute, second) = (
        (rem / 3600) as u32,
        ((rem % 3600) / 60) as u32,
        (rem % 60) as u32,
    );
    // Howard Hinnant's civil_from_days, days offset from 1970-01-01.
    let z = days + 719_468;
    let era = if z >= 0 {
        z / 146_097
    } else {
        (z - 146_096) / 146_097
    };
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = if month <= 2 { y + 1 } else { y };
    (year, month, day, hour, minute, second)
}

fn format_utc(secs: u64) -> String {
    let (year, month, day, hour, minute, second) = civil_from_unix(secs);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

fn compact_utc(secs: u64) -> String {
    let (year, month, day, hour, minute, second) = civil_from_unix(secs);
    format!("{year:04}{month:02}{day:02}T{hour:02}{minute:02}{second:02}Z")
}

// ---------------------------------------------------------------------------
// Report schema (version 1)
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
struct Stats {
    mean: f64,
    p50: f64,
    p95: f64,
    min: f64,
    max: f64,
}

#[derive(Debug, Serialize)]
struct RtfStats {
    p50: f64,
    p95: f64,
}

#[derive(Debug, Serialize)]
struct Throughput {
    audio_s_per_s: Option<f64>,
    req_per_s: f64,
    chars_per_s: Option<f64>,
    words_per_s: Option<f64>,
}

#[derive(Debug, Serialize)]
struct HostCtx {
    loadavg_before: f64,
    loadavg_after: f64,
    host_polluted: bool,
}

#[derive(Debug, Serialize)]
struct ModelRef {
    name: String,
    sha256: String,
}

#[derive(Debug, Serialize)]
struct Rep {
    i: u32,
    valid: bool,
    latency_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    engine_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rtf: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_transcript_chars: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_duration_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    wav_bytes: Option<usize>,
}

#[derive(Debug, Serialize)]
struct Cell {
    backend: String,
    model: ModelRef,
    kind: String,
    mode: String,
    fixture_id: String,
    threads: u32,
    concurrency: u32,
    streaming: bool,
    cold_start_ms: f64,
    idle_rss_mib: f64,
    peak_rss_mib: f64,
    host: HostCtx,
    n_valid: usize,
    n_invalid: usize,
    latency_ms: Stats,
    engine_ms: Option<Stats>,
    http_overhead_ms: Option<f64>,
    ttfa_ms: Option<Stats>,
    rtf: RtfStats,
    throughput: Option<Throughput>,
    reps: Vec<Rep>,
}

#[derive(Debug, Serialize)]
struct ToolInfo {
    name: String,
    version: String,
    git_sha: String,
}

#[derive(Debug, Serialize)]
struct HostInfo {
    cpu_model: String,
    logical_cpus: usize,
    ram_gib: f64,
}

#[derive(Debug, Serialize)]
struct FixtureInfo {
    id: String,
    sha256: String,
    duration_s: f64,
    sample_rate: u32,
    channels: u16,
}

#[derive(Debug, Serialize)]
struct RunConfig {
    warmup_reps: u32,
    measured_reps: u32,
    threads_sweep: Vec<u32>,
    concurrency_sweep: Vec<u32>,
}

#[derive(Debug, Serialize)]
struct Report {
    schema_version: u32,
    tool: ToolInfo,
    created_at_utc: String,
    host: HostInfo,
    fixtures: Vec<FixtureInfo>,
    run_config: RunConfig,
    cells: Vec<Cell>,
}

fn new_report(params: &BenchParams, fixtures: &Fixtures) -> Report {
    Report {
        schema_version: 1,
        tool: ToolInfo {
            name: "oris bench".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            git_sha: git_sha().to_string(),
        },
        created_at_utc: format_utc(now_unix_secs()),
        host: HostInfo {
            cpu_model: host_cpu_model(),
            logical_cpus: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(0),
            ram_gib: host_ram_gib(),
        },
        fixtures: fixture_infos(fixtures),
        run_config: RunConfig {
            warmup_reps: params.warmup,
            measured_reps: params.reps,
            threads_sweep: params.threads.clone(),
            concurrency_sweep: params.concurrency.clone(),
        },
        cells: Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// Cell finalisation (shared timing core)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct RawRep {
    latency_ms: f64,
    engine_ms: Option<f64>,
    transcript: Option<String>,
    output_duration_s: Option<f64>,
    wav_bytes: Option<usize>,
    failed: bool,
}

impl RawRep {
    fn failed(latency_ms: f64, wav_bytes: Option<usize>) -> Self {
        Self {
            latency_ms,
            engine_ms: None,
            transcript: None,
            output_duration_s: None,
            wav_bytes,
            failed: true,
        }
    }
}

struct CellSpec<'a> {
    backend: &'a str,
    kind: BenchKind,
    mode: &'a str,
    fixture_id: &'a str,
    threads: u32,
    concurrency: u32,
    cold_start_ms: f64,
    idle_rss_mib: f64,
    peak_pid: Option<u32>,
    loadavg_before: f64,
    loadavg_after: f64,
    stt_duration_s: f64,
    tts_fixture: Option<&'a TtsFixture>,
    throughput_elapsed_s: Option<f64>,
}

fn build_cell(spec: &CellSpec<'_>, raw: Vec<RawRep>) -> Cell {
    // Validity: STT reps must equal the cell modal transcript; TTS reps must
    // land within 20% of the cell median output duration. Failed reps are
    // always invalid. Validity is computed over successful reps only.
    let valid: Vec<bool> = match spec.kind {
        BenchKind::Stt => {
            let texts: Vec<&str> = raw
                .iter()
                .filter(|r| !r.failed)
                .filter_map(|r| r.transcript.as_deref())
                .collect();
            let modal = modal_text(&texts);
            raw.iter()
                .map(|r| {
                    !r.failed && modal.is_some() && r.transcript.as_deref() == modal.as_deref()
                })
                .collect()
        }
        BenchKind::Tts => {
            let mut durations: Vec<f64> = raw
                .iter()
                .filter(|r| !r.failed)
                .filter_map(|r| r.output_duration_s)
                .collect();
            durations.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let median = percentile_nearest_rank(&durations, 50.0);
            raw.iter()
                .map(|r| {
                    !r.failed
                        && median > 0.0
                        && r.output_duration_s
                            .is_some_and(|d| d >= median * 0.8 && d <= median * 1.2)
                })
                .collect()
        }
    };

    let mut reps: Vec<Rep> = Vec::with_capacity(raw.len());
    let mut valid_latencies: Vec<f64> = Vec::new();
    let mut valid_engine_ms: Vec<f64> = Vec::new();
    let mut valid_rtfs: Vec<f64> = Vec::new();
    let mut valid_transcript_chars: usize = 0;
    let mut valid_transcript_words: usize = 0;
    let mut valid_output_duration_s: f64 = 0.0;
    let mut n_valid: usize = 0;

    for (idx, (rep, is_valid)) in raw.iter().zip(&valid).enumerate() {
        let rtf = match spec.kind {
            BenchKind::Stt => {
                if spec.stt_duration_s > 0.0 {
                    Some(rep.latency_ms / 1000.0 / spec.stt_duration_s)
                } else {
                    None
                }
            }
            BenchKind::Tts => rep
                .output_duration_s
                .filter(|d| *d > 0.0)
                .map(|d| rep.latency_ms / 1000.0 / d),
        };
        if *is_valid {
            n_valid += 1;
            valid_latencies.push(rep.latency_ms);
            if let Some(engine_ms) = rep.engine_ms {
                valid_engine_ms.push(engine_ms);
            }
            if let Some(rtf_value) = rtf {
                valid_rtfs.push(rtf_value);
            }
            if let Some(text) = &rep.transcript {
                valid_transcript_chars += text.chars().count();
                valid_transcript_words += text.split_whitespace().count();
            }
            if let Some(duration) = rep.output_duration_s {
                valid_output_duration_s += duration;
            }
        }
        reps.push(Rep {
            i: (idx + 1) as u32,
            valid: *is_valid,
            latency_ms: rep.latency_ms,
            engine_ms: rep.engine_ms,
            rtf,
            output_transcript_chars: match spec.kind {
                BenchKind::Stt => rep.transcript.as_ref().map(|t| t.chars().count()),
                BenchKind::Tts => None,
            },
            output_duration_s: match spec.kind {
                BenchKind::Tts => rep.output_duration_s,
                BenchKind::Stt => None,
            },
            wav_bytes: rep.wav_bytes,
        });
    }

    let latency_ms = stats_from(&valid_latencies);
    let engine_ms = if valid_engine_ms.is_empty() {
        None
    } else {
        Some(stats_from(&valid_engine_ms))
    };
    // Non-streaming TTS: first audio is only available with the complete
    // response, so ttfa equals total latency for every valid rep.
    let ttfa_ms = match spec.kind {
        BenchKind::Tts if n_valid > 0 => Some(stats_from(&valid_latencies)),
        _ => None,
    };
    let mut sorted_rtfs = valid_rtfs.clone();
    sorted_rtfs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let rtf = RtfStats {
        p50: percentile_nearest_rank(&sorted_rtfs, 50.0),
        p95: percentile_nearest_rank(&sorted_rtfs, 95.0),
    };

    let throughput = if n_valid == 0 {
        None
    } else {
        let total_s = spec
            .throughput_elapsed_s
            .unwrap_or_else(|| valid_latencies.iter().sum::<f64>() / 1000.0);
        if total_s <= 0.0 {
            None
        } else {
            let (audio_s_per_s, chars_per_s, words_per_s) = match spec.kind {
                BenchKind::Stt => (
                    Some(n_valid as f64 * spec.stt_duration_s / total_s),
                    Some(valid_transcript_chars as f64 / total_s),
                    Some(valid_transcript_words as f64 / total_s),
                ),
                BenchKind::Tts => {
                    let fixture = spec.tts_fixture;
                    (
                        Some(valid_output_duration_s / total_s),
                        fixture.map(|f| n_valid as f64 * f.chars as f64 / total_s),
                        fixture.map(|f| n_valid as f64 * f.words as f64 / total_s),
                    )
                }
            };
            Some(Throughput {
                audio_s_per_s,
                req_per_s: n_valid as f64 / total_s,
                chars_per_s,
                words_per_s,
            })
        }
    };

    let (model_name, model_sha) = primary_model(
        if spec.backend == "nspeech" {
            EngineArg::Nspeech
        } else {
            EngineArg::Sherpa
        },
        spec.kind,
    );
    let (_, peak_rss_mib) = rss_mib_for_pid(spec.peak_pid);

    Cell {
        backend: spec.backend.to_string(),
        model: ModelRef {
            name: model_name.to_string(),
            sha256: model_sha.to_string(),
        },
        kind: spec.kind.as_str().to_string(),
        mode: spec.mode.to_string(),
        fixture_id: spec.fixture_id.to_string(),
        threads: spec.threads,
        concurrency: spec.concurrency,
        streaming: false,
        cold_start_ms: spec.cold_start_ms,
        idle_rss_mib: spec.idle_rss_mib,
        peak_rss_mib,
        host: HostCtx {
            loadavg_before: spec.loadavg_before,
            loadavg_after: spec.loadavg_after,
            host_polluted: spec.loadavg_before > HOST_POLLUTED_LOAD1
                || spec.loadavg_after > HOST_POLLUTED_LOAD1,
        },
        n_valid,
        n_invalid: raw.len() - n_valid,
        latency_ms,
        engine_ms,
        http_overhead_ms: None,
        ttfa_ms,
        rtf,
        throughput,
        reps,
    }
}

// ---------------------------------------------------------------------------
// Engine mode
// ---------------------------------------------------------------------------

/// Reword an NSpeech load failure from the once-per-process rayon pool
/// (a second load with a different thread count in the same process)
/// into bench guidance: one invocation per thread count.
#[cfg(any(feature = "nspeech", test))]
fn nspeech_pool_once_hint(message: &str) -> Option<String> {
    let lower = message.to_ascii_lowercase();
    if lower.contains("pool") && lower.contains("already initialized") {
        Some(format!(
            "{message}; the nspeech rayon thread pool is built once per \
             process with the first load's thread count, so run one \
             `oris bench` invocation per --threads value"
        ))
    } else {
        None
    }
}

fn load_engine(
    engine: EngineArg,
    kind: BenchKind,
    models_dir: &Path,
    threads: u32,
) -> Result<Box<dyn Engine>, String> {
    let threads = crate::serve::effective_threads(threads);
    let threads =
        i32::try_from(threads).map_err(|_| format!("--threads {threads} is too large"))?;
    match engine {
        EngineArg::Sherpa => {
            #[cfg(feature = "sherpa")]
            {
                let loaded = match kind {
                    BenchKind::Stt => oris_sherpa::SherpaEngine::load_stt(models_dir, threads),
                    BenchKind::Tts => oris_sherpa::SherpaEngine::load_tts(models_dir, threads),
                };
                loaded
                    .map(|e| Box::new(e) as Box<dyn Engine>)
                    .map_err(|e| e.to_string())
            }
            #[cfg(not(feature = "sherpa"))]
            {
                let _ = (kind, models_dir, threads);
                Err("engine `sherpa` is not available in this build; \
                     rebuild with default features (`cargo build --release`)"
                    .to_string())
            }
        }
        EngineArg::Nspeech => {
            #[cfg(feature = "nspeech")]
            {
                // NspeechEngine::load builds both halves; rayon's pool is
                // sized once per process from the first load's threads.
                oris_nspeech::NspeechEngine::load(models_dir, threads)
                    .map(|e| Box::new(e) as Box<dyn Engine>)
                    .map_err(|e| {
                        let message = e.to_string();
                        nspeech_pool_once_hint(&message).unwrap_or(message)
                    })
            }
            #[cfg(not(feature = "nspeech"))]
            {
                let _ = (kind, models_dir, threads);
                Err("engine `nspeech` requires the `nspeech` Cargo feature; \
                     rebuild with `--features nspeech` \
                     (`cargo build --release --features nspeech`)"
                    .to_string())
            }
        }
    }
}

fn pick_voice(ids: &[String]) -> String {
    for preferred in ["af_bella", "af_heart", "af"] {
        if ids.iter().any(|id| id == preferred) {
            return preferred.to_string();
        }
    }
    ids.first().cloned().unwrap_or_default()
}

fn engine_once(
    engine: &dyn Engine,
    kind: BenchKind,
    stt: Option<&SttFixture>,
    tts: Option<&TtsFixture>,
    voice: &str,
) -> RawRep {
    let start = Instant::now();
    match kind {
        BenchKind::Stt => {
            let fixture = stt.expect("stt fixture");
            match engine.transcribe(&fixture.audio, &TranscribeOpts::default()) {
                Ok(transcript) => RawRep {
                    latency_ms: elapsed_ms(start),
                    engine_ms: Some(transcript.engine_ms as f64),
                    transcript: Some(transcript.text),
                    output_duration_s: None,
                    wav_bytes: Some(fixture.bytes.len()),
                    failed: false,
                },
                Err(_) => RawRep::failed(elapsed_ms(start), Some(fixture.bytes.len())),
            }
        }
        BenchKind::Tts => {
            let fixture = tts.expect("tts fixture");
            match engine.synthesize(&fixture.text, voice, &SynthOpts::default()) {
                Ok(audio) => {
                    let duration_s = if audio.sample_rate > 0 {
                        audio.samples.len() as f64 / f64::from(audio.sample_rate)
                    } else {
                        0.0
                    };
                    RawRep {
                        latency_ms: elapsed_ms(start),
                        engine_ms: None,
                        transcript: None,
                        output_duration_s: Some(duration_s),
                        // 16-bit mono WAV body size (44-byte header + samples).
                        wav_bytes: Some(44 + audio.samples.len() * 2),
                        failed: false,
                    }
                }
                Err(_) => RawRep::failed(elapsed_ms(start), None),
            }
        }
    }
}

fn run_engine_reps(
    engine: &dyn Engine,
    kind: BenchKind,
    stt: Option<&SttFixture>,
    tts: Option<&TtsFixture>,
    voice: &str,
    warmup: u32,
    reps: u32,
) -> Vec<RawRep> {
    for _ in 0..warmup {
        let _ = engine_once(engine, kind, stt, tts, voice);
    }
    (0..reps)
        .map(|_| engine_once(engine, kind, stt, tts, voice))
        .collect()
}

fn engine_cell(
    params: &BenchParams,
    models_dir: &Path,
    threads: u32,
    kind: BenchKind,
    stt: Option<&SttFixture>,
    tts: Option<&TtsFixture>,
) -> Result<Cell, String> {
    let backend = backend_name(params.engine);
    let loadavg_before = read_loadavg1();
    let start = Instant::now();
    let engine = load_engine(params.engine, kind, models_dir, threads)?;
    let cold_start_ms = elapsed_ms(start);
    let (idle_rss_mib, _) = rss_mib_for_pid(None);
    let voice_ids: Vec<String> = engine.voices().iter().map(|v| v.id.clone()).collect();
    let voice = pick_voice(&voice_ids);
    let raw = run_engine_reps(
        engine.as_ref(),
        kind,
        stt,
        tts,
        &voice,
        params.warmup,
        params.reps,
    );
    let loadavg_after = read_loadavg1();
    let spec = CellSpec {
        backend,
        kind,
        mode: "engine",
        fixture_id: match kind {
            BenchKind::Stt => stt.expect("stt fixture").id.as_str(),
            BenchKind::Tts => tts.expect("tts fixture").id.as_str(),
        },
        threads,
        concurrency: 1,
        cold_start_ms,
        idle_rss_mib,
        peak_pid: None,
        loadavg_before,
        loadavg_after,
        stt_duration_s: stt.map_or(0.0, |f| f.duration_s),
        tts_fixture: tts,
        throughput_elapsed_s: None,
    };
    let cell = build_cell(&spec, raw);
    drop(engine);
    Ok(cell)
}

fn run_engine(params: &BenchParams, models_dir: &Path) -> Result<Report, String> {
    let fixtures = load_fixtures(params, models_dir)?;
    let mut report = new_report(params, &fixtures);
    for &threads in &params.threads {
        if params.want_stt {
            let stt = fixtures.stt.as_ref().expect("stt fixture loaded");
            report.cells.push(engine_cell(
                params,
                models_dir,
                threads,
                BenchKind::Stt,
                Some(stt),
                None,
            )?);
        }
        if params.want_tts {
            for tts in &fixtures.tts {
                report.cells.push(engine_cell(
                    params,
                    models_dir,
                    threads,
                    BenchKind::Tts,
                    None,
                    Some(tts),
                )?);
            }
        }
    }
    Ok(report)
}

// ---------------------------------------------------------------------------
// Server mode
// ---------------------------------------------------------------------------

fn http_agent(timeout: Duration) -> ureq::Agent {
    let config = ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .build();
    ureq::Agent::from(config)
}

struct ServerGuard {
    child: Child,
    port: u16,
}

impl ServerGuard {
    fn pid(&self) -> u32 {
        self.child.id()
    }

    fn kill_and_wait(&mut self) {
        if matches!(self.child.try_wait(), Ok(Some(_))) {
            return;
        }
        stop_child(&mut self.child);
    }

    fn shutdown(mut self) {
        self.kill_and_wait();
        verify_port_free(self.port);
    }
}

impl Drop for ServerGuard {
    fn drop(&mut self) {
        self.kill_and_wait();
    }
}

/// Stop a spawned serve child: ask it to exit on SIGTERM (Unix),
/// wait up to `CHILD_SHUTDOWN_GRACE` for it to comply, then
/// force-kill and reap it. Without the grace bound a stuck drain
/// would stall cell teardown; without SIGTERM the child never gets
/// to shut down cleanly. Off Unix there is no SIGTERM in std, so
/// force-kill immediately.
fn stop_child(child: &mut Child) {
    #[cfg(unix)]
    {
        // SAFETY: `child` is a live, not-yet-waited process spawned
        // by this process, so its pid cannot have been reused.
        unsafe {
            libc::kill(child.id() as libc::pid_t, libc::SIGTERM);
        }
        if wait_child_exit(child, CHILD_SHUTDOWN_GRACE) {
            return;
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(unix)]
fn wait_child_exit(child: &mut Child, grace: Duration) -> bool {
    let deadline = Instant::now() + grace;
    loop {
        if matches!(child.try_wait(), Ok(Some(_))) {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}

/// Whether anything already accepts connections on the bench port.
/// A foreign `oris serve` answering readiness while our child died
/// on bind would silently benchmark the wrong server, so the port
/// is probed before spawning (and the child re-checked after the
/// first ready response below).
fn port_accepts_connections(port: u16) -> bool {
    TcpStream::connect(("127.0.0.1", port)).is_ok()
}

fn verify_port_free(port: u16) {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match TcpStream::connect(("127.0.0.1", port)) {
            Ok(_) => {
                if Instant::now() >= deadline {
                    eprintln!(
                        "oris bench: warning: port {port} still accepts connections \
                         after stopping the bench server child"
                    );
                    return;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(_) => return,
        }
    }
}

fn spawn_server(
    engine: EngineArg,
    models_dir: &Path,
    port: u16,
    threads: u32,
) -> Result<(ServerGuard, f64), String> {
    if port_accepts_connections(port) {
        return Err(format!(
            "port {port} already accepts connections; stop the running \
             `oris serve` first or pass --port to bench server"
        ));
    }
    let exe = std::env::current_exe().map_err(|e| format!("locating current exe: {e}"))?;
    let start = Instant::now();
    let child = Command::new(&exe)
        .arg("serve")
        .args(["--engine", backend_name(engine)])
        .args(["--host", "127.0.0.1"])
        .args(["--port", &port.to_string()])
        .args(["--models-dir", &models_dir.to_string_lossy()])
        .args(["--threads", &threads.to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .spawn()
        .map_err(|e| format!("spawning `{}` serve: {e}", exe.display()))?;
    let mut guard = ServerGuard { child, port };

    let ready_url = format!("http://127.0.0.1:{port}/health/ready");
    let agent = http_agent(Duration::from_secs(2));
    let deadline = Instant::now() + CHILD_READY_TIMEOUT;
    loop {
        if let Ok(Some(status)) = guard.child.try_wait() {
            return Err(format!(
                "bench server child exited early ({status}) before answering \
                 {ready_url}; the port may be in use or the engine failed to load"
            ));
        }
        match agent.get(&ready_url).call() {
            Ok(response) if response.status().as_u16() == 200 => {
                // Something answered ready; make sure it is our
                // child and it is still running (a foreign server
                // can win the port while our child dies on bind).
                if let Ok(Some(status)) = guard.child.try_wait() {
                    return Err(format!(
                        "bench server child exited early ({status}) before answering \
                         {ready_url}; the port may be in use or the engine failed to load"
                    ));
                }
                return Ok((guard, elapsed_ms(start)));
            }
            _ => {}
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "bench server child did not become ready at {ready_url} \
                 within {}s",
                CHILD_READY_TIMEOUT.as_secs()
            ));
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

fn base_url(port: u16) -> String {
    format!("http://127.0.0.1:{port}")
}

fn build_multipart(wav: &[u8], boundary: &str) -> Vec<u8> {
    let mut body = Vec::with_capacity(wav.len() + 256);
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; \
             filename=\"0.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(wav);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    body
}

struct HttpCtx<'a> {
    agent: &'a ureq::Agent,
    base: &'a str,
    kind: BenchKind,
    stt: Option<&'a SttFixture>,
    tts: Option<&'a TtsFixture>,
    voice: &'a str,
}

impl HttpCtx<'_> {
    fn once(&self, seq: u64) -> RawRep {
        let start = Instant::now();
        match self.kind {
            BenchKind::Stt => {
                let fixture = self.stt.expect("stt fixture");
                let boundary = format!("----oris-bench-{}-{seq}", std::process::id());
                let body = build_multipart(&fixture.bytes, &boundary);
                let url = format!("{}/v1/audio/transcriptions", self.base);
                let result = self
                    .agent
                    .post(&url)
                    .header(
                        "content-type",
                        format!("multipart/form-data; boundary={boundary}"),
                    )
                    .send(body);
                match result {
                    Ok(mut response) => {
                        let status = response.status().as_u16();
                        let bytes = response.body_mut().read_to_vec().unwrap_or_default();
                        let latency_ms = elapsed_ms(start);
                        let text = if status == 200 {
                            serde_json::from_slice::<serde_json::Value>(&bytes)
                                .ok()
                                .and_then(|v| v["text"].as_str().map(str::to_string))
                        } else {
                            None
                        };
                        match text {
                            Some(text) => RawRep {
                                latency_ms,
                                engine_ms: None,
                                transcript: Some(text),
                                output_duration_s: None,
                                wav_bytes: Some(fixture.bytes.len()),
                                failed: false,
                            },
                            None => RawRep::failed(latency_ms, Some(fixture.bytes.len())),
                        }
                    }
                    Err(_) => RawRep::failed(elapsed_ms(start), Some(fixture.bytes.len())),
                }
            }
            BenchKind::Tts => {
                let fixture = self.tts.expect("tts fixture");
                let payload = serde_json::json!({
                    "input": fixture.text,
                    "voice": self.voice,
                    "response_format": "wav",
                })
                .to_string();
                let url = format!("{}/v1/audio/speech", self.base);
                let result = self
                    .agent
                    .post(&url)
                    .header("content-type", "application/json")
                    .send(payload);
                match result {
                    Ok(mut response) => {
                        let status = response.status().as_u16();
                        let bytes = response.body_mut().read_to_vec().unwrap_or_default();
                        let latency_ms = elapsed_ms(start);
                        let duration_s = if status == 200 {
                            wav_duration_s(&bytes)
                        } else {
                            None
                        };
                        match duration_s {
                            Some(duration_s) => RawRep {
                                latency_ms,
                                engine_ms: None,
                                transcript: None,
                                output_duration_s: Some(duration_s),
                                wav_bytes: Some(bytes.len()),
                                failed: false,
                            },
                            None => RawRep::failed(latency_ms, Some(bytes.len())),
                        }
                    }
                    Err(_) => RawRep::failed(elapsed_ms(start), None),
                }
            }
        }
    }

    fn run_sequential(&self, warmup: u32, reps: u32) -> Vec<RawRep> {
        let mut seq: u64 = 0;
        for _ in 0..warmup {
            seq += 1;
            let _ = self.once(seq);
        }
        (0..reps)
            .map(|_| {
                seq += 1;
                self.once(seq)
            })
            .collect()
    }
}

fn fetch_voice(agent: &ureq::Agent, base: &str, engine: EngineArg) -> String {
    let fallback = match engine {
        EngineArg::Sherpa => "af".to_string(),
        EngineArg::Nspeech => "af_heart".to_string(),
    };
    let url = format!("{base}/v1/audio/voices");
    let result = agent.get(&url).call();
    let Ok(mut response) = result else {
        eprintln!("oris bench: warning: fetching voices failed; using fallback {fallback}");
        return fallback;
    };
    let Ok(bytes) = response.body_mut().read_to_vec() else {
        return fallback;
    };
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return fallback;
    };
    let Some(voices) = value["voices"].as_array() else {
        return fallback;
    };
    let ids: Vec<String> = voices
        .iter()
        .filter_map(|v| v["id"].as_str().map(str::to_string))
        .collect();
    let picked = pick_voice(&ids);
    if picked.is_empty() { fallback } else { picked }
}

fn run_server_latency_cell(
    params: &BenchParams,
    models_dir: &Path,
    threads: u32,
    kind: BenchKind,
    stt: Option<&SttFixture>,
    tts: Option<&TtsFixture>,
) -> Result<Cell, String> {
    let loadavg_before = read_loadavg1();
    let (guard, cold_start_ms) = spawn_server(params.engine, models_dir, params.port, threads)?;
    let pid = guard.pid();
    let (idle_rss_mib, _) = rss_mib_for_pid(Some(pid));
    let base = base_url(params.port);
    let agent = http_agent(HTTP_TIMEOUT);
    let voice = if kind == BenchKind::Tts {
        fetch_voice(&agent, &base, params.engine)
    } else {
        String::new()
    };
    let ctx = HttpCtx {
        agent: &agent,
        base: &base,
        kind,
        stt,
        tts,
        voice: &voice,
    };
    let raw = ctx.run_sequential(params.warmup, params.reps);
    let loadavg_after = read_loadavg1();
    let spec = CellSpec {
        backend: backend_name(params.engine),
        kind,
        mode: "server",
        fixture_id: match kind {
            BenchKind::Stt => stt.expect("stt fixture").id.as_str(),
            BenchKind::Tts => tts.expect("tts fixture").id.as_str(),
        },
        threads,
        concurrency: 1,
        cold_start_ms,
        idle_rss_mib,
        peak_pid: Some(pid),
        loadavg_before,
        loadavg_after,
        stt_duration_s: stt.map_or(0.0, |f| f.duration_s),
        tts_fixture: tts,
        throughput_elapsed_s: None,
    };
    let cell = build_cell(&spec, raw);
    guard.shutdown();
    Ok(cell)
}

fn run_concurrency_cell(
    params: &BenchParams,
    models_dir: &Path,
    threads: u32,
    concurrency: u32,
    kind: BenchKind,
    stt: Option<&SttFixture>,
    tts: Option<&TtsFixture>,
) -> Result<Cell, String> {
    let loadavg_before = read_loadavg1();
    let (guard, cold_start_ms) = spawn_server(params.engine, models_dir, params.port, threads)?;
    let pid = guard.pid();
    let (idle_rss_mib, _) = rss_mib_for_pid(Some(pid));
    let base = base_url(params.port);
    let probe_agent = http_agent(HTTP_TIMEOUT);
    let voice = if kind == BenchKind::Tts {
        fetch_voice(&probe_agent, &base, params.engine)
    } else {
        String::new()
    };
    // Sequential warmup on the probe connection before the window opens.
    {
        let ctx = HttpCtx {
            agent: &probe_agent,
            base: &base,
            kind,
            stt,
            tts,
            voice: &voice,
        };
        let mut seq: u64 = 0;
        for _ in 0..params.warmup {
            seq += 1;
            let _ = ctx.once(seq);
        }
    }

    let collected: Arc<Mutex<Vec<RawRep>>> = Arc::new(Mutex::new(Vec::new()));
    let window_start = Instant::now();
    let deadline = window_start + Duration::from_secs(params.window_secs);
    std::thread::scope(|scope| {
        for worker in 0..concurrency {
            let collected = Arc::clone(&collected);
            let base_ref = &base;
            let voice_ref = voice.as_str();
            scope.spawn(move || {
                let agent = http_agent(HTTP_TIMEOUT);
                let ctx = HttpCtx {
                    agent: &agent,
                    base: base_ref,
                    kind,
                    stt,
                    tts,
                    voice: voice_ref,
                };
                let mut seq: u64 = u64::from(worker) * 1_000_000;
                while Instant::now() < deadline {
                    seq += 1;
                    let raw = ctx.once(seq);
                    if let Ok(mut guard) = collected.lock() {
                        guard.push(raw);
                    }
                }
            });
        }
    });
    let elapsed_s = window_start.elapsed().as_secs_f64();
    let raw = Arc::try_unwrap(collected)
        .map(|mutex| mutex.into_inner().unwrap_or_default())
        .unwrap_or_default();
    let loadavg_after = read_loadavg1();
    let spec = CellSpec {
        backend: backend_name(params.engine),
        kind,
        mode: "server",
        fixture_id: match kind {
            BenchKind::Stt => stt.expect("stt fixture").id.as_str(),
            BenchKind::Tts => tts.expect("tts fixture").id.as_str(),
        },
        threads,
        concurrency,
        cold_start_ms,
        idle_rss_mib,
        peak_pid: Some(pid),
        loadavg_before,
        loadavg_after,
        stt_duration_s: stt.map_or(0.0, |f| f.duration_s),
        tts_fixture: tts,
        throughput_elapsed_s: Some(elapsed_s),
    };
    let cell = build_cell(&spec, raw);
    guard.shutdown();
    Ok(cell)
}

/// Mean valid latency of paired in-process engine reps for one fixture, used
/// only to derive `http_overhead_ms` for the matching server cell.
fn paired_engine_mean(
    params: &BenchParams,
    threads: u32,
    kind: BenchKind,
    stt: Option<&SttFixture>,
    tts: Option<&TtsFixture>,
    loaded: &dyn Engine,
    voice: &str,
) -> Option<f64> {
    let raw = run_engine_reps(loaded, kind, stt, tts, voice, params.warmup, params.reps);
    let spec = CellSpec {
        backend: backend_name(params.engine),
        kind,
        mode: "engine",
        fixture_id: match kind {
            BenchKind::Stt => stt.expect("stt fixture").id.as_str(),
            BenchKind::Tts => tts.expect("tts fixture").id.as_str(),
        },
        threads,
        concurrency: 1,
        cold_start_ms: 0.0,
        idle_rss_mib: 0.0,
        peak_pid: None,
        loadavg_before: 0.0,
        loadavg_after: 0.0,
        stt_duration_s: stt.map_or(0.0, |f| f.duration_s),
        tts_fixture: tts,
        throughput_elapsed_s: None,
    };
    let cell = build_cell(&spec, raw);
    if cell.n_valid > 0 {
        Some(cell.latency_ms.mean)
    } else {
        None
    }
}

fn run_server(params: &BenchParams, models_dir: &Path) -> Result<Report, String> {
    let fixtures = load_fixtures(params, models_dir)?;
    let mut report = new_report(params, &fixtures);

    for &threads in &params.threads {
        // Index ranges of this thread level's latency cells in report.cells,
        // so paired overhead can be filled in afterwards.
        let latency_start = report.cells.len();
        if params.want_stt {
            let stt = fixtures.stt.as_ref().expect("stt fixture loaded");
            report.cells.push(run_server_latency_cell(
                params,
                models_dir,
                threads,
                BenchKind::Stt,
                Some(stt),
                None,
            )?);
        }
        if params.want_tts {
            for tts in &fixtures.tts {
                report.cells.push(run_server_latency_cell(
                    params,
                    models_dir,
                    threads,
                    BenchKind::Tts,
                    None,
                    Some(tts),
                )?);
            }
        }
        let latency_end = report.cells.len();

        // Paired engine cells (not emitted): same fixtures/threads as the
        // latency cells above, one engine load per kind.
        if params.want_stt {
            let stt = fixtures.stt.as_ref().expect("stt fixture loaded");
            let engine = load_engine(params.engine, BenchKind::Stt, models_dir, threads)?;
            if let Some(mean) = paired_engine_mean(
                params,
                threads,
                BenchKind::Stt,
                Some(stt),
                None,
                engine.as_ref(),
                "",
            ) {
                // The STT latency cell for this thread level is the first in
                // the range (STT runs before TTS).
                report.cells[latency_start].http_overhead_ms =
                    Some(report.cells[latency_start].latency_ms.mean - mean);
            }
        }
        if params.want_tts {
            let engine = load_engine(params.engine, BenchKind::Tts, models_dir, threads)?;
            let voice_ids: Vec<String> = engine.voices().iter().map(|v| v.id.clone()).collect();
            let voice = pick_voice(&voice_ids);
            let first_tts_index = latency_start + usize::from(params.want_stt);
            for (offset, tts) in fixtures.tts.iter().enumerate() {
                let index = first_tts_index + offset;
                if index >= latency_end {
                    break;
                }
                if let Some(mean) = paired_engine_mean(
                    params,
                    threads,
                    BenchKind::Tts,
                    None,
                    Some(tts),
                    engine.as_ref(),
                    &voice,
                ) {
                    report.cells[index].http_overhead_ms =
                        Some(report.cells[index].latency_ms.mean - mean);
                }
            }
        }

        // Concurrency window cells: fresh server per cell.
        for &concurrency in &params.concurrency {
            if params.want_stt {
                let stt = fixtures.stt.as_ref().expect("stt fixture loaded");
                report.cells.push(run_concurrency_cell(
                    params,
                    models_dir,
                    threads,
                    concurrency,
                    BenchKind::Stt,
                    Some(stt),
                    None,
                )?);
            }
            if params.want_tts {
                for tts in &fixtures.tts {
                    report.cells.push(run_concurrency_cell(
                        params,
                        models_dir,
                        threads,
                        concurrency,
                        BenchKind::Tts,
                        None,
                        Some(tts),
                    )?);
                }
            }
        }
    }
    Ok(report)
}

// ---------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------

fn print_table(report: &Report) {
    println!(
        "{:<8} {:<4} {:<16} {:<8} {:>3} {:>3} {:>7} {:>10} {:>10} {:>8} {:>10} {:>10}",
        "backend",
        "kind",
        "fixture",
        "mode",
        "thr",
        "con",
        "n_valid",
        "lat_p50",
        "lat_p95",
        "rtf_p50",
        "cold_ms",
        "overhead"
    );
    for cell in &report.cells {
        let overhead = cell
            .http_overhead_ms
            .map(|v| format!("{v:.3}"))
            .unwrap_or_else(|| "-".to_string());
        println!(
            "{:<8} {:<4} {:<16} {:<8} {:>3} {:>3} {:>7} {:>10.3} {:>10.3} {:>8.4} {:>10.1} {:>10}",
            cell.backend,
            cell.kind,
            cell.fixture_id,
            cell.mode,
            cell.threads,
            cell.concurrency,
            cell.n_valid,
            cell.latency_ms.p50,
            cell.latency_ms.p95,
            cell.rtf.p50,
            cell.cold_start_ms,
            overhead
        );
        if cell.n_invalid > 0 || cell.host.host_polluted {
            println!(
                "  warning: {} invalid rep(s); host_polluted={} (loadavg {:.2} -> {:.2})",
                cell.n_invalid,
                cell.host.host_polluted,
                cell.host.loadavg_before,
                cell.host.loadavg_after
            );
        }
    }
}

fn finish_named(report: &Report, requested: Option<PathBuf>) -> Result<(), String> {
    let path = requested.unwrap_or_else(|| {
        PathBuf::from(format!("oris-bench-{}.json", compact_utc(now_unix_secs())))
    });
    let json = serde_json::to_string_pretty(report)
        .map_err(|e| format!("serialising bench report: {e}"))?;
    fs::write(&path, json).map_err(|e| format!("writing {}: {e}", path.display()))?;
    print_table(report);
    println!("wrote {}", path.display());

    let zero_valid: Vec<&Cell> = report.cells.iter().filter(|c| c.n_valid == 0).collect();
    if !zero_valid.is_empty() {
        let description = zero_valid
            .iter()
            .map(|c| {
                format!(
                    "{} {} fixture={} mode={} concurrency={}",
                    c.backend, c.kind, c.fixture_id, c.mode, c.concurrency
                )
            })
            .collect::<Vec<_>>()
            .join("; ");
        return Err(format!(
            "{} cell(s) produced zero valid reps: {description}",
            zero_valid.len()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cell_with(raw: Vec<RawRep>) -> Cell {
        let spec = CellSpec {
            backend: "sherpa",
            kind: BenchKind::Stt,
            mode: "engine",
            fixture_id: "0",
            threads: 4,
            concurrency: 1,
            cold_start_ms: 1.0,
            idle_rss_mib: 1.0,
            peak_pid: None,
            loadavg_before: 1.0,
            loadavg_after: 1.0,
            stt_duration_s: 2.0,
            tts_fixture: None,
            throughput_elapsed_s: None,
        };
        build_cell(&spec, raw)
    }

    fn stt_raw(text: &str, latency_ms: f64) -> RawRep {
        RawRep {
            latency_ms,
            engine_ms: Some(latency_ms),
            transcript: Some(text.to_string()),
            output_duration_s: None,
            wav_bytes: Some(10),
            failed: false,
        }
    }

    #[test]
    fn nspeech_pool_once_hint_matches_pool_errors_only() {
        let pool_error = "rayon thread pool already initialized with 4 threads; \
                          cannot load the nspeech engine with 8 threads in the same process";
        let hint = nspeech_pool_once_hint(pool_error).expect("pool error gets a hint");
        assert!(hint.contains("one `oris bench` invocation per --threads value"));
        assert!(
            nspeech_pool_once_hint("rayon global thread pool was already initialized").is_some()
        );
        assert!(nspeech_pool_once_hint("model file not found: moonshine_q8_0.gguf").is_none());
    }

    #[cfg(unix)]
    #[test]
    fn stop_child_terminates_live_child_within_grace() {
        let mut sleeper = Command::new("sleep")
            .arg("30")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn sleep");
        // A short grace of patience is not enough to exit on its own...
        assert!(
            !wait_child_exit(&mut sleeper, Duration::from_millis(50)),
            "sleep must still be running after a short grace"
        );
        // ...but stop_child's SIGTERM ends it well within the
        // force-kill grace, and it is reaped (try_wait reports a
        // status instead of leaving a zombie).
        let start = Instant::now();
        stop_child(&mut sleeper);
        assert!(
            start.elapsed() < Duration::from_secs(1),
            "SIGTERM should stop sleep promptly, took {:?}",
            start.elapsed()
        );
        assert!(matches!(sleeper.try_wait(), Ok(Some(_))));
    }

    #[test]
    fn port_accepts_connections_tracks_listener() {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        assert!(port_accepts_connections(port), "bound port must accept");
        drop(listener);
        // Poll like verify_port_free: a just-released ephemeral port can
        // still appear to accept briefly (lingering backlog state, or a
        // parallel test transiently re-binding the same ephemeral port),
        // so a single immediate probe is a race, not a contract.
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if !port_accepts_connections(port) {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "released port must refuse connections"
            );
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    #[test]
    fn percentile_nearest_rank_edges() {
        let values: Vec<f64> = (1..=20).map(f64::from).collect();
        assert_eq!(percentile_nearest_rank(&values, 50.0), 10.0);
        assert_eq!(percentile_nearest_rank(&values, 95.0), 19.0);
        assert_eq!(percentile_nearest_rank(&values, 100.0), 20.0);
        assert_eq!(percentile_nearest_rank(&values, 0.0), 1.0);
        assert_eq!(percentile_nearest_rank(&[42.0], 95.0), 42.0);
        assert_eq!(percentile_nearest_rank(&[], 95.0), 0.0);
    }

    #[test]
    fn stats_mean_min_max_p50_p95() {
        let stats = stats_from(&[30.0, 10.0, 20.0, 40.0]);
        assert_eq!(stats.mean, 25.0);
        assert_eq!(stats.min, 10.0);
        assert_eq!(stats.max, 40.0);
        assert_eq!(stats.p50, 20.0);
        assert_eq!(stats.p95, 40.0);
        let empty = stats_from(&[]);
        assert_eq!(empty.mean, 0.0);
        assert_eq!(empty.p95, 0.0);
    }

    #[test]
    fn modal_picks_most_frequent_with_earliest_tiebreak() {
        assert_eq!(modal_text(&["a", "b", "a", "b", "a"]).as_deref(), Some("a"));
        assert_eq!(modal_text(&["x", "y"]).as_deref(), Some("x"));
        assert_eq!(modal_text(&[]), None);
    }

    #[test]
    fn stt_validity_uses_modal_transcript() {
        let cell = cell_with(vec![
            stt_raw("hello world", 100.0),
            stt_raw("hello world", 120.0),
            stt_raw("garbled", 50.0),
            RawRep::failed(10.0, Some(10)),
        ]);
        assert_eq!(cell.n_valid, 2);
        assert_eq!(cell.n_invalid, 2);
        assert!(cell.reps[0].valid);
        assert!(!cell.reps[2].valid);
        assert!(!cell.reps[3].valid);
        // rtf = latency_s / fixture duration (2 s).
        assert_eq!(cell.reps[0].rtf, Some(0.05));
        assert_eq!(cell.reps[0].output_transcript_chars, Some(11));
        assert_eq!(cell.reps[0].output_duration_s, None);
    }

    #[test]
    fn tts_validity_uses_median_duration_window() {
        let fixture = TtsFixture {
            id: "voxline".to_string(),
            text: "The quick brown fox jumps over the lazy dog.".to_string(),
            chars: 44,
            words: 9,
            sha256: sha256_hex(b"vox"),
        };
        let mut raw: Vec<RawRep> = Vec::new();
        for duration in [2.0, 2.0, 2.0, 2.0, 5.0] {
            raw.push(RawRep {
                latency_ms: 100.0,
                engine_ms: None,
                transcript: None,
                output_duration_s: Some(duration),
                wav_bytes: Some(44),
                failed: false,
            });
        }
        let spec = CellSpec {
            backend: "sherpa",
            kind: BenchKind::Tts,
            mode: "engine",
            fixture_id: "voxline",
            threads: 4,
            concurrency: 1,
            cold_start_ms: 1.0,
            idle_rss_mib: 1.0,
            peak_pid: None,
            loadavg_before: 1.0,
            loadavg_after: 1.0,
            stt_duration_s: 0.0,
            tts_fixture: Some(&fixture),
            throughput_elapsed_s: None,
        };
        let cell = build_cell(&spec, raw);
        assert_eq!(cell.n_valid, 4);
        assert_eq!(cell.n_invalid, 1);
        assert!(!cell.reps[4].valid);
        assert!(cell.ttfa_ms.is_some());
        assert!(cell.engine_ms.is_none());
        let throughput = cell.throughput.expect("throughput");
        // 4 valid reps * 44 chars over 0.4 s of valid latency.
        assert!((throughput.chars_per_s.unwrap() - 440.0).abs() < 1e-9);
    }

    #[test]
    fn parse_u32_list_validates_entries() {
        assert_eq!(parse_u32_list("1,2,4", "--threads").unwrap(), vec![1, 2, 4]);
        assert_eq!(
            parse_u32_list(" 4 , 4 ,6 ", "--threads").unwrap(),
            vec![4, 6]
        );
        for bad in ["", "0", "1,x", "1,,2", "-1"] {
            assert!(
                parse_u32_list(bad, "--threads").is_err(),
                "{bad:?} must be rejected"
            );
        }
    }

    #[test]
    fn stt_fixture_sha_constant_is_pinned() {
        assert_eq!(
            STT_FIXTURE_SHA256,
            "6bc58a4efdf20daac252b6b1502632601a71efe0308f6757dc1eda34891a7e4f"
        );
        assert_eq!(STT_FIXTURE_SHA256.len(), 64);
        assert!(STT_FIXTURE_SHA256.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn sha256_hex_known_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn tts_fixture_parsing_computes_counts() {
        let contents = r#"[{"id":"short","text":"Hello world.","chars":12,"words":2}]"#;
        let fixtures = parse_tts_fixtures(contents).unwrap();
        assert_eq!(fixtures.len(), 1);
        assert_eq!(fixtures[0].id, "short");
        assert_eq!(fixtures[0].chars, 12);
        assert_eq!(fixtures[0].words, 2);
        assert!(parse_tts_fixtures("[]").is_err());
        assert!(parse_tts_fixtures("not json").is_err());
    }

    #[test]
    fn utc_formatting_known_instants() {
        assert_eq!(format_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_utc(86_400), "1970-01-02T00:00:00Z");
        assert_eq!(format_utc(1_700_000_000), "2023-11-14T22:13:20Z");
        assert_eq!(compact_utc(0), "19700101T000000Z");
    }

    #[test]
    fn loadavg_and_status_parsing() {
        assert_eq!(parse_first_float("3.50 2.10 1.90 4/1234 5678"), Some(3.5));
        assert_eq!(parse_first_float("{ 1.25 2.50 3.75 }"), Some(1.25));
        let status = "Name:\toris\nVmRSS:\t  2048 kB\nVmHWM:\t 4096 kB\n";
        assert_eq!(parse_status_kib(status, "VmRSS:"), Some(2048));
        assert_eq!(parse_status_kib(status, "VmHWM:"), Some(4096));
        assert_eq!(parse_status_kib(status, "VmSize:"), None);
    }

    #[test]
    fn wav_duration_from_header() {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut buffer = Cursor::new(Vec::new());
        {
            let mut writer = hound::WavWriter::new(&mut buffer, spec).unwrap();
            for _ in 0..8_000 {
                writer.write_sample(1_000i16).unwrap();
            }
            writer.finalize().unwrap();
        }
        assert_eq!(wav_duration_s(buffer.into_inner().as_slice()), Some(0.5));
        assert_eq!(wav_duration_s(b"not a wav"), None);
    }

    #[test]
    fn multipart_body_frames_the_wav() {
        let body = build_multipart(b"RIFFdata", "BOUNDARY");
        let text = String::from_utf8_lossy(&body);
        assert!(text.starts_with("--BOUNDARY\r\n"));
        assert!(text.contains("name=\"file\""));
        assert!(text.contains("RIFFdata"));
        assert!(text.ends_with("\r\n--BOUNDARY--\r\n"));
    }

    #[test]
    fn report_json_shape_is_schema_v1() {
        let mut cell = cell_with(vec![stt_raw("hello world", 100.0)]);
        cell.http_overhead_ms = Some(2.5);
        let report = Report {
            schema_version: 1,
            tool: ToolInfo {
                name: "oris bench".to_string(),
                version: "0.1.0".to_string(),
                git_sha: "deadbeef".to_string(),
            },
            created_at_utc: "1970-01-01T00:00:00Z".to_string(),
            host: HostInfo {
                cpu_model: "test cpu".to_string(),
                logical_cpus: 12,
                ram_gib: 62.0,
            },
            fixtures: vec![FixtureInfo {
                id: "0".to_string(),
                sha256: STT_FIXTURE_SHA256.to_string(),
                duration_s: 6.625,
                sample_rate: 16_000,
                channels: 1,
            }],
            run_config: RunConfig {
                warmup_reps: 3,
                measured_reps: 20,
                threads_sweep: vec![1, 2, 4],
                concurrency_sweep: vec![1, 2],
            },
            cells: vec![cell],
        };
        let value = serde_json::to_value(&report).unwrap();
        assert_eq!(value["schema_version"], 1);
        assert_eq!(value["tool"]["name"], "oris bench");
        assert_eq!(value["tool"]["git_sha"], "deadbeef");
        assert!(value["host"]["cpu_model"].as_str().is_some());
        assert_eq!(value["fixtures"][0]["duration_s"], 6.625);
        assert_eq!(
            value["run_config"]["threads_sweep"],
            serde_json::json!([1, 2, 4])
        );
        let cell = &value["cells"][0];
        assert_eq!(cell["backend"], "sherpa");
        assert_eq!(
            cell["model"]["sha256"],
            primary_model(EngineArg::Sherpa, BenchKind::Stt).1
        );
        assert_eq!(cell["kind"], "stt");
        assert_eq!(cell["mode"], "engine");
        assert_eq!(cell["n_valid"], 1);
        assert!(cell["latency_ms"]["p95"].as_f64().is_some());
        assert!(cell["engine_ms"]["mean"].as_f64().is_some());
        // Server-only fields are present as explicit nulls on engine cells,
        // and TTS-only ttfa is null for STT.
        assert!(cell["ttfa_ms"].is_null());
        assert_eq!(cell["http_overhead_ms"], 2.5);
        assert!(cell["throughput"]["req_per_s"].as_f64().is_some());
        let rep = &cell["reps"][0];
        assert_eq!(rep["i"], 1);
        assert_eq!(rep["valid"], true);
        assert_eq!(rep["output_transcript_chars"], 11);
    }
}
