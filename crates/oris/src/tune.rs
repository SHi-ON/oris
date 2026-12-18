//! `oris tune`: measure installed registry models per engine and
//! persist the measured picks to the `[tune]` table of `oris.yaml`.
//!
//! Semantics (plan D1, vox-adapted): sweep thread counts
//! `{1, 2, 4, 6}` (clamped to the usable CPU count) for each installed
//! batch-capable candidate of the selected engine. Each
//! `(model, threads)` cell is loaded fresh, warmed up once (discarded),
//! then measured over `--runs` reps (default 3, clamped to `1..=20`);
//! table numbers are medians. STT picks prefer word accuracy within an
//! RTF budget of `0.30` (ties within `0.02` accuracy go to the fastest;
//! with no reference text the lowest-thread in-budget cell wins; with
//! nothing in budget the fastest overall wins). TTS picks the fastest
//! RTF. Only measured values are written: fields for a direction that
//! was not measured are omitted entirely.
//!
//! The `[tune]` write merges into the chosen config file through a
//! serde_yaml `Value` round-trip, so other keys survive; the whole
//! file is rewritten and YAML comments are lost (documented in
//! `--help`). `--dry-run` enumerates installed candidates without
//! loading any engine or writing; `--no-save` measures and prints but
//! never writes.

use std::collections::HashMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use clap::Args;
use oris_core::{Audio16kMono, Engine, SynthOpts, TranscribeOpts, models};
use serde::Deserialize;

use crate::serve::EngineArg;

/// STT RTF budget for the accuracy-preferring pick (plan D1).
const STT_RTF_BUDGET: f64 = 0.30;
/// Accuracy window (better than this loses to the fastest in-window cell).
const STT_ACCURACY_TIE: f64 = 0.02;
/// Reference transcript for the bench fixture `0.wav` (nightfall clip).
const FIXTURE_REFERENCE_TEXT: &str = "After early nightfall, the yellow lamps would light up here and there \
     the squalid quarter of the brothels.";
/// Minimum `--sample` duration in seconds.
const MIN_SAMPLE_SECS: f64 = 0.5;
/// Number of leading `tts.json` entries synthesized per TTS rep.
const TTS_FIXTURE_COUNT: usize = 2;
/// Built-in TTS texts used when `tts.json` cannot be read.
const FALLBACK_TTS_TEXTS: [&str; 2] = [
    "Hello world.",
    "The quick brown fox jumps over the lazy dog.",
];

#[derive(Debug, Args)]
pub struct TuneArgs {
    /// Enumerate installed candidates and print a dry-run
    /// recommendation without loading engines or writing anything.
    #[arg(long)]
    pub dry_run: bool,
    /// Measure and print, but do not write the `[tune]` table.
    #[arg(long)]
    pub no_save: bool,
    /// Sample WAV (16 kHz mono 16-bit, at least 0.5 s) to transcribe.
    /// Without a reference text, word accuracy is skipped. Default:
    /// the bench fixture `stt/0.wav` under `--fixtures-dir`.
    #[arg(long, value_name = "WAV")]
    pub sample: Option<PathBuf>,
    /// Measured reps per (model, threads) cell after one warmup.
    /// Clamped to 1..=20.
    #[arg(long, default_value_t = 3)]
    pub runs: u32,
    /// Engine thread counts to sweep, comma-separated. Each value is
    /// clamped to the usable CPU count and de-duplicated after
    /// clamping.
    #[arg(long, default_value = "1,2,4,6")]
    pub threads: String,
    /// Inference backend.
    #[cfg_attr(feature = "nspeech", arg(long, value_enum, default_value_t = EngineArg::Sherpa))]
    #[cfg_attr(
        not(feature = "nspeech"),
        arg(
            long,
            value_enum,
            default_value_t = EngineArg::Sherpa,
            help = "Inference backend. (nspeech requires a build with --features nspeech)"
        )
    )]
    pub engine: EngineArg,
    /// Config file whose `[tune]` table is written (created if
    /// missing). Default: `$ORIS_CONFIG`, then a discovered
    /// `oris.yaml`, then `./oris.yaml`. Saving rewrites the whole
    /// file as YAML (other keys are preserved; comments are lost).
    #[arg(long, value_name = "PATH")]
    pub config: Option<PathBuf>,
    /// Fixtures directory (STT wav under `stt/`, TTS texts in
    /// `tts.json`); used when `--sample` is not given.
    #[arg(long, default_value = "benches/fixtures")]
    pub fixtures_dir: PathBuf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Stt,
    Tts,
}

impl Kind {
    fn label(self) -> &'static str {
        match self {
            Kind::Stt => "stt",
            Kind::Tts => "tts",
        }
    }
}

/// One batch-capable registry candidate for an engine. `model` is the
/// primary registry name recorded in `[tune]`; `download_hint` names
/// every registry entry the load needs.
#[derive(Debug, Clone, Copy)]
struct Candidate {
    kind: Kind,
    model: &'static str,
    download_hint: &'static str,
}

fn candidates_for(engine: EngineArg) -> Vec<Candidate> {
    match engine {
        EngineArg::Sherpa => vec![
            Candidate {
                kind: Kind::Stt,
                model: "sherpa-whisper-tiny-en",
                download_hint: "sherpa-whisper-tiny-en",
            },
            Candidate {
                kind: Kind::Tts,
                model: "sherpa-kokoro-int8-en",
                download_hint: "sherpa-kokoro-int8-en sherpa-lexicon-en-us",
            },
        ],
        EngineArg::Nspeech => vec![
            Candidate {
                kind: Kind::Stt,
                model: "nspeech-moonshine",
                download_hint: "nspeech-moonshine nspeech-moonshine-config \
                                nspeech-moonshine-tokenizer",
            },
            Candidate {
                kind: Kind::Tts,
                model: "nspeech-kokoro",
                download_hint: "nspeech-kokoro nspeech-kokoro-config \
                                nspeech-kokoro-voice-af-heart nspeech-us-gold \
                                nspeech-us-silver",
            },
        ],
    }
}

fn engine_name(engine: EngineArg) -> &'static str {
    match engine {
        EngineArg::Sherpa => "sherpa",
        EngineArg::Nspeech => "nspeech",
    }
}

fn registry_all_downloaded(names: &[&str], models_dir: &Path) -> bool {
    names
        .iter()
        .all(|name| models::find(name).is_some_and(|info| info.is_downloaded(models_dir)))
}

/// Whether `candidate` is installed (loadable) under `models_dir`.
/// Sherpa halves use the adapters' own presence checks (they accept
/// flat, registry, tarball, and HF-snapshot layouts); the nspeech
/// sets check their registry entries at recorded sizes.
fn candidate_installed(candidate: &Candidate, models_dir: &Path) -> bool {
    match candidate.model {
        "sherpa-whisper-tiny-en" => {
            #[cfg(feature = "sherpa")]
            {
                oris_sherpa::SherpaStt::model_present(models_dir)
            }
            #[cfg(not(feature = "sherpa"))]
            {
                registry_all_downloaded(&[candidate.model], models_dir)
            }
        }
        "sherpa-kokoro-int8-en" => {
            #[cfg(feature = "sherpa")]
            {
                oris_sherpa::SherpaTts::model_present(models_dir)
            }
            #[cfg(not(feature = "sherpa"))]
            {
                registry_all_downloaded(
                    &["sherpa-kokoro-int8-en", "sherpa-lexicon-en-us"],
                    models_dir,
                )
            }
        }
        "nspeech-moonshine" => registry_all_downloaded(
            &[
                "nspeech-moonshine",
                "nspeech-moonshine-config",
                "nspeech-moonshine-tokenizer",
            ],
            models_dir,
        ),
        "nspeech-kokoro" => registry_all_downloaded(
            &[
                "nspeech-kokoro",
                "nspeech-kokoro-config",
                "nspeech-kokoro-voice-af-heart",
                "nspeech-us-gold",
                "nspeech-us-silver",
            ],
            models_dir,
        ),
        _ => false,
    }
}

/// One measured `(model, threads)` cell.
#[derive(Debug, Clone, PartialEq)]
struct Measurement {
    model: String,
    threads: u32,
    load_ms: f64,
    median_ms: f64,
    rtf: f64,
    accuracy: Option<f64>,
}

fn clamp_runs(runs: u32) -> u32 {
    runs.clamp(1, 20)
}

/// Clamp each requested thread count to `available` CPUs and
/// de-duplicate (first occurrence wins). `available == 0` never
/// clamps (unreportable host).
fn clamp_thread_values(requested: &[u32], available: usize) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    for &value in requested {
        let effective = if available == 0 {
            value
        } else {
            value.min(u32::try_from(available).unwrap_or(u32::MAX))
        };
        if !out.contains(&effective) {
            out.push(effective);
        }
    }
    out
}

fn parse_threads_with_available(input: &str, available: usize) -> Result<Vec<u32>, String> {
    let mut requested: Vec<u32> = Vec::new();
    for part in input.split(',') {
        let part = part.trim();
        if part.is_empty() {
            return Err(format!(
                "--threads has an empty entry in {input:?}; expected e.g. \"1,2,4\""
            ));
        }
        let value: u32 = part
            .parse()
            .map_err(|_| format!("--threads entry {part:?} is not a positive integer"))?;
        if value == 0 {
            return Err("--threads entries must be positive, got 0".to_string());
        }
        requested.push(value);
    }
    if requested.is_empty() {
        return Err("--threads must list at least one value".to_string());
    }
    Ok(clamp_thread_values(&requested, available))
}

fn parse_threads(input: &str) -> Result<Vec<u32>, String> {
    let available = std::thread::available_parallelism().map_or(0, |n| n.get());
    let out = parse_threads_with_available(input, available)?;
    if available > 0
        && let Some(&max) = out.iter().max()
        && max as usize == available
        && input
            .split(',')
            .filter_map(|p| p.trim().parse::<u32>().ok())
            .any(|v| v as usize > available)
    {
        eprintln!(
            "oris tune: WARNING: --threads {input:?} exceeds usable CPUs ({available}); \
             clamping the sweep to the usable count"
        );
    }
    Ok(out)
}

fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    }
}

/// Most frequent text; ties resolve to the earliest first occurrence
/// (the bench convention).
fn modal_text(texts: &[String]) -> Option<String> {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for text in texts {
        *counts.entry(text.as_str()).or_default() += 1;
    }
    let mut best: Option<(&str, usize)> = None;
    for text in texts {
        let count = counts[text.as_str()];
        if best.is_none_or(|(_, best_count)| count > best_count) {
            best = Some((text.as_str(), count));
        }
    }
    best.map(|(text, _)| text.to_string())
}

fn normalized_words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|word| {
            word.trim_matches(|c: char| !c.is_alphanumeric())
                .to_ascii_lowercase()
        })
        .filter(|word| !word.is_empty())
        .collect()
}

/// Word accuracy `1 - WER` (word Levenshtein distance over reference
/// words), clamped to `0.0..=1.0`. `None` when the reference has no
/// words (accuracy is then meaningless rather than zero).
fn word_accuracy(hypothesis: &str, reference: &str) -> Option<f64> {
    let reference_words = normalized_words(reference);
    if reference_words.is_empty() {
        return None;
    }
    let hypothesis_words = normalized_words(hypothesis);
    let mut prev: Vec<usize> = (0..=hypothesis_words.len()).collect();
    let mut curr = vec![0usize; hypothesis_words.len() + 1];
    for (i, ref_word) in reference_words.iter().enumerate() {
        curr[0] = i + 1;
        for (j, hyp_word) in hypothesis_words.iter().enumerate() {
            let cost = usize::from(ref_word != hyp_word);
            curr[j + 1] = (prev[j] + cost).min(prev[j + 1] + 1).min(curr[j] + 1);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    let distance = prev[hypothesis_words.len()] as f64;
    Some((1.0 - distance / reference_words.len() as f64).clamp(0.0, 1.0))
}

fn measurable(row: &Measurement) -> bool {
    row.rtf.is_finite() && row.median_ms.is_finite() && row.load_ms.is_finite()
}

/// Fastest-first ordering key shared by every pick: RTF, then median
/// latency, then thread count (lower is cheaper), then model name.
fn fastest<'a>(rows: &[&'a Measurement]) -> Option<&'a Measurement> {
    rows.iter().copied().min_by(|a, b| {
        a.rtf
            .partial_cmp(&b.rtf)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                a.median_ms
                    .partial_cmp(&b.median_ms)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.threads.cmp(&b.threads))
            .then_with(|| a.model.cmp(&b.model))
    })
}

/// STT pick (plan D1): within the RTF budget prefer word accuracy and
/// let the fastest cell win ties within `STT_ACCURACY_TIE` of the best
/// accuracy. With no accuracy anywhere, the lowest-thread in-budget
/// cell wins (cheapest first; document order is thread count, then
/// RTF). With nothing in budget, the fastest measured cell wins.
fn pick_stt(rows: &[Measurement]) -> Option<(Measurement, String)> {
    let usable: Vec<&Measurement> = rows.iter().filter(|r| measurable(r)).collect();
    let fastest_overall = fastest(&usable)?;
    let in_budget: Vec<&Measurement> = usable
        .iter()
        .copied()
        .filter(|r| r.rtf <= STT_RTF_BUDGET)
        .collect();
    if in_budget.is_empty() {
        return Some((
            fastest_overall.clone(),
            format!("no candidate within RTF budget {STT_RTF_BUDGET:.2}; fastest measured"),
        ));
    }
    let with_accuracy: Vec<&Measurement> = in_budget
        .iter()
        .copied()
        .filter(|r| r.accuracy.is_some())
        .collect();
    if let Some(best_accuracy) = with_accuracy
        .iter()
        .filter_map(|r| r.accuracy)
        .reduce(f64::max)
    {
        let leaders: Vec<&Measurement> = with_accuracy
            .iter()
            .copied()
            .filter(|r| {
                r.accuracy
                    .is_some_and(|a| a >= best_accuracy - STT_ACCURACY_TIE)
            })
            .collect();
        let pick = fastest(&leaders).expect("leader set is non-empty");
        return Some((
            pick.clone(),
            format!(
                "best word accuracy {:.1}% within RTF budget {STT_RTF_BUDGET:.2} \
                 (fastest within {:.2} of the best)",
                best_accuracy * 100.0,
                STT_ACCURACY_TIE
            ),
        ));
    }
    let pick = in_budget
        .iter()
        .copied()
        .min_by(|a, b| {
            a.threads
                .cmp(&b.threads)
                .then_with(|| {
                    a.rtf
                        .partial_cmp(&b.rtf)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| a.model.cmp(&b.model))
        })
        .expect("in-budget set is non-empty");
    Some((
        pick.clone(),
        format!(
            "no reference text (accuracy skipped); lowest thread count within \
             RTF budget {STT_RTF_BUDGET:.2}"
        ),
    ))
}

/// TTS pick (plan D1): fastest RTF.
fn pick_tts(rows: &[Measurement]) -> Option<(Measurement, String)> {
    let usable: Vec<&Measurement> = rows.iter().filter(|r| measurable(r)).collect();
    let pick = fastest(&usable)?;
    Some((pick.clone(), "fastest RTF".to_string()))
}

fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

fn yaml_num(value: f64) -> serde_yaml::Value {
    serde_yaml::to_value(round3(value)).unwrap_or(serde_yaml::Value::Null)
}

/// Build the `[tune]` mapping with ONLY measured fields: a direction
/// without a pick contributes no keys at all.
fn tune_yaml_value(
    engine: EngineArg,
    stt: Option<&Measurement>,
    tts: Option<&Measurement>,
    measured_unix: u64,
    machine: &str,
) -> serde_yaml::Value {
    let mut tune = serde_yaml::Mapping::new();
    tune.insert(
        serde_yaml::Value::String("measured_unix".into()),
        serde_yaml::Value::Number(measured_unix.into()),
    );
    tune.insert(
        serde_yaml::Value::String("machine".into()),
        serde_yaml::Value::String(machine.to_string()),
    );
    tune.insert(
        serde_yaml::Value::String("engine".into()),
        serde_yaml::Value::String(engine_name(engine).into()),
    );
    if let Some(stt) = stt {
        tune.insert(
            serde_yaml::Value::String("stt_model".into()),
            serde_yaml::Value::String(stt.model.clone()),
        );
        tune.insert(
            serde_yaml::Value::String("stt_rtf".into()),
            yaml_num(stt.rtf),
        );
        if let Some(accuracy) = stt.accuracy {
            tune.insert(
                serde_yaml::Value::String("stt_word_accuracy".into()),
                yaml_num(accuracy),
            );
        }
    }
    if let Some(tts) = tts {
        tune.insert(
            serde_yaml::Value::String("tts_model".into()),
            serde_yaml::Value::String(tts.model.clone()),
        );
        tune.insert(
            serde_yaml::Value::String("tts_rtf".into()),
            yaml_num(tts.rtf),
        );
    }
    serde_yaml::Value::Mapping(tune)
}

/// Merge `tune_value` (a `[tune]` mapping) into the config file at
/// `path`, preserving every other key via a serde_yaml `Value`
/// round-trip. Creates the file (and parent directories) when
/// missing. The whole file is rewritten; YAML comments are lost.
fn write_tune_config(path: &Path, tune_value: serde_yaml::Value) -> Result<(), String> {
    let mut root = if path.is_file() {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("reading {}: {e}", path.display()))?;
        if text.trim().is_empty() {
            serde_yaml::Mapping::new()
        } else {
            match serde_yaml::from_str::<serde_yaml::Value>(&text)
                .map_err(|e| format!("{}: invalid YAML: {e}", path.display()))?
            {
                serde_yaml::Value::Null => serde_yaml::Mapping::new(),
                serde_yaml::Value::Mapping(mapping) => mapping,
                other => {
                    return Err(format!(
                        "{}: top level is {}, not a mapping; refusing to overwrite",
                        path.display(),
                        match other {
                            serde_yaml::Value::Sequence(_) => "a sequence",
                            serde_yaml::Value::String(_) => "a string",
                            serde_yaml::Value::Number(_) => "a number",
                            serde_yaml::Value::Bool(_) => "a boolean",
                            serde_yaml::Value::Tagged(_) => "a tagged value",
                            _ => "not a mapping",
                        }
                    ));
                }
            }
        }
    } else {
        serde_yaml::Mapping::new()
    };
    root.insert(serde_yaml::Value::String("tune".into()), tune_value);
    let serialized = serde_yaml::to_string(&serde_yaml::Value::Mapping(root))
        .map_err(|e| format!("serializing {}: {e}", path.display()))?;
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("creating {}: {e}", parent.display()))?;
    }
    let tmp_name = format!(
        ".{}.tune-tmp-{}",
        path.file_name().map_or_else(
            || "oris.yaml".to_string(),
            |n| n.to_string_lossy().into_owned()
        ),
        std::process::id()
    );
    let tmp_path = path
        .parent()
        .map_or_else(|| PathBuf::from(&tmp_name), |p| p.join(&tmp_name));
    std::fs::write(&tmp_path, &serialized)
        .map_err(|e| format!("writing {}: {e}", tmp_path.display()))?;
    std::fs::rename(&tmp_path, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        format!("replacing {}: {e}", path.display())
    })
}

/// Config file `oris tune` writes to: explicit `--config` (created if
/// missing), else `$ORIS_CONFIG`, else the first discovered existing
/// `oris.yaml`, else `./oris.yaml` (created on save).
fn resolve_config_target(
    explicit: Option<&Path>,
    env_config: Option<&Path>,
    cwd: &Path,
    xdg_config_home: Option<&Path>,
    home_dir: Option<&Path>,
) -> PathBuf {
    if let Some(path) = explicit {
        return path.to_path_buf();
    }
    if let Some(path) = env_config {
        return path.to_path_buf();
    }
    if let Ok(Some(path)) =
        crate::config::discover_config_path(None, None, cwd, xdg_config_home, home_dir)
    {
        return path;
    }
    cwd.join("oris.yaml")
}

/// Models directory: global `--models-dir` flag > `ORIS_MODELS_DIR` >
/// config file `models_dir` > `./models` (the serve precedence,
/// restricted to the sources `tune` has).
fn resolve_models_dir_tune(
    flag: Option<PathBuf>,
    env: Option<PathBuf>,
    file: Option<PathBuf>,
) -> PathBuf {
    flag.or(env)
        .or(file)
        .unwrap_or_else(|| PathBuf::from("./models"))
}

/// CPU model string for `[tune].machine` (`/proc/cpuinfo` model name,
/// then the macOS brand string), or `"unknown"`.
fn machine_string() -> String {
    if let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("model name") {
                let model = rest.trim().trim_start_matches(':').trim();
                if !model.is_empty() {
                    return model.to_string();
                }
            }
        }
    }
    if let Ok(output) = std::process::Command::new("sysctl")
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

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Decode a 16 kHz mono 16-bit WAV file into the STT input contract
/// (the same strictness as the serve HTTP layer), with a context
/// label for errors.
fn decode_wav_file(path: &Path) -> Result<(Audio16kMono, f64), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
    let mut reader = hound::WavReader::new(Cursor::new(&bytes))
        .map_err(|e| format!("decoding {}: {e}", path.display()))?;
    let spec = reader.spec();
    if spec.sample_rate != 16_000 || spec.channels != 1 {
        return Err(format!(
            "{}: expected 16000 Hz mono WAV, got {} Hz, {} channel(s)",
            path.display(),
            spec.sample_rate,
            spec.channels
        ));
    }
    if spec.sample_format != hound::SampleFormat::Int || spec.bits_per_sample != 16 {
        return Err(format!(
            "{}: expected 16-bit integer WAV samples, got {:?} {}-bit",
            path.display(),
            spec.sample_format,
            spec.bits_per_sample
        ));
    }
    let samples: Vec<f32> = reader
        .samples::<i16>()
        .map(|s| s.map(|v| f32::from(v) / 32_768.0))
        .collect::<Result<_, _>>()
        .map_err(|e| format!("reading {} samples: {e}", path.display()))?;
    if samples.is_empty() {
        return Err(format!("{}: no audio samples", path.display()));
    }
    let duration_s = samples.len() as f64 / 16_000.0;
    Ok((Audio16kMono { samples }, duration_s))
}

fn decode_sample(path: &Path) -> Result<(Audio16kMono, f64), String> {
    let (audio, duration_s) = decode_wav_file(path)?;
    if duration_s < MIN_SAMPLE_SECS {
        return Err(format!(
            "--sample {}: audio must be at least {MIN_SAMPLE_SECS:.1} s (got {duration_s:.3} s)",
            path.display()
        ));
    }
    Ok((audio, duration_s))
}

/// Resolve the bench fixture `0.wav` like `oris bench` does, but
/// without downloading: the pinned file under `--fixtures-dir` first,
/// then the same inner path inside an extracted whisper model under
/// `--models-dir`. The sha256 is verified against the bench pin; on
/// failure the error names the manual fetch in
/// `benches/fixtures/stt/PROVENANCE.md`.
fn fixture_audio(
    fixtures_dir: &Path,
    models_dir: &Path,
) -> Result<(Audio16kMono, f64, PathBuf), String> {
    let dest = fixtures_dir.join("stt").join("0.wav");
    let candidates = [
        dest.clone(),
        models_dir.join("sherpa-onnx-whisper-tiny.en/test_wavs/0.wav"),
        models_dir.join("sherpa-whisper-tiny-en/test_wavs/0.wav"),
    ];
    let mut notes: Vec<String> = Vec::new();
    for candidate in &candidates {
        if !candidate.is_file() {
            continue;
        }
        match models::hash_file(candidate) {
            Ok(actual) if actual == crate::bench::STT_FIXTURE_SHA256 => {
                let (audio, duration_s) = decode_wav_file(candidate)?;
                return Ok((audio, duration_s, candidate.clone()));
            }
            Ok(actual) => notes.push(format!(
                "{} has sha256 {actual}, expected {}",
                candidate.display(),
                crate::bench::STT_FIXTURE_SHA256
            )),
            Err(e) => notes.push(format!("{}: {e}", candidate.display())),
        }
    }
    Err(format!(
        "STT fixture not found (expected sha256 {} at {}); tried: {}; \
         fetch it per benches/fixtures/stt/PROVENANCE.md \
         (curl -L -o /tmp/oris-fixture.tar.bz2 \
         https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2, \
         tar xjf /tmp/oris-fixture.tar.bz2 -C /tmp \
         sherpa-onnx-whisper-tiny.en/test_wavs/0.wav, \
         cp /tmp/sherpa-onnx-whisper-tiny.en/test_wavs/0.wav {}), \
         or pass --sample <wav>",
        crate::bench::STT_FIXTURE_SHA256,
        dest.display(),
        if notes.is_empty() {
            "no candidate file exists".to_string()
        } else {
            notes.join("; ")
        },
        dest.display()
    ))
}

#[derive(Debug, Deserialize)]
struct RawTtsFixture {
    #[allow(dead_code)]
    id: Option<String>,
    text: String,
}

/// First `TTS_FIXTURE_COUNT` non-empty texts from
/// `fixtures_dir/tts.json`; built-in fallbacks when the file cannot
/// be read (noted on stderr by the caller through the empty result).
fn tts_texts(fixtures_dir: &Path) -> Vec<String> {
    let path = fixtures_dir.join("tts.json");
    if let Ok(contents) = std::fs::read_to_string(&path)
        && let Ok(raw) = serde_json::from_str::<Vec<RawTtsFixture>>(&contents)
    {
        let texts: Vec<String> = raw
            .into_iter()
            .map(|entry| entry.text)
            .filter(|text| !text.trim().is_empty())
            .take(TTS_FIXTURE_COUNT)
            .collect();
        if !texts.is_empty() {
            return texts;
        }
    }
    eprintln!(
        "oris tune: WARNING: no usable TTS fixtures at {}; using built-in texts",
        path.display()
    );
    FALLBACK_TTS_TEXTS.iter().map(|s| s.to_string()).collect()
}

fn pick_voice(ids: &[String]) -> String {
    for preferred in ["af_bella", "af_heart", "af"] {
        if ids.iter().any(|id| id == preferred) {
            return preferred.to_string();
        }
    }
    ids.first().cloned().unwrap_or_default()
}

/// Load a one-direction engine for `kind` at `threads`. Sherpa loads
/// its one-sided halves; nspeech loads the partial engine (its rayon
/// pool is built once per process, so only the first thread count of
/// a sweep can succeed there — see the module docs of oris-nspeech).
fn load_measure_engine(
    engine: EngineArg,
    kind: Kind,
    models_dir: &Path,
    threads: u32,
) -> Result<Box<dyn Engine>, String> {
    let threads_i32 =
        i32::try_from(threads).map_err(|_| format!("--threads {threads} is too large"))?;
    match engine {
        EngineArg::Sherpa => {
            #[cfg(feature = "sherpa")]
            {
                let loaded = match kind {
                    Kind::Stt => oris_sherpa::SherpaEngine::load_stt(models_dir, threads_i32),
                    Kind::Tts => oris_sherpa::SherpaEngine::load_tts(models_dir, threads_i32),
                };
                loaded
                    .map(|e| Box::new(e) as Box<dyn Engine>)
                    .map_err(|e| e.to_string())
            }
            #[cfg(not(feature = "sherpa"))]
            {
                let _ = (kind, models_dir, threads_i32);
                Err("engine `sherpa` is not available in this build; \
                     rebuild with default features (`cargo build --release`)"
                    .to_string())
            }
        }
        EngineArg::Nspeech => {
            #[cfg(feature = "nspeech")]
            {
                oris_nspeech::NspeechEngine::load_partial(models_dir, threads_i32)
                    .map(|e| Box::new(e) as Box<dyn Engine>)
                    .map_err(|e| {
                        let message = e.to_string();
                        if message.contains("already initialized") {
                            format!(
                                "{message}; the nspeech rayon pool is sized once per \
                                 process, so sweep one --threads value per invocation \
                                 (`oris tune --engine nspeech --threads {threads}`)"
                            )
                        } else {
                            message
                        }
                    })
            }
            #[cfg(not(feature = "nspeech"))]
            {
                let _ = (kind, models_dir, threads_i32);
                Err("engine `nspeech` requires the `nspeech` Cargo feature; \
                     rebuild with `--features nspeech` \
                     (`cargo build --release --features nspeech`)"
                    .to_string())
            }
        }
    }
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

struct SttOutcome {
    median_ms: f64,
    rtf: f64,
    accuracy: Option<f64>,
}

fn measure_stt(
    engine: &dyn Engine,
    audio: &Audio16kMono,
    duration_s: f64,
    reference: Option<&str>,
    runs: u32,
) -> Result<SttOutcome, String> {
    engine
        .transcribe(audio, &TranscribeOpts::default())
        .map_err(|e| format!("warmup transcription failed: {e}"))?;
    let mut latencies: Vec<f64> = Vec::new();
    let mut transcripts: Vec<String> = Vec::new();
    for _ in 0..runs {
        let start = Instant::now();
        let transcript = engine
            .transcribe(audio, &TranscribeOpts::default())
            .map_err(|e| e.to_string())?;
        latencies.push(elapsed_ms(start));
        transcripts.push(transcript.text);
    }
    let median_ms = median(&latencies);
    let accuracy = reference.and_then(|reference_text| {
        modal_text(&transcripts).and_then(|text| word_accuracy(&text, reference_text))
    });
    Ok(SttOutcome {
        median_ms,
        rtf: median_ms / 1000.0 / duration_s,
        accuracy,
    })
}

struct TtsOutcome {
    median_ms: f64,
    rtf: f64,
}

fn measure_tts(
    engine: &dyn Engine,
    texts: &[String],
    voice: &str,
    runs: u32,
) -> Result<TtsOutcome, String> {
    let synth_all = |engine: &dyn Engine| -> Result<(f64, f64), String> {
        let mut total_ms = 0.0;
        let mut total_output_s = 0.0;
        for text in texts {
            let start = Instant::now();
            let audio = engine
                .synthesize(text, voice, &SynthOpts::default())
                .map_err(|e| e.to_string())?;
            total_ms += elapsed_ms(start);
            if audio.sample_rate == 0 {
                return Err("synthesis produced audio with sample rate 0".to_string());
            }
            total_output_s += audio.samples.len() as f64 / f64::from(audio.sample_rate);
        }
        Ok((total_ms, total_output_s))
    };
    let _ = synth_all(engine)?;
    let mut totals_ms: Vec<f64> = Vec::new();
    let mut rtfs: Vec<f64> = Vec::new();
    for _ in 0..runs {
        let (total_ms, total_output_s) = synth_all(engine)?;
        if total_output_s <= 0.0 {
            return Err("synthesis produced no audio".to_string());
        }
        totals_ms.push(total_ms);
        rtfs.push(total_ms / 1000.0 / total_output_s);
    }
    Ok(TtsOutcome {
        median_ms: median(&totals_ms),
        rtf: median(&rtfs),
    })
}

fn format_accuracy(accuracy: Option<f64>) -> String {
    accuracy.map_or_else(|| "n/a".to_string(), |a| format!("{:.1}%", a * 100.0))
}

pub fn run(args: TuneArgs, models_dir_flag: Option<PathBuf>) -> Result<(), String> {
    #[cfg(not(feature = "nspeech"))]
    if args.engine == EngineArg::Nspeech {
        return Err("engine `nspeech` requires the `nspeech` Cargo feature; \
             rebuild with `--features nspeech` \
             (`cargo build --release --features nspeech`)"
            .to_string());
    }

    let runs = clamp_runs(args.runs);
    if runs != args.runs {
        eprintln!(
            "oris tune: WARNING: --runs {} clamped to {runs} (allowed 1..=20)",
            args.runs
        );
    }
    let threads = parse_threads(&args.threads)?;

    let env = crate::config::EnvConfig::from_env();
    let xdg = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let home = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let config_target = resolve_config_target(
        args.config.as_deref(),
        env.config.as_deref(),
        Path::new("."),
        xdg.as_deref(),
        home.as_deref(),
    );
    let file_config = if config_target.is_file() {
        crate::config::load_config_file(&config_target)?
    } else {
        crate::config::FileConfig::default()
    };
    let models_dir = resolve_models_dir_tune(
        models_dir_flag,
        env.models_dir.clone(),
        file_config.models_dir.clone(),
    );

    let candidates = candidates_for(args.engine);
    let installed: Vec<(Candidate, bool)> = candidates
        .iter()
        .map(|c| (*c, candidate_installed(c, &models_dir)))
        .collect();
    let threads_csv = threads
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");

    println!(
        "oris tune: engine={} models_dir={} threads={} runs={} ({} warmup)",
        engine_name(args.engine),
        models_dir.display(),
        threads_csv,
        runs,
        1
    );
    match &args.sample {
        Some(path) => println!(
            "sample: {} (no reference text; word accuracy skipped)",
            path.display()
        ),
        None => println!(
            "sample: fixture {}/stt/0.wav (reference text known)",
            args.fixtures_dir.display()
        ),
    }
    println!(
        "config: {} ({})",
        config_target.display(),
        if config_target.is_file() {
            "exists; [tune] will be merged on save"
        } else {
            "will create on save"
        }
    );

    if args.dry_run {
        for (candidate, is_installed) in &installed {
            println!(
                "{} {} threads={} {} — not measured (--dry-run){}",
                candidate.kind.label(),
                candidate.model,
                threads_csv,
                if *is_installed {
                    "installed"
                } else {
                    "missing"
                },
                if *is_installed {
                    String::new()
                } else {
                    format!(
                        "; install with: oris models download {}",
                        candidate.download_hint
                    )
                }
            );
        }
        for kind in [Kind::Stt, Kind::Tts] {
            match installed
                .iter()
                .find(|(c, is_installed)| c.kind == kind && *is_installed)
            {
                Some((candidate, _)) => println!(
                    "Recommendation ({}, dry-run): {} — first installed candidate; \
                     run without --dry-run to measure RTF{}",
                    kind.label(),
                    candidate.model,
                    if kind == Kind::Stt { "/accuracy" } else { "" }
                ),
                None => {
                    let hint = candidates
                        .iter()
                        .find(|c| c.kind == kind)
                        .map_or("", |c| c.download_hint);
                    println!(
                        "Recommendation ({}, dry-run): none — install with: \
                         oris models download {}",
                        kind.label(),
                        hint
                    );
                }
            }
        }
        println!("dry-run: no engines loaded, nothing written");
        return Ok(());
    }

    let any_stt = installed.iter().any(|(c, ok)| c.kind == Kind::Stt && *ok);
    let any_tts = installed.iter().any(|(c, ok)| c.kind == Kind::Tts && *ok);
    let (stt_audio, stt_duration_s, reference): (Option<Audio16kMono>, f64, Option<&str>) =
        if any_stt {
            match &args.sample {
                Some(path) => {
                    let (audio, duration_s) = decode_sample(path)?;
                    (Some(audio), duration_s, None)
                }
                None => {
                    let (audio, duration_s, _) = fixture_audio(&args.fixtures_dir, &models_dir)?;
                    (Some(audio), duration_s, Some(FIXTURE_REFERENCE_TEXT))
                }
            }
        } else {
            (None, 0.0, None)
        };
    let texts: Vec<String> = if any_tts {
        tts_texts(&args.fixtures_dir)
    } else {
        Vec::new()
    };

    let mut stt_rows: Vec<Measurement> = Vec::new();
    let mut tts_rows: Vec<Measurement> = Vec::new();
    for (candidate, is_installed) in &installed {
        if !is_installed {
            println!(
                "{} {} threads={} missing — skipped; install with: oris models download {}",
                candidate.kind.label(),
                candidate.model,
                threads_csv,
                candidate.download_hint
            );
            continue;
        }
        for &thread_count in &threads {
            let load_start = Instant::now();
            let engine =
                match load_measure_engine(args.engine, candidate.kind, &models_dir, thread_count) {
                    Ok(engine) => engine,
                    Err(e) => {
                        println!(
                            "{} {} threads={} FAILED to load: {}",
                            candidate.kind.label(),
                            candidate.model,
                            thread_count,
                            e
                        );
                        continue;
                    }
                };
            let load_ms = elapsed_ms(load_start);
            let outcome = match candidate.kind {
                Kind::Stt => {
                    let audio = stt_audio.as_ref().expect("STT audio resolved above");
                    measure_stt(engine.as_ref(), audio, stt_duration_s, reference, runs)
                        .map(|o| (o.median_ms, o.rtf, o.accuracy))
                }
                Kind::Tts => {
                    let voice_ids: Vec<String> =
                        engine.voices().iter().map(|v| v.id.clone()).collect();
                    let voice = pick_voice(&voice_ids);
                    if voice.is_empty() {
                        Err("engine reports no TTS voices".to_string())
                    } else {
                        measure_tts(engine.as_ref(), &texts, &voice, runs)
                            .map(|o| (o.median_ms, o.rtf, None))
                    }
                }
            };
            match outcome {
                Ok((median_ms, rtf, accuracy)) => {
                    let row = Measurement {
                        model: candidate.model.to_string(),
                        threads: thread_count,
                        load_ms,
                        median_ms,
                        rtf,
                        accuracy,
                    };
                    match candidate.kind {
                        Kind::Stt => {
                            println!(
                                "stt {} threads={} load={:.1}ms median={:.1}ms RTF={:.3} words={}",
                                row.model,
                                row.threads,
                                row.load_ms,
                                row.median_ms,
                                row.rtf,
                                format_accuracy(row.accuracy)
                            );
                            stt_rows.push(row);
                        }
                        Kind::Tts => {
                            println!(
                                "tts {} threads={} load={:.1}ms median={:.1}ms RTF={:.3}",
                                row.model, row.threads, row.load_ms, row.median_ms, row.rtf
                            );
                            tts_rows.push(row);
                        }
                    }
                }
                Err(e) => {
                    println!(
                        "{} {} threads={} FAILED: {}",
                        candidate.kind.label(),
                        candidate.model,
                        thread_count,
                        e
                    );
                }
            }
        }
    }

    let stt_pick = pick_stt(&stt_rows);
    let tts_pick = pick_tts(&tts_rows);
    match &stt_pick {
        Some((row, reason)) => println!(
            "Recommendation (stt): {} (threads={}) RTF={:.3} words={} — {}",
            row.model,
            row.threads,
            row.rtf,
            format_accuracy(row.accuracy),
            reason
        ),
        None => println!("Recommendation (stt): none measured"),
    }
    match &tts_pick {
        Some((row, reason)) => println!(
            "Recommendation (tts): {} (threads={}) RTF={:.3} — {}",
            row.model, row.threads, row.rtf, reason
        ),
        None => println!("Recommendation (tts): none measured"),
    }

    if stt_pick.is_none() && tts_pick.is_none() {
        return Err(format!(
            "no models were measured under {}; install with: {}",
            models_dir.display(),
            candidates
                .iter()
                .map(|c| format!("oris models download {}", c.download_hint))
                .collect::<Vec<_>>()
                .join(" && ")
        ));
    }

    if args.no_save {
        println!(
            "not saving (--no-save): measured values not written to {}",
            config_target.display()
        );
        return Ok(());
    }

    let tune_value = tune_yaml_value(
        args.engine,
        stt_pick.as_ref().map(|(row, _)| row),
        tts_pick.as_ref().map(|(row, _)| row),
        now_unix_secs(),
        &machine_string(),
    );
    write_tune_config(&config_target, tune_value)?;
    println!("wrote [tune] to {}", config_target.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(model: &str, threads: u32, rtf: f64, accuracy: Option<f64>) -> Measurement {
        Measurement {
            model: model.to_string(),
            threads,
            load_ms: 10.0,
            median_ms: rtf * 10_000.0,
            rtf,
            accuracy,
        }
    }

    #[test]
    fn runs_clamp_to_1_to_20() {
        assert_eq!(clamp_runs(0), 1);
        assert_eq!(clamp_runs(1), 1);
        assert_eq!(clamp_runs(3), 3);
        assert_eq!(clamp_runs(20), 20);
        assert_eq!(clamp_runs(99), 20);
    }

    #[test]
    fn threads_parse_clamps_and_dedupes() {
        assert_eq!(
            parse_threads_with_available("1,2,4,6", 6).unwrap(),
            vec![1, 2, 4, 6]
        );
        assert_eq!(
            parse_threads_with_available("1,2,4,6,99", 4).unwrap(),
            vec![1, 2, 4]
        );
        assert_eq!(
            parse_threads_with_available(" 4 , 4 ,2 ", 0).unwrap(),
            vec![4, 2]
        );
        assert!(parse_threads_with_available("", 4).is_err());
        assert!(parse_threads_with_available("1,,2", 4).is_err());
        assert!(parse_threads_with_available("0", 4).is_err());
        assert!(parse_threads_with_available("x", 4).is_err());
    }

    #[test]
    fn word_accuracy_exact_partial_and_empty() {
        assert_eq!(word_accuracy("Hello, world!", "hello world"), Some(1.0));
        let acc = word_accuracy("hello brave world", "hello world").unwrap();
        assert!(
            (acc - 0.5).abs() < 1e-9,
            "one insertion over 2 ref words: {acc}"
        );
        assert_eq!(word_accuracy("anything", ""), None);
        assert_eq!(word_accuracy("", "hello world"), Some(0.0));
    }

    #[test]
    fn pick_stt_prefers_accuracy_within_budget() {
        // The accurate-but-slower cell wins over the fast inaccurate one.
        let rows = vec![
            row("fast", 6, 0.05, Some(0.80)),
            row("accurate", 1, 0.25, Some(0.97)),
        ];
        let (pick, reason) = pick_stt(&rows).unwrap();
        assert_eq!(pick.model, "accurate");
        assert!(reason.contains("accuracy"), "{reason}");
    }

    #[test]
    fn pick_stt_accuracy_tie_goes_to_fastest() {
        // Within 0.02 accuracy of the best, the fastest RTF wins.
        let rows = vec![
            row("best-acc", 1, 0.28, Some(0.98)),
            row("near-best-fast", 4, 0.10, Some(0.97)),
            row("outside-fast", 6, 0.05, Some(0.90)),
        ];
        let (pick, _) = pick_stt(&rows).unwrap();
        assert_eq!(pick.model, "near-best-fast");
    }

    #[test]
    fn pick_stt_no_accuracy_prefers_lowest_threads_in_budget() {
        let rows = vec![
            row("t4", 4, 0.10, None),
            row("t1-in", 1, 0.29, None),
            row("t2", 2, 0.20, None),
            row("t1-out", 1, 0.50, None),
        ];
        let (pick, reason) = pick_stt(&rows).unwrap();
        assert_eq!(pick.model, "t1-in");
        assert!(reason.contains("lowest thread"), "{reason}");
    }

    #[test]
    fn pick_stt_none_in_budget_picks_fastest() {
        let rows = vec![
            row("slow", 1, 0.90, Some(0.99)),
            row("fast", 6, 0.40, Some(0.50)),
        ];
        let (pick, reason) = pick_stt(&rows).unwrap();
        assert_eq!(pick.model, "fast");
        assert!(
            reason.contains("no candidate within RTF budget"),
            "{reason}"
        );
    }

    #[test]
    fn pick_stt_ignores_non_finite_and_empty() {
        assert!(pick_stt(&[]).is_none());
        let mut bad = row("bad", 1, f64::NAN, Some(1.0));
        bad.median_ms = f64::INFINITY;
        assert!(pick_stt(&[bad]).is_none());
    }

    #[test]
    fn pick_tts_fastest_rtf() {
        let rows = vec![
            row("t1", 1, 0.40, None),
            row("t4", 4, 0.15, None),
            row("t2", 2, 0.25, None),
        ];
        let (pick, reason) = pick_tts(&rows).unwrap();
        assert_eq!(pick.model, "t4");
        assert!(reason.contains("fastest"), "{reason}");
        assert!(pick_tts(&[]).is_none());
    }

    fn tmpdir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "oris-tune-test-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn yaml_write_preserves_other_keys_and_round_trips() {
        let dir = tmpdir("roundtrip");
        let path = dir.join("oris.yaml");
        std::fs::write(
            &path,
            "engine: sherpa\nthreads: 4\nport: 18080\nnested:\n  a: [1, 2]\n",
        )
        .unwrap();
        let stt = row("sherpa-whisper-tiny-en", 2, 0.12345, Some(0.98765));
        let tts = row("sherpa-kokoro-int8-en", 4, 0.23456, None);
        let value = tune_yaml_value(
            EngineArg::Sherpa,
            Some(&stt),
            Some(&tts),
            1_700_000_000,
            "Test CPU",
        );
        write_tune_config(&path, value).unwrap();

        let parsed: serde_yaml::Value =
            serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(parsed["engine"], serde_yaml::Value::String("sherpa".into()));
        assert_eq!(parsed["threads"], serde_yaml::Value::Number(4.into()));
        assert_eq!(parsed["port"], serde_yaml::Value::Number(18080.into()));
        assert_eq!(
            parsed["nested"]["a"][1],
            serde_yaml::Value::Number(2.into())
        );
        let tune = &parsed["tune"];
        assert_eq!(
            tune["measured_unix"],
            serde_yaml::Value::Number(1_700_000_000u64.into())
        );
        assert_eq!(
            tune["machine"],
            serde_yaml::Value::String("Test CPU".into())
        );
        assert_eq!(tune["engine"], serde_yaml::Value::String("sherpa".into()));
        assert_eq!(
            tune["stt_model"],
            serde_yaml::Value::String(stt.model.clone())
        );
        assert_eq!(tune["stt_rtf"].as_f64(), Some(0.123));
        assert_eq!(tune["stt_word_accuracy"].as_f64(), Some(0.988));
        assert_eq!(tune["tts_rtf"].as_f64(), Some(0.235));

        // The file also parses through the typed serve config.
        let file =
            crate::config::parse_config_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(file.engine.as_deref(), Some("sherpa"));
        assert_eq!(
            file.tune.expect("tune table").stt_model.as_deref(),
            Some(stt.model.as_str())
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn yaml_write_only_measured_fields_and_new_file() {
        let dir = tmpdir("only-measured");
        let path = dir.join("sub/oris.yaml");
        let tts = row("sherpa-kokoro-int8-en", 4, 0.2, None);
        let value = tune_yaml_value(EngineArg::Sherpa, None, Some(&tts), 42, "unknown");
        write_tune_config(&path, value).unwrap();
        let parsed: serde_yaml::Value =
            serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let tune = parsed["tune"].as_mapping().expect("tune mapping");
        assert!(!tune.contains_key(serde_yaml::Value::String("stt_model".into())));
        assert!(!tune.contains_key(serde_yaml::Value::String("stt_rtf".into())));
        assert!(tune.contains_key(serde_yaml::Value::String("tts_model".into())));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn yaml_write_refuses_non_mapping_root() {
        let dir = tmpdir("nonmapping");
        let path = dir.join("oris.yaml");
        std::fs::write(&path, "- just\n- a\n- list\n").unwrap();
        let value = tune_yaml_value(EngineArg::Sherpa, None, None, 1, "unknown");
        let err = write_tune_config(&path, value).unwrap_err();
        assert!(err.contains("refusing to overwrite"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn config_target_precedence_and_fallback() {
        let dir = tmpdir("target");
        let cwd = dir.join("cwd");
        std::fs::create_dir_all(&cwd).unwrap();
        let explicit = dir.join("explicit.yaml");
        let env_cfg = dir.join("env.yaml");
        // Explicit and env paths win even when the file is missing
        // (tune creates them on save).
        assert_eq!(
            resolve_config_target(Some(&explicit), Some(&env_cfg), &cwd, None, None),
            explicit
        );
        assert_eq!(
            resolve_config_target(None, Some(&env_cfg), &cwd, None, None),
            env_cfg
        );
        // A discovered existing file wins over the cwd fallback.
        std::fs::write(cwd.join("oris.yaml"), "port: 1\n").unwrap();
        assert_eq!(
            resolve_config_target(None, None, &cwd, None, None),
            cwd.join("oris.yaml")
        );
        std::fs::remove_file(cwd.join("oris.yaml")).unwrap();
        assert_eq!(
            resolve_config_target(None, None, &cwd, None, None),
            cwd.join("oris.yaml")
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn decode_sample_rejects_short_audio() {
        let dir = tmpdir("short-sample");
        let path = dir.join("short.wav");
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(&path, spec).unwrap();
        for _ in 0..4000 {
            writer.write_sample(0i16).unwrap();
        }
        writer.finalize().unwrap();
        let err = decode_sample(&path).unwrap_err();
        assert!(err.contains("at least 0.5 s"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }
}
