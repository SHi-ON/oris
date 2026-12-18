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

#![allow(dead_code, unused_imports)]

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
    Err("oris tune measurement is not available in this build yet".to_string())
}
