//! `oris doctor` subcommand: read-only diagnostics for the models
//! directory. Reports the resolved models directory and its source,
//! the compiled engines, and per-role status (STT / TTS / streaming /
//! VAD) for the selected engine, with the exact
//! `oris models download ...` fix command for anything missing.
//! With `--verify` every present registry file is sha256-checked via
//! `oris_core::models::verify_file`. No downloads, no engine loads.
//!
//! Exit code: 0 iff every required role for the selected engine is
//! present (and, with `--verify`, hash-valid) and the engine is
//! compiled into this build; 1 otherwise. Streaming and VAD are
//! optional and never fail the run on their own.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use clap::Args;
use oris_core::models::{ModelInfo, REGISTRY};

use crate::serve::EngineArg;

#[derive(Debug, Args)]
pub struct DoctorArgs {
    /// Hash every present registry file (sha256 vs the registry).
    #[arg(long)]
    pub verify: bool,
    /// Engine whose required roles decide the exit code
    /// (env ORIS_ENGINE, then config file, default sherpa).
    #[arg(long, value_enum)]
    pub engine: Option<EngineArg>,
}

/// Engines compiled into this build, in `--version` suffix order.
const COMPILED_ENGINES: &[&str] = &[
    #[cfg(feature = "sherpa")]
    "sherpa",
    #[cfg(feature = "nspeech")]
    "nspeech",
];

fn version_line() -> String {
    format!(
        "{} (engines: {})",
        env!("CARGO_PKG_VERSION"),
        COMPILED_ENGINES.join(", ")
    )
}

fn is_engine_compiled(engine: EngineArg) -> bool {
    match engine {
        EngineArg::Sherpa => cfg!(feature = "sherpa"),
        EngineArg::Nspeech => cfg!(feature = "nspeech"),
    }
}

fn engine_name(engine: EngineArg) -> &'static str {
    match engine {
        EngineArg::Sherpa => "sherpa",
        EngineArg::Nspeech => "nspeech",
    }
}

/// One diagnostics role: a named set of registry entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoleSpec {
    pub label: &'static str,
    pub required: bool,
    pub entries: &'static [&'static str],
    /// Streaming Zipformers are alternatives: any one complete entry
    /// satisfies the role.
    pub any_of: bool,
}

/// Role definitions for `engine`, mirroring the sets its loader
/// requires (batch STT and TTS) plus the optional streaming and VAD
/// assets. For nspeech, streaming runs Moonshine gated by the Silero
/// VAD pair, so the streaming role is that union.
pub fn role_specs(engine: EngineArg) -> Vec<RoleSpec> {
    match engine {
        EngineArg::Sherpa => vec![
            RoleSpec {
                label: "stt",
                required: true,
                entries: &["sherpa-whisper-tiny-en"],
                any_of: false,
            },
            RoleSpec {
                label: "tts",
                required: true,
                entries: &["sherpa-kokoro-int8-en", "sherpa-lexicon-en-us"],
                any_of: false,
            },
            RoleSpec {
                label: "streaming",
                required: false,
                entries: &[
                    "sherpa-streaming-zipformer-en-20M-2023-02-17",
                    "sherpa-streaming-zipformer-en-2023-06-26",
                ],
                any_of: true,
            },
            RoleSpec {
                label: "vad",
                required: false,
                entries: &["sherpa-silero-vad-v5"],
                any_of: false,
            },
        ],
        EngineArg::Nspeech => vec![
            RoleSpec {
                label: "stt",
                required: true,
                entries: &[
                    "nspeech-moonshine",
                    "nspeech-moonshine-config",
                    "nspeech-moonshine-tokenizer",
                ],
                any_of: false,
            },
            RoleSpec {
                label: "tts",
                required: true,
                entries: &[
                    "nspeech-kokoro",
                    "nspeech-kokoro-config",
                    "nspeech-kokoro-voice-af-heart",
                    "nspeech-us-gold",
                    "nspeech-us-silver",
                ],
                any_of: false,
            },
            RoleSpec {
                label: "streaming",
                required: false,
                entries: &[
                    "nspeech-moonshine",
                    "nspeech-moonshine-config",
                    "nspeech-moonshine-tokenizer",
                    "nspeech-silero-vad",
                    "nspeech-silero-vad-config",
                ],
                any_of: false,
            },
            RoleSpec {
                label: "vad",
                required: false,
                entries: &["nspeech-silero-vad", "nspeech-silero-vad-config"],
                any_of: false,
            },
        ],
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoleStatus {
    Ok,
    Missing,
    /// Present at the right sizes but a `--verify` hash/size check
    /// failed for (one of) its entries.
    Invalid,
}

impl RoleStatus {
    pub fn tag(self) -> &'static str {
        match self {
            RoleStatus::Ok => "[ok]",
            RoleStatus::Missing => "[missing]",
            RoleStatus::Invalid => "[invalid]",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntryStatus {
    pub name: &'static str,
    pub present_bytes: u64,
    pub expected_bytes: u64,
    pub downloaded: bool,
    /// True when `--verify` found a hash/size mismatch in this
    /// entry's files.
    pub verify_failed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoleReport {
    pub label: &'static str,
    pub required: bool,
    pub status: RoleStatus,
    pub entries: Vec<EntryStatus>,
}

impl RoleReport {
    /// Registry names still needed for this role (empty when ok).
    pub fn missing_entries(&self) -> Vec<&'static str> {
        if self.status == RoleStatus::Ok {
            return Vec::new();
        }
        self.entries
            .iter()
            .filter(|e| !e.downloaded || e.verify_failed)
            .map(|e| e.name)
            .collect()
    }

    pub fn fix_command(&self) -> Option<String> {
        let missing = self.missing_entries();
        if missing.is_empty() {
            None
        } else {
            Some(format!("oris models download {}", missing.join(" ")))
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyOutcome {
    pub entry: &'static str,
    pub path: PathBuf,
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartialFile {
    pub path: PathBuf,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    pub roles: Vec<RoleReport>,
    pub partials: Vec<PartialFile>,
    pub verify: Vec<VerifyOutcome>,
    pub engine_compiled: bool,
    /// Required roles missing/invalid, plus 1 when the selected
    /// engine is not compiled into this build.
    pub required_failures: usize,
}

impl Report {
    pub fn exit_code(&self) -> i32 {
        if self.required_failures > 0 { 1 } else { 0 }
    }

    pub fn verify_mismatches(&self) -> usize {
        self.verify.iter().filter(|v| v.error.is_some()).count()
    }
}

fn present_bytes(info: &ModelInfo, models_dir: &Path) -> u64 {
    info.files
        .iter()
        .map(|f| {
            fs::metadata(models_dir.join(f.path))
                .ok()
                .filter(|m| m.is_file())
                .map_or(0, |m| m.len())
        })
        .sum()
}

fn expected_bytes(info: &ModelInfo) -> u64 {
    info.files.iter().map(|f| f.bytes).sum()
}

/// Verify every present registry file under `models_dir` (all
/// engines), using the shared `oris_core::models::verify_file`.
fn verify_present_files(models_dir: &Path) -> Vec<VerifyOutcome> {
    let mut out = Vec::new();
    for info in REGISTRY {
        for file in info.files {
            let path = models_dir.join(file.path);
            if !path.is_file() {
                continue;
            }
            let error = oris_core::models::verify_file(&path, file.sha256, Some(file.bytes))
                .err()
                .map(|e| e.to_string());
            out.push(VerifyOutcome {
                entry: info.name,
                path,
                error,
            });
        }
    }
    out
}

/// Recursively list leftover download temp files (names containing
/// `.part`, e.g. `.<file>.part-<pid>-<seq>` from `models download`).
fn list_partials(models_dir: &Path) -> Vec<PartialFile> {
    let mut out = Vec::new();
    fn walk(dir: &Path, out: &mut Vec<PartialFile>) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, out);
            } else if entry.file_name().to_string_lossy().contains(".part")
                && let Ok(meta) = entry.metadata()
            {
                out.push(PartialFile {
                    path,
                    bytes: meta.len(),
                });
            }
        }
    }
    walk(models_dir, &mut out);
    out.sort_by(|a, b| a.path.cmp(&b.path));
    out
}

/// Compute the full diagnostics report. `engine_compiled` is passed
/// in (rather than read from cfg here) so tests can exercise the
/// uncompiled-engine path on any build.
pub fn compute_report(
    models_dir: &Path,
    engine: EngineArg,
    verify: bool,
    engine_compiled: bool,
) -> Report {
    let verify_outcomes = if verify {
        verify_present_files(models_dir)
    } else {
        Vec::new()
    };
    let failed_entries: Vec<&str> = verify_outcomes
        .iter()
        .filter(|v| v.error.is_some())
        .map(|v| v.entry)
        .collect();

    let mut roles = Vec::new();
    for spec in role_specs(engine) {
        let mut entries = Vec::new();
        for name in spec.entries {
            let Some(info) = oris_core::models::find(name) else {
                continue;
            };
            entries.push(EntryStatus {
                name: info.name,
                present_bytes: present_bytes(info, models_dir),
                expected_bytes: expected_bytes(info),
                downloaded: info.is_downloaded(models_dir),
                verify_failed: failed_entries.contains(&info.name),
            });
        }
        let complete = if spec.any_of {
            entries.iter().any(|e| e.downloaded)
        } else {
            !entries.is_empty() && entries.iter().all(|e| e.downloaded)
        };
        let status = if !complete {
            RoleStatus::Missing
        } else if verify {
            // An any-of role stays ok while one complete alternative
            // verifies clean; other roles fail on any failed entry.
            let invalid = if spec.any_of {
                let downloaded: Vec<&EntryStatus> =
                    entries.iter().filter(|e| e.downloaded).collect();
                !downloaded.is_empty() && downloaded.iter().all(|e| e.verify_failed)
            } else {
                entries.iter().any(|e| e.verify_failed)
            };
            if invalid {
                RoleStatus::Invalid
            } else {
                RoleStatus::Ok
            }
        } else {
            RoleStatus::Ok
        };
        roles.push(RoleReport {
            label: spec.label,
            required: spec.required,
            status,
            entries,
        });
    }

    let mut required_failures: usize = roles
        .iter()
        .filter(|r| r.required && r.status != RoleStatus::Ok)
        .count();
    if !engine_compiled {
        required_failures += 1;
    }

    Report {
        roles,
        partials: list_partials(models_dir),
        verify: verify_outcomes,
        engine_compiled,
        required_failures,
    }
}

/// Effective doctor settings plus where each value came from.
#[derive(Debug)]
pub struct ResolvedDoctor {
    pub engine: EngineArg,
    pub engine_source: String,
    pub models_dir: PathBuf,
    pub models_dir_source: String,
}

fn parse_engine(value: &str, source: &str) -> Result<EngineArg, String> {
    match value.trim().to_ascii_lowercase().as_str() {
        "sherpa" => Ok(EngineArg::Sherpa),
        "nspeech" => Ok(EngineArg::Nspeech),
        other => Err(format!(
            "{source}: unknown engine `{other}` (expected `sherpa` or `nspeech`)"
        )),
    }
}

/// Precedence flag > env > config file > default, mirroring
/// `serve::resolve_serve_config` for the keys doctor uses.
pub fn resolve_doctor(
    flag_engine: Option<EngineArg>,
    models_dir_flag: Option<PathBuf>,
    env: &crate::config::EnvConfig,
    file: &crate::config::FileConfig,
    config_path: Option<&Path>,
) -> Result<ResolvedDoctor, String> {
    let (engine, engine_source) = match (flag_engine, &env.engine, &file.engine) {
        (Some(v), _, _) => (v, "--engine flag".to_string()),
        (None, Some(v), _) => (
            parse_engine(v, "ORIS_ENGINE")?,
            "ORIS_ENGINE env".to_string(),
        ),
        (None, None, Some(v)) => (
            parse_engine(v, "config `engine`")?,
            config_source(config_path, "engine"),
        ),
        (None, None, None) => (EngineArg::Sherpa, "default".to_string()),
    };
    let (models_dir, models_dir_source) = match (models_dir_flag, &env.models_dir, &file.models_dir)
    {
        (Some(v), _, _) => (v, "--models-dir flag".to_string()),
        (None, Some(v), _) => (v.clone(), "ORIS_MODELS_DIR env".to_string()),
        (None, None, Some(v)) => (v.clone(), config_source(config_path, "models_dir")),
        (None, None, None) => (PathBuf::from("./models"), "default".to_string()),
    };
    Ok(ResolvedDoctor {
        engine,
        engine_source,
        models_dir,
        models_dir_source,
    })
}

fn config_source(config_path: Option<&Path>, key: &str) -> String {
    match config_path {
        Some(path) => format!("config file {} key `{key}`", path.display()),
        None => format!("config file key `{key}`"),
    }
}

pub fn format_report(
    resolved: &ResolvedDoctor,
    report: &Report,
    verify: bool,
    models_dir_exists: bool,
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "oris doctor");
    let _ = writeln!(out, "version: {}", version_line());
    let _ = writeln!(
        out,
        "compiled engines: {}{}",
        COMPILED_ENGINES.join(", "),
        if COMPILED_ENGINES.is_empty() {
            " (none)"
        } else {
            ""
        }
    );
    let _ = writeln!(
        out,
        "selected engine: {} (source: {}){}",
        engine_name(resolved.engine),
        resolved.engine_source,
        if report.engine_compiled {
            ""
        } else {
            " -- not compiled into this build; rebuild with the matching feature"
        }
    );
    let _ = writeln!(
        out,
        "models dir: {} (source: {}){}",
        resolved.models_dir.display(),
        resolved.models_dir_source,
        if models_dir_exists {
            ""
        } else {
            " -- directory does not exist"
        }
    );

    let _ = writeln!(out, "\nroles:");
    for role in &report.roles {
        let present: u64 = role.entries.iter().map(|e| e.present_bytes).sum();
        let expected: u64 = role.entries.iter().map(|e| e.expected_bytes).sum();
        let ok_count = role.entries.iter().filter(|e| e.downloaded).count();
        let _ = writeln!(
            out,
            "{} {} ({}): {}/{} entries, {} / {} bytes",
            role.status.tag(),
            role.label,
            if role.required {
                "required"
            } else {
                "optional"
            },
            ok_count,
            role.entries.len(),
            present,
            expected
        );
        for entry in &role.entries {
            let tag = if entry.verify_failed && verify {
                "[invalid]"
            } else if entry.downloaded {
                "[ok]"
            } else {
                "[missing]"
            };
            let _ = writeln!(
                out,
                "  {} {}: {} / {} bytes",
                tag, entry.name, entry.present_bytes, entry.expected_bytes
            );
        }
        if let Some(fix) = role.fix_command() {
            let _ = writeln!(out, "  fix: {fix}");
        }
    }

    let _ = writeln!(out, "\npartial downloads:");
    if report.partials.is_empty() {
        let _ = writeln!(out, "  (none)");
    } else {
        for partial in &report.partials {
            let display = partial
                .path
                .strip_prefix(&resolved.models_dir)
                .unwrap_or(&partial.path)
                .display();
            let _ = writeln!(out, "  {display} ({} bytes)", partial.bytes);
        }
    }

    if verify {
        let _ = writeln!(out, "\nverification: sha256 of present registry files");
        if report.verify.is_empty() {
            let _ = writeln!(out, "  (no registry files present)");
        }
        for outcome in &report.verify {
            match &outcome.error {
                None => {
                    let _ = writeln!(out, "  [ok] {} ({})", outcome.path.display(), outcome.entry);
                }
                Some(error) => {
                    let _ = writeln!(
                        out,
                        "  [mismatch] {} ({}): {error}",
                        outcome.path.display(),
                        outcome.entry
                    );
                    let _ = writeln!(out, "  fix: oris models download {}", outcome.entry);
                }
            }
        }
        let _ = writeln!(
            out,
            "  {} file(s) checked, {} mismatch(es)",
            report.verify.len(),
            report.verify_mismatches()
        );
    }

    let required_bad = report
        .roles
        .iter()
        .filter(|r| r.required && r.status != RoleStatus::Ok)
        .count();
    let required_total = report.roles.iter().filter(|r| r.required).count();
    let optional_bad = report
        .roles
        .iter()
        .filter(|r| !r.required && r.status != RoleStatus::Ok)
        .count();
    let _ = writeln!(
        out,
        "\nsummary: required roles {}/{} ok ({} failing{}), optional roles failing: {}",
        required_total - required_bad,
        required_total,
        required_bad,
        if report.engine_compiled {
            ""
        } else {
            ", selected engine not compiled"
        },
        optional_bad
    );
    if report.exit_code() == 0 {
        let _ = writeln!(out, "result: ok");
    } else {
        let _ = writeln!(
            out,
            "result: FAILED ({} required failure(s))",
            report.required_failures
        );
    }
    out
}

/// Run `oris doctor`. Returns the process exit code (0 ok, 1 a
/// required role is missing/invalid or the engine is not compiled).
pub fn run(args: DoctorArgs, models_dir_flag: Option<PathBuf>) -> Result<i32, String> {
    let env = crate::config::EnvConfig::from_env();
    let xdg = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let home = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let config_path = crate::config::discover_config_path(
        None,
        env.config.as_deref(),
        Path::new("."),
        xdg.as_deref(),
        home.as_deref(),
    )?;
    let file = match &config_path {
        Some(path) => crate::config::load_config_file(path)?,
        None => crate::config::FileConfig::default(),
    };
    let resolved = resolve_doctor(
        args.engine,
        models_dir_flag,
        &env,
        &file,
        config_path.as_deref(),
    )?;
    let report = compute_report(
        &resolved.models_dir,
        resolved.engine,
        args.verify,
        is_engine_compiled(resolved.engine),
    );
    let exists = resolved.models_dir.is_dir();
    print!("{}", format_report(&resolved, &report, args.verify, exists));
    Ok(report.exit_code())
}
