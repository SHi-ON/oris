//! `oris.yaml` configuration file support for `oris serve`.
//!
//! Discovery order: `--config <path>`, then `$ORIS_CONFIG`, then
//! `./oris.yaml`, then `$XDG_CONFIG_HOME/oris/oris.yaml`, then
//! `~/.config/oris/oris.yaml`. A missing file at any non-explicit
//! step falls through to the next candidate, and no file at all
//! means built-in defaults. Only an explicit `--config` path that
//! does not exist is an error.
//!
//! Per-key precedence is applied in [`crate::serve::resolve_serve_config`]:
//! CLI flag > environment variable > config file > built-in default.

use std::path::{Path, PathBuf};

use serde::Deserialize;

/// Measured profile written by `oris tune` into the `[tune]` table.
/// Every field is optional: only measured directions are recorded,
/// so a partial profile simply omits the other direction's keys.
#[derive(Debug, Default, Clone, PartialEq, Deserialize)]
pub struct TuneConfig {
    pub measured_unix: Option<u64>,
    pub machine: Option<String>,
    pub engine: Option<String>,
    pub stt_model: Option<String>,
    pub stt_rtf: Option<f64>,
    pub stt_word_accuracy: Option<f64>,
    pub tts_model: Option<String>,
    pub tts_rtf: Option<f64>,
}

/// Keys recognized in `oris.yaml`. Unknown keys are ignored so newer
/// files stay readable by older binaries.
#[derive(Debug, Default, Clone, PartialEq, Deserialize)]
pub struct FileConfig {
    pub engine: Option<String>,
    pub threads: Option<u32>,
    pub host: Option<String>,
    pub port: Option<u16>,
    pub models_dir: Option<PathBuf>,
    pub voice: Option<String>,
    /// Auto-download missing models on startup (default false).
    pub auto: Option<bool>,
    /// Measured profile from `oris tune`; informational for serve.
    pub tune: Option<TuneConfig>,
}

/// Environment overrides, read once at startup. Empty or whitespace
/// only values count as unset.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct EnvConfig {
    /// `$ORIS_CONFIG`: config file path candidate.
    pub config: Option<PathBuf>,
    pub engine: Option<String>,
    pub threads: Option<String>,
    pub host: Option<String>,
    pub port: Option<String>,
    pub models_dir: Option<PathBuf>,
    pub voice: Option<String>,
    pub auto: Option<String>,
}

impl EnvConfig {
    pub fn from_env() -> Self {
        fn var(name: &str) -> Option<String> {
            std::env::var(name)
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        }
        fn var_path(name: &str) -> Option<PathBuf> {
            std::env::var_os(name)
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        }
        Self {
            config: var_path("ORIS_CONFIG"),
            engine: var("ORIS_ENGINE"),
            threads: var("ORIS_THREADS"),
            host: var("ORIS_HOST"),
            port: var("ORIS_PORT"),
            models_dir: var_path("ORIS_MODELS_DIR"),
            voice: var("ORIS_VOICE"),
            auto: var("ORIS_AUTO"),
        }
    }
}

/// Parse `oris.yaml` contents. An empty document is an all-defaults
/// config, not an error.
pub fn parse_config_str(text: &str) -> Result<FileConfig, String> {
    if text.trim().is_empty() {
        return Ok(FileConfig::default());
    }
    serde_yaml::from_str(text).map_err(|e| format!("invalid config YAML: {e}"))
}

/// Read and parse the config file at `path`.
pub fn load_config_file(path: &Path) -> Result<FileConfig, String> {
    let text =
        std::fs::read_to_string(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
    parse_config_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// Pick the config file to load. `explicit` (`--config`) must exist;
/// `env_config` (`$ORIS_CONFIG`) and the search candidates are skipped
/// when missing.
pub fn discover_config_path(
    explicit: Option<&Path>,
    env_config: Option<&Path>,
    cwd: &Path,
    xdg_config_home: Option<&Path>,
    home_dir: Option<&Path>,
) -> Result<Option<PathBuf>, String> {
    if let Some(path) = explicit {
        if path.is_file() {
            return Ok(Some(path.to_path_buf()));
        }
        return Err(format!("--config {}: no such file", path.display()));
    }
    if let Some(path) = env_config
        && path.is_file()
    {
        return Ok(Some(path.to_path_buf()));
    }
    let mut candidates = vec![cwd.join("oris.yaml")];
    if let Some(xdg) = xdg_config_home.filter(|p| !p.as_os_str().is_empty()) {
        candidates.push(xdg.join("oris").join("oris.yaml"));
    }
    if let Some(home) = home_dir.filter(|p| !p.as_os_str().is_empty()) {
        candidates.push(home.join(".config").join("oris").join("oris.yaml"));
    }
    Ok(candidates.into_iter().find(|p| p.is_file()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "oris-config-test-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write(path: &Path, text: &str) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    #[test]
    fn parses_all_keys() {
        let cfg = parse_config_str(
            "engine: nspeech\nthreads: 8\nhost: 0.0.0.0\nport: 19090\n\
             models_dir: /srv/models\nvoice: af_sky\nauto: true\n",
        )
        .unwrap();
        assert_eq!(cfg.engine.as_deref(), Some("nspeech"));
        assert_eq!(cfg.threads, Some(8));
        assert_eq!(cfg.host.as_deref(), Some("0.0.0.0"));
        assert_eq!(cfg.port, Some(19090));
        assert_eq!(cfg.models_dir, Some(PathBuf::from("/srv/models")));
        assert_eq!(cfg.voice.as_deref(), Some("af_sky"));
        assert_eq!(cfg.auto, Some(true));
    }

    #[test]
    fn unknown_keys_are_tolerated() {
        let cfg = parse_config_str(
            "engine: sherpa\nfuture_key: 123\nnested:\n  a: [1, 2]\nanother: text\n",
        )
        .unwrap();
        assert_eq!(cfg.engine.as_deref(), Some("sherpa"));
        assert_eq!(cfg.port, None);
    }

    #[test]
    fn empty_document_is_defaults() {
        assert_eq!(parse_config_str("").unwrap(), FileConfig::default());
        assert_eq!(parse_config_str("  \n").unwrap(), FileConfig::default());
    }

    #[test]
    fn malformed_yaml_is_an_error() {
        assert!(parse_config_str("port: notanumber\n").is_err());
        assert!(parse_config_str("engine: [unclosed\n").is_err());
    }

    #[test]
    fn discovery_explicit_missing_file_errors() {
        let dir = tmpdir("explicit-missing");
        let missing = dir.join("nope.yaml");
        let err = discover_config_path(Some(&missing), None, &dir, None, None).unwrap_err();
        assert!(err.contains("--config"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn discovery_order_flag_env_cwd_xdg_home() {
        let dir = tmpdir("order");
        let cwd = dir.join("cwd");
        let xdg = dir.join("xdg");
        let home = dir.join("home");
        let explicit = dir.join("explicit.yaml");
        let env_cfg = dir.join("env.yaml");
        write(&explicit, "port: 1\n");
        write(&env_cfg, "port: 2\n");
        write(&cwd.join("oris.yaml"), "port: 3\n");
        write(&xdg.join("oris/oris.yaml"), "port: 4\n");
        write(&home.join(".config/oris/oris.yaml"), "port: 5\n");

        // Each tier wins over every lower tier while present.
        assert_eq!(
            discover_config_path(
                Some(&explicit),
                Some(&env_cfg),
                &cwd,
                Some(&xdg),
                Some(&home)
            )
            .unwrap(),
            Some(explicit.clone())
        );
        assert_eq!(
            discover_config_path(None, Some(&env_cfg), &cwd, Some(&xdg), Some(&home)).unwrap(),
            Some(env_cfg.clone())
        );
        assert_eq!(
            discover_config_path(None, None, &cwd, Some(&xdg), Some(&home)).unwrap(),
            Some(cwd.join("oris.yaml"))
        );
        std::fs::remove_file(cwd.join("oris.yaml")).unwrap();
        assert_eq!(
            discover_config_path(None, None, &cwd, Some(&xdg), Some(&home)).unwrap(),
            Some(xdg.join("oris/oris.yaml"))
        );
        std::fs::remove_file(xdg.join("oris/oris.yaml")).unwrap();
        assert_eq!(
            discover_config_path(None, None, &cwd, Some(&xdg), Some(&home)).unwrap(),
            Some(home.join(".config/oris/oris.yaml"))
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn discovery_missing_env_config_falls_through_and_none_is_ok() {
        let dir = tmpdir("fallthrough");
        let cwd = dir.join("cwd");
        assert_eq!(
            discover_config_path(None, Some(&dir.join("absent.yaml")), &cwd, None, None).unwrap(),
            None
        );
        write(&cwd.join("oris.yaml"), "port: 3\n");
        assert_eq!(
            discover_config_path(None, Some(&dir.join("absent.yaml")), &cwd, None, None).unwrap(),
            Some(cwd.join("oris.yaml"))
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}
