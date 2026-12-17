//! `oris models` subcommand: list, download, and locate pinned models.

use std::io::{self, Write};
use std::path::{Path, PathBuf};

use clap::{Args, Subcommand};
use oris_core::models::{ModelInfo, REGISTRY};

#[derive(Args)]
pub struct ModelsArgs {
    #[command(subcommand)]
    pub command: Option<ModelsCommand>,
}

#[derive(Subcommand)]
pub enum ModelsCommand {
    /// List registered models and whether each is downloaded.
    List,
    /// Download one or more models by name, or all models with --all.
    Download {
        /// Model name(s); run `oris models list` to see them (--all downloads every model).
        #[arg(required_unless_present = "all", conflicts_with = "all")]
        names: Vec<String>,
        /// Download every registered model.
        #[arg(long)]
        all: bool,
        /// Never access the network; fail if a model is missing.
        #[arg(long)]
        offline: bool,
    },
    /// Print the path where a model is (or would be) installed.
    Path {
        /// Model name from the registry.
        name: String,
    },
}

pub fn run(args: ModelsArgs, models_dir: Option<PathBuf>) -> Result<(), String> {
    let dir = resolve_models_dir(models_dir);
    match args.command {
        None => {
            print_models_help();
            Ok(())
        }
        Some(ModelsCommand::List) => {
            print!("{}", format_list(REGISTRY, &dir));
            Ok(())
        }
        Some(ModelsCommand::Download {
            names,
            all,
            offline,
        }) => download_all(&names, all, offline, &dir),
        Some(ModelsCommand::Path { name }) => {
            let info = lookup(&name)?;
            if !info.is_downloaded(&dir) {
                eprintln!(
                    "note: model `{name}` is not downloaded yet; \
                     run `oris models download {name}`"
                );
            }
            println!("{}", model_path(info, &dir).display());
            Ok(())
        }
    }
}

fn print_models_help() {
    let mut cmd = <ModelsArgs as clap::Args>::augment_args(clap::Command::new("models"));
    let _ = cmd.print_help();
    println!();
}

fn resolve_models_dir(explicit: Option<PathBuf>) -> PathBuf {
    let env = std::env::var_os("ORIS_MODELS_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    resolve_from(explicit, env)
}

fn resolve_from(explicit: Option<PathBuf>, env: Option<PathBuf>) -> PathBuf {
    explicit.or(env).unwrap_or_else(|| PathBuf::from("models"))
}

fn lookup(name: &str) -> Result<&'static ModelInfo, String> {
    oris_core::models::find(name).ok_or_else(|| {
        let available: Vec<&str> = REGISTRY.iter().map(|m| m.name).collect();
        format!(
            "unknown model `{name}`\navailable models:\n{}",
            available
                .iter()
                .map(|n| format!("  {n}"))
                .collect::<Vec<_>>()
                .join("\n")
        )
    })
}

fn format_list(infos: &[ModelInfo], models_dir: &Path) -> String {
    let name_w = infos
        .iter()
        .map(|m| m.name.len())
        .chain(std::iter::once("name".len()))
        .max()
        .unwrap_or(4);
    let kind_w = infos
        .iter()
        .map(|m| m.kind.as_str().len())
        .chain(std::iter::once("kind".len()))
        .max()
        .unwrap_or(4);
    let mut out = format!(
        "{:<name_w$} {:<kind_w$} {:>12} downloaded\n",
        "name", "kind", "size (bytes)"
    );
    for info in infos {
        out.push_str(&format!(
            "{:<name_w$} {:<kind_w$} {:>12} {}\n",
            info.name,
            info.kind.as_str(),
            info.bytes,
            if info.is_downloaded(models_dir) {
                "yes"
            } else {
                "no"
            },
        ));
    }
    out.push_str(
        "kind: stt=speech-to-text, tts=text-to-speech, \
         vad=voice activity detection, lexicon=pronunciation data; \
         download with `oris models download <name>` or `--all`\n",
    );
    if infos
        .iter()
        .any(|i| i.name.starts_with("nspeech-") && !i.is_downloaded(models_dir))
    {
        out.push_str(
            "note: nspeech models download from the assets-v1 release \
             (https://github.com/SHi-ON/oris/releases/tag/assets-v1)\n",
        );
    }
    out
}

/// Path of a model under `models_dir`: the single file for single-file
/// entries, or the common parent directory of the files otherwise.
fn model_path(info: &ModelInfo, models_dir: &Path) -> PathBuf {
    if info.files.len() == 1 {
        return models_dir.join(info.files[0].path);
    }
    let mut common: Option<PathBuf> = None;
    for file in info.files {
        let parent = Path::new(file.path)
            .parent()
            .unwrap_or(Path::new(""))
            .to_path_buf();
        common = Some(match common {
            None => parent,
            Some(prev) => common_prefix(&prev, &parent),
        });
    }
    models_dir.join(common.unwrap_or_default())
}

fn common_prefix(a: &Path, b: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for (x, y) in a.components().zip(b.components()) {
        if x != y {
            break;
        }
        out.push(x.as_os_str());
    }
    out
}

fn download_all(
    names: &[String],
    all: bool,
    offline: bool,
    models_dir: &Path,
) -> Result<(), String> {
    let infos: Vec<&'static ModelInfo> = if all {
        REGISTRY.iter().collect()
    } else {
        names.iter().map(|n| lookup(n)).collect::<Result<_, _>>()?
    };

    for info in infos {
        // `download` itself verifies the hashes of already-present
        // files before treating them as downloaded (the size-only
        // `is_downloaded` check is only the `list` fast path), so
        // there is no trusted short-circuit here.
        let mut last_pct: Option<u64> = None;
        let mut progress = |downloaded: u64, total: u64| {
            let pct = downloaded
                .checked_mul(100)
                .and_then(|n| n.checked_div(total))
                .unwrap_or(0);
            if last_pct != Some(pct) {
                last_pct = Some(pct);
                eprint!("\r{}: {downloaded}/{total} bytes ({pct}%)", info.name);
                let _ = io::stderr().flush();
            }
        };
        oris_core::models::download(info, models_dir, offline, &mut progress)
            .map_err(|e| e.to_string())?;
        if last_pct.is_some() {
            eprintln!();
        }
        eprintln!("{}: downloaded ({} bytes)", info.name, info.bytes);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("oris-models-test-{}-{tag}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            TempDir(dir)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn list_marks_downloaded_by_exact_file_size() {
        let dir = TempDir::new("list");
        let info = oris_core::models::find("sherpa-silero-vad-v5").unwrap();
        let file = dir.path().join(info.files[0].path);
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::File::create(&file)
            .unwrap()
            .set_len(info.files[0].bytes)
            .unwrap();

        let out = format_list(REGISTRY, dir.path());
        let lines: Vec<&str> = out.lines().collect();
        // Header + footer + nspeech note (nspeech models are not
        // downloaded in this temp dir).
        assert_eq!(lines.len(), REGISTRY.len() + 3);
        assert!(
            lines[0].contains("name")
                && lines[0].contains("size (bytes)")
                && lines[0].contains("downloaded"),
            "{}",
            lines[0]
        );
        assert!(out.contains("oris models download"), "{out}");
        assert!(out.contains("assets-v1"), "{out}");
        let vad = lines
            .iter()
            .find(|l| l.contains("sherpa-silero-vad-v5"))
            .unwrap();
        assert!(vad.ends_with("yes"), "{vad}");
        let other = lines
            .iter()
            .find(|l| l.contains("sherpa-whisper-tiny-en"))
            .unwrap();
        assert!(other.ends_with("no"), "{other}");
    }

    #[test]
    fn path_is_file_for_single_and_dir_for_multi_file_models() {
        let dir = Path::new("/tmp/models");
        let vad = oris_core::models::find("sherpa-silero-vad-v5").unwrap();
        assert_eq!(
            model_path(vad, dir),
            PathBuf::from("/tmp/models/silero_vad_v5.onnx")
        );
        let whisper = oris_core::models::find("sherpa-whisper-tiny-en").unwrap();
        assert_eq!(
            model_path(whisper, dir),
            PathBuf::from("/tmp/models/sherpa-onnx-whisper-tiny.en")
        );
    }

    #[test]
    fn models_dir_precedence_explicit_then_env_then_default() {
        assert_eq!(
            resolve_from(Some(PathBuf::from("/flag")), Some(PathBuf::from("/env"))),
            PathBuf::from("/flag")
        );
        assert_eq!(
            resolve_from(None, Some(PathBuf::from("/env"))),
            PathBuf::from("/env")
        );
        assert_eq!(resolve_from(None, None), PathBuf::from("models"));
    }

    #[test]
    fn unknown_name_lists_available_models() {
        let err = lookup("no-such-model").unwrap_err();
        assert!(err.contains("unknown model `no-such-model`"), "{err}");
        assert!(err.contains("sherpa-silero-vad-v5"), "{err}");
        assert!(err.contains("nspeech-kokoro"), "{err}");
    }

    #[test]
    fn offline_download_of_missing_model_errors_with_hint() {
        let dir = TempDir::new("offline");
        let err = download_all(
            &["sherpa-silero-vad-v5".to_string()],
            false,
            true,
            dir.path(),
        )
        .unwrap_err();
        assert!(err.contains("offline"), "{err}");
        assert!(
            err.contains("oris models download sherpa-silero-vad-v5"),
            "{err}"
        );
    }

    #[test]
    fn same_size_wrong_contents_is_not_trusted_even_offline() {
        let dir = TempDir::new("noop");
        let info = oris_core::models::find("sherpa-silero-vad-v5").unwrap();
        let file = dir.path().join(info.files[0].path);
        fs::File::create(&file)
            .unwrap()
            .set_len(info.files[0].bytes)
            .unwrap();
        // Right size (sparse zeros) but wrong sha256: the download
        // path verifies hashes, so offline it errors instead of
        // reporting the model as already downloaded.
        let err = download_all(
            &["sherpa-silero-vad-v5".to_string()],
            false,
            true,
            dir.path(),
        )
        .unwrap_err();
        assert!(err.contains("sha256 mismatch"), "{err}");
        assert!(err.contains(info.files[0].path), "{err}");
    }

    #[test]
    #[ignore = "downloads from the network; run with --ignored"]
    fn download_silero_vad_lands_verified_file() {
        let dir = TempDir::new("download");
        download_all(
            &["sherpa-silero-vad-v5".to_string()],
            false,
            false,
            dir.path(),
        )
        .unwrap();
        let info = oris_core::models::find("sherpa-silero-vad-v5").unwrap();
        assert!(info.is_downloaded(dir.path()));
    }
}
