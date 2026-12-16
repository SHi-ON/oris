//! Pinned model registry with verified download.
//!
//! Every entry names one downloadable artifact (one URL, one sha256, one
//! byte size) plus the file(s) it must produce under the models directory.
//! Logical models with companion files (config, tokenizer, voices) are
//! split into one entry per artifact so [`download`] can fetch, verify and
//! install each one independently; names share the logical model's prefix
//! (e.g. `nspeech-kokoro`, `nspeech-kokoro-config`,
//! `nspeech-kokoro-voice-af-heart`).
//!
//! Layout under the models directory:
//! sherpa tarballs extract into their top-level directory, single sherpa
//! files sit at the root, and NSpeech assets live under `nspeech/`.
//!
//! All hashes and sizes were measured from the upstream artifacts
//! (`sha256sum` + `stat`). NSpeech entries point at the
//! `assets-v1` GitHub release of `SHi-ON/oris`; those URLs will 404
//! until the assets are uploaded there.

use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};
use thiserror::Error;

/// Kind of model artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelKind {
    Stt,
    Tts,
    Vad,
    /// Auxiliary text data (e.g. the sherpa lexicon / pronunciation dicts
    /// are registry entries of their own kind where noted).
    Lexicon,
}

impl ModelKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            ModelKind::Stt => "stt",
            ModelKind::Tts => "tts",
            ModelKind::Vad => "vad",
            ModelKind::Lexicon => "lexicon",
        }
    }
}

/// One file an entry must produce: path relative to the models directory
/// and its exact size in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelFile {
    pub path: &'static str,
    pub bytes: u64,
}

/// One pinned downloadable model artifact.
///
/// `bytes` and `sha256` describe the downloaded artifact at `url` (the
/// tarball for `.tar.bz2` entries, the file itself otherwise). `files`
/// lists the installed file(s) checked by [`ModelInfo::is_downloaded`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelInfo {
    pub name: &'static str,
    pub kind: ModelKind,
    pub url: &'static str,
    pub sha256: &'static str,
    pub bytes: u64,
    pub files: &'static [ModelFile],
}

impl ModelInfo {
    /// True when every expected file exists under `models_dir` with the
    /// exact recorded size.
    pub fn is_downloaded(&self, models_dir: &Path) -> bool {
        self.files.iter().all(|f| {
            fs::metadata(models_dir.join(f.path)).is_ok_and(|m| m.is_file() && m.len() == f.bytes)
        })
    }
}

/// Errors from registry lookup and download/verify.
#[derive(Debug, Error)]
pub enum ModelError {
    #[error("unknown model: {0}")]
    UnknownModel(String),
    #[error(
        "model `{0}` is not downloaded and offline mode is enabled; \
         run `oris models download {0}`"
    )]
    Offline(String),
    #[error("download of {url} failed: {message}")]
    Download { url: String, message: String },
    #[error("size mismatch for {name}: expected {expected} bytes, got {actual}")]
    SizeMismatch {
        name: String,
        expected: u64,
        actual: u64,
    },
    #[error("sha256 mismatch for {name}: expected {expected}, got {actual}")]
    HashMismatch {
        name: String,
        expected: String,
        actual: String,
    },
    #[error("failed to extract {0}: {1}")]
    Extract(String, String),
    #[error(transparent)]
    Io(#[from] io::Error),
}

/// The pinned model registry. Sizes/hashes pinned per entry.
pub static REGISTRY: &[ModelInfo] = &[
    ModelInfo {
        name: "sherpa-whisper-tiny-en",
        kind: ModelKind::Stt,
        url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2",
        sha256: "2bd6cf965c8bb3e068ef9fa2191387ee63a9dfa2a4e37582a8109641c20005dd",
        bytes: 118_071_777,
        files: &[
            ModelFile {
                path: "sherpa-onnx-whisper-tiny.en/tiny.en-encoder.int8.onnx",
                bytes: 12_937_772,
            },
            ModelFile {
                path: "sherpa-onnx-whisper-tiny.en/tiny.en-decoder.int8.onnx",
                bytes: 89_853_865,
            },
            ModelFile {
                path: "sherpa-onnx-whisper-tiny.en/tiny.en-tokens.txt",
                bytes: 835_554,
            },
        ],
    },
    ModelInfo {
        name: "sherpa-kokoro-int8-en",
        kind: ModelKind::Tts,
        url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-int8-en-v0_19.tar.bz2",
        sha256: "c9f0dd393615805b0bab050c340834d5e684e732aec91c0e860cd30e982c08bd",
        bytes: 103_248_205,
        files: &[
            ModelFile {
                path: "kokoro-int8-en-v0_19/model.int8.onnx",
                bytes: 134_186_977,
            },
            ModelFile {
                path: "kokoro-int8-en-v0_19/voices.bin",
                bytes: 5_755_904,
            },
            ModelFile {
                path: "kokoro-int8-en-v0_19/tokens.txt",
                bytes: 1_078,
            },
        ],
    },
    ModelInfo {
        name: "sherpa-lexicon-en-us",
        kind: ModelKind::Lexicon,
        url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-en-us.txt",
        sha256: "8b67ae549a465eee78f92ecb74644ad90c3c58ce65f19c68baf85878a10ef73a",
        bytes: 6_305_773,
        files: &[ModelFile {
            path: "lexicon-en-us.txt",
            bytes: 6_305_773,
        }],
    },
    ModelInfo {
        // Measured by downloading this URL: 2,313,101 bytes.
        name: "sherpa-silero-vad-v5",
        kind: ModelKind::Vad,
        url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad_v5.onnx",
        sha256: "6b99cbfd39246b6706f98ec13c7c50c6b299181f2474fa05cbc8046acc274396",
        bytes: 2_313_101,
        files: &[ModelFile {
            path: "silero_vad_v5.onnx",
            bytes: 2_313_101,
        }],
    },
    // NSpeech assets below were measured from the quantized artifacts.
    // Their `assets-v1` release URLs follow the release pattern and
    // will 404 until the assets are uploaded there.
    ModelInfo {
        name: "nspeech-moonshine",
        kind: ModelKind::Stt,
        url: "https://github.com/SHi-ON/oris/releases/download/assets-v1/moonshine_q8_0.gguf",
        sha256: "2d7820925aab984e31a98dc6cf3225dcc03b660efa2859795978bfc4cc2b2c11",
        bytes: 283_274_336,
        files: &[ModelFile {
            path: "nspeech/moonshine_q8_0.gguf",
            bytes: 283_274_336,
        }],
    },
    ModelInfo {
        name: "nspeech-moonshine-config",
        kind: ModelKind::Stt,
        url: "https://github.com/SHi-ON/oris/releases/download/assets-v1/moonshine-config.json",
        sha256: "5abd0d66a5bff2f0d67b6e0531230c449158c7fb7c5e5015f5ff67bb5e613234",
        bytes: 1_212,
        files: &[ModelFile {
            path: "nspeech/moonshine-config.json",
            bytes: 1_212,
        }],
    },
    ModelInfo {
        name: "nspeech-moonshine-tokenizer",
        kind: ModelKind::Stt,
        url: "https://github.com/SHi-ON/oris/releases/download/assets-v1/moonshine-tokenizer.json",
        sha256: "28bbc54a47dfa33673affa26010f23ac452685b18c76e81451d9b3ea25a54d54",
        bytes: 1_676_069,
        files: &[ModelFile {
            path: "nspeech/moonshine-tokenizer.json",
            bytes: 1_676_069,
        }],
    },
    ModelInfo {
        name: "nspeech-kokoro",
        kind: ModelKind::Tts,
        url: "https://github.com/SHi-ON/oris/releases/download/assets-v1/kokoro_q8_0.gguf",
        sha256: "4e52c4ae490135ead6919b0fcc92a77e4b9f1a2b87dff38eb45aa3b455316853",
        bytes: 140_370_720,
        files: &[ModelFile {
            path: "nspeech/kokoro_q8_0.gguf",
            bytes: 140_370_720,
        }],
    },
    ModelInfo {
        name: "nspeech-kokoro-config",
        kind: ModelKind::Tts,
        url: "https://github.com/SHi-ON/oris/releases/download/assets-v1/kokoro-config.json",
        sha256: "5abb01e2403b072bf03d04fde160443e209d7a0dad49a423be15196b9b43c17f",
        bytes: 2_351,
        files: &[ModelFile {
            path: "nspeech/kokoro-config.json",
            bytes: 2_351,
        }],
    },
    ModelInfo {
        name: "nspeech-kokoro-voice-af-heart",
        kind: ModelKind::Tts,
        url: "https://github.com/SHi-ON/oris/releases/download/assets-v1/kokoro-af_heart.safetensors",
        sha256: "a08cae8ed90703144760aa9a2cf09559ebba9c2f5e22844a802ae02d0d9c2bfa",
        bytes: 522_320,
        files: &[ModelFile {
            path: "nspeech/kokoro-af_heart.safetensors",
            bytes: 522_320,
        }],
    },
    ModelInfo {
        name: "nspeech-us-gold",
        kind: ModelKind::Tts,
        url: "https://github.com/SHi-ON/oris/releases/download/assets-v1/us_gold.json",
        sha256: "dc414872a49a28ae6c141463d502fd945f3b2fde040484fdc47d00cc4612686f",
        bytes: 3_000_469,
        files: &[ModelFile {
            path: "nspeech/us_gold.json",
            bytes: 3_000_469,
        }],
    },
    ModelInfo {
        name: "nspeech-us-silver",
        kind: ModelKind::Tts,
        url: "https://github.com/SHi-ON/oris/releases/download/assets-v1/us_silver.json",
        sha256: "de8f67be911bb6c659187b4a65fd966b6a30e56350e0f790d763210b053ac475",
        bytes: 3_099_517,
        files: &[ModelFile {
            path: "nspeech/us_silver.json",
            bytes: 3_099_517,
        }],
    },
    ModelInfo {
        // `vad16.config.json.zst` is a mandatory pair file for the NSpeech
        // streaming loader; it is the separate `nspeech-silero-vad-config`
        // entry below and must be downloaded alongside this one.
        name: "nspeech-silero-vad",
        kind: ModelKind::Vad,
        url: "https://github.com/SHi-ON/oris/releases/download/assets-v1/vad16_q8_0.gguf",
        sha256: "b6e42e449ae92261f953ca6aa922d19decd06922a5ff98d9ea98b1300de4a289",
        bytes: 673_856,
        files: &[ModelFile {
            path: "nspeech/vad16_q8_0.gguf",
            bytes: 673_856,
        }],
    },
    ModelInfo {
        name: "nspeech-silero-vad-config",
        kind: ModelKind::Vad,
        url: "https://github.com/SHi-ON/oris/releases/download/assets-v1/vad16.config.json.zst",
        sha256: "40be98f3957c84bad919fbf7a98eb0dae609ef221277c6a11f34867b5dff66e7",
        bytes: 197,
        files: &[ModelFile {
            path: "nspeech/vad16.config.json.zst",
            bytes: 197,
        }],
    },
];

/// Look up a registry entry by name.
pub fn find(name: &str) -> Option<&'static ModelInfo> {
    REGISTRY.iter().find(|m| m.name == name)
}

/// Look up a registry entry by name, erroring if absent.
pub fn get(name: &str) -> Result<&'static ModelInfo, ModelError> {
    find(name).ok_or_else(|| ModelError::UnknownModel(name.to_string()))
}

/// Lowercase hex sha256 of a file's contents.
pub fn hash_file(path: &Path) -> Result<String, ModelError> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex(&hasher.finalize()))
}

/// Verify a file's size (when `expected_bytes` is given) and sha256.
pub fn verify_file(
    path: &Path,
    expected_sha256: &str,
    expected_bytes: Option<u64>,
) -> Result<(), ModelError> {
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());
    if let Some(expected) = expected_bytes {
        let actual = fs::metadata(path)?.len();
        if actual != expected {
            return Err(ModelError::SizeMismatch {
                name,
                expected,
                actual,
            });
        }
    }
    let actual = hash_file(path)?;
    if actual != expected_sha256 {
        return Err(ModelError::HashMismatch {
            name,
            expected: expected_sha256.to_string(),
            actual,
        });
    }
    Ok(())
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn tmp_path(dir: &Path, file_name: &str) -> PathBuf {
    dir.join(format!(".{file_name}.part-{}", std::process::id()))
}

/// Download a model artifact into `models_dir`, verify it, and install it.
///
/// - Already-downloaded models (per [`ModelInfo::is_downloaded`]) are a
///   no-op and never touch the network.
/// - With `offline = true` a missing model errors immediately, naming the
///   `oris models download <name>` command; nothing is fetched.
/// - Otherwise the artifact streams to a temp file in the destination
///   directory while its sha256 is computed, the size and hash are checked
///   against the registry, and only then is it installed: single files by
///   atomic rename, `.tar.bz2` archives by extraction into `models_dir`.
/// - `progress(downloaded, total)` is called as bytes arrive (and once
///   with `(bytes, bytes)` on the already-downloaded no-op path).
pub fn download(
    info: &ModelInfo,
    models_dir: &Path,
    offline: bool,
    progress: &mut dyn FnMut(u64, u64),
) -> Result<(), ModelError> {
    if info.is_downloaded(models_dir) {
        progress(info.bytes, info.bytes);
        return Ok(());
    }
    if offline {
        return Err(ModelError::Offline(info.name.to_string()));
    }

    let is_tar = info.url.ends_with(".tar.bz2");
    let file_name = info
        .url
        .rsplit('/')
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or(info.name);
    // Temp file lives next to its final destination so the rename for
    // single-file entries is atomic (same filesystem).
    let dest_dir: PathBuf = if is_tar {
        models_dir.to_path_buf()
    } else {
        models_dir.join(
            Path::new(info.files[0].path)
                .parent()
                .unwrap_or(Path::new("")),
        )
    };
    fs::create_dir_all(&dest_dir)?;
    let tmp = tmp_path(&dest_dir, file_name);

    let result = download_to_tmp(info, &tmp, progress);
    if let Err(e) = result {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }

    if is_tar {
        let extract = (|| -> Result<(), ModelError> {
            let file = fs::File::open(&tmp)?;
            let mut archive = tar::Archive::new(bzip2::read::BzDecoder::new(file));
            archive
                .unpack(models_dir)
                .map_err(|e| ModelError::Extract(info.name.to_string(), e.to_string()))?;
            Ok(())
        })();
        let _ = fs::remove_file(&tmp);
        extract
    } else {
        let dest = models_dir.join(info.files[0].path);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)?;
        }
        match fs::rename(&tmp, &dest) {
            Ok(()) => Ok(()),
            Err(e) => {
                let _ = fs::remove_file(&tmp);
                Err(ModelError::Io(e))
            }
        }
    }
}

fn download_to_tmp(
    info: &ModelInfo,
    tmp: &Path,
    progress: &mut dyn FnMut(u64, u64),
) -> Result<(), ModelError> {
    let mut response = ureq::get(info.url)
        .call()
        .map_err(|e| ModelError::Download {
            url: info.url.to_string(),
            message: e.to_string(),
        })?;
    let mut reader = response.body_mut().as_reader();
    let mut out = fs::File::create(tmp)?;
    let mut hasher = Sha256::new();
    let mut downloaded: u64 = 0;
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf).map_err(|e| ModelError::Download {
            url: info.url.to_string(),
            message: e.to_string(),
        })?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])?;
        hasher.update(&buf[..n]);
        downloaded += n as u64;
        progress(downloaded, info.bytes);
    }
    out.flush()?;
    drop(out);
    drop(reader);

    if downloaded != info.bytes {
        return Err(ModelError::SizeMismatch {
            name: info.name.to_string(),
            expected: info.bytes,
            actual: downloaded,
        });
    }
    let actual = hex(&hasher.finalize());
    if actual != info.sha256 {
        return Err(ModelError::HashMismatch {
            name: info.name.to_string(),
            expected: info.sha256.to_string(),
            actual,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("oris-core-test-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn registry_invariants_hold() {
        let mut names = HashSet::new();
        let mut paths = HashSet::new();
        for info in REGISTRY {
            assert!(
                names.insert(info.name),
                "duplicate model name {}",
                info.name
            );
            assert!(!info.url.is_empty(), "{}: empty url", info.name);
            assert!(info.url.starts_with("https://"), "{}: url", info.name);
            assert_eq!(info.sha256.len(), 64, "{}: sha256 length", info.name);
            assert!(
                info.sha256
                    .chars()
                    .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
                "{}: sha256 must be lowercase hex",
                info.name
            );
            assert!(info.bytes > 0, "{}: zero bytes", info.name);
            assert!(!info.files.is_empty(), "{}: no files", info.name);
            for f in info.files {
                assert!(f.bytes > 0, "{}:{} zero file bytes", info.name, f.path);
                assert!(paths.insert(f.path), "duplicate installed path {}", f.path);
            }
        }
        // The primary entries named in the plan must exist.
        for name in [
            "sherpa-whisper-tiny-en",
            "sherpa-kokoro-int8-en",
            "sherpa-lexicon-en-us",
            "sherpa-silero-vad-v5",
            "nspeech-moonshine",
            "nspeech-kokoro",
            "nspeech-silero-vad",
            "nspeech-silero-vad-config",
        ] {
            assert!(find(name).is_some(), "missing registry entry {name}");
        }
    }

    #[test]
    fn single_file_entries_agree_with_download_size() {
        for info in REGISTRY {
            if info.files.len() == 1 && !info.url.ends_with(".tar.bz2") {
                assert_eq!(
                    info.files[0].bytes, info.bytes,
                    "{}: installed file size must equal download size",
                    info.name
                );
            }
        }
    }

    #[test]
    fn verify_file_rejects_hash_mismatch() {
        let dir = temp_dir("verify");
        let path = dir.join("tiny.bin");
        fs::write(&path, b"hello oris").unwrap();
        let good = hash_file(&path).unwrap();
        verify_file(&path, &good, Some(10)).unwrap();
        let err = verify_file(&path, &"0".repeat(64), Some(10)).unwrap_err();
        assert!(
            matches!(err, ModelError::HashMismatch { .. }),
            "expected HashMismatch, got {err:?}"
        );
        let err = verify_file(&path, &good, Some(99)).unwrap_err();
        assert!(
            matches!(err, ModelError::SizeMismatch { .. }),
            "expected SizeMismatch, got {err:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn offline_missing_model_errors_with_download_hint() {
        let dir = temp_dir("offline");
        let info = get("sherpa-silero-vad-v5").unwrap();
        assert!(!info.is_downloaded(&dir));
        let err = download(info, &dir, true, &mut |_, _| {}).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("oris models download sherpa-silero-vad-v5"),
            "offline error must name the download command, got: {msg}"
        );
        assert!(!dir.join("silero_vad_v5.onnx").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn is_downloaded_checks_existence_and_sizes() {
        let dir = temp_dir("downloaded");
        let info = get("sherpa-silero-vad-v5").unwrap();
        assert!(!info.is_downloaded(&dir));
        let dest = dir.join(info.files[0].path);
        // Wrong size: present but not downloaded.
        fs::write(&dest, b"x").unwrap();
        assert!(!info.is_downloaded(&dir));
        // Correct size (sparse): downloaded.
        let f = fs::OpenOptions::new().write(true).open(&dest).unwrap();
        f.set_len(info.files[0].bytes).unwrap();
        drop(f);
        assert!(info.is_downloaded(&dir));
        // Offline download of a present model is a no-op success.
        download(info, &dir, true, &mut |_, _| {}).unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unknown_model_errors() {
        assert!(find("no-such-model").is_none());
        assert!(matches!(
            get("no-such-model"),
            Err(ModelError::UnknownModel(_))
        ));
    }
}
