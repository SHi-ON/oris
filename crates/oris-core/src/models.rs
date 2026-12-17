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
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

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

/// One file an entry must produce: path relative to the models directory,
/// its exact size in bytes, and the sha256 of its installed contents.
/// For tar entries the hashes were measured from the extracted files;
/// for single-file entries they equal the artifact `sha256`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelFile {
    pub path: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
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
    #[error(
        "insufficient disk space for {name}: need {needed} bytes free, \
         only {available} bytes available under {models_dir}"
    )]
    InsufficientSpace {
        name: String,
        needed: u64,
        available: u64,
        models_dir: String,
    },
    #[error("refusing to install {name} outside the models directory: {message}")]
    UnsafeInstallPath { name: String, message: String },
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
                sha256: "0ce578b827c94a961aacb8fa14b02f096504b337e5c94be37c36238cbe3e8bc6",
            },
            ModelFile {
                path: "sherpa-onnx-whisper-tiny.en/tiny.en-decoder.int8.onnx",
                bytes: 89_853_865,
                sha256: "06c0e6ff6348d427e51839219d1c886c18cfdf411e629e33f5e1679bff9c1527",
            },
            ModelFile {
                path: "sherpa-onnx-whisper-tiny.en/tiny.en-tokens.txt",
                bytes: 835_554,
                sha256: "306cd27f03c1a714eca7108e03d66b7dc042abe8c258b44c199a7ed9838dd930",
            },
        ],
    },
    ModelInfo {
        name: "sherpa-streaming-zipformer-en-20M-2023-02-17",
        kind: ModelKind::Stt,
        url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17.tar.bz2",
        sha256: "9c559283e8498d3fe95913c79ca1cb454bb26281ac2b102b41306c7d752765d9",
        bytes: 127_887_156,
        files: &[
            ModelFile {
                path: "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/encoder-epoch-99-avg-1.int8.onnx",
                bytes: 42_845_182,
                sha256: "3810755ce7c3ab26b42a8bcf39d191308fa27fb0f53358823ba46141d03b7eb3",
            },
            ModelFile {
                path: "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/decoder-epoch-99-avg-1.int8.onnx",
                bytes: 539_499,
                sha256: "21e2a2acd961b3ac72f55be2f10f1a285e1b0b0ba010d7c0b6eab141411b163c",
            },
            ModelFile {
                path: "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/joiner-epoch-99-avg-1.int8.onnx",
                bytes: 259_572,
                sha256: "e085d73b593cf9b0707f370dbd656d58327d3fe36d80d849202ef81df02cb01e",
            },
            ModelFile {
                path: "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/tokens.txt",
                bytes: 5_048,
                sha256: "49e3c2646595fd907228b3c6787069658f67b17377c60aeb8619c4551b2316fb",
            },
        ],
    },
    ModelInfo {
        name: "sherpa-streaming-zipformer-en-2023-06-26",
        kind: ModelKind::Stt,
        url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2",
        sha256: "639e25b578e9e997131402199419c13a941f8e4e198e2da1ce57dbf5cf401282",
        bytes: 310_414_022,
        files: &[
            ModelFile {
                path: "sherpa-onnx-streaming-zipformer-en-2023-06-26/encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
                bytes: 70_108_816,
                sha256: "5022b2eca5b19d1bc104fcf33e26bc32604b7df553cd2e1f62e31dc7b05e9c87",
            },
            ModelFile {
                path: "sherpa-onnx-streaming-zipformer-en-2023-06-26/decoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
                bytes: 540_688,
                sha256: "780c63ee94c7cfa314211172e5d09b406c0da2beab5c40ea2f54cc95670b76a5",
            },
            ModelFile {
                path: "sherpa-onnx-streaming-zipformer-en-2023-06-26/joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
                bytes: 259_416,
                sha256: "abd5e30f3f16fc510605c6029dba33f10e4386bd75c5bdc30cf94076864db10d",
            },
            ModelFile {
                path: "sherpa-onnx-streaming-zipformer-en-2023-06-26/tokens.txt",
                bytes: 5_048,
                sha256: "49e3c2646595fd907228b3c6787069658f67b17377c60aeb8619c4551b2316fb",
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
                sha256: "e0530c5031c03c5dc957edfc6d72582c2246e9b4566643ff67eeb03610c11641",
            },
            ModelFile {
                path: "kokoro-int8-en-v0_19/voices.bin",
                bytes: 5_755_904,
                sha256: "a372c67b056ef0b695c375d39b99630d23fb07ad4c8d87aa32a19a62fca523ad",
            },
            ModelFile {
                path: "kokoro-int8-en-v0_19/tokens.txt",
                bytes: 1_078,
                sha256: "4f31c71282d14af4e926cd12462078fe9d20d00c589e63fe2750a8f56d6d7f7b",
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
            sha256: "8b67ae549a465eee78f92ecb74644ad90c3c58ce65f19c68baf85878a10ef73a",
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
            sha256: "6b99cbfd39246b6706f98ec13c7c50c6b299181f2474fa05cbc8046acc274396",
        }],
    },
    // NSpeech assets below were measured from the quantized artifacts.
    // Their `assets-v1` release URLs follow the release pattern and
    // will 404 until the assets are uploaded there.
    ModelInfo {
        name: "nspeech-moonshine",
        kind: ModelKind::Stt,
        url: "https://github.com/SHi-ON/oris/releases/download/assets-v1/moonshine_q8_0.gguf",
        sha256: "102ac0bac9d065af8e74685cf6d210437cbfccccf3e46cfa9162dc0bf748f215",
        bytes: 283_274_336,
        files: &[ModelFile {
            path: "nspeech/moonshine_q8_0.gguf",
            bytes: 283_274_336,
            sha256: "102ac0bac9d065af8e74685cf6d210437cbfccccf3e46cfa9162dc0bf748f215",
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
            sha256: "5abd0d66a5bff2f0d67b6e0531230c449158c7fb7c5e5015f5ff67bb5e613234",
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
            sha256: "28bbc54a47dfa33673affa26010f23ac452685b18c76e81451d9b3ea25a54d54",
        }],
    },
    ModelInfo {
        name: "nspeech-kokoro",
        kind: ModelKind::Tts,
        url: "https://github.com/SHi-ON/oris/releases/download/assets-v1/kokoro_q8_0.gguf",
        sha256: "5e62d1fafd8e939aa37ac47bef385eac069e8a88a4cb21f914a2d57aeee1c758",
        bytes: 140_370_720,
        files: &[ModelFile {
            path: "nspeech/kokoro_q8_0.gguf",
            bytes: 140_370_720,
            sha256: "5e62d1fafd8e939aa37ac47bef385eac069e8a88a4cb21f914a2d57aeee1c758",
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
            sha256: "5abb01e2403b072bf03d04fde160443e209d7a0dad49a423be15196b9b43c17f",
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
            sha256: "a08cae8ed90703144760aa9a2cf09559ebba9c2f5e22844a802ae02d0d9c2bfa",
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
            sha256: "dc414872a49a28ae6c141463d502fd945f3b2fde040484fdc47d00cc4612686f",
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
            sha256: "de8f67be911bb6c659187b4a65fd966b6a30e56350e0f790d763210b053ac475",
        }],
    },
    ModelInfo {
        // `vad16.config.json.zst` is a mandatory pair file for the NSpeech
        // streaming loader; it is the separate `nspeech-silero-vad-config`
        // entry below and must be downloaded alongside this one.
        name: "nspeech-silero-vad",
        kind: ModelKind::Vad,
        url: "https://github.com/SHi-ON/oris/releases/download/assets-v1/vad16_q8_0.gguf",
        sha256: "29e936af81ec00ef701aa225b484ae94b882061c4c76d80be94d479b8b13de73",
        bytes: 673_856,
        files: &[ModelFile {
            path: "nspeech/vad16_q8_0.gguf",
            bytes: 673_856,
            sha256: "29e936af81ec00ef701aa225b484ae94b882061c4c76d80be94d479b8b13de73",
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
            sha256: "40be98f3957c84bad919fbf7a98eb0dae609ef221277c6a11f34867b5dff66e7",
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

fn tmp_candidate(dir: &Path, file_name: &str, seq: u64) -> PathBuf {
    dir.join(format!(".{file_name}.part-{}-{seq}", std::process::id()))
}

static NEXT_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn create_tmp_file(dir: &Path, file_name: &str) -> Result<(PathBuf, fs::File), ModelError> {
    create_tmp_file_from(dir, file_name, NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed))
}

/// Create a temp file exclusively (`create_new`), retrying with the
/// next sequence number when the candidate already exists, so a
/// concurrent or leftover file is never truncated.
fn create_tmp_file_from(
    dir: &Path,
    file_name: &str,
    start_seq: u64,
) -> Result<(PathBuf, fs::File), ModelError> {
    let mut last_err: Option<io::Error> = None;
    for i in 0..64u64 {
        let path = tmp_candidate(dir, file_name, start_seq.saturating_add(i));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(file) => return Ok((path, file)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => last_err = Some(e),
            Err(e) => return Err(ModelError::Io(e)),
        }
    }
    Err(ModelError::Io(last_err.unwrap_or_else(|| {
        io::Error::new(io::ErrorKind::AlreadyExists, "temp file exists")
    })))
}

/// Verify size and sha256 of every installed file. This is the check
/// [`download`] runs before trusting files that are already present;
/// [`ModelInfo::is_downloaded`] (size only) stays the fast check for
/// listings.
fn verify_installed_files(info: &ModelInfo, models_dir: &Path) -> Result<(), ModelError> {
    for f in info.files {
        let path = models_dir.join(f.path);
        let actual_bytes = fs::metadata(&path)?.len();
        if actual_bytes != f.bytes {
            return Err(ModelError::SizeMismatch {
                name: f.path.to_string(),
                expected: f.bytes,
                actual: actual_bytes,
            });
        }
        let actual = hash_file(&path)?;
        if actual != f.sha256 {
            return Err(ModelError::HashMismatch {
                name: f.path.to_string(),
                expected: f.sha256.to_string(),
                actual,
            });
        }
    }
    Ok(())
}

fn file_matches(f: &ModelFile, models_dir: &Path) -> bool {
    fs::metadata(models_dir.join(f.path)).is_ok_and(|m| m.is_file() && m.len() == f.bytes)
}

/// Unpack a `.tar.bz2` artifact into `models_dir`, then check the
/// entry's expected files are present at the recorded sizes.
fn extract_tar(tmp: &Path, info: &ModelInfo, models_dir: &Path) -> Result<(), ModelError> {
    let file = fs::File::open(tmp)?;
    let mut archive = tar::Archive::new(bzip2::read::BzDecoder::new(file));
    archive
        .unpack(models_dir)
        .map_err(|e| ModelError::Extract(info.name.to_string(), e.to_string()))?;
    if !info.is_downloaded(models_dir) {
        let missing: Vec<&str> = info
            .files
            .iter()
            .filter(|f| !file_matches(f, models_dir))
            .map(|f| f.path)
            .collect();
        return Err(ModelError::Extract(
            info.name.to_string(),
            format!(
                "extraction did not produce expected files: {}",
                missing.join(", ")
            ),
        ));
    }
    Ok(())
}

/// Total size in bytes of the files an entry installs (the sum of its
/// [`ModelFile`] sizes).
fn installed_bytes(info: &ModelInfo) -> u64 {
    info.files
        .iter()
        .fold(0u64, |acc, f| acc.saturating_add(f.bytes))
}

/// Free bytes [`download`] must see on the models filesystem before it
/// starts fetching `info`.
///
/// Peak usage while installing is the downloaded artifact plus, for
/// `.tar.bz2` entries, the extracted files (the tarball temp file is held
/// until extraction finishes); single files peak at the artifact alone
/// because the temp file is renamed into place. A 1.25x margin over that
/// peak covers filesystem overhead and partial leftovers:
///
/// - single file: `ceil(1.25 * info.bytes)`
/// - tar entry: `ceil(1.25 * (info.bytes + sum(info.files.bytes)))`
pub fn required_free_bytes(info: &ModelInfo) -> u64 {
    let installed = installed_bytes(info);
    let peak = if info.url.ends_with(".tar.bz2") {
        info.bytes.saturating_add(installed)
    } else {
        info.bytes
    };
    // ceil(peak * 5 / 4) in u128 so the multiplication cannot overflow.
    let needed = (peak as u128 * 5).div_ceil(4);
    u64::try_from(needed).unwrap_or(u64::MAX)
}

/// Free bytes available to unprivileged writers on the filesystem
/// holding `path` (the `f_bavail` block count, not the root reserve).
///
/// Unix-only via `statvfs`; other targets report unbounded space, as
/// they do not support the server platforms this crate ships for.
fn free_bytes(path: &Path) -> Result<u64, ModelError> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;

        let c_path = std::ffi::CString::new(path.as_os_str().as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL"))?;
        let mut buf: libc::statvfs = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::statvfs(c_path.as_ptr(), &mut buf) };
        if rc != 0 {
            return Err(ModelError::Io(io::Error::last_os_error()));
        }
        let frag = if buf.f_frsize != 0 {
            buf.f_frsize
        } else {
            buf.f_bsize
        };
        Ok(buf.f_bavail.saturating_mul(frag))
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        Ok(u64::MAX)
    }
}

/// Minimum free bytes an install must leave visible, or plain
/// [`required_free_bytes`] when unset/unparseable. `ORIS_MIN_FREE_BYTES`
/// can only raise the floor (a test/ops hook for exercising the guard on
/// a roomy disk); it never lowers or bypasses the computed requirement.
fn required_free_bytes_with_env_floor(info: &ModelInfo) -> u64 {
    let needed = required_free_bytes(info);
    match std::env::var("ORIS_MIN_FREE_BYTES") {
        Ok(v) => v
            .trim()
            .parse::<u64>()
            .map_or(needed, |floor| needed.max(floor)),
        Err(_) => needed,
    }
}

/// Refuse to start a download unless `free_fn(models_dir)` reports at
/// least the required free bytes.
fn check_free_space(
    info: &ModelInfo,
    models_dir: &Path,
    free_fn: &dyn Fn(&Path) -> Result<u64, ModelError>,
) -> Result<(), ModelError> {
    let needed = required_free_bytes_with_env_floor(info);
    let available = free_fn(models_dir)?;
    if available < needed {
        return Err(ModelError::InsufficientSpace {
            name: info.name.to_string(),
            needed,
            available,
            models_dir: models_dir.display().to_string(),
        });
    }
    Ok(())
}

/// Download a model artifact into `models_dir`, verify it, and install it.
///
/// - Already-present models (right sizes per [`ModelInfo::is_downloaded`])
///   have every installed file's sha256 verified first: a match is a
///   no-op that never touches the network, a mismatch re-downloads
///   online (repair) or errors offline.
/// - With `offline = true` a missing model errors immediately, naming the
///   `oris models download <name>` command; nothing is fetched.
/// - Otherwise the artifact streams to an exclusively created temp file
///   in the destination directory while its sha256 is computed; the
///   stream aborts as soon as it exceeds the recorded size, and the
///   size and hash are checked against the registry before install:
///   single files by atomic rename, `.tar.bz2` archives by extraction
///   into `models_dir` followed by a check that the expected files
///   were produced.
/// - Before any network traffic, the free space on the models
///   filesystem must cover [`required_free_bytes`] (plus the optional
///   `ORIS_MIN_FREE_BYTES` floor); otherwise the download refuses to
///   start with [`ModelError::InsufficientSpace`] and writes nothing.
/// - `progress(downloaded, total)` is called as bytes arrive (and once
///   with `(bytes, bytes)` on the already-downloaded no-op path).
pub fn download(
    info: &ModelInfo,
    models_dir: &Path,
    offline: bool,
    progress: &mut dyn FnMut(u64, u64),
) -> Result<(), ModelError> {
    download_inner(info, models_dir, offline, progress, &free_bytes)
}

fn download_inner(
    info: &ModelInfo,
    models_dir: &Path,
    offline: bool,
    progress: &mut dyn FnMut(u64, u64),
    free_fn: &dyn Fn(&Path) -> Result<u64, ModelError>,
) -> Result<(), ModelError> {
    if info.is_downloaded(models_dir) {
        match verify_installed_files(info, models_dir) {
            Ok(()) => {
                progress(info.bytes, info.bytes);
                return Ok(());
            }
            Err(e @ ModelError::HashMismatch { .. }) if offline => return Err(e),
            Err(ModelError::HashMismatch { .. }) => {}
            Err(e) => return Err(e),
        }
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
    if !is_tar {
        let canonical_parent = fs::canonicalize(&dest_dir)?;
        let canonical_models = fs::canonicalize(models_dir)?;
        if !canonical_parent.starts_with(&canonical_models) {
            return Err(ModelError::UnsafeInstallPath {
                name: info.name.to_string(),
                message: format!(
                    "destination directory {} resolves to {} outside models directory {}",
                    dest_dir.display(),
                    canonical_parent.display(),
                    canonical_models.display()
                ),
            });
        }
    }
    // Refuse before creating the temp file or touching the network:
    // a model that cannot finish installing must not fill the disk
    // halfway. dest_dir/models_dir exist by now, so statvfs resolves
    // the real destination filesystem.
    check_free_space(info, models_dir, free_fn)?;
    let (tmp, tmp_file) = create_tmp_file(&dest_dir, file_name)?;

    let result = download_to_tmp(info, tmp_file, progress);
    if let Err(e) = result {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }

    if is_tar {
        let extract = extract_tar(&tmp, info, models_dir);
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

/// Format a failed HTTP download. A 404 keeps the usual first line and
/// gains a hint naming the assets-v1 release the nspeech files are
/// published in; the temp file is removed by the caller, so no model
/// files were written.
fn download_error(info: &ModelInfo, err: ureq::Error) -> ModelError {
    let message = err.to_string();
    if matches!(err, ureq::Error::StatusCode(404)) {
        ModelError::Download {
            url: info.url.to_string(),
            message: format!(
                "{message}\nhint: model files are published in the assets-v1 release \
                 (https://github.com/SHi-ON/oris/releases/tag/assets-v1); \
                 no model files were written"
            ),
        }
    } else {
        ModelError::Download {
            url: info.url.to_string(),
            message,
        }
    }
}

fn download_to_tmp(
    info: &ModelInfo,
    mut out: fs::File,
    progress: &mut dyn FnMut(u64, u64),
) -> Result<(), ModelError> {
    let config = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_per_read(Some(Duration::from_secs(300)))
        .build();
    let agent = ureq::Agent::from(config);
    let mut response = agent
        .get(info.url)
        .call()
        .map_err(|e| download_error(info, e))?;
    let reader = response.body_mut().as_reader();
    let (downloaded, actual) = stream_bounded(info, reader, &mut out, progress)?;
    out.flush()?;
    drop(out);

    if downloaded != info.bytes {
        return Err(ModelError::SizeMismatch {
            name: info.name.to_string(),
            expected: info.bytes,
            actual: downloaded,
        });
    }
    if actual != info.sha256 {
        return Err(ModelError::HashMismatch {
            name: info.name.to_string(),
            expected: info.sha256.to_string(),
            actual,
        });
    }
    Ok(())
}

/// Copy `reader` to `out` while hashing, stopping as soon as more
/// than the recorded size arrives (the reader is capped at
/// `bytes + 1`, and the chunk that crosses the limit errors before
/// anything beyond the limit is written). Returns the byte count
/// and the hex sha256 of what was written.
fn stream_bounded<R: Read>(
    info: &ModelInfo,
    reader: R,
    out: &mut fs::File,
    progress: &mut dyn FnMut(u64, u64),
) -> Result<(u64, String), ModelError> {
    let mut limited = reader.take(info.bytes.saturating_add(1));
    let mut hasher = Sha256::new();
    let mut downloaded: u64 = 0;
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = limited.read(&mut buf).map_err(|e| ModelError::Download {
            url: info.url.to_string(),
            message: e.to_string(),
        })?;
        if n == 0 {
            break;
        }
        downloaded += n as u64;
        if downloaded > info.bytes {
            return Err(ModelError::SizeMismatch {
                name: info.name.to_string(),
                expected: info.bytes,
                actual: downloaded,
            });
        }
        out.write_all(&buf[..n])?;
        hasher.update(&buf[..n]);
        progress(downloaded, info.bytes);
    }
    Ok((downloaded, hex(&hasher.finalize())))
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
                assert_eq!(f.sha256.len(), 64, "{}:{} sha256 length", info.name, f.path);
                assert!(
                    f.sha256
                        .chars()
                        .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
                    "{}:{} sha256 must be lowercase hex",
                    info.name,
                    f.path
                );
                assert!(paths.insert(f.path), "duplicate installed path {}", f.path);
            }
        }
        // The primary entries named in the plan must exist.
        for name in [
            "sherpa-whisper-tiny-en",
            "sherpa-streaming-zipformer-en-20M-2023-02-17",
            "sherpa-streaming-zipformer-en-2023-06-26",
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
                assert_eq!(
                    info.files[0].sha256, info.sha256,
                    "{}: installed file hash must equal download hash",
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
    fn download_404_error_carries_assets_hint() {
        let info = find("nspeech-moonshine").unwrap();
        let err = download_error(info, ureq::Error::StatusCode(404));
        let msg = err.to_string();
        assert!(
            msg.starts_with(&format!(
                "download of {} failed: http status: 404",
                info.url
            )),
            "{msg}"
        );
        assert!(msg.contains("assets-v1"), "{msg}");
        assert!(msg.contains("no model files were written"), "{msg}");

        let err = download_error(info, ureq::Error::StatusCode(500));
        let msg = err.to_string();
        assert!(!msg.contains("no model files were written"), "{msg}");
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

    #[cfg(unix)]
    #[test]
    fn symlinked_destination_parent_outside_models_dir_is_rejected() {
        let dir = temp_dir("symlink-parent");
        let outside = temp_dir("symlink-outside");
        std::os::unix::fs::symlink(&outside, dir.join("nspeech")).unwrap();
        let info = get("nspeech-moonshine-config").unwrap();
        let err = download(info, &dir, false, &mut |_, _| {}).unwrap_err();
        assert!(
            matches!(err, ModelError::UnsafeInstallPath { .. }),
            "expected UnsafeInstallPath, got {err:?}"
        );
        assert!(
            !outside.join("moonshine-config.json").exists(),
            "no file may be installed through the symlink"
        );
        assert_eq!(
            fs::read_dir(&outside).unwrap().count(),
            0,
            "no temp file may be created through the symlink"
        );
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&outside);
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
        // Correct size (sparse): the size-only fast check reports
        // downloaded (that is what `models list` shows)...
        let f = fs::OpenOptions::new().write(true).open(&dest).unwrap();
        f.set_len(info.files[0].bytes).unwrap();
        drop(f);
        assert!(info.is_downloaded(&dir));
        // ...but `download` verifies the installed file's sha256
        // before trusting it, so the zero-filled sparse file is a
        // hash mismatch (it cannot be repaired offline).
        let err = download(info, &dir, true, &mut |_, _| {}).unwrap_err();
        assert!(
            matches!(err, ModelError::HashMismatch { .. }),
            "expected HashMismatch, got {err:?}"
        );
        assert!(
            err.to_string().contains(info.files[0].path),
            "hash error must name the installed file, got: {err}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn download_verifies_hashes_of_already_present_files() {
        // sha256 of the synthetic contents "hello oris" (10 bytes).
        const SHA: &str = "6920838679e10c384518667af434253835415259cc664e693776fddcba9616f1";
        static FILES: &[ModelFile] = &[ModelFile {
            path: "synthetic.bin",
            bytes: 10,
            sha256: SHA,
        }];
        let dir = temp_dir("verify-present");
        let dest = dir.join("synthetic.bin");
        fs::write(&dest, b"hello oris").unwrap();
        assert_eq!(hash_file(&dest).unwrap(), SHA);
        let info = ModelInfo {
            name: "synthetic",
            kind: ModelKind::Stt,
            url: "https://example.invalid/synthetic.bin",
            sha256: SHA,
            bytes: 10,
            files: FILES,
        };
        // Correct-size file with the right hash: offline no-op success.
        assert!(info.is_downloaded(&dir));
        download(&info, &dir, true, &mut |_, _| {}).unwrap();
        // Same size, wrong contents: the hash check rejects it.
        fs::write(&dest, b"HELLO ORIS").unwrap();
        assert!(info.is_downloaded(&dir), "size-only check still passes");
        let err = download(&info, &dir, true, &mut |_, _| {}).unwrap_err();
        assert!(
            matches!(err, ModelError::HashMismatch { .. }),
            "expected HashMismatch, got {err:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tmp_file_creation_never_truncates_an_existing_file() {
        let dir = temp_dir("tmp-exclusive");
        // A file already sits at the first candidate path: creation
        // must skip it (retry) instead of truncating it.
        let blocked = tmp_candidate(&dir, "model.bin", 7777);
        fs::write(&blocked, b"keep me").unwrap();
        let (path, file) = create_tmp_file_from(&dir, "model.bin", 7777).unwrap();
        assert_ne!(path, blocked);
        drop(file);
        assert_eq!(fs::read(&blocked).unwrap(), b"keep me".to_vec());
        // Successive creations never hand out the same path.
        let (first, _) = create_tmp_file(&dir, "model.bin").unwrap();
        let (second, _) = create_tmp_file(&dir, "model.bin").unwrap();
        assert_ne!(first, second);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn oversize_download_stream_aborts_before_writing_beyond_limit() {
        static FILES: &[ModelFile] = &[ModelFile {
            path: "tiny.bin",
            bytes: 4,
            sha256: "0000000000000000000000000000000000000000000000000000000000000000",
        }];
        let info = ModelInfo {
            name: "tiny",
            kind: ModelKind::Stt,
            url: "https://example.invalid/tiny.bin",
            sha256: "0000000000000000000000000000000000000000000000000000000000000000",
            bytes: 4,
            files: FILES,
        };
        let dir = temp_dir("oversize-stream");
        let path = dir.join("out.bin");
        let mut out = fs::File::create(&path).unwrap();
        let err = stream_bounded(
            &info,
            std::io::Cursor::new(b"123456789".to_vec()),
            &mut out,
            &mut |_, _| {},
        )
        .unwrap_err();
        drop(out);
        match err {
            ModelError::SizeMismatch {
                expected, actual, ..
            } => {
                assert_eq!(expected, 4);
                assert_eq!(actual, 5, "reader is capped at bytes + 1");
            }
            other => panic!("expected SizeMismatch, got {other:?}"),
        }
        assert!(
            fs::metadata(&path).unwrap().len() <= 4,
            "nothing beyond the recorded size may be written"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn extract_tar_reports_missing_expected_files() {
        static FILES: &[ModelFile] = &[
            ModelFile {
                path: "present.txt",
                bytes: 3,
                sha256: "0000000000000000000000000000000000000000000000000000000000000000",
            },
            ModelFile {
                path: "missing.txt",
                bytes: 4,
                sha256: "0000000000000000000000000000000000000000000000000000000000000000",
            },
        ];
        let info = ModelInfo {
            name: "synthetic-tar",
            kind: ModelKind::Stt,
            url: "https://example.invalid/synthetic.tar.bz2",
            sha256: "0000000000000000000000000000000000000000000000000000000000000000",
            bytes: 128,
            files: FILES,
        };
        let dir = temp_dir("extract-missing");
        let tar_path = dir.join("in.tar.bz2");
        {
            let encoder = bzip2::write::BzEncoder::new(
                fs::File::create(&tar_path).unwrap(),
                bzip2::Compression::default(),
            );
            let mut builder = tar::Builder::new(encoder);
            let mut header = tar::Header::new_gnu();
            header.set_size(3);
            header.set_mode(0o644);
            header.set_path("present.txt").unwrap();
            header.set_cksum();
            builder
                .append_data(&mut header, "present.txt", &b"abc"[..])
                .unwrap();
            let encoder = builder.into_inner().unwrap();
            encoder.finish().unwrap();
        }
        let models_dir = dir.join("models");
        fs::create_dir_all(&models_dir).unwrap();
        let err = extract_tar(&tar_path, &info, &models_dir).unwrap_err();
        match err {
            ModelError::Extract(name, message) => {
                assert_eq!(name, "synthetic-tar");
                assert!(
                    message.contains("missing.txt"),
                    "error must name the missing file: {message}"
                );
                assert!(
                    !message.contains("present.txt"),
                    "present file must not be reported missing: {message}"
                );
            }
            other => panic!("expected Extract error, got {other:?}"),
        }
        assert!(models_dir.join("present.txt").is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    fn synthetic_tar_info() -> ModelInfo {
        static FILES: &[ModelFile] = &[
            ModelFile {
                path: "a.bin",
                bytes: 1_200,
                sha256: "0000000000000000000000000000000000000000000000000000000000000000",
            },
            ModelFile {
                path: "b.bin",
                bytes: 800,
                sha256: "1111111111111111111111111111111111111111111111111111111111111111",
            },
        ];
        ModelInfo {
            name: "synthetic-tar-guard",
            kind: ModelKind::Stt,
            url: "https://example.invalid/synthetic.tar.bz2",
            sha256: "2222222222222222222222222222222222222222222222222222222222222222",
            bytes: 1_000,
            files: FILES,
        }
    }

    #[test]
    fn required_free_bytes_applies_margin_to_peak_usage() {
        // Tar peak: 1000-byte tarball held while 2000 bytes extract;
        // ceil(1.25 * 3000) = 3750.
        let tar = synthetic_tar_info();
        assert_eq!(required_free_bytes(&tar), 3_750);
        // Registry tar entry: whisper-tiny tarball 118_071_777 plus its
        // recorded installed files.
        let whisper = get("sherpa-whisper-tiny-en").unwrap();
        assert_eq!(required_free_bytes(whisper), 277_123_710);
        // Single file: ceil(1.25 * 2_313_101) = 2_891_377 (temp is
        // renamed into place, so there is no second full copy).
        let vad = get("sherpa-silero-vad-v5").unwrap();
        assert_eq!(required_free_bytes(vad), 2_891_377);
    }

    #[test]
    fn download_refuses_when_free_space_is_below_required() {
        // One byte short of the 3750-byte requirement: refuse before
        // any temp file or network traffic (the URL is unroutable, so
        // reaching the network would fail differently and slower).
        let info = synthetic_tar_info();
        let dir = temp_dir("guard-refuse");
        let err =
            download_inner(&info, &dir, false, &mut |_, _| {}, &|_| Ok(3_749)).unwrap_err();
        let msg = err.to_string();
        match err {
            ModelError::InsufficientSpace {
                name,
                needed,
                available,
                models_dir,
            } => {
                assert_eq!(name, "synthetic-tar-guard");
                assert_eq!(needed, 3_750);
                assert_eq!(available, 3_749);
                assert!(models_dir.contains("guard-refuse"), "{models_dir}");
            }
            other => panic!("expected InsufficientSpace, got {other:?}"),
        }
        assert!(
            msg.contains("3750"),
            "error must name the requirement: {msg}"
        );
        assert!(msg.contains("3749"), "error must name the available: {msg}");
        assert_eq!(
            fs::read_dir(&dir).unwrap().count(),
            0,
            "refusal must write nothing"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn check_free_space_passes_at_exactly_the_required_space() {
        let info = synthetic_tar_info();
        let dir = temp_dir("guard-exact");
        check_free_space(&info, &dir, &|_| Ok(3_750)).unwrap();
        check_free_space(&info, &dir, &|_| Ok(3_751)).unwrap();
        assert!(check_free_space(&info, &dir, &|_| Ok(0)).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn free_bytes_reports_the_real_filesystem() {
        let dir = temp_dir("guard-real");
        let free = free_bytes(&dir).unwrap();
        assert!(free > 0, "temp filesystem must report free bytes, got 0");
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
