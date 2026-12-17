//! Live-path check for the disk-budget guard.
//!
//! Ignored by default because it mutates process environment: it sets
//! `ORIS_MIN_FREE_BYTES` to a huge value through a separate test binary,
//! then calls the public [`download`] on a roomy filesystem and expects
//! `InsufficientSpace` before any temp file or network traffic (the
//! registry entry used here is real, so reaching the network would
//! attempt a large real download). Run explicitly with:
//!
//! `cargo test -p oris-core --test disk_guard -- --ignored`

use std::fs;
use std::path::PathBuf;

use oris_core::models::{ModelError, download, get};

#[test]
#[ignore = "sets ORIS_MIN_FREE_BYTES process-wide; run explicitly"]
fn env_floor_refuses_live_download_before_network() {
    let dir: PathBuf =
        std::env::temp_dir().join(format!("oris-disk-guard-live-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let info = get("sherpa-silero-vad-v5").unwrap();
    // SAFETY: this binary contains only this one (ignored-by-default)
    // test, so no other thread reads the environment concurrently.
    let result = unsafe {
        std::env::set_var("ORIS_MIN_FREE_BYTES", u64::MAX.to_string());
        let live = download(info, &dir, false, &mut |_, _| {});
        std::env::remove_var("ORIS_MIN_FREE_BYTES");
        live
    };

    let err = result.unwrap_err();
    match err {
        ModelError::InsufficientSpace {
            needed, available, ..
        } => {
            assert_eq!(needed, u64::MAX);
            assert!(available > 0, "real filesystem free space expected");
        }
        other => panic!("expected InsufficientSpace, got {other:?}"),
    }
    assert_eq!(
        fs::read_dir(&dir).unwrap().count(),
        0,
        "refusal must write nothing"
    );
    let _ = fs::remove_dir_all(&dir);
}
