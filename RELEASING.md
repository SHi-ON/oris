# Releasing and Changelog Guide

This document is the single source for Oris release policy and the release checklist. It follows Semantic Versioning and keeps a human-focused changelog. It adapts the SI release guide (`Aureuma/si/docs/RELEASING.md`) and the ReleaseMind runbook action to Oris, a Rust binary plus Docker image with runtime-downloaded models.

## Versioning Rules

- Use the SemVer shape `MAJOR.MINOR.PATCH`, applied operationally as in the SI guide.
- Keep one hard-coded Oris version source of truth: root `Cargo.toml` under `[workspace.package].version`, in bare `MAJOR.MINOR.PATCH` form with no `v` prefix. The current value is `0.1.0`.
- Treat every other Oris version surface (lockfile entries, crate manifests, Docker tags, docs) as derived data from that root workspace version, not as an independently maintained version.
- Every commit must bump PATCH in the same commit while work is in progress between releases.
- A published release bumps MINOR, resets PATCH to `0`, and uses a release tag of `vX.Y.0`.
- Only minor release versions are tagged and published to GitHub Releases or external distribution channels.
- Use the `v` prefix consistently for release tags and GitHub Releases. The canonical form is `vX.Y.0`. Bare forms such as `0.2.0` are non-canonical and must not be introduced.
- Patch versions such as `vX.Y.1` remain commit-scoped working versions only, except for the corrective patch exception in Tagging Rules. They must not have GitHub Release entries in ordinary flow.
- There must be exactly one canonical GitHub Release per minor release tag. Do not leave duplicate release entries for a bare tag and a `v`-prefixed tag on the same version line.
- MAJOR changes remain exceptional and must be called out explicitly when they happen.
- The next release after `v0.1.0` is expected to be `v0.2.0`, because features have landed since `v0.1.0`. It is cut only at owner discretion through the release process below. Ordinary commits do not create tags or releases.

## Changelog Format

Use this structure for each release entry in `CHANGELOG.md`:

```
## [vX.Y.0] - YYYY-MM-DD
### Added
- ...
### Changed
- ...
### Fixed
- ...
### Removed
- ...
### Security
- ...
```

Guidelines:

- Newest first, with `## [Unreleased]` above the released sections.
- Use only the sections that apply.
- Short, user-facing bullets in past tense.
- Dates are UTC in `YYYY-MM-DD`.
- The release entry covers every PATCH-bump commit since the previous minor release.

## Release Process

This sequence follows typical maintainer workflows: verify state, prepare release notes, update versions, tag, push, then publish a GitHub Release.

### 0) Pre-flight checks (clean repo, sync tags)

```
git status -sb
git fetch --tags origin
git switch main
git pull --ff-only
git tag -l
gh release list --limit 20
```

- Ensure CI is green on `main`.
- Ensure you can push tags and create GitHub releases.
- Ensure the working tree is clean and the branch is up to date.
- Make sure you have all remote tags locally before picking the next version.
- Confirm there are no stray patch-version releases such as `vX.Y.1` (outside the corrective exception), no bare-tag releases such as `0.2.0`, and no duplicate release entries for the same minor line.

### 1) Determine the next version and release name

- Decide the next release version `vX.Y.0`. For the release after `v0.1.0` this is `v0.2.0`.
- Choose a short suggested name for the release title.
- Title format for the GitHub Release: `vX.Y.0 - Suggested Name`.
- Do not cut release tags or release titles in bare form such as `0.2.0 - Suggested Name`.

### 2) Draft the changelog entry (authoritative notes)

1. Add a new entry to the top of `CHANGELOG.md` with today UTC date, under `## [Unreleased]`.
2. Summarize user-facing changes in 2 to 6 bullets.
3. Keep language past tense and user-focused.
4. Cover the full set of PATCH-bump commits since the previous minor release.

### 3) Bump version strings in code

Update release version metadata:

- Root `Cargo.toml` `workspace.package.version = "X.Y.0"`.
- `Cargo.lock` follows that same workspace version update in the same commit.

Do not invent or hand-maintain separate Oris versions in crate manifests, packaging templates, or docs. Those must derive from the root workspace version.

### 4) Verify and commit the release prep

```
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
git add CHANGELOG.md Cargo.toml Cargo.lock
git commit -m "release: vX.Y.0"
```

- Keep release prep changes in a dedicated commit.
- Publishing the GitHub Release triggers `.github/workflows/release.yml`, which re-validates that the tag matches the workspace version and that a changelog section exists. A local packaging preflight is still recommended before tagging when the archive layout changes.

### 5) Create an annotated tag for the release commit

```
git tag -a vX.Y.0 -m "vX.Y.0"
```

- Annotated tags are required for releases.
- Do not create patch tags such as `vX.Y.1` in ordinary flow.
- Do not create bare tags such as `X.Y.0`.

### 6) Push commits and the new tag

```
git push
git push origin vX.Y.0
```

- Push the tag explicitly to avoid conflicts with existing tags.
- `gh release create` can auto-create a tag if it does not exist. Using `--verify-tag` ensures you only release a tag you already created and pushed.

### 7) Prepare release notes and publish release

If you need a quick summary of commits since the last release:

```
git log --oneline "$(git describe --tags --abbrev=0)..HEAD"
```

GitHub Releases should include a clear, hand-written release note, not just a verbatim copy of `CHANGELOG.md`. Use the changelog and commit history as inputs, then write a concise user-facing summary of what changed since the last published GitHub Release.

Option A: Use the changelog entry as the release body.

1. Extract the new `vX.Y.0` section into `release-notes.md`.
2. Create the release with a title and notes file:

```
gh release create vX.Y.0 \
  --title "vX.Y.0 - Suggested Name" \
  --notes-file release-notes.md \
  --verify-tag
```

Option B: Use the annotated tag message as the release body.

```
gh release create vX.Y.0 \
  --title "vX.Y.0 - Suggested Name" \
  --notes-from-tag \
  --verify-tag
```

Option C: Use GitHub auto-generated release notes and prepend highlights.

```
gh release create vX.Y.0 \
  --title "vX.Y.0 - Suggested Name" \
  --generate-notes \
  --notes-start-tag vA.B.0 \
  --notes "Highlights:\n- ..." \
  --verify-tag
```

Notes:

- `--verify-tag` aborts if the tag does not already exist on the remote.
- `--generate-notes` uses the GitHub Release Notes API and can be combined with `--notes`.
- Add `--notes-start-tag vA.B.0` to define the start tag for generated notes when needed.
- Options B and C are the manual fallback when ReleaseMind automation secrets are absent. See ReleaseMind Automation below.

Publishing the release triggers `.github/workflows/release.yml`, which builds and uploads the binary tarballs and `checksums.txt`, attests them, and builds and pushes the Docker image. Publishing release notes manually first is the expected Oris flow while ReleaseMind secrets are owner-side and absent. The ReleaseMind step in the workflow is validate-only (`publish=false`) and never rewrites already published notes.

### 8) Verify the published release

```
gh release view vX.Y.0 --web
gh release view vX.Y.0 --json tag_name,title,isPrerelease,assets
```

- Confirm title, notes, and tag target are correct.
- Confirm the release `tag_name` is exactly `vX.Y.0`.
- Confirm the expected assets are attached (see step 9).
- Confirm there is no duplicate bare-tag release such as `X.Y.0`.
- Confirm there is no GitHub Release entry for any patch tag in that release line.

### 8.1) Canonicalize accidental duplicate release entries

If you discover a non-canonical release entry after publication:

- Keep the canonical `vX.Y.0` tag and GitHub Release.
- Remove patch-version GitHub Releases in ordinary flow and bare-tag GitHub Releases when a canonical `v`-prefixed release already exists.
- If both local and remote git tags exist for a non-canonical tag, delete both:

```
git tag -d vX.Y.Z
git push origin :refs/tags/vX.Y.Z
```

- Re-fetch tags after cleanup so local state matches the remote:

```
git fetch --tags --prune origin
```

### 9) Verify automated release assets and Docker image

When a GitHub Release is published, workflow `.github/workflows/release.yml` runs automatically, then:

- builds per-target tarballs on native runners (see Docker for the image legs)
- writes `checksums.txt` over all tarballs
- attests build provenance for the tarballs and `checksums.txt`
- uploads the tarballs and `checksums.txt` to the release, overwriting same-name assets
- pushes the multi-platform Docker image to GHCR

Supported binary targets:

- `linux/amd64` (`x86_64-unknown-linux-gnu` on `ubuntu-latest`)
- `linux/arm64` (`aarch64-unknown-linux-gnu` on `ubuntu-24.04-arm`)
- `darwin/arm64` (`aarch64-apple-darwin` on `macos-latest`)
- `windows/amd64` (`x86_64-pc-windows-msvc` on `windows-latest`)

Expected assets:

- `oris_<version>_linux_amd64.tar.gz`
- `oris_<version>_linux_arm64.tar.gz`
- `oris_<version>_darwin_arm64.tar.gz`
- `oris_<version>_windows_amd64.tar.gz`
- `checksums.txt`

Verification commands:

```
gh run list --workflow release --limit 5
gh release view vX.Y.0 --json assets --jq '.assets[].name'
docker buildx imagetools inspect ghcr.io/shi-on/oris:X.Y.0
```

Notes:

- The workflow validates that the workspace `Cargo.toml` version matches the release tag, and that a changelog section for the version exists, before building anything. Legacy exception: a tag tree with no `CHANGELOG.md` passes only if `docs/release-notes-v<version>.md` exists (grandfathers `v0.1.0`).
- Release binaries are built with default features, which means the sherpa engine only. The nspeech engine is not built into the release tarballs. It is built manually on Linux when needed (the Docker image builds with `--features nspeech`), and nspeech tarballs are staged manually. See the comment at the top of the build matrix in `.github/workflows/release.yml`.
- A failed workflow means release notes and the tag were published, but binary assets were not fully attached.

## Tagging Rules

- Use annotated tags only for minor releases: `git tag -a vX.Y.0 -m "vX.Y.0" <commit>`.
- Tags should point at the release commit that includes the changelog update.
- Push tags explicitly: `git push origin vX.Y.0`.
- Tag names are canonical only in `vX.Y.0` form.
- Do not create bare release tags such as `X.Y.0`.
- Do not create or keep patch-only release tags as part of the published release surface.
- Corrective patch exception: if a published minor release is defective, never reuse, move, or re-release its tag with different content. Fix forward on the same minor line instead. That fix becomes a corrective patch release (`vX.Y.1`) with its own changelog entry, tagged and published the same way, and mark the defective release as superseded. Use this only when the published release is actually broken.

## Release Notes Style

- Lead with 2 to 4 key changes.
- Balance Added, Changed, and Fixed where possible.
- Keep tone concise and user-focused.
- Name the asset targets and the Docker image when they change.
- State plainly when models are not included and must be downloaded at runtime.

## Docker

The image is built from the repo root `Dockerfile` (see `DOCKER.md`). It contains only the `oris` binary, built with both engines (`--features nspeech`, so sherpa is the default and nspeech is available). Model files are never baked into the image. They live in the `/models` volume and download at runtime.

On release, `.github/workflows/release.yml` builds the image twice on native runners and merges the results into one multi-platform manifest:

- `linux/amd64` on `ubuntu-latest`
- `linux/arm64` on `ubuntu-24.04-arm`

Per-arch images are pushed as `ghcr.io/shi-on/oris:<version>-amd64` and `ghcr.io/shi-on/oris:<version>-arm64`, by digest. A manifest job then publishes `ghcr.io/shi-on/oris:<version>`, plus `ghcr.io/shi-on/oris:latest` only when the release is not a prerelease.

Native per-arch builders are used instead of one QEMU cross-build. Evidence: `sherpa-onnx-sys` 2.0.4 `build.rs` selects its prebuilt archive from Cargo target variables (`CARGO_CFG_TARGET_OS` and `CARGO_CFG_TARGET_ARCH`, via `archive_name()`), mapping Linux arm64 targets to the `linux-aarch64-static` archive and Linux x86_64 targets to the `linux-x64-static` archive. The Dockerfile runs a plain `cargo build` with no `--target`, so each native builder downloads the prebuilt matching its own architecture. Native runners keep that correct without relying on emulation, and they avoid sharing one cargo target cache mount between architectures.

Manual build and run instructions are in `DOCKER.md`. Verify a published image with:

```
docker buildx imagetools inspect ghcr.io/shi-on/oris:X.Y.0
docker run --rm ghcr.io/shi-on/oris:X.Y.0 --version
```

## Models Not in Releases

Models are never included in a GitHub Release tarball or in the Docker image. This is an owner decision, not an oversight.

- Tarballs contain only the `oris` binary, `LICENSE`, and `README-models-note.txt`, which states that models are not included.
- The Docker image contains only the `oris` binary. Models live in the `/models` volume.
- Models download at runtime through the existing `assets-v1` path (`oris models download ...`, or `oris serve --auto`). Downloads are verified against pinned SHA-256 hashes in the registry.
- The nspeech GGUF files stay in the separate `assets-v1` release. Do not attach model weights to a versioned GitHub Release, and do not copy model files into a tarball or image layer to make a release feel complete.

## ReleaseMind Automation

Oris adapts the SI ReleaseMind flow with one deliberate difference. In SI, the runbook action prepares a draft release and publishes it. In Oris, release notes are published manually first (step 7 above), and the workflow ReleaseMind step is validate-only. It proves the runbook wiring without letting automation rewrite published notes.

Runbook action, pinned by full SHA because the action no longer exists on `Aureuma/releasemind` main:

```
Aureuma/releasemind/.github/actions/releasemind-release-runbook@d117d52422083f393fcc9bbf4b6884ac52e49e3c
```

Required repository secrets (owner-side, not present by default):

- `RELEASEMIND_API_BASE_URL` — base URL of the ReleaseMind automation API.
- `RELEASEMIND_AUTOMATION_TOKEN` — automation token (`rmatk.<id>.<secret>`).

Prerequisites on the ReleaseMind side:

- This repository must be connected in ReleaseMind.
- Billing must be active for the workspace. The API returns HTTP `402` when billing is inactive, and the runbook step fails until billing is fixed.

Guarded fallback when secrets are absent (the current state):

- The `releasemind-validate` job in `.github/workflows/release.yml` checks for `RELEASEMIND_API_BASE_URL` in a gate step. When it is empty, the job logs that automation is skipped and succeeds. Binary, checksum, attestation, and Docker jobs are unaffected.
- Release notes then follow the manual fallback in step 7. Option B uses `--notes-from-tag`. Option C uses `--generate-notes` with a hand-written highlights lead.
- When the owner adds both secrets and connects the repo with active billing, the same job calls the pinned runbook action with `publish=false`, `changelog_path=CHANGELOG.md`, and a preflight stub echo. The deterministic tag, version, and changelog gates remain the `verify-tag` job, which runs before the ReleaseMind step.

Do not unpin the action to a branch ref, and do not set `publish=true` in the Oris workflow unless the owner deliberately switches Oris to the SI publish-ahead-of-assets flow and updates this document in the same change.
