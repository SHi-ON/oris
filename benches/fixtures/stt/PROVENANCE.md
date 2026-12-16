# STT fixture provenance

The STT fixture WAV is **not committed to this repository**. It is fetched at
bench time from a pinned upstream tarball, cached locally (gitignored), and
verified by SHA-256 before use. See the license note below for why the file
itself is not redistributed here.

## Fetch contract

- Local cache path (gitignored, never commit): `benches/fixtures/stt/0.wav`
  (`benches/fixtures/stt/.gitignore` contains `0.wav`)
- Source tarball: `sherpa-onnx-whisper-tiny.en.tar.bz2`
- Pinned upstream URL: https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2
- Tarball SHA-256 (as downloaded): `2bd6cf965c8bb3e068ef9fa2191387ee63a9dfa2a4e37582a8109641c20005dd`
- Inner path to extract verbatim (no transcoding or editing): `sherpa-onnx-whisper-tiny.en/test_wavs/0.wav`

Fetch and extract (example):

```sh
mkdir -p /tmp/oris-fixture-fetch
curl -L -o /tmp/oris-fixture-fetch/sherpa-onnx-whisper-tiny.en.tar.bz2 \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2
tar xjf /tmp/oris-fixture-fetch/sherpa-onnx-whisper-tiny.en.tar.bz2 \
  -C /tmp/oris-fixture-fetch sherpa-onnx-whisper-tiny.en/test_wavs/0.wav
cp /tmp/oris-fixture-fetch/sherpa-onnx-whisper-tiny.en/test_wavs/0.wav \
  benches/fixtures/stt/0.wav
```

## Expected local file

- Path (local cache only): `benches/fixtures/stt/0.wav`
- Byte size: 212044
- SHA-256 (must equal exactly): `6bc58a4efdf20daac252b6b1502632601a71efe0308f6757dc1eda34891a7e4f`
- Format: WAV, PCM16
- Sample rate: 16000 Hz
- Channels: 1 (mono)
- Frames: 106000
- Duration: 6.625 seconds (106000 frames / 16000 Hz, verified with Python's `wave` module)

Verify after fetching:

```sh
sha256sum benches/fixtures/stt/0.wav
wc -c benches/fixtures/stt/0.wav
```

Expected output:

```text
6bc58a4efdf20daac252b6b1502632601a71efe0308f6757dc1eda34891a7e4f  benches/fixtures/stt/0.wav
212044 benches/fixtures/stt/0.wav
```

A bench run must refuse to use the fixture (fail loudly) if the cached file's
SHA-256 differs from the pinned value above — never silently substitute
another clip.

## License note

**Doubt flagged — planner decision required (recorded 2026-12-16).**

`sherpa-onnx` is released under the Apache-2.0 license, and its released
models are described upstream as being for research use. The clip is a single
short (6.625 s) real-speech WAV taken from the released model tarball's own
`test_wavs/` directory, used unmodified.

However, the tarball does not carry a separate license file specifically
covering the test audio, and the upstream "research use" wording for the
models means redistribution rights for this clip in a public repository are
**not confirmed** by anything found in the tarball itself.

**Planner decision:** do **not** commit `0.wav` to the public repo. Fetch it
at bench time from the pinned tarball URL above instead (this file's fetch
contract), keeping the audio out of version control so this repository does
not redistribute it. If that decision is ever revisited, replace the clip with
one carrying an explicit permissive license (e.g. a LibriSpeech sample), or
generate/record an equivalent fixture.
