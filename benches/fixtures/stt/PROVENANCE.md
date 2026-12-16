# STT fixture provenance

## File

- Path in this repo: `benches/fixtures/stt/0.wav`
- Byte size: 212044
- SHA-256: `6bc58a4efdf20daac252b6b1502632601a71efe0308f6757dc1eda34891a7e4f`
- Format: WAV, PCM16
- Sample rate: 16000 Hz
- Channels: 1 (mono)
- Frames: 106000
- Duration: 6.625 seconds (106000 frames / 16000 Hz, verified with Python's `wave` module)

Verify:

```sh
sha256sum benches/fixtures/stt/0.wav
wc -c benches/fixtures/stt/0.wav
```

Expected output:

```text
6bc58a4efdf20daac252b6b1502632601a71efe0308f6757dc1eda34891a7e4f  benches/fixtures/stt/0.wav
212044 benches/fixtures/stt/0.wav
```

## Source

- Source tarball: `sherpa-onnx-whisper-tiny.en.tar.bz2`
- Upstream URL: https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2
- Tarball SHA-256 (as downloaded): `2bd6cf965c8bb3e068ef9fa2191387ee63a9dfa2a4e37582a8109641c20005dd`
- Inner path extracted verbatim (no transcoding or editing): `sherpa-onnx-whisper-tiny.en/test_wavs/0.wav`
- Downloaded on VVPS into the shared models directory (`~/Development/oris/models`) and extracted from that tarball; this file is a byte-for-byte copy of the extracted member.

## License note

**Doubt flagged for the planner — please decide before merging.**

`sherpa-onnx` is released under the Apache-2.0 license, and its released models are described upstream as being for research use. This fixture is a single short (6.625 s) real-speech WAV clip taken from the released model tarball's own `test_wavs/` directory, redistributed here unmodified and identified by hash so it can be removed or replaced if needed.

However, the tarball does not carry a separate license file specifically covering the test audio, and the upstream "research use" wording for the models means redistribution rights for this clip in a public repository are **not confirmed** by anything found in the tarball itself. Options for the planner: keep it with this note, replace it with a clip with an explicit permissive license (e.g. a LibriSpeech sample), or generate/record an equivalent fixture.
