# Oris v0.1.0

Oris provides speech-to-text and text-to-speech that runs entirely on
CPU, served over HTTP with a command-line interface and built-in
benchmarks.

## Highlights

- Two engines to choose from with `--engine sherpa|nspeech` (default
  `sherpa`): `sherpa` is included in the default build; `nspeech` is
  available with `cargo build --release --features nspeech`.
- HTTP server (`oris serve`, binds to `127.0.0.1:18080` by default)
  with transcription, speech synthesis, voice listing, health, and
  `GET /v1/capabilities` endpoints.
- Model management (`oris models list|download|path`): downloads are
  verified against pinned SHA-256 hashes and stored under `./models`
  by default.
- Built-in benchmark harness (`oris bench engine|server`) that writes
  JSON results. The canonical results committed in this repository
  are summarized in `docs/benchmarks.md`.

## Benchmark headlines

From the canonical run documented in
[docs/benchmarks.md](https://github.com/SHi-ON/oris/blob/main/docs/benchmarks.md)
(AMD Ryzen 5 3600X, 12 logical CPUs, shared host):

- Speech-to-text, `sherpa` at 4 threads: RTF p50 0.0703, mean latency
  470.7 ms for a 6.625 s clip. `nspeech` best was RTF p50 0.1877 at
  6 threads.
- Text-to-speech on the 44-character `voxline` fixture: RTF p50 0.8907
  with `nspeech` at 6 threads (mean latency 3017.0 ms), against 1.2466
  with `sherpa` at 4 threads (mean latency 3559.8 ms).
- HTTP overhead on the standard server cells was small next to engine
  latency (for example 39.3 ms on a 458.5 ms sherpa speech-to-text
  server mean).

See the benchmarks document for thread sweeps, server overhead,
concurrency throughput, and shared-host caveats. RTF below 1.0 means
faster than realtime; numbers will differ on other hardware.

## NSpeech model assets

The `nspeech` engine uses quantized GGUF model files distributed
through the separate `assets-v1` release of this repository. The
model registry points at that release, and downloads are verified
against pinned SHA-256 hashes. The canonical GGUF checksums are:

- `moonshine_q8_0.gguf`: `102ac0bac9d065af8e74685cf6d210437cbfccccf3e46cfa9162dc0bf748f215`
- `kokoro_q8_0.gguf`: `5e62d1fafd8e939aa37ac47bef385eac069e8a88a4cb21f914a2d57aeee1c758`
- `vad16_q8_0.gguf`: `29e936af81ec00ef701aa225b484ae94b882061c4c76d80be94d479b8b13de73`

The GGUFs were generated with the upstream quantizers patched to
sort tensors by name before writing, making the output
byte-reproducible; see
[docs/benchmarks.md](https://github.com/SHi-ON/oris/blob/main/docs/benchmarks.md)
for measurement background. If those assets are not available in
your environment, obtain the same quantized files with local
quantization and place them under `./models` at the paths shown by
`oris models path <name>`, or download only the `sherpa` models. See
the `assets-v1` release notes for verification commands.

## Install and quickstart

```sh
cargo build --release
./target/release/oris models download --all
./target/release/oris serve --engine sherpa --threads 4
```

Then transcribe a 16 kHz mono WAV file and synthesize speech with
`curl` against `http://127.0.0.1:18080`. Full instructions are in
the [README](https://github.com/SHi-ON/oris#quickstart).

## Known limitations

- The server binds to loopback (`127.0.0.1:18080`) by default.
- Transcription uploads expect a 16 kHz mono WAV file in the `file`
  field; speech responses are `wav` or `pcm`.
- Text-to-speech on longer texts measured slower than realtime in
  the canonical run: RTF p50 for the 354-character `long` fixture
  was 1.2845 with `sherpa` at 4 threads and 1.2774 with `nspeech` at
  6 threads. These runs were not streaming, so time to first audio
  equaled total latency. Streaming (WebSocket/SSE) landed on
  `main` after this tag was cut, so it is not part of v0.1.0.
- A server built without the `nspeech` feature exits before listening
  for `--engine nspeech`, with a (501) hint to rebuild with
  `--features nspeech`.

## Requirements and license

See the [README](https://github.com/SHi-ON/oris) for build and engine
requirements. Oris is licensed under Apache-2.0.
