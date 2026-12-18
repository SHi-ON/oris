# Oris

Oris provides speech-to-text and text-to-speech that runs entirely on CPU, served over HTTP with a command-line interface and built-in benchmarks.

## Build

```sh
cargo build --release
```

## Quickstart

Build the server (the default build includes the `sherpa` engine):

```sh
cargo build --release
```

List and download the speech models. Downloads are verified against
pinned SHA-256 hashes and stored under `./models` by default:

```sh
./target/release/oris models list
./target/release/oris models download sherpa-whisper-tiny-en sherpa-kokoro-int8-en sherpa-lexicon-en-us sherpa-silero-vad-v5
./target/release/oris models path <name>
```

The `nspeech` model files download from the `assets-v1` release of
this repository (published with v0.1.0; if that release is
unavailable in your environment, those entries return 404). Model
names come from `oris models list`; `oris models path <name>` prints
where a named model lives (or would live). `./target/release/oris models download --all`
downloads every registered model, sherpa and nspeech alike. The
`nspeech` engine needs the full asset set, not just one file:
download `nspeech-moonshine`, `nspeech-kokoro`, and
`nspeech-silero-vad` (or use `--all`) before serving with
`--engine nspeech`.

Check a setup before serving (`doctor` is read-only; `--verify`
sha256-checks installed files) and preview measured engine picks
with `tune --dry-run` (no engines are loaded or files written):

```sh
./target/release/oris doctor --verify
./target/release/oris tune --dry-run
```

Start the server. It binds to `127.0.0.1:18080` by default:

```sh
./target/release/oris serve --engine sherpa --threads 4
```

Check readiness, list voices, transcribe a 16 kHz mono WAV file, and
synthesize speech. Copy the bundled test clip from the downloaded
whisper model (its `test_wavs/0.wav` fixture) to `clip.wav` first:

```sh
cp models/sherpa-onnx-whisper-tiny.en/test_wavs/0.wav clip.wav
curl http://127.0.0.1:18080/health/ready
curl http://127.0.0.1:18080/v1/audio/voices
curl -F file=@clip.wav http://127.0.0.1:18080/v1/audio/transcriptions
curl -X POST http://127.0.0.1:18080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input": "Hello world.", "response_format": "wav"}' \
  --output hello.wav
```

The speech request accepts an optional `voice` (see the voices list;
OpenAI-style names `alloy`, `echo`, `fable`, `onyx`, `nova`,
`shimmer`, and `af_alloy` are also accepted and mapped to a canonical
voice — sherpa by closest gender/region, nspeech always to
`af_heart`)
and `response_format` of `wav` or `pcm`. The transcription endpoint
expects a 16 kHz mono WAV upload in the `file` field and returns JSON
with a `text` field. `GET /v1/capabilities` reports the engine, voices,
and sample rates of the running server.

Other endpoints: `GET /health` and its alias `GET /healthz` report liveness, `GET /v1/models` and `GET /v1/models/{id}` list registry models, and `GET /v1/audio/transcriptions/stream` is a WebSocket streaming STT endpoint (binary 16 kHz PCM in, partial/final JSON events out). Transcriptions also accept multipart `response_format` values `verbose_json`, `text`, `srt`, and `vtt`, and `stream=true` for server-sent events. Speech accepts `"stream": true` with `response_format: "pcm"` for sentence-chunked PCM. `GET /v1/stats` reports aggregate counters (requests by class, client/server errors, average transcribe/synthesize latency, uptime, inference slots in use, WebSocket sessions) with no per-request data. Raw-body aliases accept a WAV request body directly: `POST /v1/transcribe` takes any sample rate from 4 kHz to 384 kHz and any channel count (downmixed and resampled to 16 kHz mono, 30-minute cap) and returns `text`, `language`, `duration_ms`, and `processing_time_ms`; `POST /v1/synthesize` takes JSON `{"text": ..., "voice": ..., "format": ...}` with `format` of `wav` (default), `wav_f32`, or `pcm`. `GET /` serves an embedded demo page (transcribe, synthesize, and streaming forms, no external assets).

HTTP requests pass a Host/Origin guard before routing: a `Host` header must name a loopback or bind host on the server port, and an `Origin` header, when present, must be an http(s) loopback or bind origin on the server port. Extra hosts can be listed in `ORIS_ALLOWED_HOSTS` (comma-separated `name[:port]`) and extra origins in `ORIS_ALLOWED_ORIGINS` (comma-separated). Rejected requests get 403 with code `host_not_allowed` or `origin_not_allowed`, and every response carries `X-Content-Type-Options: nosniff`. This guard is a DNS-rebinding and browser drive-by defence, not authentication: the server still has no auth and should stay on loopback (or a trusted bind) unless it sits behind a proxy that provides access control.

Run the built-in benchmarks (see [Benchmarks](#benchmarks)). This
reduced example runs in minutes, longer on loaded hosts. Before the
server example, stop the quickstart server first (`bench server`
binds the same default port 18080 and refuses to start while it is
in use), or pass `--port` to `bench server`:

```sh
./target/release/oris bench engine --engine sherpa --reps 3 --warmup 1 --threads 4 --out bench-engine.json
./target/release/oris bench server --engine sherpa --reps 3 --warmup 1 --threads 4 --out bench-server.json
```

Warning: with default settings (20 reps, 3 warmups, and the full
thread and concurrency sweeps) a complete benchmark run takes
roughly 90 minutes.

The binary provides five subcommands:

- `oris serve` — start the HTTP speech server.
- `oris models` — list, download, and locate speech models.
- `oris bench` — benchmark speech engines and the HTTP server.
- `oris doctor` — read-only diagnostics: resolved models directory,
  compiled engines, per-role (STT/TTS/streaming/VAD) model status
  with fix commands; `--verify` sha256-checks present files. Exit
  code is non-zero when a required role for the selected engine
  (`--engine sherpa|nspeech`) is missing or invalid.
- `oris tune` — measure installed models across thread counts and record the measured picks in `oris.yaml` (`--dry-run` to preview).

## Request logging

Per-request latency logging is off by default. Enable it with
`ORIS_LOG_REQUESTS=1` (also `true`/`on`/`yes`) when starting the
server; each request then writes one line to stderr:

```text
request method=GET path=/v1/audio/voices status=200 elapsed_ms=1.23 bytes_in=- bytes_out=87
```

Only the path is logged, never the query string. `bytes_in` is the
request `Content-Length` and `bytes_out` the response length
(header, or the body's known exact length); unknown lengths
(chunked/streaming) are `-`. /health and /health/... probes are excluded unless ORIS_LOG_HEALTH_REQUESTS=1 is also set (the /healthz alias is logged).

## Benchmarks

The full results, host description, and measurement protocol are in
[docs/benchmarks.md](https://github.com/SHi-ON/oris/blob/main/docs/benchmarks.md). The engine-mode numbers are computed from the raw JSON files in `benches/results/`; most server-mode raw files are not published, as noted in that document. Headline numbers from
that run (AMD Ryzen 5 3600X, 12 logical CPUs, shared host):

- Speech-to-text with the `sherpa` engine at 4 threads: RTF p50 0.0703,
  mean latency 470.7 ms for a 6.625 s clip.
- Text-to-speech on the 44-character `voxline` fixture: RTF p50 0.8907
  with `nspeech` at 6 threads (mean latency 3017.0 ms), against 1.2466
  with `sherpa` at 4 threads (mean latency 3559.8 ms).
- HTTP overhead on the standard server cells was small next to engine
  latency (for example 39.3 ms on a 458.5 ms sherpa speech-to-text
  server mean).

See [docs/benchmarks.md](https://github.com/SHi-ON/oris/blob/main/docs/benchmarks.md) for thread sweeps, server
overhead, concurrency throughput, and the shared-host caveats that
apply to these numbers.

## Engines

Select the inference engine with `--engine sherpa|nspeech` on
`oris serve` and `oris bench`. The default is `sherpa`. `--threads N`
sets the engine thread count (default 4 for `oris serve` and
`oris bench server`, always an explicit positive value;
`oris bench engine` sweeps 1, 2, 4, 6, and 12 threads by default).
A `--threads` value above the usable CPU count
(`available_parallelism`) is clamped to that count with a stderr
warning: engine threads (sherpa `num_threads` / the rayon pool) run
alongside tokio's worker pool (one worker per CPU by default,
running HTTP/IO) and `spawn_blocking` tasks, so oversubscribing
starves the serving path. Leaving a core free helps -- on the
6-core benchmark host, `--threads 4` was the sweet spot.

- `sherpa` is included in the default build (`cargo build --release`).
- `nspeech` is optional and requires a build with its Cargo feature:
  `cargo build --release --features nspeech`. Without the feature,
  `oris serve --engine nspeech` exits before listening with an error
  carrying a (501) hint to rebuild with `--features nspeech`. For
  engine benchmarks with `nspeech`, run one process per thread count.

`oris serve --auto` downloads any missing registry models for the
selected engine (with progress on stderr) before loading it, so a
fresh models directory needs no separate `oris models download` step.
It is off by default, and `--auto` together with `--offline` is a
startup error naming the conflict. `--offline` on `oris serve` never
accesses the network.

`oris serve` also reads an optional `oris.yaml` config file (path from `--config` or `$ORIS_CONFIG`, otherwise `./oris.yaml`, then `$XDG_CONFIG_HOME/oris/oris.yaml`, then `~/.config/oris/oris.yaml`). Per key, a CLI flag beats the environment variable, which beats the file, which beats the built-in default. Copy `oris.yaml.example` to get started.

The `nspeech` model files are quantized GGUF assets distributed
through this repository's release assets. The model registry URLs
point at the `assets-v1` release. If those release assets are not
available in your environment, obtain the same quantized files with
local quantization and place them under `./models` at the paths shown
by `oris models path <name>`, or download only the `sherpa` models.

## License

Apache-2.0. See [LICENSE](https://github.com/SHi-ON/oris/blob/main/LICENSE).
