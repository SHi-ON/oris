# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `oris doctor [--verify] [--engine sherpa|nspeech]`: read-only
  diagnostics printing version/compiled engines, the resolved
  models directory and its source (flag/env/file/default), and
  per-role STT/TTS/streaming/VAD status with sizes and exact
  `oris models download ...` fix commands; `--verify` sha256-checks
  every present registry file. Exit code 1 when a required role for
  the selected engine is missing/invalid (streaming/VAD are optional).
- `oris tune` measures installed models for the selected engine
  (`--engine sherpa|nspeech`) across thread counts 1/2/4/6 (clamped to
  the usable CPU count): median-of-`--runs` STT latency/RTF/word
  accuracy against the bench fixture (or `--sample`, accuracy skipped)
  and TTS RTF over the first fixture texts. Picks (STT accuracy within
  RTF 0.30, TTS fastest) are written as measured-only values to the
  `[tune]` table of `oris.yaml`, preserving other keys. `--dry-run`
  enumerates installed candidates without loading engines; `--no-save`
  measures without writing.
- `GET /v1/stats`: aggregate serve counters (requests,
  transcriptions, syntheses, client/server errors, average
  transcribe/synthesize latency, uptime, inference slots, and
  WebSocket session gauges). Reading stats does not count itself,
  and no per-request data is exposed.
- Raw-body endpoints: `POST /v1/transcribe` accepts a WAV body at
  any sample rate from 4 kHz to 384 kHz and any channel count
  (downmixed/resampled to 16 kHz mono, 30-minute cap returning
  413), and `POST /v1/synthesize` accepts JSON
  `{"text", "voice"?, "format"?}` with `wav`/`wav_f32`/`pcm`
  formats, sharing the speech route's text and voice validation.
- Embedded demo page at `GET /`: a single self-contained HTML page
  (no external assets) for transcribing a file, synthesizing speech
  with a voice chosen from `GET /v1/audio/voices`, and streaming a
  file over the WebSocket endpoint, served with CSP, `nosniff`, and
  `no-store` headers.
- Host/Origin guard on the HTTP routes: `Host` must name a loopback
  or bind host on the server port and `Origin`, when present, must
  be an http(s) loopback or bind origin, with extra values allowed
  through `ORIS_ALLOWED_HOSTS` and `ORIS_ALLOWED_ORIGINS`.
  Rejections return 403 (`host_not_allowed`/`origin_not_allowed`)
  and every response carries `X-Content-Type-Options: nosniff`. The
  WebSocket route keeps its existing stricter Origin check. This is
  not authentication.
- `oris serve --auto` downloads missing registry models for the
  selected engine before loading it. `--auto` with `--offline` is a
  startup error.
- Optional `--warmup` flag for `oris serve`: after loading the engine,
  runs one tiny "Hello." synthesis with the default voice and one 1 s
  noise transcription (logging each step's timing) so the first real
  request avoids lazy-init latency. Off by default; warmup failures
  warn and do not block startup.
- `oris.yaml` config file support for `oris serve` (flag > env >
  file > default precedence for engine, threads, host, port, models
  directory, voice, and `auto`), with an `oris.yaml.example` sample.
- SRT and VTT `response_format` values for transcriptions, derived
  from word/segment timings (with a streaming-session fallback; an
  honest 400 when no timings exist anywhere).
- SSE batch streaming for transcriptions (`stream=true` multipart
  field): `transcript.text.delta` / `transcript.text.done` events,
  for nspeech these events are driven by a real streaming session over the uploaded audio, for sherpa by the batch transcript sent as one delta (a streaming start that answers Unsupported also falls back to batch).
- WebSocket streaming STT endpoint `GET
  /v1/audio/transcriptions/stream`: binary PCM in, partial/final
  JSON events out, with hello/ready gating and session limits.
- Streaming TTS via `"stream": true` together with `"response_format": "pcm"` on `POST /v1/audio/speech`: PCM sentence-chunked response (`stream: true` with any other format is rejected).
- OpenAI-style voice aliases (`alloy`, `echo`, `fable`, `onyx`,
  `nova`, `shimmer`, `af_alloy`) accepted by both engines' speech
  route, mapped to each engine's canonical voices.
- `--threads` values are clamped to the usable CPU count with a
  warning, in both `oris serve` and `oris bench`.
- `--stt-model` / `--tts-model` validate registry model names for
  the selected engine at startup, with errors naming the valid
  choice for that engine.
- Richer `GET /v1/capabilities` manifest: per-model entries,
  models-by-capability/engine groupings, formats, limits, and
  streaming availability.
- Opt-in per-request latency logging for `oris serve`
  (`ORIS_LOG_REQUESTS`); health probes are excluded by default and
  query strings are never logged.
- Sherpa model resolution from Hugging Face hub cache snapshots
  (`models--*/snapshots/*/` under the models directory) for STT, TTS,
  and streaming models.
- Lazy per-direction engine loading in `oris serve`: a missing STT
  or TTS model set degrades that direction to 501 (naming the
  download command) while the other keeps serving; a missing nspeech
  VAD pair disables only streaming. Capabilities report which
  directions actually loaded.
- Registry entries for the two sherpa streaming Zipformer models
  (`sherpa-streaming-zipformer-en-20M-2023-02-17` and
  `sherpa-streaming-zipformer-en-2023-06-26`).
- Bind-first startup readiness: the listener binds before the engine
  loads, so `/health` (and its `/healthz` alias) answers 200 during
  load while `/health/ready` stays 503 until the engine is loaded and
  warmed up.

### Changed

- `oris serve` with the sherpa engine and no models installed now
  starts with an empty engine (both directions answer 501) and
  keeps answering `/health`, instead of exiting at startup.
  Present-but-broken model sets still fail to load.

### Fixed

- The nspeech engine now reuses the candle device chosen at load time for every operation, fixing macOS Metal device-mismatch errors in batch transcription and synthesis.
- Sherpa streaming `finish` now feeds a 480 ms silence pad before finishing, so trailing token pieces are not lost (for example "brothels" no longer truncates to "brothel").
- `oris serve` now bounds only the graceful-shutdown drain (the 30
  second timeout starts when the shutdown signal fires, not when the
  server becomes ready), so healthy long-running servers and
  `bench server` children are no longer killed 30 seconds after
  startup. `bench server` also fails fast when its port is already
  in use instead of benchmarking a foreign server.
- Model downloads now refuse to start when the models filesystem has
  less free space than the install needs (artifact plus extracted
  files, with a 1.25x margin), instead of filling the disk mid-download
  or mid-extraction.

## [v0.1.0] - 2026-12-17

### Added

- CPU speech-to-text and text-to-speech via two engines selectable with
  `--engine sherpa|nspeech` (default `sherpa`): the `sherpa` engine is
  included in the default build, and `nspeech` is available with
  `cargo build --release --features nspeech`.
- HTTP server (`oris serve`, binding to `127.0.0.1:18080` by default) with
  transcription, speech synthesis, voice listing, health, and
  `GET /v1/capabilities` endpoints; speech responses are `wav` or `pcm`,
  and transcription uploads expect a 16 kHz mono WAV file in the `file` field.
- Model management commands (`oris models list|download|path`): downloads
  are verified against pinned SHA-256 hashes and stored under `./models`
  by default, and installed model files are hash-verified on the download path.
- Built-in benchmark harness (`oris bench engine|server`) with fixtures,
  timing helpers, JSON result output, and table output; canonical results
  are summarized in `docs/benchmarks.md`.
- OpenAI-compatible response shapes for the HTTP speech endpoints, a
  language field on transcription requests, and a 413 response for oversized
  request bodies.
- Concurrency limit for engine work in the server and bounds on speech inputs.
- A systemd user service draft for `oris serve`.
- Workspace crate manifests prepared for crates.io publication.
- Quickstart, benchmark highlights, and engine documentation in the README,
  plus the canonical benchmark results documented in `docs/benchmarks.md`.

### Changed

- The `nspeech` engine builds its rayon global thread pool once instead of
  per load, so `--threads` takes effect for the engine's lifetime.
- NSpeech GGUF model hashes in the registry were re-pinned to the canonical
  sorted builds (`moonshine_q8_0.gguf`, `kokoro_q8_0.gguf`, `vad16_q8_0.gguf`),
  distributed through the separate `assets-v1` release.
- CI dependencies are locked, and clippy and tests also run with the
  `nspeech` feature enabled.

### Fixed

- Server hardening: audio decode, encoding, and model loading run on blocking
  threads instead of the async runtime, and the server shuts down cleanly on
  SIGTERM.
- Non-English `language` values are rejected for `nspeech` transcription.
- Bench fixture downloads and model install paths are hardened against
  unsafe destinations.
- The Kokoro model candidate search continues past a missing lexicon instead
  of stopping at the first candidate.
- Test WAV readers scale samples by the actual bit width.
- A clippy warning (`vec_init_then_push`) in the bench fixture lookup.

[Unreleased]: https://github.com/SHi-ON/oris/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/SHi-ON/oris/releases/tag/v0.1.0
