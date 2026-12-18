# Docker

The image contains only the `oris` binary (built with both engines:
`cargo build --locked --release --features nspeech`, so sherpa is the
default and nspeech is available via `--engine nspeech`). Model files
are never baked into the image. They live in the `/models` volume and
are downloaded at runtime.

## Build

```sh
docker build -t oris:0.1.0 -t oris:latest .
```

## Download models (first run)

Download the sherpa trio into a named volume before serving. The
image entrypoint defaults to `oris serve`, so override it for the
one-shot download. `--models-dir` is a global flag and goes before
the `models` subcommand:

```sh
docker run --rm -v oris-models:/models --entrypoint oris oris:0.1.0 \
  --models-dir /models models download \
  sherpa-whisper-tiny-en sherpa-kokoro-int8-en sherpa-lexicon-en-us
```

Downloads are verified against pinned SHA-256 hashes. Add
`sherpa-silero-vad-v5` for streaming voice activity detection, or the
`nspeech-*` models for the nspeech engine (`oris --models-dir /models
models list` shows the registry). Alternatively append `--auto` to the
serve command (`docker run ... oris:0.1.0 --auto`) to download missing
models on startup.

## Run

```sh
docker run -d --name oris --restart unless-stopped \
  -p 127.0.0.1:18080:18080 -v oris-models:/models oris:0.1.0
```

Or with Compose, which wires up the same loopback bind and named
volume:

```sh
docker compose up -d --build
```

The server listens on port 18080 in the container. Check
`http://127.0.0.1:18080/health/ready`, then use the API as documented
in the README.

## Security note

Oris has no authentication. Keep the published port bound to
loopback (`127.0.0.1:18080:18080`) as in the examples above, or put
the container behind an authenticated reverse proxy. Do not publish
18080 on a public interface.
