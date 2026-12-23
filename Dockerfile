# syntax=docker/dockerfile:1

FROM rust:1.100.1-bookworm AS builder
WORKDIR /src
COPY . .
RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,target=/usr/local/cargo/git,sharing=locked \
    --mount=type=cache,target=/src/target,id=oris-target,sharing=locked \
    cargo build --locked --release --features nspeech \
    && cp target/release/oris /usr/local/bin/oris

FROM debian:bookworm-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /usr/local/bin/oris /usr/local/bin/oris
VOLUME /models
EXPOSE 18080
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://127.0.0.1:18080/health || exit 1
ENTRYPOINT ["oris", "serve", "--host", "0.0.0.0", "--port", "18080", "--models-dir", "/models"]
CMD []
