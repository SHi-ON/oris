# Oris

Oris provides speech-to-text and text-to-speech that runs entirely on CPU, served over HTTP with a command-line interface and built-in benchmarks.

## Build

```sh
cargo build --release
```

## Usage

```sh
./target/release/oris --help
./target/release/oris --version
```

The binary provides three subcommands:

- `oris serve` — start the HTTP speech server.
- `oris models` — list, download, and locate speech models.
- `oris bench` — benchmark speech engines and the HTTP server.

Models are stored under `./models` by default. This workspace skeleton
is still being built out, so the subcommands currently report that they
are not yet implemented.

## License

Apache-2.0. See [LICENSE](LICENSE).
