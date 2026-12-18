use std::path::PathBuf;

use clap::{CommandFactory, Parser, Subcommand};

mod bench;
mod config;
mod doctor;
mod models;
mod request_log;
mod serve;
mod tune;

/// Speech-to-text and text-to-speech server that runs entirely on CPU.
#[derive(Parser)]
#[cfg_attr(
    feature = "nspeech",
    command(
        name = "oris",
        version,
        long_version = "0.1.0 (engines: sherpa, nspeech)",
        about
    )
)]
#[cfg_attr(
    not(feature = "nspeech"),
    command(
        name = "oris",
        version,
        long_version = "0.1.0 (engines: sherpa)",
        about
    )
)]
struct Cli {
    /// Directory holding downloaded models (env ORIS_MODELS_DIR, default ./models).
    #[arg(long, value_name = "DIR", global = true)]
    models_dir: Option<PathBuf>,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Start the HTTP speech server.
    Serve(serve::ServeArgs),
    /// List, download, and locate speech models.
    Models(models::ModelsArgs),
    /// Benchmark speech engines and the HTTP server.
    Bench(bench::BenchArgs),
    /// Diagnose models directory, engines, and per-role model status.
    Doctor(doctor::DoctorArgs),
    /// Measure installed models and record the best picks in oris.yaml.
    Tune(tune::TuneArgs),
}

fn main() {
    #[cfg(feature = "sherpa")]
    let _ = oris_sherpa::ENGINE;
    #[cfg(feature = "nspeech")]
    let _ = oris_nspeech::ENGINE;

    let Cli {
        models_dir,
        command,
    } = Cli::parse();

    match command {
        Some(Command::Serve(args)) => {
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build();
            let result = runtime
                .map_err(|e| format!("building tokio runtime: {e}"))
                .and_then(|rt| rt.block_on(serve::run(args, models_dir)));
            if let Err(e) = result {
                eprintln!("oris serve: {e}");
                std::process::exit(1);
            }
        }
        Some(Command::Models(args)) => {
            if let Err(e) = models::run(args, models_dir) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        Some(Command::Bench(args)) => {
            if let Err(e) = bench::run(args, models_dir) {
                eprintln!("oris bench: {e}");
                std::process::exit(1);
            }
        }
        Some(Command::Doctor(args)) => match doctor::run(args, models_dir) {
            Ok(0) => {}
            Ok(code) => std::process::exit(code),
            Err(e) => {
                eprintln!("oris doctor: {e}");
                std::process::exit(1);
            }
        },
        Some(Command::Tune(args)) => {
            if let Err(e) = tune::run(args, models_dir) {
                eprintln!("oris tune: {e}");
                std::process::exit(1);
            }
        }
        None => {
            let _ = Cli::command().print_help();
            println!();
        }
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser as _;

    use super::Cli;

    #[test]
    fn serve_port_zero_is_rejected_at_parse() {
        let err = Cli::try_parse_from(["oris", "serve", "--port", "0"])
            .err()
            .expect("port 0 must be rejected");
        assert_eq!(err.exit_code(), 2, "{err}");
    }

    #[test]
    fn bench_server_port_zero_is_rejected_at_parse() {
        let err = Cli::try_parse_from(["oris", "bench", "server", "--port", "0"])
            .err()
            .expect("port 0 must be rejected");
        assert_eq!(err.exit_code(), 2, "{err}");
    }

    #[test]
    fn serve_auto_defaults_off_and_parses() {
        let cli = Cli::try_parse_from(["oris", "serve"]).unwrap();
        let Some(super::Command::Serve(args)) = cli.command else {
            panic!("expected serve command");
        };
        assert!(
            args.auto.is_none() && !args.offline,
            "auto/offline default off"
        );

        let cli = Cli::try_parse_from(["oris", "serve", "--auto"]).unwrap();
        let Some(super::Command::Serve(args)) = cli.command else {
            panic!("expected serve command");
        };
        assert_eq!(args.auto, Some(true));
        assert!(!args.offline);
    }

    #[test]
    fn serve_warmup_flag_parses_and_defaults_off() {
        let cli = Cli::try_parse_from(["oris", "serve"]).unwrap();
        let Some(super::Command::Serve(args)) = cli.command else {
            panic!("expected serve subcommand");
        };
        assert!(!args.warmup, "warmup must default off");
        let cli = Cli::try_parse_from(["oris", "serve", "--warmup"]).unwrap();
        let Some(super::Command::Serve(args)) = cli.command else {
            panic!("expected serve subcommand");
        };
        assert!(args.warmup);
    }

    #[test]
    fn serve_port_in_range_parses() {
        assert!(Cli::try_parse_from(["oris", "serve", "--port", "18080"]).is_ok());
        assert!(Cli::try_parse_from(["oris", "serve", "--port", "65535"]).is_ok());
        assert!(Cli::try_parse_from(["oris", "serve", "--port", "65536"]).is_err());
    }
}
