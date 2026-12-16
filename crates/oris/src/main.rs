use std::path::PathBuf;

use clap::{CommandFactory, Parser, Subcommand};

mod models;

/// Speech-to-text and text-to-speech server that runs entirely on CPU.
#[derive(Parser)]
#[command(name = "oris", version, about)]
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
    Serve,
    /// List, download, and locate speech models.
    Models(models::ModelsArgs),
    /// Benchmark speech engines and the HTTP server.
    Bench,
}

fn main() {
    #[cfg(feature = "sherpa")]
    let _ = oris_sherpa::ENGINE;
    #[cfg(feature = "nspeech")]
    let _ = oris_nspeech::ENGINE;

    let cli = Cli::parse();

    match cli.command {
        Some(Command::Serve) => {
            println!("oris serve: not yet implemented");
        }
        Some(Command::Models(args)) => {
            if let Err(e) = models::run(args, cli.models_dir) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        Some(Command::Bench) => {
            println!("oris bench: not yet implemented");
        }
        None => {
            let _ = Cli::command().print_help();
            println!();
        }
    }
}
