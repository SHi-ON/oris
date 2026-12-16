use clap::{CommandFactory, Parser, Subcommand};

/// Speech-to-text and text-to-speech server that runs entirely on CPU.
#[derive(Parser)]
#[command(name = "oris", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Start the HTTP speech server.
    Serve,
    /// List, download, and locate speech models.
    Models,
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
        Some(Command::Models) => {
            println!("oris models: not yet implemented");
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
