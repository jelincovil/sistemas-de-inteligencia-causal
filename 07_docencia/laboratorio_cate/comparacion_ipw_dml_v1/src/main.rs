use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};
use comparacion_ipw_dml_v1::{generate, load_protocol, validate_protocol_and_sources, verify};

#[derive(Debug, Parser)]
#[command(
    about = "Comparación pareada IPW y DR/AIPW (Double ML), sin reselección, promoción ni holdout"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    Validate {
        #[arg(long)]
        protocol: PathBuf,
    },
    Generate {
        #[arg(long)]
        protocol: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    Verify {
        #[arg(long)]
        protocol: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Validate { protocol } => {
            let loaded = load_protocol(&protocol)?;
            validate_protocol_and_sources(&loaded)?;
            println!(
                "protocolo y fuentes válidos; execution_authorized={}, producción=false",
                loaded.protocol.execution_authorized
            );
            Ok(())
        }
        Command::Generate { protocol, output } => {
            let loaded = load_protocol(&protocol)?;
            generate(&loaded, &output)
        }
        Command::Verify { protocol, output } => {
            let loaded = load_protocol(&protocol)?;
            verify(&loaded, &output)
        }
    }
}
