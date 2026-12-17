use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};
use laboratorio_cate_descubrimiento::{config::Config, workflow};

#[derive(Debug, Parser)]
#[command(
    name = "laboratorio-cate-descubrimiento",
    about = "Descubrimiento adaptativo CATE solo con train/validation; jamás abre test"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Ejecuta cribado, caché, halving, robustez final condicionada, informe, sello y verificación.
    Run {
        #[arg(long, default_value = "protocol.toml")]
        config: PathBuf,
    },
    /// Congela la corrida y verifica entradas de desarrollo, sin abrir test.
    Preflight {
        #[arg(long, default_value = "protocol.toml")]
        config: PathBuf,
    },
    /// Verifica código, preregistro, entradas, árbol oficial y manifiesto de la corrida.
    Verify {
        #[arg(long, default_value = "protocol.toml")]
        config: PathBuf,
    },
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Commands::Run { config } => {
            workflow::run_all(&Config::load(&config)?)?;
        }
        Commands::Preflight { config } => {
            workflow::preflight(&Config::load(&config)?)?;
        }
        Commands::Verify { config } => {
            workflow::verify(&Config::load(&config)?)?;
        }
    }
    Ok(())
}
