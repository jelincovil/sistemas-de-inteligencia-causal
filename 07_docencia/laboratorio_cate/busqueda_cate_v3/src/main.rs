use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};
use laboratorio_cate_busqueda_cate_v3::{config::Config, workflow};

#[derive(Debug, Parser)]
#[command(
    name = "laboratorio-cate-busqueda-cate-v3",
    about = "Búsqueda estructural CATE v3 aislada; train primero y jamás test/truth"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Valida configuración y fuentes sin cargar datos ni escribir artefactos.
    Validate {
        #[arg(long, default_value = "protocol.toml")]
        config: PathBuf,
    },
    /// Verifica el sello v1 y enumera sus dos estructuras y 12 exclusiones.
    AuditExclusions {
        #[arg(long, default_value = "protocol.toml")]
        config: PathBuf,
    },
    /// Preregistra estructuras descubiertas con train; requiere autorización explícita.
    Preflight {
        #[arg(long, default_value = "protocol.toml")]
        config: PathBuf,
    },
    /// Ejecuta el protocolo preregistrado; requiere autorización explícita.
    Run {
        #[arg(long, default_value = "protocol.toml")]
        config: PathBuf,
    },
    /// Verifica en modo estrictamente lectura una corrida completada y sellada.
    Verify {
        #[arg(long, default_value = "protocol.toml")]
        config: PathBuf,
    },
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Commands::Validate { config } => workflow::validate(&Config::load(&config)?),
        Commands::AuditExclusions { config } => workflow::audit_exclusions(&Config::load(&config)?),
        Commands::Preflight { config } => {
            workflow::preflight(&Config::load(&config)?)?;
            Ok(())
        }
        Commands::Run { config } => {
            workflow::run(&Config::load(&config)?)?;
            Ok(())
        }
        Commands::Verify { config } => workflow::verify(&Config::load(&config)?),
    }
}
