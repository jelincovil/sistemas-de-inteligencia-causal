use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};
use laboratorio_cate::config::Config;
use laboratorio_cate::workflow;

#[derive(Debug, Parser)]
#[command(
    name = "laboratorio-cate",
    about = "Workflow aislado de desarrollo y evaluación CATE; nunca promueve al prototipo oficial"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Preflight, matriz de desarrollo, robustez, un único holdout si está autorizado, informe e integridad.
    Run {
        #[arg(long, default_value = "protocol.toml")]
        config: PathBuf,
    },
    /// Preregistra y verifica entradas sin abrir observed_test.
    Preflight {
        #[arg(long, default_value = "protocol.toml")]
        config: PathBuf,
    },
    /// Ejecuta pruebas DAG y selección sólo con train/validation.
    Develop {
        #[arg(long, default_value = "protocol.toml")]
        config: PathBuf,
    },
    /// Calcula Manski, Rosenbaum y placebos en paralelo al CATE sin reordenar candidatos.
    Robustness {
        #[arg(long, default_value = "protocol.toml")]
        config: PathBuf,
    },
    /// Abre una única vez test, con bloqueo global persistente del dataset.
    Finalize {
        #[arg(long, default_value = "protocol.toml")]
        config: PathBuf,
    },
    /// Regenera el informe derivado sin consultar datos observados.
    Report {
        #[arg(long, default_value = "protocol.toml")]
        config: PathBuf,
    },
    /// Verifica hashes y que el árbol oficial no cambió.
    Verify {
        #[arg(long, default_value = "protocol.toml")]
        config: PathBuf,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Run { config } => {
            workflow::run_all(&Config::load(&config)?)?;
        }
        Commands::Preflight { config } => {
            workflow::preflight(&Config::load(&config)?)?;
        }
        Commands::Develop { config } => workflow::develop(&Config::load(&config)?)?,
        Commands::Robustness { config } => workflow::robustness(&Config::load(&config)?)?,
        Commands::Finalize { config } => workflow::finalize(&Config::load(&config)?)?,
        Commands::Report { config } => {
            workflow::report(&Config::load(&config)?)?;
        }
        Commands::Verify { config } => workflow::verify(&Config::load(&config)?)?,
    }
    Ok(())
}
