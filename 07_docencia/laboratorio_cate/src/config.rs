use std::collections::BTreeSet;
use std::fs;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub schema_version: String,
    pub protocol_id: String,
    pub official_root: PathBuf,
    pub output_root: PathBuf,
    pub scenario: String,
    pub treatment: String,
    pub outcome: String,
    pub all_covariates: Vec<String>,
    pub calibration_variable: String,
    pub folds: usize,
    pub repeats: usize,
    pub base_seed: u64,
    pub placebo_repetitions: usize,
    pub development_only: bool,
    pub refit_on_train_validation: bool,
    pub second_stage_ridge_grid: Vec<f64>,
    pub propensity_l2: f64,
    pub outcome_ridge: f64,
    pub probability_clip: [f64; 2],
    pub thresholds: Thresholds,
    pub dags: Vec<DagSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Thresholds {
    pub min_support_fraction: f64,
    pub min_ess_fraction: f64,
    pub max_weighted_smd_abs: f64,
    pub alpha_conditional_independence: f64,
    pub refuted_dag_is_ineligible: bool,
    pub negative_control_is_ineligible: bool,
    pub max_loss_ratio_to_best_baseline: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DagSpec {
    pub name: String,
    pub description: String,
    pub adjustment_set: Vec<String>,
    pub treatment_parents: Vec<String>,
    pub outcome_parents: Vec<String>,
    pub negative_control_variable: String,
    pub test_exposure_exclusions: bool,
}

#[derive(Debug, Clone)]
pub struct LoadedConfig {
    pub config: Config,
    pub config_path: PathBuf,
    pub lab_root: PathBuf,
    pub official_root: PathBuf,
    pub output_root: PathBuf,
}

impl Config {
    pub fn load(path: &Path) -> Result<LoadedConfig> {
        let config_path = path
            .canonicalize()
            .with_context(|| format!("no existe la configuración {}", path.display()))?;
        let raw = fs::read_to_string(&config_path)?;
        let mut config: Config = toml::from_str(&raw)
            .with_context(|| format!("TOML inválido en {}", config_path.display()))?;
        let lab_root = config_path
            .parent()
            .context("la configuración no tiene directorio padre")?
            .to_path_buf();
        let official_root = absolutize(&lab_root, &config.official_root)?;
        let output_root = resolve_new_output_root(&lab_root, &config.output_root)?;
        config.official_root = official_root.clone();
        config.output_root = output_root.clone();
        if !output_root.starts_with(&lab_root) || output_root == lab_root {
            bail!("output_root debe ser un subdirectorio del laboratorio");
        }
        config.validate(&official_root, &output_root)?;
        Ok(LoadedConfig {
            config,
            config_path,
            lab_root,
            official_root,
            output_root,
        })
    }

    fn validate(&self, official_root: &Path, output_root: &Path) -> Result<()> {
        if self.schema_version != "1.0" {
            bail!("schema_version debe ser 1.0");
        }
        validate_protocol_id(&self.protocol_id)?;
        require_exact_name(&self.treatment, "treatment")?;
        require_exact_name(&self.outcome, "outcome")?;
        if self.treatment == self.outcome {
            bail!("treatment y outcome deben ser distintos");
        }

        if self.folds < 2 || self.folds > 20 {
            bail!("folds debe estar entre 2 y 20");
        }
        if self.repeats == 0 || self.repeats > 100 {
            bail!("repeats debe estar entre 1 y 100");
        }
        if self.placebo_repetitions < 2 || self.placebo_repetitions > 10_000 {
            bail!("placebo_repetitions debe estar entre 2 y 10000");
        }
        if self.dags.is_empty() {
            bail!("debe declarar al menos un DAG");
        }
        if self.second_stage_ridge_grid.is_empty()
            || self
                .second_stage_ridge_grid
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.0)
        {
            bail!("second_stage_ridge_grid exige valores finitos positivos");
        }
        if !(0.0 < self.probability_clip[0]
            && self.probability_clip[0] < self.probability_clip[1]
            && self.probability_clip[1] < 1.0)
        {
            bail!("probability_clip debe cumplir 0 < inferior < superior < 1");
        }
        if !self.thresholds.alpha_conditional_independence.is_finite()
            || !(0.0..1.0).contains(&self.thresholds.alpha_conditional_independence)
            || !self.thresholds.max_weighted_smd_abs.is_finite()
            || self.thresholds.max_weighted_smd_abs < 0.0
        {
            bail!("alpha y umbral SMD inválidos");
        }
        if !self.propensity_l2.is_finite()
            || self.propensity_l2 < 0.0
            || !self.outcome_ridge.is_finite()
            || self.outcome_ridge <= 0.0
        {
            bail!("regularización inválida");
        }
        if !self.thresholds.min_support_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.thresholds.min_support_fraction)
            || !self.thresholds.min_ess_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.thresholds.min_ess_fraction)
            || !self.thresholds.max_loss_ratio_to_best_baseline.is_finite()
            || self.thresholds.max_loss_ratio_to_best_baseline <= 0.0
        {
            bail!("umbrales automáticos inválidos");
        }
        if self
            .scenario
            .split('/')
            .any(|p| p.is_empty() || p == "." || p == "..")
        {
            bail!("scenario contiene una ruta no admitida");
        }
        if output_root == official_root || output_root.starts_with(official_root) {
            bail!("output_root debe permanecer fuera del prototipo oficial");
        }
        enforce_unique_finite_names(&self.all_covariates, "all_covariates")?;
        if self
            .all_covariates
            .iter()
            .any(|name| name == &self.treatment || name == &self.outcome)
        {
            bail!("all_covariates no puede contener treatment ni outcome");
        }
        require_exact_name(&self.calibration_variable, "calibration_variable")?;
        if self.all_covariates.is_empty() {
            bail!("all_covariates no puede estar vacío");
        }
        let permitted: BTreeSet<_> = self.all_covariates.iter().cloned().collect();
        if !permitted.contains(&self.calibration_variable) {
            bail!("calibration_variable debe pertenecer a all_covariates");
        }
        let mut dag_names = BTreeSet::new();
        for dag in &self.dags {
            require_exact_name(&dag.name, "dag.name")?;
            if !dag_names.insert(dag.name.clone()) {
                bail!("nombres de DAG vacíos o duplicados");
            }
            for (field, values) in [
                ("adjustment_set", &dag.adjustment_set),
                ("treatment_parents", &dag.treatment_parents),
                ("outcome_parents", &dag.outcome_parents),
            ] {
                enforce_unique_finite_names(values, field)?;
                if let Some(missing) = values.iter().find(|v| !permitted.contains(*v)) {
                    bail!("{}: {} no está en all_covariates", dag.name, missing);
                }
            }
            require_exact_name(&dag.negative_control_variable, "negative_control_variable")?;
            if !permitted.contains(&dag.negative_control_variable) {
                bail!(
                    "negative_control_variable fuera de all_covariates en {}",
                    dag.name
                );
            }
            if dag.adjustment_set.is_empty()
                || dag.adjustment_set.contains(&self.treatment)
                || dag.adjustment_set.contains(&self.outcome)
            {
                bail!("adjustment_set inválido en {}", dag.name);
            }
        }
        let marker = official_root.join("data_benchmark_causal");
        if !marker.is_dir() {
            bail!(
                "official_root no contiene data_benchmark_causal: {}",
                official_root.display()
            );
        }
        Ok(())
    }
}

fn validate_protocol_id(protocol_id: &str) -> Result<()> {
    if protocol_id.is_empty()
        || matches!(protocol_id, "." | "..")
        || !protocol_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
    {
        bail!("protocol_id debe ser un slug ASCII no vacío formado sólo por [A-Za-z0-9._-]");
    }
    let path = Path::new(protocol_id);
    let mut components = path.components();
    if path.is_absolute()
        || !matches!(
            components.next(),
            Some(Component::Normal(component)) if component.to_str() == Some(protocol_id)
        )
        || components.next().is_some()
    {
        bail!("protocol_id debe ser un único componente de ruta normal");
    }
    Ok(())
}

fn require_exact_name(value: &str, field: &str) -> Result<()> {
    if value.is_empty() || value.trim() != value {
        bail!("{field} debe ser un nombre no vacío, sin espacios sobrantes");
    }
    Ok(())
}

fn enforce_unique_finite_names(values: &[String], field: &str) -> Result<()> {
    let mut unique = BTreeSet::new();
    for value in values {
        require_exact_name(value, field)?;
        if !unique.insert(value) {
            bail!("{field} contiene nombres duplicados");
        }
    }
    Ok(())
}

fn absolutize(base: &Path, value: &Path) -> Result<PathBuf> {
    let joined = if value.is_absolute() {
        value.to_path_buf()
    } else {
        base.join(value)
    };
    joined
        .canonicalize()
        .with_context(|| format!("no se puede canonicalizar {}", joined.display()))
}

fn resolve_new_output_root(base: &Path, value: &Path) -> Result<PathBuf> {
    if value
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        bail!("output_root no puede contener '..'");
    }
    let joined = if value.is_absolute() {
        value.to_path_buf()
    } else {
        base.join(value)
    };
    if joined.exists() {
        return joined.canonicalize().context("canonicalizando output_root");
    }
    let parent = joined.parent().context("output_root sin padre")?;
    let parent = parent
        .canonicalize()
        .with_context(|| format!("crea primero el directorio padre {}", parent.display()))?;
    let name = joined.file_name().context("output_root sin nombre")?;
    Ok(parent.join(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protocol_id_rechaza_traversal_y_acepta_un_slug() {
        for invalid in [
            "../escape",
            "/tmp/escape",
            "nested/run",
            ".",
            "..",
            "con espacio",
            "no ascii:á",
        ] {
            assert!(validate_protocol_id(invalid).is_err(), "aceptó {invalid}");
        }
        assert!(validate_protocol_id("protocolo_1.2-final").is_ok());
    }

    #[test]
    fn output_no_puede_escapar_por_parent_dir() {
        let result = resolve_new_output_root(Path::new("/tmp/lab"), Path::new("../oficial"));
        assert!(result.is_err());
    }
}
