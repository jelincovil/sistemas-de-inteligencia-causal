use std::collections::BTreeSet;
use std::fs;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, bail};
use laboratorio_cate::config::{Config as BaseConfig, DagSpec, Thresholds};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub schema_version: String,
    pub protocol_id: String,
    pub official_root: PathBuf,
    pub output_root: PathBuf,
    pub scenario: String,
    pub base: BaseSpec,
    pub discovery: DiscoverySpec,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BaseSpec {
    pub treatment: String,
    pub outcome: String,
    pub all_covariates: Vec<String>,
    pub calibration_variable: String,
    pub folds: usize,
    pub base_seed: u64,
    pub placebo_repetitions: usize,
    pub second_stage_ridge_grid: Vec<f64>,
    pub propensity_l2: f64,
    pub outcome_ridge: f64,
    pub probability_clip: [f64; 2],
    pub thresholds: Thresholds,
    pub dags: Vec<DagSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiscoverySpec {
    pub round_repeats: Vec<usize>,
    pub keep_fraction: f64,
    pub max_finalists: usize,
    pub provisional_loss_gate: bool,
    pub screen_refuted_dags_before_fitting: bool,
    pub screen_failed_support_before_fitting: bool,
}

#[derive(Debug, Clone)]
pub struct LoadedConfig {
    pub config: Config,
    pub base: BaseConfig,
    pub config_path: PathBuf,
    pub lab_root: PathBuf,
    pub parent_lab_root: PathBuf,
    pub official_root: PathBuf,
    pub output_root: PathBuf,
}

impl Config {
    pub fn load(path: &Path) -> Result<LoadedConfig> {
        let config_path = path
            .canonicalize()
            .with_context(|| format!("no existe la configuración {}", path.display()))?;
        let config: Config = toml::from_str(&fs::read_to_string(&config_path)?)
            .with_context(|| format!("TOML inválido en {}", config_path.display()))?;
        let lab_root = config_path
            .parent()
            .context("la configuración no tiene directorio padre")?
            .canonicalize()?;
        let parent_lab_root = lab_root
            .parent()
            .context("descubrimiento debe estar dentro de laboratorio_cate")?
            .canonicalize()?;
        let official_root = absolutize(&lab_root, &config.official_root)?;
        let output_root = resolve_output_root(&lab_root, &config.output_root)?;
        if output_root == lab_root || !output_root.starts_with(&lab_root) {
            bail!("output_root debe quedar estrictamente bajo descubrimiento");
        }
        if output_root.starts_with(&official_root) {
            bail!("output_root no puede estar dentro del oficial");
        }
        let repeats = *config
            .discovery
            .round_repeats
            .last()
            .context("round_repeats no puede estar vacío")?;
        let base = config.base.to_base_config(&config, repeats);
        config.validate(&official_root, &base)?;
        Ok(LoadedConfig {
            config,
            base,
            config_path,
            lab_root,
            parent_lab_root,
            official_root,
            output_root,
        })
    }

    fn validate(&self, official_root: &Path, base: &BaseConfig) -> Result<()> {
        if self.schema_version != "2.0" {
            bail!("schema_version debe ser 2.0");
        }
        let id_path = Path::new(&self.protocol_id);
        let mut components = id_path.components();
        if self.protocol_id.is_empty()
            || !self
                .protocol_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
            || id_path.is_absolute()
            || !matches!(components.next(), Some(Component::Normal(value)) if value.to_str() == Some(self.protocol_id.as_str()))
            || components.next().is_some()
        {
            bail!("protocol_id debe ser un único slug ASCII seguro");
        }
        if self
            .scenario
            .split('/')
            .any(|part| part.is_empty() || matches!(part, "." | ".."))
        {
            bail!("scenario contiene una ruta insegura");
        }
        if self
            .output_root
            .components()
            .any(|part| matches!(part, Component::ParentDir))
        {
            bail!("output_root no puede contener '..'");
        }
        if !official_root.join("data_benchmark_causal").is_dir() {
            bail!("official_root no contiene el benchmark declarado");
        }
        let rounds = &self.discovery.round_repeats;
        if rounds.first() != Some(&1)
            || rounds.iter().any(|value| *value == 0 || *value > 100)
            || rounds.windows(2).any(|pair| pair[0] >= pair[1])
        {
            bail!("round_repeats debe empezar en 1 y crecer estrictamente hasta 100");
        }
        if !self.discovery.keep_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.discovery.keep_fraction)
            || self.discovery.keep_fraction == 0.0
            || self.discovery.max_finalists == 0
        {
            bail!("keep_fraction debe estar en (0,1] y max_finalists >= 1");
        }
        if base.folds < 2
            || base.folds > 20
            || base.placebo_repetitions < 2
            || base.placebo_repetitions > 10_000
            || base.dags.is_empty()
            || base.second_stage_ridge_grid.is_empty()
            || base.treatment == base.outcome
        {
            bail!("parámetros base inválidos");
        }
        if base
            .second_stage_ridge_grid
            .iter()
            .any(|lambda| !lambda.is_finite() || *lambda <= 0.0)
            || !(0.0 < base.probability_clip[0]
                && base.probability_clip[0] < base.probability_clip[1]
                && base.probability_clip[1] < 1.0)
        {
            bail!("ridge grid o clipping inválido");
        }
        if !base.propensity_l2.is_finite()
            || base.propensity_l2 < 0.0
            || !base.outcome_ridge.is_finite()
            || base.outcome_ridge <= 0.0
        {
            bail!("regularización base inválida");
        }
        let covariates = base.all_covariates.iter().collect::<BTreeSet<_>>();
        if covariates.len() != base.all_covariates.len()
            || base.all_covariates.is_empty()
            || !covariates.contains(&base.calibration_variable)
            || covariates.contains(&base.treatment)
            || covariates.contains(&base.outcome)
        {
            bail!("covariables base duplicadas, vacías o inválidas");
        }
        let thresholds = &base.thresholds;
        if !thresholds.alpha_conditional_independence.is_finite()
            || !(0.0..1.0).contains(&thresholds.alpha_conditional_independence)
            || !(0.0..=1.0).contains(&thresholds.min_support_fraction)
            || !(0.0..=1.0).contains(&thresholds.min_ess_fraction)
            || !thresholds.max_weighted_smd_abs.is_finite()
            || thresholds.max_weighted_smd_abs < 0.0
            || !thresholds.max_loss_ratio_to_best_baseline.is_finite()
            || thresholds.max_loss_ratio_to_best_baseline <= 0.0
        {
            bail!("umbrales base inválidos");
        }
        let mut dags = BTreeSet::new();
        for dag in &base.dags {
            if dag.name.trim().is_empty() || !dags.insert(&dag.name) {
                bail!("nombres DAG vacíos o duplicados");
            }
            for variables in [
                &dag.adjustment_set,
                &dag.treatment_parents,
                &dag.outcome_parents,
            ] {
                let unique = variables.iter().collect::<BTreeSet<_>>();
                if unique.len() != variables.len()
                    || unique.iter().any(|v| !covariates.contains(*v))
                {
                    bail!(
                        "variables duplicadas o fuera de all_covariates en {}",
                        dag.name
                    );
                }
            }
            if !covariates.contains(&dag.negative_control_variable) {
                bail!("control negativo fuera de covariables en {}", dag.name);
            }
        }
        Ok(())
    }
}

impl BaseSpec {
    fn to_base_config(&self, config: &Config, repeats: usize) -> BaseConfig {
        BaseConfig {
            schema_version: "1.0".into(),
            protocol_id: config.protocol_id.clone(),
            official_root: config.official_root.clone(),
            output_root: config.output_root.clone(),
            scenario: config.scenario.clone(),
            treatment: self.treatment.clone(),
            outcome: self.outcome.clone(),
            all_covariates: self.all_covariates.clone(),
            calibration_variable: self.calibration_variable.clone(),
            folds: self.folds,
            repeats,
            base_seed: self.base_seed,
            placebo_repetitions: self.placebo_repetitions,
            development_only: true,
            refit_on_train_validation: false,
            second_stage_ridge_grid: self.second_stage_ridge_grid.clone(),
            propensity_l2: self.propensity_l2,
            outcome_ridge: self.outcome_ridge,
            probability_clip: self.probability_clip,
            thresholds: self.thresholds.clone(),
            dags: self.dags.clone(),
        }
    }
}

fn absolutize(base: &Path, value: &Path) -> Result<PathBuf> {
    let path = if value.is_absolute() {
        value.to_path_buf()
    } else {
        base.join(value)
    };
    path.canonicalize()
        .with_context(|| format!("canonicalizando {}", path.display()))
}

fn resolve_output_root(base: &Path, value: &Path) -> Result<PathBuf> {
    let path = if value.is_absolute() {
        value.to_path_buf()
    } else {
        base.join(value)
    };
    if path.exists() {
        path.canonicalize().context("canonicalizando output_root")
    } else {
        let parent = path.parent().context("output_root sin padre")?;
        let name = path.file_name().context("output_root sin nombre")?;
        Ok(parent
            .canonicalize()
            .with_context(|| format!("crear primero {}", parent.display()))?
            .join(name))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn configuracion_real_usa_tres_repeticiones_y_desarrollo_solo() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("protocol.toml");
        let loaded = Config::load(&path).unwrap();
        assert_eq!(loaded.base.repeats, 3);
        assert_eq!(loaded.base.development_only, true);
        assert!(!loaded.base.refit_on_train_validation);
        assert_eq!(loaded.config.discovery.round_repeats, vec![1, 3]);
        assert_eq!(loaded.base.dags.len(), 2);
        assert_eq!(loaded.base.second_stage_ridge_grid.len(), 3);
    }
}
