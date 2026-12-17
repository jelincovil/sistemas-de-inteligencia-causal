use std::collections::BTreeSet;
use std::ffi::OsString;
use std::fs;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, bail};
use laboratorio_cate::config::{Config as BaseConfig, DagSpec};
use serde::{Deserialize, Serialize};

use crate::{identification::IdentificationSpec, structure::StructureSpec};

const EXPECTED_PROTOCOL_ID: &str = "cate_descubrimiento_ihdp_v3";
const EXPECTED_COVARIATES: [&str; 25] = [
    "bw",
    "b.head",
    "preterm",
    "birth.o",
    "nnhealth",
    "momage",
    "sex",
    "twin",
    "b.marr",
    "mom.lths",
    "mom.hs",
    "mom.scoll",
    "cig",
    "first",
    "booze",
    "drugs",
    "work.dur",
    "prenatal",
    "ark",
    "ein",
    "har",
    "mia",
    "pen",
    "tex",
    "was",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub schema_version: String,
    pub protocol_id: String,
    pub official_root: PathBuf,
    pub output_root: PathBuf,
    pub scenario: String,
    pub execution_authorized: bool,
    pub repeats: usize,
    pub v1_run: PathBuf,
    pub base: BaseSpec,
    pub discovery: DiscoverySpec,
    pub structure: StructureSpec,
    pub identification: IdentificationSpec,
}

/// Puertas heredadas de v1; las repeticiones se preregistran en `Config::repeats`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiscoverySpec {
    pub provisional_loss_gate: bool,
    pub screen_refuted_dags_before_fitting: bool,
    pub screen_failed_support_before_fitting: bool,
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
    pub thresholds: laboratorio_cate::config::Thresholds,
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
    pub v1_run: PathBuf,
}

impl Config {
    pub fn load(path: &Path) -> Result<LoadedConfig> {
        let config_path = path
            .canonicalize()
            .with_context(|| format!("no existe la configuración {}", path.display()))?;
        let config: Config = toml::from_str(
            &fs::read_to_string(&config_path)
                .with_context(|| format!("leyendo {}", config_path.display()))?,
        )
        .with_context(|| format!("TOML inválido en {}", config_path.display()))?;
        config.validate_values()?;

        let lab_root = config_path
            .parent()
            .context("la configuración no tiene directorio padre")?
            .canonicalize()
            .context("canonicalizando la raíz de v3")?;
        let parent_lab_root = lab_root
            .parent()
            .context("busqueda_cate_v3 debe estar dentro de laboratorio_cate")?
            .canonicalize()
            .context("canonicalizando laboratorio_cate")?;

        let expected_lab_root = parent_lab_root.join("busqueda_cate_v3");
        if lab_root != expected_lab_root {
            bail!(
                "la configuración debe residir en {}: encontrada {}",
                expected_lab_root.display(),
                lab_root.display()
            );
        }
        let expected_config_path = expected_lab_root.join("protocol.toml");
        if config_path != expected_config_path {
            bail!(
                "la configuración debe ser exactamente {}",
                expected_config_path.display()
            );
        }

        let official_root = canonicalize_from(&lab_root, &config.official_root)
            .context("resolviendo official_root")?;
        let course_root = parent_lab_root
            .parent()
            .context("laboratorio_cate no tiene directorio padre")?;
        let expected_official_root = course_root
            .join("prototipo_ml_causal")
            .canonicalize()
            .context("canonicalizando el oficial esperado")?;
        if official_root != expected_official_root {
            bail!(
                "official_root debe resolver a {}: resolvió {}",
                expected_official_root.display(),
                official_root.display()
            );
        }
        if !official_root.join("data_benchmark_causal").is_dir() {
            bail!("official_root no contiene data_benchmark_causal");
        }

        let output_root = resolve_output_root(&lab_root, &config.output_root)?;
        if output_root == lab_root || !output_root.starts_with(&lab_root) {
            bail!("output_root debe quedar estrictamente bajo busqueda_cate_v3");
        }
        if output_root == official_root || output_root.starts_with(&official_root) {
            bail!("output_root no puede estar dentro del oficial");
        }

        let v1_run = canonicalize_from(&lab_root, &config.v1_run).context("resolviendo v1_run")?;
        let expected_v1_run = parent_lab_root
            .join("descubrimiento/runs/cate_descubrimiento_ihdp_v1")
            .canonicalize()
            .context("canonicalizando la corrida v1 esperada")?;
        if v1_run != expected_v1_run || !v1_run.is_dir() {
            bail!(
                "v1_run debe resolver exactamente a {}: resolvió {}",
                expected_v1_run.display(),
                v1_run.display()
            );
        }

        let base = config
            .base
            .to_base_config(&config, config.repeats, Vec::new());
        Ok(LoadedConfig {
            config,
            base,
            config_path,
            lab_root,
            parent_lab_root,
            official_root,
            output_root,
            v1_run,
        })
    }

    pub fn base_for_dags(&self, dags: Vec<DagSpec>) -> Result<BaseConfig> {
        self.validate_values()?;
        if dags.is_empty() {
            bail!("base_for_dags exige estructuras seleccionadas; load sí admite base.dags vacío");
        }
        validate_dags(&self.base, &dags)?;
        Ok(self.base.to_base_config(self, self.repeats, dags))
    }

    fn validate_values(&self) -> Result<()> {
        if self.schema_version != "3.0" {
            bail!("schema_version debe ser exactamente 3.0");
        }
        if self.protocol_id != EXPECTED_PROTOCOL_ID {
            bail!("protocol_id debe ser exactamente {EXPECTED_PROTOCOL_ID}");
        }
        if self.scenario != "synthetic/ihdp" {
            bail!("scenario debe ser exactamente synthetic/ihdp");
        }
        if self
            .output_root
            .components()
            .any(|component| matches!(component, Component::ParentDir))
        {
            bail!("output_root no puede contener '..'");
        }

        let base = &self.base;
        if base.treatment != "treatment" || base.outcome != "outcome" {
            bail!("treatment y outcome deben conservar los nombres de v1");
        }
        let covariates = base
            .all_covariates
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>();
        if covariates != EXPECTED_COVARIATES {
            bail!("all_covariates debe conservar exactamente las 25 covariables de v1");
        }
        let unique_covariates = covariates.iter().copied().collect::<BTreeSet<_>>();
        if unique_covariates.len() != covariates.len()
            || unique_covariates.contains(base.treatment.as_str())
            || unique_covariates.contains(base.outcome.as_str())
        {
            bail!("all_covariates contiene duplicados o variables de tratamiento/outcome");
        }
        if base.calibration_variable != "bw"
            || !unique_covariates.contains(base.calibration_variable.as_str())
        {
            bail!("calibration_variable debe ser bw y pertenecer a all_covariates");
        }
        if base.folds != 5 || base.base_seed != 20_261_117 || base.placebo_repetitions != 20 {
            bail!("folds, base_seed y placebo_repetitions deben conservar los valores de v1");
        }
        if base.second_stage_ridge_grid != vec![0.1, 1.0, 10.0]
            || base
                .second_stage_ridge_grid
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
        {
            bail!("second_stage_ridge_grid debe ser exactamente [0.1, 1.0, 10.0]");
        }
        if base.propensity_l2 != 0.1 || base.outcome_ridge != 1.0 {
            bail!("las regularizaciones de nuisances deben conservar los valores de v1");
        }
        if base.probability_clip != [0.02, 0.98]
            || !(0.0 < base.probability_clip[0]
                && base.probability_clip[0] < base.probability_clip[1]
                && base.probability_clip[1] < 1.0)
        {
            bail!("probability_clip debe ser exactamente [0.02, 0.98]");
        }

        let thresholds = &base.thresholds;
        if thresholds.min_support_fraction != 0.8
            || thresholds.min_ess_fraction != 0.2
            || thresholds.max_weighted_smd_abs != 0.25
            || thresholds.alpha_conditional_independence != 0.05
            || !thresholds.refuted_dag_is_ineligible
            || thresholds.negative_control_is_ineligible
            || thresholds.max_loss_ratio_to_best_baseline != 1.0
        {
            bail!("los umbrales deben conservar exactamente los valores de v1");
        }

        if self.repeats != 3 {
            bail!("repeats debe ser exactamente 3");
        }

        let discovery = &self.discovery;
        if !discovery.provisional_loss_gate
            || !discovery.screen_refuted_dags_before_fitting
            || !discovery.screen_failed_support_before_fitting
        {
            bail!("discovery debe conservar exactamente las puertas de v1");
        }

        self.structure.validate()?;
        if self.structure.bootstrap_replicates != 8
            || self.structure.seed != 20_261_118
            || self.structure.alphas != vec![0.01, 0.05]
            || self.structure.max_conditioning_sets != vec![1, 2]
        {
            bail!(
                "structure debe fijar bootstrap_replicates=8, seed=20261118, alphas=[0.01, 0.05] y max_conditioning_sets=[1, 2]"
            );
        }
        if self.identification != IdentificationSpec::default() {
            bail!("identification debe coincidir exactamente con IdentificationSpec::default()");
        }
        Ok(())
    }
}

impl BaseSpec {
    fn to_base_config(&self, config: &Config, repeats: usize, dags: Vec<DagSpec>) -> BaseConfig {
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
            dags,
        }
    }
}

fn validate_dags(base: &BaseSpec, dags: &[DagSpec]) -> Result<()> {
    let covariates = base.all_covariates.iter().collect::<BTreeSet<_>>();
    let mut names = BTreeSet::new();
    let mut structures = BTreeSet::new();
    for dag in dags {
        if dag.name.is_empty() || dag.name.trim() != dag.name || !names.insert(&dag.name) {
            bail!("nombres DAG vacíos, con espacios sobrantes o duplicados");
        }
        for (field, values) in [
            ("adjustment_set", &dag.adjustment_set),
            ("treatment_parents", &dag.treatment_parents),
            ("outcome_parents", &dag.outcome_parents),
        ] {
            let unique = values.iter().collect::<BTreeSet<_>>();
            if unique.len() != values.len()
                || values
                    .iter()
                    .any(|value| value.is_empty() || value.trim() != value)
                || unique.iter().any(|value| !covariates.contains(*value))
            {
                bail!(
                    "{field} inválido en {}: duplicados o variables desconocidas",
                    dag.name
                );
            }
        }
        if dag.adjustment_set.is_empty() || !covariates.contains(&dag.negative_control_variable) {
            bail!("adjustment_set o control negativo inválido en {}", dag.name);
        }
        let mut fingerprint_input = Vec::new();
        for values in [
            &dag.adjustment_set,
            &dag.treatment_parents,
            &dag.outcome_parents,
        ] {
            let mut sorted = values.iter().collect::<Vec<_>>();
            sorted.sort();
            fingerprint_input.push(sorted);
        }
        if !structures.insert(fingerprint_input) {
            bail!(
                "colisión estructural entre DAGs seleccionados: {}",
                dag.name
            );
        }
    }
    Ok(())
}

fn canonicalize_from(base: &Path, value: &Path) -> Result<PathBuf> {
    let joined = if value.is_absolute() {
        value.to_path_buf()
    } else {
        base.join(value)
    };
    joined
        .canonicalize()
        .with_context(|| format!("no se puede canonicalizar {}", joined.display()))
}

fn resolve_output_root(base: &Path, value: &Path) -> Result<PathBuf> {
    if value
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        bail!("output_root no puede contener '..'");
    }
    let joined = if value.is_absolute() {
        value.to_path_buf()
    } else {
        base.join(value)
    };
    if joined.exists() && !joined.is_dir() {
        bail!(
            "output_root existe pero no es un directorio: {}",
            joined.display()
        );
    }

    let mut existing = joined.as_path();
    let mut suffix: Vec<OsString> = Vec::new();
    while !existing.exists() {
        let name = existing
            .file_name()
            .context("output_root no tiene un componente final normal")?;
        suffix.push(name.to_os_string());
        existing = existing
            .parent()
            .context("output_root sin ancestro existente")?;
    }
    let mut resolved = existing
        .canonicalize()
        .with_context(|| format!("canonicalizando {}", existing.display()))?;
    for component in suffix.into_iter().rev() {
        resolved.push(component);
    }
    Ok(resolved)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protocolo_real_congela_v3_sin_dags_previos() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("protocol.toml");
        let loaded = Config::load(&path).unwrap();

        assert_eq!(loaded.config.schema_version, "3.0");
        assert_eq!(loaded.config.protocol_id, EXPECTED_PROTOCOL_ID);
        assert_eq!(
            loaded.config.official_root,
            Path::new("../../prototipo_ml_causal")
        );
        assert_eq!(loaded.config.output_root, Path::new("runs"));
        assert_eq!(loaded.config.scenario, "synthetic/ihdp");
        assert!(loaded.config.execution_authorized);
        assert_eq!(loaded.config.repeats, 3);
        assert_eq!(
            loaded.config.v1_run,
            Path::new("../descubrimiento/runs/cate_descubrimiento_ihdp_v1")
        );

        let base = &loaded.config.base;
        assert_eq!(base.treatment, "treatment");
        assert_eq!(base.outcome, "outcome");
        assert_eq!(
            base.all_covariates,
            EXPECTED_COVARIATES.map(str::to_string).to_vec()
        );
        assert_eq!(base.calibration_variable, "bw");
        assert_eq!(base.folds, 5);
        assert_eq!(base.base_seed, 20_261_117);
        assert_eq!(base.placebo_repetitions, 20);
        assert_eq!(base.second_stage_ridge_grid, vec![0.1, 1.0, 10.0]);
        assert_eq!(base.propensity_l2, 0.1);
        assert_eq!(base.outcome_ridge, 1.0);
        assert_eq!(base.probability_clip, [0.02, 0.98]);
        assert_eq!(base.thresholds.min_support_fraction, 0.8);
        assert_eq!(base.thresholds.min_ess_fraction, 0.2);
        assert_eq!(base.thresholds.max_weighted_smd_abs, 0.25);
        assert_eq!(base.thresholds.alpha_conditional_independence, 0.05);
        assert!(base.thresholds.refuted_dag_is_ineligible);
        assert!(!base.thresholds.negative_control_is_ineligible);
        assert_eq!(base.thresholds.max_loss_ratio_to_best_baseline, 1.0);

        assert!(loaded.config.discovery.provisional_loss_gate);
        assert!(loaded.config.discovery.screen_refuted_dags_before_fitting);
        assert!(loaded.config.discovery.screen_failed_support_before_fitting);
        assert_eq!(loaded.config.structure.bootstrap_replicates, 8);
        assert_eq!(loaded.config.structure.seed, 20_261_118);
        assert_eq!(loaded.config.structure.alphas, vec![0.01, 0.05]);
        assert_eq!(loaded.config.structure.max_conditioning_sets, vec![1, 2]);
        assert_eq!(loaded.config.structure.analyses(), 32);
        assert_eq!(loaded.config.identification, IdentificationSpec::default());

        assert_eq!(loaded.base.repeats, 3);
        assert!(loaded.base.development_only);
        assert!(!loaded.base.refit_on_train_validation);
        assert!(loaded.base.dags.is_empty());
        assert!(loaded.config.base_for_dags(Vec::new()).is_err());

        assert_eq!(loaded.config_path, loaded.lab_root.join("protocol.toml"));
        assert_eq!(
            loaded.lab_root,
            loaded.parent_lab_root.join("busqueda_cate_v3")
        );
        assert_eq!(
            loaded.v1_run,
            loaded
                .parent_lab_root
                .join("descubrimiento/runs/cate_descubrimiento_ihdp_v1")
        );
        assert!(loaded.output_root.starts_with(&loaded.lab_root));
        assert_ne!(loaded.output_root, loaded.lab_root);
        assert!(!loaded.output_root.starts_with(&loaded.official_root));
    }
}
