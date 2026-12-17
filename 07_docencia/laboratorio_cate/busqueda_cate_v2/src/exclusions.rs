use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, bail};
use laboratorio_cate::config::{DagSpec, Thresholds};
use laboratorio_cate::learners::CandidateSpec;
use laboratorio_cate::model::LearnerKind;
use laboratorio_cate_descubrimiento::config::{Config as V1Config, DiscoverySpec};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use walkdir::WalkDir;

const MANIFEST_NAME: &str = "SHA256SUMS";
const REQUIRED_ARTIFACTS: [&str; 8] = [
    "completion.json",
    "dag_tests.json",
    "development_inputs.json",
    "discovery.json",
    "frozen_config.toml",
    "preregistration.json",
    "report.md",
    "robustness_skipped.json",
];
const V1_PROTOCOL_ID: &str = "cate_descubrimiento_ihdp_v1";
const V1_COVARIATES: [&str; 25] = [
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
pub struct ExclusionRegistry {
    pub schema_version: String,
    pub v1_protocol_id: String,
    pub v1_run: PathBuf,
    pub manifest_sha256: String,
    pub v1_hashes: BTreeMap<String, String>,
    pub structure_fingerprints: BTreeSet<String>,
    pub candidate_fingerprints: BTreeSet<String>,
    pub parameters: V1Parameters,
    pub summary: ExclusionSummary,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V1Parameters {
    pub treatment: String,
    pub outcome: String,
    pub all_covariates: Vec<String>,
    pub calibration_variable: String,
    pub folds: usize,
    pub repeats: usize,
    pub base_seed: u64,
    pub placebo_repetitions: usize,
    pub second_stage_ridge_grid: Vec<f64>,
    pub propensity_l2: f64,
    pub outcome_ridge: f64,
    pub probability_clip: [f64; 2],
    pub thresholds: Thresholds,
    pub discovery: DiscoverySpec,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExclusionSummary {
    pub completion_status: String,
    pub structure_count: usize,
    pub candidate_count: usize,
    pub fitted_cate_candidate_count: usize,
    pub finalist_count: usize,
    pub eligible_finalist_count: usize,
    pub holdout_opened: bool,
    pub ledger_created: bool,
    pub production_authorized: bool,
}

#[derive(Serialize)]
struct CanonicalStructure<'a> {
    canonicalization: &'static str,
    adjustment_set: Vec<&'a str>,
    treatment_parents: Vec<&'a str>,
    outcome_parents: Vec<&'a str>,
}

#[derive(Serialize)]
struct CanonicalCandidate {
    canonicalization: &'static str,
    structure_sha256: String,
    learner: &'static str,
    second_stage_ridge_bits: String,
}

pub fn structure_fingerprint(dag: &DagSpec) -> Result<String> {
    let adjustment_set = canonical_variables("adjustment_set", &dag.adjustment_set)?;
    let treatment_parents = canonical_variables("treatment_parents", &dag.treatment_parents)?;
    let outcome_parents = canonical_variables("outcome_parents", &dag.outcome_parents)?;
    let canonical = CanonicalStructure {
        canonicalization: "cate.structure.adjustment.v1",
        adjustment_set,
        treatment_parents,
        outcome_parents,
    };
    Ok(sha256_hex(&serde_json::to_vec(&canonical)?))
}

pub fn candidate_fingerprint(dag: &DagSpec, learner: LearnerKind, lambda: f64) -> Result<String> {
    if !lambda.is_finite() || lambda <= 0.0 {
        bail!("second_stage_ridge debe ser finito y positivo para calcular la huella");
    }
    let canonical = CanonicalCandidate {
        canonicalization: "cate.candidate.structure-learner-ridge.v1",
        structure_sha256: structure_fingerprint(dag)?,
        learner: match learner {
            LearnerKind::Ipw => "ipw",
            LearnerKind::Dr => "dr",
        },
        second_stage_ridge_bits: format!("{:016x}", lambda.to_bits()),
    };
    Ok(sha256_hex(&serde_json::to_vec(&canonical)?))
}

impl ExclusionRegistry {
    pub fn exclusion_reason(
        &self,
        dag: &DagSpec,
        learner: LearnerKind,
        lambda: f64,
    ) -> Option<String> {
        let structure = match structure_fingerprint(dag) {
            Ok(fingerprint) => fingerprint,
            Err(error) => return Some(format!("estructura inválida para exclusión: {error}")),
        };
        if self.structure_fingerprints.contains(&structure) {
            return Some(format!(
                "estructura ya explorada y descartada en v1 (huella {structure}); cambiar nombre, descripción, learner, ridge o semilla no la rehabilita"
            ));
        }
        let candidate = match candidate_fingerprint(dag, learner, lambda) {
            Ok(fingerprint) => fingerprint,
            Err(error) => return Some(format!("candidato inválido para exclusión: {error}")),
        };
        if self.candidate_fingerprints.contains(&candidate) {
            return Some(format!(
                "tupla estructura/learner/ridge ya explorada en v1 (huella {candidate})"
            ));
        }
        None
    }
}

pub fn load_v1_exclusions(v1_run: &Path) -> Result<ExclusionRegistry> {
    let v1_run = v1_run
        .canonicalize()
        .with_context(|| format!("canonicalizando v1_run {}", v1_run.display()))?;
    if !v1_run.is_dir() {
        bail!("v1_run no es un directorio: {}", v1_run.display());
    }

    let manifest_bytes = fs::read(v1_run.join(MANIFEST_NAME))
        .with_context(|| format!("leyendo {MANIFEST_NAME} de v1"))?;
    let manifest_sha256 = sha256_hex(&manifest_bytes);
    let manifest_text = std::str::from_utf8(&manifest_bytes).context("SHA256SUMS no es UTF-8")?;
    let v1_hashes = parse_manifest(manifest_text)?;
    let expected_files = REQUIRED_ARTIFACTS
        .iter()
        .map(|name| (*name).to_string())
        .collect::<BTreeSet<_>>();
    let declared_files = v1_hashes.keys().cloned().collect::<BTreeSet<_>>();
    if declared_files != expected_files {
        bail!(
            "SHA256SUMS debe declarar exactamente los 8 artefactos requeridos; faltan {:?}, sobran {:?}",
            expected_files
                .difference(&declared_files)
                .collect::<Vec<_>>(),
            declared_files
                .difference(&expected_files)
                .collect::<Vec<_>>()
        );
    }
    let artifacts = verify_all_artifacts(&v1_run, &v1_hashes)?;

    let preregistration: V1Preregistration = parse_json(
        artifact(&artifacts, "preregistration.json")?,
        "preregistration.json",
    )?;
    let frozen_text = std::str::from_utf8(artifact(&artifacts, "frozen_config.toml")?)
        .context("frozen_config.toml no es UTF-8")?;
    let frozen: V1Config =
        toml::from_str(frozen_text).context("frozen_config.toml inválido para el esquema v1")?;
    if preregistration.schema_version != "2.0"
        || preregistration.protocol_id != V1_PROTOCOL_ID
        || preregistration.holdout_access_implemented
    {
        bail!("preregistration.json no corresponde a v1 sin acceso holdout");
    }
    if preregistration.config_sha256 != v1_hashes["frozen_config.toml"] {
        bail!("config_sha256 del preregistro no coincide con frozen_config.toml");
    }
    if serde_json::to_value(&preregistration.config)? != serde_json::to_value(&frozen)? {
        bail!("config del preregistro y frozen_config.toml difieren semánticamente");
    }
    validate_v1_config(&frozen)?;

    let discovery: V1Discovery =
        parse_json(artifact(&artifacts, "discovery.json")?, "discovery.json")?;
    if discovery.schema_version != "2.0"
        || discovery.dag_tests_sha256 != v1_hashes["dag_tests.json"]
        || serde_json::to_value(&discovery.schedule)? != serde_json::to_value(&frozen.discovery)?
    {
        bail!("discovery.json no coincide con el calendario o dag_tests sellados de v1");
    }

    let completion: V1Completion =
        parse_json(artifact(&artifacts, "completion.json")?, "completion.json")?;
    let robustness: V1RobustnessSkipped = parse_json(
        artifact(&artifacts, "robustness_skipped.json")?,
        "robustness_skipped.json",
    )?;
    let development_inputs: Vec<V1DevelopmentInput> = parse_json(
        artifact(&artifacts, "development_inputs.json")?,
        "development_inputs.json",
    )?;
    validate_development_inputs(&development_inputs)?;
    if preregistration.development_inputs != development_inputs {
        bail!("development_inputs.json difiere de la declaración del preregistro");
    }
    let _: serde_json::Value =
        parse_json(artifact(&artifacts, "dag_tests.json")?, "dag_tests.json")?;

    let dags = frozen
        .base
        .dags
        .iter()
        .map(|dag| (dag.name.as_str(), dag))
        .collect::<BTreeMap<_, _>>();
    let mut structure_fingerprints = BTreeSet::new();
    let mut expected_candidates = BTreeSet::new();
    for dag in &frozen.base.dags {
        structure_fingerprints.insert(structure_fingerprint(dag)?);
        for learner in [LearnerKind::Ipw, LearnerKind::Dr] {
            for &lambda in &frozen.base.second_stage_ridge_grid {
                expected_candidates.insert(candidate_fingerprint(dag, learner, lambda)?);
            }
        }
    }
    if structure_fingerprints.len() != 2 || expected_candidates.len() != 12 {
        bail!("el preregistro v1 debe producir exactamente 2 estructuras y 12 tuplas únicas");
    }

    let mut actual_candidates = BTreeSet::new();
    if discovery.candidates.len() != 12 {
        bail!("discovery.json debe contener exactamente 12 candidatos");
    }
    for candidate in &discovery.candidates {
        let dag = dags.get(candidate.spec.dag.as_str()).with_context(|| {
            format!(
                "candidato {} referencia un DAG desconocido",
                candidate.candidate_id
            )
        })?;
        if candidate.candidate_id != candidate.spec.id() {
            bail!("candidate_id incoherente con spec en discovery.json");
        }
        if candidate.state != "discarded_before_cate_fitting"
            || candidate.decision_stage != "initial_dag_and_support_screen"
            || candidate.metrics.is_some()
            || !candidate.repeats.is_empty()
            || candidate.finalist
            || candidate.eligible
        {
            bail!(
                "el candidato {} no consta como descartado antes del ajuste CATE",
                candidate.candidate_id
            );
        }
        actual_candidates.insert(candidate_fingerprint(
            dag,
            candidate.spec.learner,
            candidate.spec.second_stage_ridge,
        )?);
    }
    if actual_candidates != expected_candidates {
        bail!("discovery.json no contiene exactamente las 12 tuplas preregistradas de v1");
    }
    if discovery.audit.full_matrix_candidate_repeats != 36
        || discovery.audit.completed_candidate_repeats != 0
        || discovery.audit.dag_training_crossfits != 0
        || discovery.audit.validation_reference_fits != 0
        || discovery.audit.second_stage_fits != 0
    {
        bail!("la auditoría de v1 no confirma cero ajustes CATE ejecutados");
    }

    validate_completion(&completion, expected_candidates.len())?;
    if robustness.schema_version != "2.0"
        || robustness.status != "skipped_no_eligible_finalists"
        || robustness.holdout_opened
        || robustness.placebo_model_fits != 0
        || robustness.production_authorized
    {
        bail!("robustness_skipped.json incoherente con una v1 sin elegibles ni holdout");
    }

    let summary = ExclusionSummary {
        completion_status: completion.status.clone(),
        structure_count: structure_fingerprints.len(),
        candidate_count: expected_candidates.len(),
        fitted_cate_candidate_count: completion.evaluated_candidate_count,
        finalist_count: completion.finalist_count,
        eligible_finalist_count: completion.eligible_finalist_count,
        holdout_opened: completion.holdout_opened,
        ledger_created: completion.ledger_created,
        production_authorized: completion.production_authorized,
    };
    let parameters = V1Parameters {
        treatment: frozen.base.treatment.clone(),
        outcome: frozen.base.outcome.clone(),
        all_covariates: frozen.base.all_covariates.clone(),
        calibration_variable: frozen.base.calibration_variable.clone(),
        folds: frozen.base.folds,
        repeats: *frozen
            .discovery
            .round_repeats
            .last()
            .context("round_repeats vacío en v1")?,
        base_seed: frozen.base.base_seed,
        placebo_repetitions: frozen.base.placebo_repetitions,
        second_stage_ridge_grid: frozen.base.second_stage_ridge_grid.clone(),
        propensity_l2: frozen.base.propensity_l2,
        outcome_ridge: frozen.base.outcome_ridge,
        probability_clip: frozen.base.probability_clip,
        thresholds: frozen.base.thresholds.clone(),
        discovery: frozen.discovery.clone(),
    };

    Ok(ExclusionRegistry {
        schema_version: "1.0".into(),
        v1_protocol_id: V1_PROTOCOL_ID.into(),
        v1_run,
        manifest_sha256,
        v1_hashes,
        structure_fingerprints,
        candidate_fingerprints: expected_candidates,
        parameters,
        summary,
    })
}

fn canonical_variables<'a>(field: &str, values: &'a [String]) -> Result<Vec<&'a str>> {
    let mut unique = BTreeSet::new();
    for value in values {
        if value.is_empty() || value.trim() != value {
            bail!("{field} contiene un nombre vacío o con espacios sobrantes");
        }
        if !unique.insert(value.as_str()) {
            bail!("{field} contiene covariables duplicadas");
        }
    }
    Ok(unique.into_iter().collect())
}

fn parse_manifest(raw: &str) -> Result<BTreeMap<String, String>> {
    let mut lines = raw.split('\n').collect::<Vec<_>>();
    if lines.last().is_some_and(|line| line.is_empty()) {
        lines.pop();
    }
    if lines.is_empty() || lines.iter().any(|line| line.is_empty()) {
        bail!("SHA256SUMS vacío o con líneas vacías");
    }

    let mut declarations = BTreeMap::new();
    for line in lines {
        let bytes = line.as_bytes();
        if bytes.len() < 67
            || !bytes[..64]
                .iter()
                .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
            || &bytes[64..66] != b"  "
        {
            bail!("línea con formato estricto inválido en SHA256SUMS: {line:?}");
        }
        let hash = &line[..64];
        let relative = &line[66..];
        validate_relative_artifact_path(relative)?;
        if declarations
            .insert(relative.to_string(), hash.to_string())
            .is_some()
        {
            bail!("ruta duplicada en SHA256SUMS: {relative}");
        }
    }
    Ok(declarations)
}

fn validate_relative_artifact_path(relative: &str) -> Result<()> {
    if relative.is_empty()
        || relative.trim() != relative
        || relative.ends_with('/')
        || relative.contains('\\')
        || relative.chars().any(char::is_control)
    {
        bail!("ruta de artefacto insegura o no normal: {relative:?}");
    }
    let mut normal = Vec::new();
    for component in Path::new(relative).components() {
        match component {
            Component::Normal(value) => normal.push(
                value
                    .to_str()
                    .context("componente de ruta no UTF-8 en SHA256SUMS")?,
            ),
            _ => {
                bail!("la ruta debe ser relativa y solo contener componentes normales: {relative}")
            }
        }
    }
    if normal.is_empty() || normal.join("/") != relative {
        bail!("ruta no normalizada en SHA256SUMS: {relative}");
    }
    Ok(())
}

fn verify_all_artifacts(
    v1_run: &Path,
    declarations: &BTreeMap<String, String>,
) -> Result<BTreeMap<String, Vec<u8>>> {
    let mut actual_files = BTreeSet::new();
    for entry in WalkDir::new(v1_run).min_depth(1).follow_links(false) {
        let entry = entry.with_context(|| format!("recorriendo {}", v1_run.display()))?;
        if entry.file_type().is_symlink() {
            bail!(
                "v1 contiene un symlink no permitido: {}",
                entry.path().display()
            );
        }
        if entry.file_type().is_dir() {
            continue;
        }
        if !entry.file_type().is_file() {
            bail!(
                "v1 contiene un archivo especial: {}",
                entry.path().display()
            );
        }
        let relative = entry
            .path()
            .strip_prefix(v1_run)?
            .to_str()
            .context("ruta de artefacto no UTF-8")?;
        validate_relative_artifact_path(relative)?;
        if relative != MANIFEST_NAME {
            actual_files.insert(relative.to_string());
        }
    }
    let declared_files = declarations.keys().cloned().collect::<BTreeSet<_>>();
    if actual_files != declared_files {
        bail!(
            "archivos actuales y SHA256SUMS difieren; faltan {:?}, no declarados {:?}",
            declared_files.difference(&actual_files).collect::<Vec<_>>(),
            actual_files.difference(&declared_files).collect::<Vec<_>>()
        );
    }

    let mut contents = BTreeMap::new();
    for (relative, expected_hash) in declarations {
        let bytes = fs::read(v1_run.join(relative))
            .with_context(|| format!("leyendo artefacto sellado {relative}"))?;
        let actual_hash = sha256_hex(&bytes);
        if &actual_hash != expected_hash {
            bail!("hash distinto para {relative}: declarado {expected_hash}, actual {actual_hash}");
        }
        contents.insert(relative.clone(), bytes);
    }
    Ok(contents)
}

fn artifact<'a>(artifacts: &'a BTreeMap<String, Vec<u8>>, name: &str) -> Result<&'a [u8]> {
    artifacts
        .get(name)
        .map(Vec::as_slice)
        .with_context(|| format!("artefacto requerido ausente: {name}"))
}

fn parse_json<T: DeserializeOwned>(bytes: &[u8], name: &str) -> Result<T> {
    serde_json::from_slice(bytes).with_context(|| format!("JSON inválido en {name}"))
}

fn validate_v1_config(config: &V1Config) -> Result<()> {
    if config.schema_version != "2.0"
        || config.protocol_id != V1_PROTOCOL_ID
        || config.official_root != Path::new("../../prototipo_ml_causal")
        || config.output_root != Path::new("runs")
        || config.scenario != "synthetic/ihdp"
    {
        bail!("metadatos o rutas inesperados en el preregistro v1");
    }
    let base = &config.base;
    if base.treatment != "treatment"
        || base.outcome != "outcome"
        || base
            .all_covariates
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            != V1_COVARIATES
        || base.calibration_variable != "bw"
        || base.folds != 5
        || base.base_seed != 20_261_117
        || base.placebo_repetitions != 20
        || base.second_stage_ridge_grid != vec![0.1, 1.0, 10.0]
        || base.propensity_l2 != 0.1
        || base.outcome_ridge != 1.0
        || base.probability_clip != [0.02, 0.98]
        || base.dags.len() != 2
    {
        bail!("parámetros base inesperados en el preregistro v1");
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
        bail!("umbrales inesperados en el preregistro v1");
    }
    if config.discovery.round_repeats != vec![1, 3]
        || config.discovery.keep_fraction != 0.5
        || config.discovery.max_finalists != 2
        || !config.discovery.provisional_loss_gate
        || !config.discovery.screen_refuted_dags_before_fitting
        || !config.discovery.screen_failed_support_before_fitting
    {
        bail!("calendario discovery inesperado en v1");
    }

    let covariates = base.all_covariates.iter().collect::<BTreeSet<_>>();
    if covariates.len() != base.all_covariates.len() {
        bail!("all_covariates duplicadas en v1");
    }
    let mut names = BTreeSet::new();
    let mut structures = BTreeSet::new();
    for dag in &base.dags {
        if dag.name.is_empty() || dag.name.trim() != dag.name || !names.insert(&dag.name) {
            bail!("nombres DAG inválidos o duplicados en v1");
        }
        for values in [
            &dag.adjustment_set,
            &dag.treatment_parents,
            &dag.outcome_parents,
        ] {
            let unique = values.iter().collect::<BTreeSet<_>>();
            if unique.len() != values.len()
                || unique.iter().any(|value| !covariates.contains(*value))
            {
                bail!("variables inválidas o duplicadas en {}", dag.name);
            }
        }
        if dag.adjustment_set.is_empty() || !covariates.contains(&dag.negative_control_variable) {
            bail!("ajuste o control negativo inválido en {}", dag.name);
        }
        if !structures.insert(structure_fingerprint(dag)?) {
            bail!("colisión de huellas estructurales dentro del preregistro v1");
        }
    }
    Ok(())
}

fn validate_development_inputs(inputs: &[V1DevelopmentInput]) -> Result<()> {
    if inputs.len() != 2 {
        bail!("v1 debe declarar exactamente train y validation");
    }
    let mut splits = BTreeSet::new();
    for input in inputs {
        let expected_file = match input.split.as_str() {
            "train" => "observed_train.csv",
            "validation" => "observed_validation.csv",
            other => bail!("split de desarrollo no permitido en v1: {other}"),
        };
        if Path::new(&input.path)
            .file_name()
            .and_then(|name| name.to_str())
            != Some(expected_file)
            || input.n_rows == 0
            || !is_lower_sha256(&input.sha256)
            || !splits.insert(input.split.as_str())
        {
            bail!(
                "declaración development_inputs inválida para {}",
                input.split
            );
        }
    }
    if splits != BTreeSet::from(["train", "validation"]) {
        bail!("development_inputs no contiene exactamente train y validation");
    }
    Ok(())
}

fn validate_completion(completion: &V1Completion, candidate_count: usize) -> Result<()> {
    if completion.status != "completed_discovery_no_eligible_candidates"
        || candidate_count != 12
        || completion.candidate_count != candidate_count
        || completion.evaluated_candidate_count != 0
        || completion.finalist_count != 0
        || completion.eligible_finalist_count != 0
        || completion.holdout_opened
        || completion.ledger_created
        || completion.production_authorized
        || !completion.official_unchanged_by_workflow
        || completion.human_evaluation_in_execution
        || completion.confirmation_limit.trim().is_empty()
    {
        bail!(
            "completion.json no confirma 12 candidatos, cero CATE/elegibles y ningún holdout/producción"
        );
    }
    Ok(())
}

fn is_lower_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
}

fn sha256_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = Sha256::digest(bytes);
    let mut encoded = String::with_capacity(64);
    for byte in digest {
        encoded.push(HEX[(byte >> 4) as usize] as char);
        encoded.push(HEX[(byte & 0x0f) as usize] as char);
    }
    encoded
}

#[derive(Debug, Deserialize)]
struct V1Preregistration {
    schema_version: String,
    protocol_id: String,
    config_sha256: String,
    development_inputs: Vec<V1DevelopmentInput>,
    config: V1Config,
    holdout_access_implemented: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
struct V1DevelopmentInput {
    split: String,
    path: String,
    n_rows: usize,
    sha256: String,
}

#[derive(Debug, Deserialize)]
struct V1Discovery {
    schema_version: String,
    dag_tests_sha256: String,
    schedule: DiscoverySpec,
    candidates: Vec<V1Candidate>,
    audit: V1DiscoveryAudit,
}

#[derive(Debug, Deserialize)]
struct V1Candidate {
    candidate_id: String,
    spec: CandidateSpec,
    state: String,
    decision_stage: String,
    metrics: Option<serde_json::Value>,
    repeats: Vec<serde_json::Value>,
    finalist: bool,
    eligible: bool,
}

#[derive(Debug, Deserialize)]
struct V1DiscoveryAudit {
    full_matrix_candidate_repeats: usize,
    completed_candidate_repeats: usize,
    dag_training_crossfits: usize,
    validation_reference_fits: usize,
    second_stage_fits: usize,
}

#[derive(Debug, Deserialize)]
struct V1Completion {
    status: String,
    candidate_count: usize,
    evaluated_candidate_count: usize,
    finalist_count: usize,
    eligible_finalist_count: usize,
    holdout_opened: bool,
    ledger_created: bool,
    production_authorized: bool,
    official_unchanged_by_workflow: bool,
    human_evaluation_in_execution: bool,
    confirmation_limit: String,
}

#[derive(Debug, Deserialize)]
struct V1RobustnessSkipped {
    schema_version: String,
    status: String,
    holdout_opened: bool,
    placebo_model_fits: usize,
    production_authorized: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dag(name: &str, adjustment: &[&str], treatment: &[&str], outcome: &[&str]) -> DagSpec {
        DagSpec {
            name: name.into(),
            description: format!("descripción de {name}"),
            adjustment_set: adjustment.iter().map(|value| (*value).into()).collect(),
            treatment_parents: treatment.iter().map(|value| (*value).into()).collect(),
            outcome_parents: outcome.iter().map(|value| (*value).into()).collect(),
            negative_control_variable: "control_a".into(),
            test_exposure_exclusions: false,
        }
    }

    fn parameters() -> V1Parameters {
        V1Parameters {
            treatment: "treatment".into(),
            outcome: "outcome".into(),
            all_covariates: vec!["bw".into()],
            calibration_variable: "bw".into(),
            folds: 5,
            repeats: 3,
            base_seed: 20_261_117,
            placebo_repetitions: 20,
            second_stage_ridge_grid: vec![0.1, 1.0, 10.0],
            propensity_l2: 0.1,
            outcome_ridge: 1.0,
            probability_clip: [0.02, 0.98],
            thresholds: Thresholds {
                min_support_fraction: 0.8,
                min_ess_fraction: 0.2,
                max_weighted_smd_abs: 0.25,
                alpha_conditional_independence: 0.05,
                refuted_dag_is_ineligible: true,
                negative_control_is_ineligible: false,
                max_loss_ratio_to_best_baseline: 1.0,
            },
            discovery: DiscoverySpec {
                round_repeats: vec![1, 3],
                keep_fraction: 0.5,
                max_finalists: 2,
                provisional_loss_gate: true,
                screen_refuted_dags_before_fitting: true,
                screen_failed_support_before_fitting: true,
            },
        }
    }

    fn empty_registry() -> ExclusionRegistry {
        ExclusionRegistry {
            schema_version: "1.0".into(),
            v1_protocol_id: V1_PROTOCOL_ID.into(),
            v1_run: PathBuf::new(),
            manifest_sha256: "0".repeat(64),
            v1_hashes: BTreeMap::new(),
            structure_fingerprints: BTreeSet::new(),
            candidate_fingerprints: BTreeSet::new(),
            parameters: parameters(),
            summary: ExclusionSummary {
                completion_status: "completed_discovery_no_eligible_candidates".into(),
                structure_count: 0,
                candidate_count: 0,
                fitted_cate_candidate_count: 0,
                finalist_count: 0,
                eligible_finalist_count: 0,
                holdout_opened: false,
                ledger_created: false,
                production_authorized: false,
            },
        }
    }

    #[test]
    fn huellas_ignoran_nombres_y_orden_y_bloquean_colisiones() {
        let original = dag("original", &["z", "a"], &["p2", "p1"], &["o2", "o1"]);
        let mut renamed = dag(
            "nombre_cosmetico",
            &["a", "z"],
            &["p1", "p2"],
            &["o1", "o2"],
        );
        renamed.description = "otra descripción y otra semilla implícita".into();
        renamed.negative_control_variable = "control_b".into();
        renamed.test_exposure_exclusions = true;

        let structure = structure_fingerprint(&original).unwrap();
        assert_eq!(structure, structure_fingerprint(&renamed).unwrap());
        let ipw = candidate_fingerprint(&original, LearnerKind::Ipw, 0.1).unwrap();
        assert_eq!(
            ipw,
            candidate_fingerprint(&renamed, LearnerKind::Ipw, 0.1).unwrap(),
            "una colisión por alias/reorden debe tener la misma huella completa"
        );
        assert_ne!(
            ipw,
            candidate_fingerprint(&original, LearnerKind::Dr, 0.1).unwrap()
        );
        assert_ne!(
            ipw,
            candidate_fingerprint(&original, LearnerKind::Ipw, 1.0).unwrap()
        );
        assert!(candidate_fingerprint(&original, LearnerKind::Ipw, f64::NAN).is_err());
        assert!(candidate_fingerprint(&original, LearnerKind::Ipw, f64::INFINITY).is_err());

        let mut registry = empty_registry();
        registry.structure_fingerprints.insert(structure);
        registry.candidate_fingerprints.insert(ipw);
        assert!(
            registry
                .exclusion_reason(&renamed, LearnerKind::Dr, 123.0)
                .is_some(),
            "la estructura previa queda bloqueada con learner/ridge/semilla nuevos"
        );
        let new_structure = dag("nueva", &["new"], &["new"], &["new"]);
        for (learner, lambda) in [
            (LearnerKind::Ipw, 0.1),
            (LearnerKind::Dr, 0.1),
            (LearnerKind::Ipw, 1.0),
            (LearnerKind::Dr, 10.0),
        ] {
            assert_eq!(
                registry.exclusion_reason(&new_structure, learner, lambda),
                None
            );
        }
    }

    #[test]
    fn la_tupla_exacta_tambien_se_bloquea_por_huella_completa() {
        let original = dag("a", &["x"], &["x"], &["x"]);
        let alias = dag("b", &["x"], &["x"], &["x"]);
        let mut registry = empty_registry();
        registry
            .candidate_fingerprints
            .insert(candidate_fingerprint(&original, LearnerKind::Dr, 1.0).unwrap());
        assert!(
            registry
                .exclusion_reason(&alias, LearnerKind::Dr, 1.0)
                .is_some()
        );
        assert_eq!(
            registry.exclusion_reason(&alias, LearnerKind::Dr, 10.0),
            None
        );
    }

    #[test]
    fn carga_la_v1_real_sellada_sin_abrir_datos() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../descubrimiento/runs/cate_descubrimiento_ihdp_v1");
        let registry = load_v1_exclusions(&path).unwrap();

        assert_eq!(registry.structure_fingerprints.len(), 2);
        assert_eq!(registry.candidate_fingerprints.len(), 12);
        assert_eq!(registry.v1_hashes.len(), 8);
        assert_eq!(registry.summary.structure_count, 2);
        assert_eq!(registry.summary.candidate_count, 12);
        assert_eq!(registry.summary.fitted_cate_candidate_count, 0);
        assert_eq!(registry.summary.finalist_count, 0);
        assert_eq!(registry.summary.eligible_finalist_count, 0);
        assert!(!registry.summary.holdout_opened);
        assert!(!registry.summary.ledger_created);
        assert!(!registry.summary.production_authorized);
        assert_eq!(
            registry.parameters.second_stage_ridge_grid,
            vec![0.1, 1.0, 10.0]
        );
    }
}
