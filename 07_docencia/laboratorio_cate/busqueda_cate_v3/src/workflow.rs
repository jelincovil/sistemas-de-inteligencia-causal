use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail, ensure};
use chrono::{SecondsFormat, Utc};
use laboratorio_cate::dag::{DagTestSuite, test_dags};
use laboratorio_cate::dataset::{InputEvidence, ObservedData, sha256_bytes, sha256_file};
use laboratorio_cate::learners::development_seed;
use laboratorio_cate::workflow::OfficialSnapshot;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use walkdir::WalkDir;

use crate::config::LoadedConfig;
use crate::exclusions::load_v1_exclusions;
use crate::paired_metrics::PairwiseMetrics;
use crate::report;
use crate::runner::{
    EXECUTION_EVALUATED, ExecutableHypothesis, LEARNERS_PER_HYPOTHESIS, MetricEvaluation,
    MetricState, SYSTEMATIC_REPEATS, SYSTEMATIC_RIDGE_GRID, SystematicReport, run_systematic,
    systematic_candidate_specs,
};
use crate::selection::{SystematicCatalog, build_catalog};
use crate::structure::{StructureDiscovery, discover_structures};
use crate::train_data::{TrainData, load_train_only};

const MANIFEST_NAME: &str = "SHA256SUMS";
const PREFLIGHT_FILES: [&str; 5] = [
    "preregistration.json",
    "frozen_config.toml",
    "train_input.json",
    "structure_discovery.json",
    "systematic_catalog.json",
];
const NO_EXECUTABLE_STATUS: &str = "completed_no_executable_hypotheses";
const SYSTEMATIC_STATUS: &str = "completed_systematic_matrix_not_confirmed";
const ROBUSTNESS_STATUS: &str = "skipped_preregistered_not_a_gate_or_rescue";
const ROBUSTNESS_REASON: &str = "Manski, Rosenbaum y placebos quedan fuera de esta fase sistemática; no se calculan como gates del CATE ni para rescatar candidatos. placebo_model_fits=0.";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Preregistration {
    pub schema_version: String,
    pub protocol_id: String,
    pub created_at: String,
    pub config_sha256: String,
    pub v3_sources: BTreeMap<String, String>,
    pub parent_code_sha256: String,
    pub v1_sources: BTreeMap<String, String>,
    pub v1_exclusions_sha256: String,
    pub parent_holdout_ledger_sha256: String,
    pub official_snapshot: OfficialSnapshot,
    pub train_declarations_sha256: String,
    pub train_input: InputEvidence,
    pub structure_discovery_sha256: String,
    pub systematic_catalog_sha256: String,
    pub executable_dags: Vec<laboratorio_cate::config::DagSpec>,
    pub validation_planned: bool,
    pub config: crate::config::Config,
    pub scope_and_permissions: String,
    pub holdout_access_implemented: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Completion {
    pub schema_version: String,
    pub status: String,
    pub finished_at: String,
    pub pc_analysis_count: usize,
    pub pc_completed_analysis_count: usize,
    pub pc_invalid_replicate_count: usize,
    pub pdag_count: usize,
    pub dag_count: usize,
    pub dag_origin_count: usize,
    pub witness_count: usize,
    pub operational_hypothesis_count: usize,
    pub executable_hypothesis_count: usize,
    pub candidate_count: usize,
    pub evaluated_candidate_count: usize,
    pub paired_comparison_count: usize,
    pub candidates_passing_core_count: usize,
    pub development_declarations_sha256: Option<String>,
    pub dag_tests_sha256: Option<String>,
    pub systematic_report_sha256: Option<String>,
    pub placebo_model_fits: usize,
    pub validation_opened: bool,
    pub holdout_opened: bool,
    pub ledger_created: bool,
    pub production_authorized: bool,
    pub official_unchanged_by_workflow: bool,
    pub human_evaluation_in_execution: bool,
    pub confirmation_limit: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RobustnessSkipped {
    pub schema_version: String,
    pub status: String,
    pub manski_computed: bool,
    pub rosenbaum_computed: bool,
    pub placebo_computed: bool,
    pub placebo_model_fits: usize,
    pub reason: String,
    pub holdout_opened: bool,
    pub production_authorized: bool,
}

/// Valida configuración y entradas de código sin cargar datos ni crear artefactos.
pub fn validate(loaded: &LoadedConfig) -> Result<()> {
    let _ = v3_source_hashes(&loaded.lab_root)?;
    let _ = v1_source_hashes(&loaded.parent_lab_root)?;
    let run_dir = run_directory(loaded)?;
    println!(
        "Configuración v3 válida; execution_authorized={}; sin límites de dos DAGs/doce candidatos; corrida existente={}. No se cargaron datos ni se escribió nada.",
        loaded.config.execution_authorized,
        run_dir.exists()
    );
    Ok(())
}

/// Audita el sello v1 y todas sus exclusiones sin cargar datos experimentales.
pub fn audit_exclusions(loaded: &LoadedConfig) -> Result<()> {
    let registry = load_v1_exclusions(&loaded.v1_run)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "status": "v1_sealed_exclusions_verified",
            "structure_count": registry.structure_fingerprints.len(),
            "candidate_count": registry.candidate_fingerprints.len(),
            "summary": registry.summary,
            "production_authorized": false,
        }))?
    );
    Ok(())
}

fn require_execution_authorized(loaded: &LoadedConfig) -> Result<()> {
    if !loaded.config.execution_authorized {
        bail!(
            "execution_authorized=false: run/preflight están detenidos antes de leer datos o escribir; no se autoriza preregistro ni ejecución"
        );
    }
    Ok(())
}

/// Descubre y congela estructuras exclusivamente con train. Nunca abre validation.
pub fn preflight(loaded: &LoadedConfig) -> Result<(PathBuf, Preregistration)> {
    require_execution_authorized(loaded)?;
    let run_dir = run_directory(loaded)?;
    let preregistration_path = run_dir.join("preregistration.json");
    if preregistration_path.exists() {
        let saved: Preregistration = read_json(&preregistration_path)?;
        require_matching_freeze(loaded, &saved)?;
        return Ok((run_dir, saved));
    }
    if run_dir.exists() {
        bail!(
            "directorio existente sin preregistro íntegro; no se reparará ni sobrescribirá: {}",
            run_dir.display()
        );
    }

    let registry = load_v1_exclusions(&loaded.v1_run)?;
    let official_snapshot = official_snapshot(loaded)?;
    let train = load_train(loaded)?;
    let structures = discover_structures(
        &train.dataset,
        &loaded.base.all_covariates,
        &loaded.base.treatment,
        &loaded.base.outcome,
        &loaded.base.calibration_variable,
        &loaded.config.structure,
    )?;
    let catalog = build_catalog(
        &structures,
        &registry,
        &loaded.base.treatment,
        &loaded.base.outcome,
        &loaded.base.calibration_variable,
        &loaded.config.identification,
    )?;
    let executable_dags = catalog
        .executable
        .iter()
        .map(|hypothesis| hypothesis.dag.clone())
        .collect::<Vec<_>>();

    let structure_discovery_bytes = json_bytes(&structures)?;
    let systematic_catalog_bytes = json_bytes(&catalog)?;
    let saved = Preregistration {
        schema_version: "3.0".into(),
        protocol_id: loaded.config.protocol_id.clone(),
        created_at: now(),
        config_sha256: sha256_file(&loaded.config_path)?,
        v3_sources: v3_source_hashes(&loaded.lab_root)?,
        parent_code_sha256: laboratorio_cate::workflow::code_fingerprint(
            &loaded.parent_lab_root,
        )?,
        v1_sources: v1_source_hashes(&loaded.parent_lab_root)?,
        v1_exclusions_sha256: sha256_bytes(&serde_json::to_vec(&registry)?),
        parent_holdout_ledger_sha256: ledger_fingerprint(&loaded.parent_lab_root)?,
        official_snapshot,
        train_declarations_sha256: train.declarations_sha256.clone(),
        train_input: train.input.clone(),
        structure_discovery_sha256: sha256_bytes(&structure_discovery_bytes),
        systematic_catalog_sha256: sha256_bytes(&systematic_catalog_bytes),
        executable_dags,
        validation_planned: !catalog.executable.is_empty(),
        config: loaded.config.clone(),
        scope_and_permissions: "PC-stable exclusivamente con observed_train.csv y splits.json antes del preregistro. El preregistro congela discovery, catálogo y ejecutables antes de abrir observed_validation.csv; validation se abre sólo en run y únicamente si hay ejecutables. Jamás test, truth, y0, y1, tau, PEHE ni promoción. Escritura create_new sólo en esta corrida v3; v1, base y oficial son de sólo lectura. Revisión humana únicamente posterior al sello.".into(),
        holdout_access_implemented: false,
    };
    validate_preregistration_inputs(&saved)?;

    fs::create_dir_all(&loaded.output_root)?;
    if loaded.output_root.canonicalize()? != loaded.output_root {
        bail!("output_root cambió de identidad antes de crear la corrida");
    }
    fs::create_dir(&run_dir)?;
    write_new_bytes(
        &run_dir.join("structure_discovery.json"),
        &structure_discovery_bytes,
    )?;
    write_new_bytes(
        &run_dir.join("systematic_catalog.json"),
        &systematic_catalog_bytes,
    )?;
    write_new_json(&run_dir.join("train_input.json"), &train.input)?;
    write_new_json(&preregistration_path, &saved)?;
    write_new_bytes(
        &run_dir.join("frozen_config.toml"),
        &fs::read(&loaded.config_path)?,
    )?;
    println!(
        "Preregistro sistemático creado en {}. Ejecutables={}; validation cargada=false. Ningún CATE ajustado.",
        run_dir.display(),
        catalog.executable.len()
    );
    Ok((run_dir, saved))
}

/// Ejecuta una sola vez el protocolo congelado; una corrida parcial es inmutable.
pub fn run(loaded: &LoadedConfig) -> Result<PathBuf> {
    require_execution_authorized(loaded)?;
    let (run_dir, saved) = preflight(loaded)?;
    require_not_started(&run_dir)?;
    if fs::read(run_dir.join("frozen_config.toml"))? != fs::read(&loaded.config_path)? {
        bail!("frozen_config.toml no coincide con protocol.toml");
    }
    let structures: StructureDiscovery = read_json(&run_dir.join("structure_discovery.json"))?;
    let catalog: SystematicCatalog = read_json(&run_dir.join("systematic_catalog.json"))?;
    validate_frozen_discovery_and_catalog(loaded, &saved, &run_dir, &structures, &catalog, false)?;

    let train = load_train(loaded)?;
    let official_unchanged = official_snapshot(loaded)? == saved.official_snapshot;
    if !official_unchanged {
        bail!("el oficial cambió durante v3; no se revierte ni se oculta");
    }

    if catalog.executable.is_empty() {
        validate_loaded_inputs(&saved, &train, None)?;
        write_new_json(
            &run_dir.join("robustness_skipped.json"),
            &skipped_robustness(),
        )?;
        let completion = completion_for(
            &saved,
            &structures,
            &catalog,
            NO_EXECUTABLE_STATUS,
            None,
            None,
            None,
            None,
            false,
            official_unchanged,
        );
        validate_completion_scope(&completion, &structures, &catalog, &saved)?;
        validate_no_executable_completion(&completion)?;
        write_new_json(&run_dir.join("completion.json"), &completion)?;
        report::write_report(&run_dir, &structures, &catalog, None)?;
        seal(&run_dir)?;
        verify(loaded)?;
        println!("{}", run_dir.display());
        return Ok(run_dir);
    }

    let base = saved.config.base_for_dags(saved.executable_dags.clone())?;
    let development = load_development(loaded, &base, &train)?;
    validate_loaded_inputs(&saved, &train, Some(&development))?;
    write_new_json(
        &run_dir.join("development_inputs.json"),
        &development.observed.inputs,
    )?;

    // Estas pruebas usan la interfaz operativa Z. Son exclusiones parciales,
    // no pruebas de todas las implicaciones de los DAG originales ni gates core.
    let dag_tests = test_dags(&development.observed.train, &base)?;
    let dag_tests_path = run_dir.join("dag_tests.json");
    write_new_json(&dag_tests_path, &dag_tests)?;
    let dag_tests_sha256 = sha256_file(&dag_tests_path)?;
    let systematic = run_systematic(
        &development.observed,
        &base,
        &catalog.executable,
        dag_tests_sha256.clone(),
    )?;
    validate_systematic(
        &systematic,
        &catalog,
        &base,
        development.observed.validation.n(),
        &dag_tests_sha256,
    )?;
    let systematic_path = run_dir.join("systematic_report.json");
    write_new_json(&systematic_path, &systematic)?;
    let systematic_sha256 = sha256_file(&systematic_path)?;
    write_new_json(
        &run_dir.join("robustness_skipped.json"),
        &skipped_robustness(),
    )?;

    let completion = completion_for(
        &saved,
        &structures,
        &catalog,
        SYSTEMATIC_STATUS,
        Some(&systematic),
        Some(development.declarations_sha256.clone()),
        Some(dag_tests_sha256),
        Some(systematic_sha256),
        true,
        official_unchanged,
    );
    validate_completion_scope(&completion, &structures, &catalog, &saved)?;
    validate_systematic_completion(&completion, &systematic, &development)?;
    write_new_json(&run_dir.join("completion.json"), &completion)?;
    report::write_report(&run_dir, &structures, &catalog, Some(&systematic))?;
    seal(&run_dir)?;
    verify(loaded)?;
    println!("{}", run_dir.display());
    Ok(run_dir)
}

#[allow(clippy::too_many_arguments)]
fn completion_for(
    _saved: &Preregistration,
    structures: &StructureDiscovery,
    catalog: &SystematicCatalog,
    status: &str,
    systematic: Option<&SystematicReport>,
    development_declarations_sha256: Option<String>,
    dag_tests_sha256: Option<String>,
    systematic_report_sha256: Option<String>,
    validation_opened: bool,
    official_unchanged: bool,
) -> Completion {
    Completion {
        schema_version: "3.0".into(),
        status: status.into(),
        finished_at: now(),
        pc_analysis_count: structures.attempted_analyses,
        pc_completed_analysis_count: structures.completed_analyses,
        pc_invalid_replicate_count: structures
            .attempted_analyses
            .saturating_sub(structures.completed_analyses),
        pdag_count: catalog.summary.pdag_count,
        dag_count: catalog.summary.dag_count,
        dag_origin_count: catalog.summary.dag_origin_count,
        witness_count: catalog.summary.witness_count,
        operational_hypothesis_count: catalog.summary.operational_hypothesis_count,
        executable_hypothesis_count: catalog.executable.len(),
        candidate_count: systematic.map_or(0, |report| report.candidates.len()),
        evaluated_candidate_count: systematic.map_or(0, |report| {
            report
                .candidates
                .iter()
                .filter(|candidate| {
                    candidate.execution_status == EXECUTION_EVALUATED
                        && candidate.repeats.len() == SYSTEMATIC_REPEATS
                })
                .count()
        }),
        paired_comparison_count: systematic.map_or(0, |report| report.paired.len()),
        candidates_passing_core_count: systematic.map_or(0, |report| {
            report
                .candidates
                .iter()
                .filter(|candidate| candidate.passes_all_core_gates)
                .count()
        }),
        development_declarations_sha256,
        dag_tests_sha256,
        systematic_report_sha256,
        placebo_model_fits: 0,
        validation_opened,
        holdout_opened: false,
        ledger_created: false,
        production_authorized: false,
        official_unchanged_by_workflow: official_unchanged,
        human_evaluation_in_execution: false,
        confirmation_limit: confirmation_limit(),
    }
}

fn skipped_robustness() -> RobustnessSkipped {
    RobustnessSkipped {
        schema_version: "3.0".into(),
        status: ROBUSTNESS_STATUS.into(),
        manski_computed: false,
        rosenbaum_computed: false,
        placebo_computed: false,
        placebo_model_fits: 0,
        reason: ROBUSTNESS_REASON.into(),
        holdout_opened: false,
        production_authorized: false,
    }
}

fn load_train(loaded: &LoadedConfig) -> Result<TrainData> {
    load_train_only(
        &loaded.official_root,
        &loaded.config.scenario,
        &loaded.base.treatment,
        &loaded.base.outcome,
        &loaded.base.all_covariates,
    )
    .context("cargando exclusivamente observed_train.csv")
}

#[derive(Debug)]
struct DevelopmentData {
    observed: ObservedData,
    declarations_sha256: String,
}

fn load_development(
    loaded: &LoadedConfig,
    base: &laboratorio_cate::config::Config,
    initial_train: &TrainData,
) -> Result<DevelopmentData> {
    let observed = ObservedData::load_development(
        &loaded.official_root,
        &loaded.config.scenario,
        &base.treatment,
        &base.outcome,
        &base.all_covariates,
    )
    .context("cargando train/validation sólo después del preregistro sistemático")?;
    let declarations_sha256 = sha256_file(&observed.dataset_dir.join("splits.json"))?;

    if declarations_sha256 != initial_train.declarations_sha256 {
        bail!("splits.json cambió entre el descubrimiento train-only y development");
    }
    if serde_json::to_vec(&observed.train)? != serde_json::to_vec(&initial_train.dataset)? {
        bail!("ObservedData::load_development devolvió un train distinto al inicial");
    }
    let train_input = observed
        .inputs
        .iter()
        .find(|input| input.split == "train")
        .context("development no declara train")?;
    if serde_json::to_vec(train_input)? != serde_json::to_vec(&initial_train.input)? {
        bail!("la evidencia train de development no coincide con la inicial");
    }
    validate_development_evidence(&observed.inputs, &initial_train.input)?;
    Ok(DevelopmentData {
        observed,
        declarations_sha256,
    })
}

fn v3_source_hashes(lab_root: &Path) -> Result<BTreeMap<String, String>> {
    source_hashes(
        lab_root,
        lab_root,
        &[
            "Cargo.toml",
            "Cargo.lock",
            "protocol.toml",
            "PLAN.md",
            "README.md",
            "docs/PROTOCOLO_DESCUBRIMIENTO_V3.md",
        ],
    )
}

fn v1_source_hashes(parent_lab_root: &Path) -> Result<BTreeMap<String, String>> {
    source_hashes(
        &parent_lab_root.join("descubrimiento"),
        parent_lab_root,
        &[
            "AGENTS.md",
            "Cargo.toml",
            "Cargo.lock",
            "protocol.toml",
            "README.md",
            "docs/PROTOCOLO_DESCUBRIMIENTO.md",
            "docs/RESULTADOS_DESCUBRIMIENTO.md",
        ],
    )
}

fn source_hashes(
    crate_root: &Path,
    relative_to: &Path,
    files: &[&str],
) -> Result<BTreeMap<String, String>> {
    let mut hashes = BTreeMap::new();
    let source_root = crate_root.join("src");
    for entry in WalkDir::new(&source_root)
        .sort_by_file_name()
        .follow_links(false)
    {
        let entry = entry?;
        if entry.file_type().is_symlink() {
            bail!(
                "symlink no permitido en fuentes: {}",
                entry.path().display()
            );
        }
        if entry.file_type().is_file() && entry.path().extension().is_some_and(|ext| ext == "rs") {
            let relative = entry
                .path()
                .strip_prefix(relative_to)?
                .to_str()
                .context("ruta fuente no UTF-8")?;
            hashes.insert(relative.to_string(), sha256_file(entry.path())?);
        }
    }
    if hashes.is_empty() {
        bail!(
            "no se encontraron fuentes Rust en {}",
            source_root.display()
        );
    }
    for name in files {
        let path = crate_root.join(name);
        let metadata = fs::symlink_metadata(&path)
            .with_context(|| format!("comprobando fuente congelada {}", path.display()))?;
        if !metadata.file_type().is_file() || metadata.file_type().is_symlink() {
            bail!("fuente congelada ausente o no regular: {}", path.display());
        }
        let relative = path
            .strip_prefix(relative_to)?
            .to_str()
            .context("ruta fuente no UTF-8")?;
        hashes.insert(relative.to_string(), sha256_file(&path)?);
    }
    Ok(hashes)
}

fn ledger_fingerprint(parent_lab_root: &Path) -> Result<String> {
    let path = parent_lab_root.join("holdout_ledger");
    if !path.exists() {
        return Ok(sha256_bytes(b"sin_ledger_padre"));
    }
    let mut hashes = BTreeMap::new();
    for entry in WalkDir::new(&path).sort_by_file_name().follow_links(false) {
        let entry = entry?;
        if entry.file_type().is_symlink() {
            bail!("symlink no permitido en ledger: {}", entry.path().display());
        }
        if entry.file_type().is_file() {
            let relative = entry
                .path()
                .strip_prefix(parent_lab_root)?
                .to_str()
                .context("ruta de ledger no UTF-8")?;
            hashes.insert(relative.to_string(), sha256_file(entry.path())?);
        } else if !entry.file_type().is_dir() {
            bail!("archivo especial en ledger: {}", entry.path().display());
        }
    }
    Ok(sha256_bytes(&serde_json::to_vec(&hashes)?))
}

const UNTRACKED_CONTENT_NOT_READ: &[u8] = b"contenido_untracked_no_leido_por_alcance_v3";

fn official_snapshot(loaded: &LoadedConfig) -> Result<OfficialSnapshot> {
    official_snapshot_at(&loaded.official_root)
}

fn official_snapshot_at(official_root: &Path) -> Result<OfficialSnapshot> {
    let root = official_root
        .canonicalize()
        .context("canonicalizando official_root para el snapshot")?;
    let run = |args: &[&str]| -> Result<Vec<u8>> {
        let output = Command::new("git")
            .args(args)
            .current_dir(&root)
            .output()
            .context("snapshot Git de sólo lectura")?;
        if !output.status.success() {
            bail!("git {args:?}: {}", String::from_utf8_lossy(&output.stderr));
        }
        Ok(output.stdout)
    };
    let head = String::from_utf8(run(&["rev-parse", "HEAD"])?)?
        .trim()
        .to_string();
    let status = run(&["--no-optional-locks", "status", "--porcelain=v1", "-z"])?;
    let unstaged_diff = run(&["--no-pager", "diff", "--binary"])?;
    let head_diff = run(&["--no-pager", "diff", "--binary", "HEAD"])?;
    Ok(OfficialSnapshot {
        head,
        status_sha256: sha256_bytes(&status),
        unstaged_diff_sha256: sha256_bytes(&unstaged_diff),
        head_diff_sha256: sha256_bytes(&head_diff),
        untracked_content_sha256: sha256_bytes(UNTRACKED_CONTENT_NOT_READ),
    })
}

fn validate_preregistration_inputs(saved: &Preregistration) -> Result<()> {
    if saved.schema_version != "3.0"
        || !saved.config.execution_authorized
        || saved.holdout_access_implemented
        || saved.validation_planned != !saved.executable_dags.is_empty()
    {
        bail!("preregistro v3 inválido, autorización o rama de validation incoherentes");
    }
    validate_input_evidence(&saved.train_input, "train", "observed_train.csv")?;
    validate_lower_sha256(
        &saved.train_declarations_sha256,
        "train_declarations_sha256",
    )?;
    validate_lower_sha256(
        &saved.structure_discovery_sha256,
        "structure_discovery_sha256",
    )?;
    validate_lower_sha256(
        &saved.systematic_catalog_sha256,
        "systematic_catalog_sha256",
    )?;
    Ok(())
}

fn validate_development_evidence(
    inputs: &[InputEvidence],
    initial_train: &InputEvidence,
) -> Result<()> {
    if inputs.len() != 2
        || inputs.iter().filter(|input| input.split == "train").count() != 1
        || inputs
            .iter()
            .filter(|input| input.split == "validation")
            .count()
            != 1
    {
        bail!("development_inputs debe contener exactamente una entrada train y una validation");
    }
    for input in inputs {
        match input.split.as_str() {
            "train" => {
                validate_input_evidence(input, "train", "observed_train.csv")?;
                if serde_json::to_vec(input)? != serde_json::to_vec(initial_train)? {
                    bail!("train difiere entre train_input y development_inputs");
                }
            }
            "validation" => {
                validate_input_evidence(input, "validation", "observed_validation.csv")?
            }
            other => bail!("split de desarrollo no permitido: {other}"),
        }
    }
    Ok(())
}

fn validate_input_evidence(input: &InputEvidence, split: &str, file_name: &str) -> Result<()> {
    if input.split != split
        || input.path.file_name().and_then(|name| name.to_str()) != Some(file_name)
        || input.n_rows == 0
    {
        bail!("InputEvidence no corresponde a {split}/{file_name}");
    }
    validate_lower_sha256(&input.sha256, "input.sha256")
}

fn validate_lower_sha256(value: &str, field: &str) -> Result<()> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        bail!("{field} debe ser SHA-256 hexadecimal minúsculo de 64 caracteres");
    }
    Ok(())
}

fn validate_loaded_inputs(
    saved: &Preregistration,
    train: &TrainData,
    development: Option<&DevelopmentData>,
) -> Result<()> {
    if train.declarations_sha256 != saved.train_declarations_sha256
        || serde_json::to_vec(&train.input)? != serde_json::to_vec(&saved.train_input)?
    {
        bail!("train o splits.json cambiaron respecto al preregistro");
    }
    match (saved.validation_planned, development) {
        (false, None) => {}
        (true, Some(actual)) => {
            if actual.declarations_sha256 != saved.train_declarations_sha256
                || serde_json::to_vec(&actual.observed.train)?
                    != serde_json::to_vec(&train.dataset)?
            {
                bail!("development o su declaración cambiaron respecto al preregistro");
            }
            validate_development_evidence(&actual.observed.inputs, &saved.train_input)?;
        }
        _ => bail!("presencia de validation incoherente con el preregistro"),
    }
    Ok(())
}

fn require_matching_freeze(loaded: &LoadedConfig, saved: &Preregistration) -> Result<()> {
    let registry = load_v1_exclusions(&loaded.v1_run)?;
    if saved.protocol_id != loaded.config.protocol_id
        || saved.config_sha256 != sha256_file(&loaded.config_path)?
        || saved.v3_sources != v3_source_hashes(&loaded.lab_root)?
        || saved.parent_code_sha256
            != laboratorio_cate::workflow::code_fingerprint(&loaded.parent_lab_root)?
        || saved.v1_sources != v1_source_hashes(&loaded.parent_lab_root)?
        || saved.v1_exclusions_sha256 != sha256_bytes(&serde_json::to_vec(&registry)?)
        || saved.parent_holdout_ledger_sha256 != ledger_fingerprint(&loaded.parent_lab_root)?
        || saved.official_snapshot != official_snapshot(loaded)?
        || serde_json::to_vec(&saved.config)? != serde_json::to_vec(&loaded.config)?
    {
        bail!(
            "configuración, código, documentación, exclusiones, oficial o ledger cambiaron; no se repara ni continúa la corrida"
        );
    }
    validate_preregistration_inputs(saved)
}

fn require_not_started(run_dir: &Path) -> Result<()> {
    if !run_dir.join("preregistration.json").is_file() {
        bail!("falta el preregistro íntegro; no se iniciará una corrida parcial");
    }
    let allowed = PREFLIGHT_FILES.into_iter().collect::<BTreeSet<_>>();
    for entry in WalkDir::new(run_dir).min_depth(1).follow_links(false) {
        let entry = entry?;
        let relative = entry
            .path()
            .strip_prefix(run_dir)?
            .to_str()
            .context("ruta de corrida no UTF-8")?;
        if !entry.file_type().is_file() || !allowed.contains(relative) {
            bail!(
                "la corrida ya contiene resultados, sello o artefactos no preregistrados ({}); es inmutable",
                relative
            );
        }
    }
    Ok(())
}

/// Verifica una corrida sellada sin crear, reparar ni sobrescribir artefactos.
pub fn verify(loaded: &LoadedConfig) -> Result<()> {
    let run_dir = run_directory(loaded)?;
    let saved: Preregistration = read_json(&run_dir.join("preregistration.json"))?;
    validate_preregistration_inputs(&saved)?;
    require_matching_freeze(loaded, &saved)?;
    if fs::read(run_dir.join("frozen_config.toml"))? != fs::read(&loaded.config_path)? {
        bail!("frozen_config.toml no coincide con protocol.toml");
    }
    if ledger_fingerprint(&loaded.parent_lab_root)? != saved.parent_holdout_ledger_sha256
        || loaded.lab_root.join("holdout_ledger").exists()
    {
        bail!("un ledger holdout cambió o apareció: v3 no debe abrir test");
    }

    let train = load_train(loaded)?;
    if fs::read(run_dir.join("train_input.json"))? != json_bytes(&saved.train_input)? {
        bail!("train_input.json no coincide con la evidencia preregistrada");
    }
    let structures: StructureDiscovery = read_json(&run_dir.join("structure_discovery.json"))?;
    let catalog: SystematicCatalog = read_json(&run_dir.join("systematic_catalog.json"))?;
    validate_frozen_discovery_and_catalog(loaded, &saved, &run_dir, &structures, &catalog, true)?;
    let completion: Completion = read_json(&run_dir.join("completion.json"))?;
    validate_completion_scope(&completion, &structures, &catalog, &saved)?;
    let skipped: RobustnessSkipped = read_json(&run_dir.join("robustness_skipped.json"))?;
    validate_skipped_robustness(&skipped, &completion)?;

    let mut core_pass_count = 0;
    if catalog.executable.is_empty() {
        for forbidden in [
            "development_inputs.json",
            "dag_tests.json",
            "systematic_report.json",
        ] {
            if run_dir.join(forbidden).exists() {
                bail!("artefacto {forbidden} incompatible con la rama sin ejecutables");
            }
        }
        validate_loaded_inputs(&saved, &train, None)?;
        validate_no_executable_completion(&completion)?;
        report::verify_report(&run_dir, &structures, &catalog, None)?;
    } else {
        let expected_inputs: Vec<InputEvidence> =
            read_json(&run_dir.join("development_inputs.json"))?;
        validate_development_evidence(&expected_inputs, &saved.train_input)?;
        let base = saved.config.base_for_dags(saved.executable_dags.clone())?;
        let development = load_development(loaded, &base, &train)?;
        validate_loaded_inputs(&saved, &train, Some(&development))?;
        if serde_json::to_vec(&development.observed.inputs)?
            != serde_json::to_vec(&expected_inputs)?
        {
            bail!("development_inputs.json no coincide con los datos observados");
        }
        let dag_tests: DagTestSuite = read_json(&run_dir.join("dag_tests.json"))?;
        validate_dag_tests(
            &dag_tests,
            &catalog,
            base.thresholds.alpha_conditional_independence,
        )?;
        let dag_tests_sha256 = sha256_file(&run_dir.join("dag_tests.json"))?;
        let systematic: SystematicReport = read_json(&run_dir.join("systematic_report.json"))?;
        validate_systematic(
            &systematic,
            &catalog,
            &base,
            development.observed.validation.n(),
            &dag_tests_sha256,
        )?;
        validate_systematic_completion(&completion, &systematic, &development)?;
        if completion.dag_tests_sha256.as_deref() != Some(dag_tests_sha256.as_str())
            || completion.systematic_report_sha256.as_deref()
                != Some(sha256_file(&run_dir.join("systematic_report.json"))?.as_str())
        {
            bail!("completion no conserva los hashes de dag_tests/systematic_report");
        }
        core_pass_count = systematic
            .candidates
            .iter()
            .filter(|candidate| candidate.passes_all_core_gates)
            .count();
        report::verify_report(&run_dir, &structures, &catalog, Some(&systematic))?;
    }

    for entry in WalkDir::new(&run_dir).follow_links(false) {
        let entry = entry?;
        if entry.file_type().is_file()
            && entry
                .file_name()
                .to_string_lossy()
                .to_ascii_lowercase()
                .starts_with("holdout")
        {
            bail!("artefacto holdout inesperado: {}", entry.path().display());
        }
    }
    verify_manifest(&run_dir)?;
    println!(
        "Corrida v3 verificada sin holdout ni autorización de producción: {}; candidatos que pasan las cuatro puertas core={}",
        run_dir.display(),
        core_pass_count
    );
    Ok(())
}

fn validate_frozen_discovery_and_catalog(
    loaded: &LoadedConfig,
    saved: &Preregistration,
    run_dir: &Path,
    structures: &StructureDiscovery,
    catalog: &SystematicCatalog,
    rebuild_catalog: bool,
) -> Result<()> {
    ensure!(
        sha256_file(&run_dir.join("structure_discovery.json"))? == saved.structure_discovery_sha256
            && sha256_file(&run_dir.join("systematic_catalog.json"))?
                == saved.systematic_catalog_sha256,
        "discovery o catálogo no coinciden con los hashes preregistrados"
    );
    ensure!(
        structures.schema_version == "3.0"
            && structures.seed == loaded.config.structure.seed
            && structures.bootstrap_replicates_per_configuration
                == loaded.config.structure.bootstrap_replicates
            && structures.attempted_analyses == loaded.config.structure.analyses()
            && structures.attempted_analyses == 32,
        "discovery no conserva exactamente los 32 análisis PC-stable preregistrados"
    );
    ensure!(
        structures.runs.len()
            == loaded.config.structure.alphas.len()
                * loaded.config.structure.max_conditioning_sets.len()
            && structures.replicate_trace.len() == structures.attempted_analyses
            && structures.completed_analyses <= structures.attempted_analyses,
        "cobertura de análisis/replicas PC-stable incoherente"
    );
    let completed = structures
        .replicate_trace
        .iter()
        .filter(|trace| trace.status == "completed")
        .count();
    let invalid = structures
        .replicate_trace
        .iter()
        .filter(|trace| trace.status == "invalid_numerical_replicate")
        .count();
    ensure!(
        completed == structures.completed_analyses
            && completed + invalid == structures.attempted_analyses,
        "las réplicas válidas/inválidas no explican los 32 intentos"
    );
    for trace in &structures.replicate_trace {
        match trace.status.as_str() {
            "completed" => ensure!(
                trace.graph_sha256.is_some() && trace.error.is_none(),
                "réplica completada sin grafo o con error"
            ),
            "invalid_numerical_replicate" => ensure!(
                trace.graph_sha256.is_none()
                    && trace
                        .error
                        .as_ref()
                        .is_some_and(|error| !error.trim().is_empty()),
                "réplica inválida sin razón explícita"
            ),
            other => bail!("estado de réplica desconocido: {other}"),
        }
    }
    for run in &structures.runs {
        ensure!(
            run.attempted_replicates == structures.bootstrap_replicates_per_configuration
                && run.completed_replicates + run.invalid_replicates == run.attempted_replicates,
            "réplicas inválidas no auditadas en config_index={}",
            run.config_index
        );
    }
    let occurrence_count = structures
        .candidates
        .iter()
        .map(|candidate| candidate.occurrences.len())
        .sum::<usize>();
    ensure!(
        occurrence_count == structures.completed_analyses
            && structures.candidates.iter().all(|candidate| {
                candidate.stability_count == candidate.occurrences.len()
                    && candidate.stability_fraction.is_finite()
            }),
        "los PDAG no conservan todas las ocurrencias completadas"
    );
    ensure!(
        catalog.schema_version == "3.0"
            && catalog.summary.pdag_count == structures.candidates.len()
            && catalog.pdags.len() == structures.candidates.len()
            && catalog.summary.dag_count == catalog.dags.len()
            && catalog.summary.witness_count == catalog.witnesses.len()
            && catalog.summary.operational_hypothesis_count == catalog.operational_hypotheses.len()
            && catalog.summary.executable_hypothesis_count == catalog.executable.len(),
        "conteos del catálogo sistemático incoherentes"
    );
    let executable_dags = catalog
        .executable
        .iter()
        .map(|hypothesis| hypothesis.dag.clone())
        .collect::<Vec<_>>();
    ensure!(
        serde_json::to_vec(&executable_dags)? == serde_json::to_vec(&saved.executable_dags)?,
        "executable_dags difiere entre preregistro y catálogo"
    );
    if !catalog.executable.is_empty() {
        let _ = saved.config.base_for_dags(saved.executable_dags.clone())?;
    }
    let registry = load_v1_exclusions(&loaded.v1_run)?;
    if rebuild_catalog {
        let rebuilt = build_catalog(
            structures,
            &registry,
            &loaded.base.treatment,
            &loaded.base.outcome,
            &loaded.base.calibration_variable,
            &loaded.config.identification,
        )?;
        ensure!(
            json_bytes(&rebuilt)? == json_bytes(catalog)?,
            "el catálogo no se reproduce deterministicamente desde discovery y exclusiones"
        );
    }
    Ok(())
}

fn validate_dag_tests(suite: &DagTestSuite, catalog: &SystematicCatalog, alpha: f64) -> Result<()> {
    ensure!(
        suite.alpha == alpha && suite.reports.len() == catalog.executable.len(),
        "dag_tests no cubre exactamente las hipótesis operativas"
    );
    let expected = catalog
        .executable
        .iter()
        .map(|hypothesis| hypothesis.dag.name.as_str())
        .collect::<BTreeSet<_>>();
    let actual = suite
        .reports
        .iter()
        .map(|report| report.dag.as_str())
        .collect::<BTreeSet<_>>();
    ensure!(
        actual.len() == suite.reports.len() && actual == expected,
        "IDs de dag_tests incoherentes"
    );
    for report in &suite.reports {
        ensure!(
            report.power_and_scope.contains("no rechazar")
                && report.identification_status.contains("no_elegible") == report.refuted,
            "prueba estructural sin alcance o coherencia de refutación"
        );
    }
    Ok(())
}

fn validate_systematic(
    systematic: &SystematicReport,
    catalog: &SystematicCatalog,
    base: &laboratorio_cate::config::Config,
    validation_n: usize,
    dag_tests_sha256: &str,
) -> Result<()> {
    ensure!(
        systematic.schema_version == "3.0"
            && systematic.dag_tests_sha256 == dag_tests_sha256
            && systematic.baselines.len() == SYSTEMATIC_REPEATS,
        "alcance/hash o baselines de systematic_report inválidos"
    );
    validate_lower_sha256(&systematic.dag_tests_sha256, "systematic.dag_tests_sha256")?;
    ensure!(
        serde_json::to_vec(&systematic.hypotheses)? == serde_json::to_vec(&catalog.executable)?,
        "systematic_report no ejecutó exactamente catalog.executable"
    );
    let expected_candidates = catalog
        .executable
        .len()
        .checked_mul(LEARNERS_PER_HYPOTHESIS)
        .context("desbordamiento del presupuesto CATE")?;
    ensure!(
        systematic.candidates.len() == expected_candidates
            && systematic.paired.len() == catalog.executable.len() * SYSTEMATIC_RIDGE_GRID.len(),
        "matriz de candidatos/emparejamientos incompleta"
    );

    let mut expected_ids = BTreeSet::new();
    let mut expected_pairs = BTreeSet::new();
    for hypothesis in &catalog.executable {
        let expected_specs = systematic_candidate_specs(&hypothesis.dag, &SYSTEMATIC_RIDGE_GRID);
        for spec in expected_specs {
            let candidate_id = format!("{}__{}", hypothesis.hypothesis_id, spec.id());
            ensure!(
                expected_ids.insert(candidate_id.clone()),
                "ID esperado duplicado"
            );
            let candidate = systematic
                .candidates
                .iter()
                .find(|candidate| candidate.candidate_id == candidate_id)
                .with_context(|| format!("falta candidato {candidate_id}"))?;
            validate_candidate(candidate, hypothesis, &spec, base, validation_n)?;
            if candidate.spec.learner == laboratorio_cate::model::LearnerKind::Dr {
                expected_pairs.insert((
                    hypothesis.hypothesis_id.clone(),
                    candidate.spec.second_stage_ridge.to_bits(),
                ));
            }
        }
    }
    let actual_ids = systematic
        .candidates
        .iter()
        .map(|candidate| candidate.candidate_id.clone())
        .collect::<BTreeSet<_>>();
    ensure!(
        actual_ids.len() == systematic.candidates.len() && actual_ids == expected_ids,
        "IDs de candidatos ausentes, agregados o duplicados"
    );
    for baseline in &systematic.baselines {
        ensure!(
            baseline.repeat < SYSTEMATIC_REPEATS
                && baseline.seed == development_seed(base, baseline.repeat) + 77
                && [
                    baseline.train_dr_ate,
                    baseline.validation_dr_ate,
                    baseline.zero_dr_loss,
                    baseline.constant_dr_loss,
                    baseline.zero_ipw_loss,
                    baseline.constant_ipw_loss,
                ]
                .into_iter()
                .all(f64::is_finite),
            "baseline inválido en repeat {}",
            baseline.repeat
        );
    }
    let baseline_repeats = systematic
        .baselines
        .iter()
        .map(|baseline| baseline.repeat)
        .collect::<BTreeSet<_>>();
    ensure!(
        baseline_repeats.into_iter().eq(0..SYSTEMATIC_REPEATS),
        "repeticiones baseline ausentes o duplicadas"
    );
    let actual_pairs = systematic
        .paired
        .iter()
        .map(|pair| {
            (
                pair.hypothesis_id.clone(),
                pair.second_stage_ridge.to_bits(),
            )
        })
        .collect::<BTreeSet<_>>();
    ensure!(
        actual_pairs.len() == systematic.paired.len() && actual_pairs == expected_pairs,
        "IDs de emparejamientos incoherentes"
    );
    for pair in &systematic.paired {
        validate_pair(pair, validation_n)?;
    }

    let full_matrix = expected_candidates * SYSTEMATIC_REPEATS;
    let shared = catalog.executable.len() * SYSTEMATIC_REPEATS;
    let audit = &systematic.audit;
    ensure!(
        audit.full_matrix_candidate_repeats == full_matrix
            && audit.full_matrix_training_crossfits == full_matrix
            && audit.full_matrix_support_fits == full_matrix
            && audit.completed_candidate_repeats == full_matrix
            && audit.second_stage_fits == full_matrix
            && audit.dag_training_crossfits == shared
            && audit.support_diagnostic_fits == shared
            && audit.validation_reference_fits == SYSTEMATIC_REPEATS
            && audit.train_reference_fits == SYSTEMATIC_REPEATS
            && audit.shared_nuisance_second_stage_uses == full_matrix - shared
            && audit.training_crossfits_saved_vs_full_matrix == full_matrix - shared
            && audit.support_fits_saved_vs_full_matrix == full_matrix - shared
            && audit.elapsed_seconds.is_finite()
            && audit.elapsed_seconds >= 0.0,
        "ComputeAudit no coincide con la matriz sistemática"
    );
    Ok(())
}

fn validate_candidate(
    candidate: &crate::runner::CandidateEvaluation,
    hypothesis: &ExecutableHypothesis,
    expected_spec: &laboratorio_cate::learners::CandidateSpec,
    base: &laboratorio_cate::config::Config,
    validation_n: usize,
) -> Result<()> {
    ensure!(
        candidate.hypothesis_id == hypothesis.hypothesis_id
            && candidate.spec == *expected_spec
            && candidate.execution_status == EXECUTION_EVALUATED
            && candidate.repeats.len() == SYSTEMATIC_REPEATS
            && candidate.metrics.repeats_used == SYSTEMATIC_REPEATS,
        "candidato {} no coincide con spec/repeticiones esperadas",
        candidate.candidate_id
    );
    let mut repeat_ids = BTreeSet::new();
    for repeat in &candidate.repeats {
        ensure!(
            repeat_ids.insert(repeat.repeat)
                && repeat.repeat < SYSTEMATIC_REPEATS
                && repeat.seed == development_seed(base, repeat.repeat) + 13
                && repeat.support.n == validation_n
                && repeat.validation_predictions.len() == validation_n
                && repeat
                    .validation_predictions
                    .iter()
                    .all(|value| value.is_finite())
                && [
                    repeat.dr_loss,
                    repeat.ipw_loss,
                    repeat.mean_predicted_cate,
                    repeat.support.support_fraction,
                    repeat.support.ess_fraction,
                    repeat.support.max_weighted_smd_abs,
                ]
                .into_iter()
                .all(f64::is_finite)
                && repeat
                    .dr_loss_ratio_to_best_baseline
                    .is_none_or(|value| value.is_finite() && value >= 0.0),
            "repeat inválido en {}",
            candidate.candidate_id
        );
    }
    ensure!(
        repeat_ids.into_iter().eq(0..SYSTEMATIC_REPEATS),
        "repeticiones incompletas"
    );
    for (metric, gate) in [
        (
            &candidate.metrics.min_support_fraction,
            &candidate.gates.support,
        ),
        (&candidate.metrics.min_ess_fraction, &candidate.gates.ess),
        (
            &candidate.metrics.max_weighted_smd_abs,
            &candidate.gates.smd,
        ),
        (
            &candidate.metrics.dr_loss_ratio_to_best_baseline,
            &candidate.gates.dr_loss_ratio_to_best_baseline,
        ),
    ] {
        ensure!(
            serde_json::to_vec(metric)? == serde_json::to_vec(gate)?,
            "métrica/gate divergen en {}",
            candidate.candidate_id
        );
    }
    for metric in [
        &candidate.metrics.mean_dr_loss,
        &candidate.metrics.mean_ipw_loss,
        &candidate.metrics.mean_best_baseline_dr_loss,
        &candidate.metrics.seed_stability_rmse,
    ] {
        validate_metric(metric, false)?;
    }
    let gates = [
        &candidate.gates.support,
        &candidate.gates.ess,
        &candidate.gates.smd,
        &candidate.gates.dr_loss_ratio_to_best_baseline,
    ];
    for gate in gates {
        validate_metric(gate, true)?;
    }
    let expected_core = [
        &candidate.gates.support,
        &candidate.gates.ess,
        &candidate.gates.smd,
        &candidate.gates.dr_loss_ratio_to_best_baseline,
    ]
    .into_iter()
    .all(|gate| gate.state == MetricState::Pasa);
    ensure!(
        candidate.passes_all_core_gates == expected_core,
        "core conjunto incoherente en {}",
        candidate.candidate_id
    );
    Ok(())
}

fn validate_metric(metric: &MetricEvaluation, is_gate: bool) -> Result<()> {
    ensure!(!metric.reason.trim().is_empty(), "métrica sin razón");
    match metric.state {
        MetricState::NoEvaluable => ensure!(metric.value.is_none(), "no_evaluable con valor"),
        MetricState::NoPasa => ensure!(
            is_gate && metric.value.is_some_and(f64::is_finite),
            "no_pasa sólo es válido para gate con valor finito"
        ),
        MetricState::Pasa => ensure!(
            metric.value.is_some_and(f64::is_finite),
            "pasa sin valor finito"
        ),
    }
    Ok(())
}

fn validate_pair(pair: &PairwiseMetrics, validation_n: usize) -> Result<()> {
    ensure!(
        pair.n_pairs == SYSTEMATIC_REPEATS * validation_n
            && [
                pair.rmse_ipw_minus_dr,
                pair.mean_abs_difference,
                pair.median_abs_difference,
                pair.max_abs_difference,
            ]
            .into_iter()
            .all(f64::is_finite)
            && pair.pearson.is_none_or(f64::is_finite)
            && pair.spearman.is_none_or(f64::is_finite)
            && !pair.pearson_reason.trim().is_empty()
            && !pair.spearman_reason.trim().is_empty(),
        "métricas emparejadas inválidas para {}",
        pair.hypothesis_id
    );
    Ok(())
}

fn validate_completion_scope(
    completion: &Completion,
    structures: &StructureDiscovery,
    catalog: &SystematicCatalog,
    saved: &Preregistration,
) -> Result<()> {
    ensure!(
        completion.schema_version == "3.0"
            && completion.pc_analysis_count == structures.attempted_analyses
            && completion.pc_completed_analysis_count == structures.completed_analyses
            && completion.pc_invalid_replicate_count
                == structures.attempted_analyses - structures.completed_analyses
            && completion.pdag_count == catalog.summary.pdag_count
            && completion.dag_count == catalog.summary.dag_count
            && completion.dag_origin_count == catalog.summary.dag_origin_count
            && completion.witness_count == catalog.summary.witness_count
            && completion.operational_hypothesis_count
                == catalog.summary.operational_hypothesis_count
            && completion.executable_hypothesis_count == catalog.executable.len()
            && completion.placebo_model_fits == 0
            && !completion.holdout_opened
            && !completion.ledger_created
            && !completion.production_authorized
            && completion.official_unchanged_by_workflow
            && !completion.human_evaluation_in_execution
            && completion.confirmation_limit == confirmation_limit()
            && !saved.holdout_access_implemented,
        "completion viola los conteos o el alcance exploratorio v3"
    );
    Ok(())
}

fn validate_no_executable_completion(completion: &Completion) -> Result<()> {
    ensure!(
        completion.status == NO_EXECUTABLE_STATUS
            && completion.executable_hypothesis_count == 0
            && completion.candidate_count == 0
            && completion.evaluated_candidate_count == 0
            && completion.paired_comparison_count == 0
            && completion.candidates_passing_core_count == 0
            && completion.development_declarations_sha256.is_none()
            && completion.dag_tests_sha256.is_none()
            && completion.systematic_report_sha256.is_none()
            && completion.placebo_model_fits == 0
            && !completion.validation_opened,
        "completion incoherente con la parada sin ejecutables"
    );
    Ok(())
}

fn validate_systematic_completion(
    completion: &Completion,
    systematic: &SystematicReport,
    development: &DevelopmentData,
) -> Result<()> {
    let evaluated = systematic
        .candidates
        .iter()
        .filter(|candidate| {
            candidate.execution_status == EXECUTION_EVALUATED
                && candidate.repeats.len() == SYSTEMATIC_REPEATS
        })
        .count();
    let passing = systematic
        .candidates
        .iter()
        .filter(|candidate| candidate.passes_all_core_gates)
        .count();
    ensure!(
        completion.status == SYSTEMATIC_STATUS
            && completion.candidate_count == systematic.candidates.len()
            && completion.evaluated_candidate_count == evaluated
            && completion.paired_comparison_count == systematic.paired.len()
            && completion.candidates_passing_core_count == passing
            && completion.development_declarations_sha256.as_deref()
                == Some(development.declarations_sha256.as_str())
            && completion.placebo_model_fits == 0
            && completion.validation_opened,
        "completion no coincide con la matriz sistemática"
    );
    Ok(())
}

fn validate_skipped_robustness(skipped: &RobustnessSkipped, completion: &Completion) -> Result<()> {
    ensure!(
        skipped.schema_version == "3.0"
            && skipped.status == ROBUSTNESS_STATUS
            && !skipped.manski_computed
            && !skipped.rosenbaum_computed
            && !skipped.placebo_computed
            && skipped.placebo_model_fits == 0
            && skipped.reason == ROBUSTNESS_REASON
            && !skipped.holdout_opened
            && !skipped.production_authorized
            && completion.placebo_model_fits == 0,
        "robustness_skipped.json o placebos no son coherentes"
    );
    Ok(())
}

fn run_directory(loaded: &LoadedConfig) -> Result<PathBuf> {
    let protocol_path = Path::new(&loaded.config.protocol_id);
    let mut components = protocol_path.components();
    if protocol_path.is_absolute()
        || !matches!(
            components.next(),
            Some(Component::Normal(component))
                if component.to_str() == Some(loaded.config.protocol_id.as_str())
        )
        || components.next().is_some()
    {
        bail!("protocol_id produce una ruta de corrida insegura");
    }
    let run_dir = loaded.output_root.join(protocol_path);
    if run_dir == loaded.output_root || !run_dir.starts_with(&loaded.output_root) {
        bail!("run_dir debe estar estrictamente bajo output_root");
    }
    if run_dir.exists() {
        let output_root = loaded.output_root.canonicalize()?;
        let canonical = run_dir.canonicalize()?;
        if canonical == output_root || !canonical.starts_with(&output_root) {
            bail!("run_dir escapa de output_root tras canonicalizar");
        }
        return Ok(canonical);
    }
    Ok(run_dir)
}

fn seal(run_dir: &Path) -> Result<()> {
    let path = run_dir.join(MANIFEST_NAME);
    if path.exists() {
        bail!("la corrida ya fue sellada; no se sobrescribe");
    }
    write_new_bytes(&path, &render_manifest(&manifest_hashes(run_dir)?))
}

fn manifest_hashes(run_dir: &Path) -> Result<BTreeMap<String, String>> {
    let run_dir = run_dir
        .canonicalize()
        .context("canonicalizando run_dir para el manifiesto")?;
    let mut entries = BTreeMap::new();
    for entry in WalkDir::new(&run_dir)
        .sort_by_file_name()
        .follow_links(false)
    {
        let entry = entry?;
        if entry.file_type().is_dir() {
            continue;
        }
        if entry.file_type().is_symlink() || !entry.file_type().is_file() {
            bail!("artefacto no regular: {}", entry.path().display());
        }
        if entry.file_name() == MANIFEST_NAME {
            continue;
        }
        let path = entry.path().canonicalize()?;
        if !path.starts_with(&run_dir) {
            bail!("artefacto escapa de run_dir: {}", entry.path().display());
        }
        let relative = path
            .strip_prefix(&run_dir)?
            .to_str()
            .context("ruta de artefacto no UTF-8")?
            .to_string();
        entries.insert(relative, sha256_file(&path)?);
    }
    Ok(entries)
}

fn render_manifest(entries: &BTreeMap<String, String>) -> Vec<u8> {
    entries
        .iter()
        .map(|(path, hash)| format!("{hash}  {path}\n"))
        .collect::<String>()
        .into_bytes()
}

fn parse_manifest(bytes: &[u8]) -> Result<BTreeMap<String, String>> {
    let text = std::str::from_utf8(bytes).context("SHA256SUMS no es UTF-8")?;
    let mut entries = BTreeMap::new();
    for (index, line) in text.lines().enumerate() {
        let (hash, path) = line
            .split_once("  ")
            .with_context(|| format!("línea {} inválida en SHA256SUMS", index + 1))?;
        if hash.len() != 64
            || !hash
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
            || path.is_empty()
            || path.trim() != path
            || path.contains('\\')
            || path.chars().any(char::is_control)
            || path == MANIFEST_NAME
            || Path::new(path).is_absolute()
            || Path::new(path)
                .components()
                .any(|part| !matches!(part, Component::Normal(_)))
        {
            bail!("entrada inválida en línea {} de SHA256SUMS", index + 1);
        }
        if entries.insert(path.to_string(), hash.to_string()).is_some() {
            bail!("ruta duplicada en SHA256SUMS: {path}");
        }
    }
    if entries.is_empty() {
        bail!("SHA256SUMS vacío");
    }
    Ok(entries)
}

fn verify_manifest(run_dir: &Path) -> Result<()> {
    let declared_bytes = fs::read(run_dir.join(MANIFEST_NAME)).context("falta SHA256SUMS")?;
    let declared = parse_manifest(&declared_bytes)?;
    let current = manifest_hashes(run_dir)?;
    let added = current
        .keys()
        .filter(|path| !declared.contains_key(*path))
        .cloned()
        .collect::<Vec<_>>();
    let deleted = declared
        .keys()
        .filter(|path| !current.contains_key(*path))
        .cloned()
        .collect::<Vec<_>>();
    let changed = current
        .iter()
        .filter(|(path, hash)| declared.get(*path).is_some_and(|saved| saved != *hash))
        .map(|(path, _)| path.clone())
        .collect::<Vec<_>>();
    if !added.is_empty() || !deleted.is_empty() || !changed.is_empty() {
        bail!(
            "manifiesto no coincide: agregados={added:?}, eliminados={deleted:?}, cambiados={changed:?}"
        );
    }
    if declared_bytes != render_manifest(&current) {
        bail!("SHA256SUMS no tiene el formato canónico");
    }
    Ok(())
}

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    serde_json::from_slice(&fs::read(path).with_context(|| format!("leyendo {}", path.display()))?)
        .with_context(|| format!("JSON inválido: {}", path.display()))
}

fn json_bytes<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    Ok(bytes)
}

fn write_new_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    write_new_bytes(path, &json_bytes(value)?)
}

fn write_new_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    Ok(file.sync_all()?)
}

fn now() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true)
}

fn confirmation_limit() -> String {
    "Exploración train-first con reutilización adaptativa de validation: no hay CATE validado, estructura confirmada, PEHE ni autorización de producción; confirmar exige datos realmente independientes y un protocolo nuevo.".into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use tempfile::TempDir;

    fn empty_structures() -> StructureDiscovery {
        StructureDiscovery {
            schema_version: "3.0".into(),
            data_scope: "test".into(),
            method: "test".into(),
            variables: Vec::new(),
            bootstrap_replicates_per_configuration: 8,
            attempted_analyses: 32,
            completed_analyses: 32,
            seed: 20_261_118,
            runs: Vec::new(),
            replicate_trace: Vec::new(),
            candidates: Vec::new(),
            interpretation: "test".into(),
        }
    }

    fn empty_catalog() -> SystematicCatalog {
        serde_json::from_value(serde_json::json!({
            "schema_version": "3.0",
            "status": "catalogo_construido",
            "method": "test",
            "pdags": [],
            "dags": [],
            "witnesses": [],
            "operational_hypotheses": [],
            "executable": [],
            "summary": {
                "pdag_count": 0,
                "dag_count": 0,
                "dag_origin_count": 0,
                "witness_count": 0,
                "empty_z_witness_count": 0,
                "nonempty_z_witness_count": 0,
                "operational_hypothesis_count": 0,
                "executable_hypothesis_count": 0,
                "v1_excluded_operational_hypothesis_count": 0,
                "audited_exclusion_tuple_count": 0,
                "excluded_exclusion_tuple_count": 0,
                "truncated_pdag_count": 0,
                "truncated_dag_extension_count": 0,
                "pdag_status_counts": {},
                "dag_extension_status_counts": {},
                "witness_execution_status_counts": {},
                "operational_execution_status_counts": {},
                "all_pdag_orientation_enumeration_complete": true,
                "all_emitted_dag_adjustment_searches_complete": true,
                "all_extensions_minimal_sets_complete": true
            },
            "caveat": "test"
        }))
        .unwrap()
    }

    fn preregistration_for_test() -> Preregistration {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("protocol.toml");
        let loaded = Config::load(&path).unwrap();
        Preregistration {
            schema_version: "3.0".into(),
            protocol_id: loaded.config.protocol_id.clone(),
            created_at: "2026-11-18T00:00:00.000Z".into(),
            config_sha256: "a".repeat(64),
            v3_sources: BTreeMap::new(),
            parent_code_sha256: "b".repeat(64),
            v1_sources: BTreeMap::new(),
            v1_exclusions_sha256: "c".repeat(64),
            parent_holdout_ledger_sha256: "d".repeat(64),
            official_snapshot: OfficialSnapshot {
                head: "test".into(),
                status_sha256: "a".repeat(64),
                unstaged_diff_sha256: "b".repeat(64),
                head_diff_sha256: "c".repeat(64),
                untracked_content_sha256: sha256_bytes(UNTRACKED_CONTENT_NOT_READ),
            },
            train_declarations_sha256: "a".repeat(64),
            train_input: InputEvidence {
                split: "train".into(),
                path: Path::new("/tmp/observed_train.csv").to_path_buf(),
                n_rows: 2,
                sha256: "a".repeat(64),
            },
            structure_discovery_sha256: "a".repeat(64),
            systematic_catalog_sha256: "b".repeat(64),
            executable_dags: Vec::new(),
            validation_planned: false,
            config: loaded.config,
            scope_and_permissions: "test".into(),
            holdout_access_implemented: false,
        }
    }

    fn completion_for_test() -> Completion {
        completion_for(
            &preregistration_for_test(),
            &empty_structures(),
            &empty_catalog(),
            NO_EXECUTABLE_STATUS,
            None,
            None,
            None,
            None,
            false,
            true,
        )
    }

    #[test]
    fn interruptor_real_gobierna_la_puerta_sin_ejecutar_experimentos_en_tests() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("protocol.toml");
        let loaded = Config::load(&path).unwrap();
        let result = require_execution_authorized(&loaded);
        if loaded.config.execution_authorized {
            assert!(result.is_ok());
        } else {
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("execution_authorized=false")
            );
        }
    }

    #[test]
    fn reejecucion_se_bloquea_con_cualquier_resultado_o_sello() {
        let temp = TempDir::new().unwrap();
        let run_dir = temp.path();
        write_new_json(
            &run_dir.join("preregistration.json"),
            &serde_json::json!({}),
        )
        .unwrap();
        require_not_started(run_dir).unwrap();
        for name in [
            "systematic_report.json",
            "development_inputs.json",
            "completion.json",
            MANIFEST_NAME,
        ] {
            if name == MANIFEST_NAME {
                fs::write(run_dir.join(name), b"sealed").unwrap();
            } else {
                write_new_json(&run_dir.join(name), &serde_json::json!({})).unwrap();
            }
            assert!(require_not_started(run_dir).is_err(), "aceptó {name}");
            fs::remove_file(run_dir.join(name)).unwrap();
        }
        fs::create_dir(run_dir.join("subdir")).unwrap();
        assert!(require_not_started(run_dir).is_err());
    }

    #[test]
    fn manifiesto_canonico_rechaza_rutas_y_hash_inseguros() {
        let map = BTreeMap::from([
            ("a.json".to_string(), "a".repeat(64)),
            ("nested/b.json".to_string(), "0".repeat(64)),
        ]);
        let bytes = render_manifest(&map);
        assert_eq!(parse_manifest(&bytes).unwrap(), map);
        for invalid in [
            format!("{}  ../escape\n", "a".repeat(64)),
            format!("{}  /tmp/escape\n", "a".repeat(64)),
            format!("{}  ./a.json\n", "a".repeat(64)),
            format!("{}  a/../b.json\n", "a".repeat(64)),
            format!("{}  SHA256SUMS\n", "a".repeat(64)),
            format!("{}  a.json\n", "A".repeat(64)),
            "not-a-hash  a.json\n".to_string(),
            String::new(),
        ] {
            assert!(
                parse_manifest(invalid.as_bytes()).is_err(),
                "aceptó {invalid:?}"
            );
        }
    }

    #[test]
    fn verify_manifest_detecta_agregados_modificados_y_borrados() {
        let temp = TempDir::new().unwrap();
        let artifact = temp.path().join("artifact.json");
        let original = json_bytes(&serde_json::json!({"value": 1})).unwrap();
        write_new_bytes(&artifact, &original).unwrap();
        seal(temp.path()).unwrap();
        verify_manifest(temp.path()).unwrap();
        let added = temp.path().join("added.json");
        fs::write(&added, b"{}").unwrap();
        assert!(
            verify_manifest(temp.path())
                .unwrap_err()
                .to_string()
                .contains("agregados")
        );
        fs::remove_file(&added).unwrap();
        fs::write(&artifact, b"{\"value\":2}\n").unwrap();
        assert!(
            verify_manifest(temp.path())
                .unwrap_err()
                .to_string()
                .contains("cambiados")
        );
        fs::write(&artifact, &original).unwrap();
        verify_manifest(temp.path()).unwrap();
        fs::remove_file(&artifact).unwrap();
        assert!(
            verify_manifest(temp.path())
                .unwrap_err()
                .to_string()
                .contains("eliminados")
        );
    }

    #[test]
    fn rama_sin_ejecutables_exige_cero_cate_placebos_y_validation() {
        let completion = completion_for_test();
        validate_no_executable_completion(&completion).unwrap();
        let mut invalid = completion_for_test();
        invalid.validation_opened = true;
        assert!(validate_no_executable_completion(&invalid).is_err());
        let mut invalid = completion_for_test();
        invalid.placebo_model_fits = 1;
        assert!(validate_no_executable_completion(&invalid).is_err());
        let mut invalid = completion_for_test();
        invalid.candidate_count = 1;
        assert!(validate_no_executable_completion(&invalid).is_err());
    }

    #[test]
    fn robustez_omitida_no_admite_placebos_ni_holdout() {
        let completion = completion_for_test();
        let skipped = skipped_robustness();
        validate_skipped_robustness(&skipped, &completion).unwrap();
        let mut invalid = skipped;
        invalid.placebo_model_fits = 1;
        assert!(validate_skipped_robustness(&invalid, &completion).is_err());
        invalid.placebo_model_fits = 0;
        invalid.holdout_opened = true;
        assert!(validate_skipped_robustness(&invalid, &completion).is_err());
    }

    #[test]
    fn snapshot_no_audita_contenido_untracked_pero_si_cambios_tracked() {
        let temp = TempDir::new().unwrap();
        let git = |args: &[&str]| {
            let output = Command::new("git")
                .args(args)
                .current_dir(temp.path())
                .output()
                .unwrap();
            assert!(output.status.success(), "git {args:?}: {:?}", output.stderr);
        };
        git(&["init", "-q"]);
        git(&["config", "user.email", "v3-tests@example.invalid"]);
        git(&["config", "user.name", "v3 tests"]);
        fs::write(temp.path().join("tracked.txt"), b"original\n").unwrap();
        git(&["add", "tracked.txt"]);
        git(&["commit", "-q", "-m", "initial"]);
        fs::write(temp.path().join("untracked-forbidden.bin"), b"first").unwrap();
        let first = official_snapshot_at(temp.path()).unwrap();
        fs::write(temp.path().join("untracked-forbidden.bin"), b"second").unwrap();
        assert_eq!(official_snapshot_at(temp.path()).unwrap(), first);
        assert_eq!(
            first.untracked_content_sha256,
            sha256_bytes(UNTRACKED_CONTENT_NOT_READ)
        );
        fs::write(temp.path().join("tracked.txt"), b"changed\n").unwrap();
        assert_ne!(official_snapshot_at(temp.path()).unwrap(), first);
    }

    #[test]
    fn congelacion_real_incluye_codigo_configuracion_y_protocolos() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("protocol.toml");
        let loaded = Config::load(&path).unwrap();
        let v3 = v3_source_hashes(&loaded.lab_root).unwrap();
        let v1 = v1_source_hashes(&loaded.parent_lab_root).unwrap();
        for required in [
            "src/workflow.rs",
            "src/main.rs",
            "Cargo.toml",
            "Cargo.lock",
            "protocol.toml",
            "PLAN.md",
            "README.md",
            "docs/PROTOCOLO_DESCUBRIMIENTO_V3.md",
        ] {
            assert!(v3.contains_key(required), "falta {required}");
        }
        assert!(v1.contains_key("descubrimiento/src/workflow.rs"));
        assert!(v1.contains_key("descubrimiento/docs/PROTOCOLO_DESCUBRIMIENTO.md"));
    }

    #[test]
    fn development_exige_un_train_y_una_validation_sin_duplicados() {
        let evidence = |split: &str, file: &str| InputEvidence {
            split: split.into(),
            path: Path::new("/tmp/fixture").join(file),
            n_rows: 2,
            sha256: "a".repeat(64),
        };
        let train = evidence("train", "observed_train.csv");
        let validation = evidence("validation", "observed_validation.csv");
        validate_development_evidence(&[train.clone(), validation.clone()], &train).unwrap();
        for invalid in [
            vec![train.clone(), train.clone()],
            vec![validation.clone(), validation.clone()],
            vec![train.clone()],
            vec![train.clone(), validation.clone(), validation.clone()],
        ] {
            assert!(validate_development_evidence(&invalid, &train).is_err());
        }
    }

    #[test]
    fn development_conserva_el_train_inicial_y_no_requiere_test() {
        let temp = TempDir::new().unwrap();
        let official_root = temp.path().join("official");
        let dataset_dir = official_root
            .join("data_benchmark_causal/causal_benchmark_synthetic/datasets")
            .join("synthetic");
        fs::create_dir_all(&dataset_dir).unwrap();
        let train_csv = b"row_id,d,y,x,w\nr1,0,1.5,0,2\nr2,1,2.0,1,3\nr3,0,0.5,2,4\nr4,1,3.0,3,5\n";
        let validation_csv = b"row_id,d,y,x,w\nr5,0,1.0,4,6\nr6,1,2.5,5,7\n";
        fs::write(dataset_dir.join("observed_train.csv"), train_csv).unwrap();
        fs::write(dataset_dir.join("observed_validation.csv"), validation_csv).unwrap();
        let declarations = serde_json::json!({
            "splits": {
                "train": {"file": "observed_train.csv", "file_sha256": sha256_bytes(train_csv), "n_rows": 4},
                "validation": {"file": "observed_validation.csv", "file_sha256": sha256_bytes(validation_csv), "n_rows": 2},
                "test": {"file": "observed_test.csv", "file_sha256": "0".repeat(64), "n_rows": 1}
            }
        });
        fs::write(
            dataset_dir.join("splits.json"),
            serde_json::to_vec_pretty(&declarations).unwrap(),
        )
        .unwrap();
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("protocol.toml");
        let mut loaded = Config::load(&path).unwrap();
        loaded.official_root = official_root.canonicalize().unwrap();
        loaded.config.scenario = "synthetic".into();
        loaded.base.treatment = "d".into();
        loaded.base.outcome = "y".into();
        loaded.base.all_covariates = vec!["x".into(), "w".into()];
        let mut train = load_train(&loaded).unwrap();
        let development = load_development(&loaded, &loaded.base, &train).unwrap();
        assert_eq!(
            serde_json::to_vec(&development.observed.train).unwrap(),
            serde_json::to_vec(&train.dataset).unwrap()
        );
        assert_eq!(development.observed.validation.n(), 2);
        assert_eq!(
            development
                .observed
                .inputs
                .iter()
                .map(|input| input.split.as_str())
                .collect::<Vec<_>>(),
            vec!["train", "validation"]
        );
        assert!(!dataset_dir.join("observed_test.csv").exists());
        train.dataset.row_ids[0] = "train-alterado".into();
        assert!(
            load_development(&loaded, &loaded.base, &train)
                .unwrap_err()
                .to_string()
                .contains("train distinto")
        );
    }
}
