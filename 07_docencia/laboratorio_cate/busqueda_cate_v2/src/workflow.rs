use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use chrono::{SecondsFormat, Utc};
use laboratorio_cate::dag::{DagTestSuite, test_dags};
use laboratorio_cate::dataset::{InputEvidence, ObservedData, sha256_bytes, sha256_file};
use laboratorio_cate::learners::{DagSelection, DevelopmentReport, FrozenModel, development_seed};
use laboratorio_cate::robustness::{RobustnessSuite, run_robustness};
use laboratorio_cate::workflow::OfficialSnapshot;
use laboratorio_cate_descubrimiento::discovery::{CandidateRecord, DiscoveryReport, run_discovery};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use walkdir::WalkDir;

use crate::config::LoadedConfig;
use crate::exclusions::load_v1_exclusions;

use crate::selection::{self, StructureSelection};
use crate::structure::{StructureDiscovery, discover_structures};
use crate::train_data::{TrainData, load_train_only};

const MANIFEST_NAME: &str = "SHA256SUMS";
const PREFLIGHT_FILES: [&str; 6] = [
    "preregistration.json",
    "frozen_config.toml",
    "train_input.json",
    "structure_discovery.json",
    "structure_selection.json",
    "development_inputs.json",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Preregistration {
    pub schema_version: String,
    pub protocol_id: String,
    pub created_at: String,
    pub config_sha256: String,
    pub v2_sources: BTreeMap<String, String>,
    pub parent_code_sha256: String,
    pub v1_sources: BTreeMap<String, String>,
    pub v1_exclusions_sha256: String,
    pub parent_holdout_ledger_sha256: String,
    pub official_snapshot: OfficialSnapshot,
    pub train_declarations_sha256: String,
    pub train_input: InputEvidence,
    pub development_declarations_sha256: Option<String>,
    pub development_inputs: Option<Vec<InputEvidence>>,
    pub structure_discovery_sha256: String,
    pub structure_selection_sha256: String,
    pub selected_dags: Vec<laboratorio_cate::config::DagSpec>,
    pub config: crate::config::Config,
    pub scope_and_permissions: String,
    pub holdout_access_implemented: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Completion {
    pub status: String,
    pub finished_at: String,
    pub structure_hypothesis_count: usize,
    pub selected_structure_count: usize,
    pub candidate_count: usize,
    pub evaluated_candidate_count: usize,
    pub finalist_count: usize,
    pub eligible_finalist_count: usize,
    pub placebo_model_fits: usize,

    pub validation_opened: bool,
    pub holdout_opened: bool,
    pub ledger_created: bool,
    pub production_authorized: bool,
    pub official_unchanged_by_workflow: bool,
    pub human_evaluation_in_execution: bool,
    pub confirmation_limit: String,
}

/// Valida configuración y entradas de código sin cargar datos ni crear artefactos.
pub fn validate(loaded: &LoadedConfig) -> Result<()> {
    let _ = v2_source_hashes(&loaded.lab_root)?;
    let _ = v1_source_hashes(&loaded.parent_lab_root)?;
    let run_dir = run_directory(loaded)?;
    println!(
        "Configuración v2 válida; execution_authorized={}; estructuras previas=0; máximo posterior=2; corrida existente={}. No se cargaron datos ni se escribió nada.",
        loaded.config.execution_authorized,
        run_dir.exists()
    );
    Ok(())
}

/// Audita v1 en memoria: comprueba su sello completo, 2 estructuras y 12 tuplas.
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

/// La puerta se invoca antes de cargar exclusiones, datos o crear directorios.
fn require_execution_authorized(loaded: &LoadedConfig) -> Result<()> {
    if !loaded.config.execution_authorized {
        bail!(
            "execution_authorized=false: run/preflight están detenidos antes de leer datos o escribir; no se autoriza preregistro ni ejecución"
        );
    }
    Ok(())
}

/// Descubre y congela estructuras con train. Validation sólo se abre si hay nuevas.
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
    let selection = selection::select_structures(&structures, &registry)?;
    let base = if selection.selected.is_empty() {
        None
    } else {
        Some(loaded.config.base_for_dags(selection.selected.clone())?)
    };
    let development = base
        .as_ref()
        .map(|base| load_development(loaded, base, &train))
        .transpose()?;

    let structure_discovery_bytes = json_bytes(&structures)?;
    let structure_selection_bytes = json_bytes(&selection)?;
    let preregistration = Preregistration {
        schema_version: "3.0".into(),
        protocol_id: loaded.config.protocol_id.clone(),
        created_at: now(),
        config_sha256: sha256_file(&loaded.config_path)?,
        v2_sources: v2_source_hashes(&loaded.lab_root)?,
        parent_code_sha256: laboratorio_cate::workflow::code_fingerprint(
            &loaded.parent_lab_root,
        )?,
        v1_sources: v1_source_hashes(&loaded.parent_lab_root)?,
        v1_exclusions_sha256: sha256_bytes(&serde_json::to_vec(&registry)?),
        parent_holdout_ledger_sha256: ledger_fingerprint(&loaded.parent_lab_root)?,
        official_snapshot,
        train_declarations_sha256: train.declarations_sha256.clone(),
        train_input: train.input.clone(),
        development_declarations_sha256: development
            .as_ref()
            .map(|development| development.declarations_sha256.clone()),
        development_inputs: development
            .as_ref()
            .map(|development| development.observed.inputs.clone()),
        structure_discovery_sha256: sha256_bytes(&structure_discovery_bytes),
        structure_selection_sha256: sha256_bytes(&structure_selection_bytes),
        selected_dags: selection.selected.clone(),
        config: loaded.config.clone(),
        scope_and_permissions: "PC-stable exclusivamente con observed_train.csv y splits.json antes de selection. observed_validation.csv sólo tras seleccionar estructuras nuevas; jamás test, truth, y0, y1, tau, PEHE ni promoción. Escritura create_new sólo en esta corrida v2; v1, base y oficial son de sólo lectura. Revisión humana únicamente posterior al sello.".into(),
        holdout_access_implemented: false,
    };
    validate_preregistration_inputs(&preregistration)?;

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
        &run_dir.join("structure_selection.json"),
        &structure_selection_bytes,
    )?;
    write_new_json(&run_dir.join("train_input.json"), &train.input)?;
    if let Some(development) = &development {
        write_new_json(
            &run_dir.join("development_inputs.json"),
            &development.observed.inputs,
        )?;
    }
    write_new_json(&preregistration_path, &preregistration)?;
    write_new_bytes(
        &run_dir.join("frozen_config.toml"),
        &fs::read(&loaded.config_path)?,
    )?;
    println!(
        "Preregistro estructural creado en {}. Validation cargada={}. Ningún CATE ajustado.",
        run_dir.display(),
        development.is_some()
    );
    Ok((run_dir, preregistration))
}

/// Reanuda exclusivamente un preregistro sin resultados; nunca sobreescribe una corrida.
pub fn run(loaded: &LoadedConfig) -> Result<PathBuf> {
    require_execution_authorized(loaded)?;
    let (run_dir, saved) = preflight(loaded)?;
    require_not_started(&run_dir)?;
    let structures: StructureDiscovery = read_json(&run_dir.join("structure_discovery.json"))?;
    let selected: StructureSelection = read_json(&run_dir.join("structure_selection.json"))?;
    if sha256_file(&run_dir.join("structure_discovery.json"))? != saved.structure_discovery_sha256
        || sha256_file(&run_dir.join("structure_selection.json"))?
            != saved.structure_selection_sha256
        || json_bytes(&selected.selected)? != json_bytes(&saved.selected_dags)?
    {
        bail!("las estructuras congeladas no coinciden con el preregistro");
    }

    if selected.selected.is_empty() {
        if saved.development_inputs.is_some() {
            bail!("la rama sin estructuras no puede tener entradas validation");
        }
        let train = load_train(loaded)?;
        validate_loaded_inputs(&saved, &train, None)?;
        let completion = Completion {
            status: "completed_no_new_admissible_structures".into(),
            finished_at: now(),
            structure_hypothesis_count: structures.candidates.len(),
            selected_structure_count: 0,
            candidate_count: 0,
            evaluated_candidate_count: 0,
            finalist_count: 0,
            eligible_finalist_count: 0,
            placebo_model_fits: 0,
            validation_opened: false,

            holdout_opened: false,
            ledger_created: false,
            production_authorized: false,
            official_unchanged_by_workflow: official_snapshot(loaded)? == saved.official_snapshot,
            human_evaluation_in_execution: false,
            confirmation_limit: confirmation_limit(),
        };
        if !completion.official_unchanged_by_workflow {
            bail!("el oficial cambió durante v2; no se revierte ni se oculta");
        }
        write_new_json(&run_dir.join("completion.json"), &completion)?;
        write_report(&run_dir, &selected, None, None, None, &completion)?;
        seal(&run_dir)?;
        verify(loaded)?;
        println!("{}", run_dir.display());
        return Ok(run_dir);
    }

    let base = loaded.config.base_for_dags(selected.selected.clone())?;
    let train = load_train(loaded)?;
    let development = load_development(loaded, &base, &train)?;
    validate_loaded_inputs(&saved, &train, Some(&development))?;
    let dag_tests = test_dags(&development.observed.train, &base)?;

    let dag_tests_path = run_dir.join("dag_tests.json");
    write_new_json(&dag_tests_path, &dag_tests)?;
    let refuted = dag_tests
        .reports
        .iter()
        .map(|report| (report.dag.clone(), report.refuted))
        .collect::<BTreeMap<_, _>>();
    let registry = load_v1_exclusions(&loaded.v1_run)?;
    for dag in &base.dags {
        for learner in [
            laboratorio_cate::model::LearnerKind::Ipw,
            laboratorio_cate::model::LearnerKind::Dr,
        ] {
            for &ridge in &base.second_stage_ridge_grid {
                if let Some(reason) = registry.exclusion_reason(dag, learner, ridge) {
                    bail!("candidato bloqueado por v1 antes de ajustar: {reason}");
                }
            }
        }
    }
    let discovery = run_discovery(
        &development.observed,
        &base,
        &loaded.config.discovery,
        &refuted,
        sha256_file(&dag_tests_path)?,
    )?;
    write_new_json(&run_dir.join("discovery.json"), &discovery)?;
    let eligible = discovery
        .candidates
        .iter()
        .filter(|candidate| candidate.eligible)
        .collect::<Vec<_>>();
    let robustness = if eligible.is_empty() {
        write_new_json(
            &run_dir.join("robustness_skipped.json"),
            &serde_json::json!({
                "schema_version": "3.0",
                "status": "skipped_no_eligible_finalists",
                "placebo_model_fits": 0,
                "reason": "Sin finalistas elegibles no se calculan Manski, Rosenbaum ni placebos para rescatar candidatos.",
                "holdout_opened": false,
                "production_authorized": false,
            }),
        )?;
        None
    } else {
        let development_report = robustness_selection(&discovery, &base)?;
        let suite = run_robustness(&development.observed.train, &base, &development_report)?;
        write_new_json(&run_dir.join("robustness.json"), &suite)?;
        Some(suite)
    };
    let completion = Completion {
        status: if eligible.is_empty() {
            "completed_discovery_no_eligible_candidates"
        } else {
            "completed_discovery_with_eligible_finalists_not_confirmed"
        }
        .into(),
        finished_at: now(),
        structure_hypothesis_count: structures.candidates.len(),
        selected_structure_count: selected.selected.len(),
        candidate_count: discovery.candidates.len(),
        evaluated_candidate_count: discovery
            .candidates
            .iter()
            .filter(|candidate| !candidate.repeats.is_empty())
            .count(),
        finalist_count: discovery
            .candidates
            .iter()
            .filter(|candidate| candidate.finalist)
            .count(),
        eligible_finalist_count: eligible.len(),
        placebo_model_fits: if eligible.is_empty() {
            0
        } else {
            eligible.len() * base.placebo_repetitions * 2
        },
        validation_opened: true,
        holdout_opened: false,
        ledger_created: false,
        production_authorized: false,
        official_unchanged_by_workflow: official_snapshot(loaded)? == saved.official_snapshot,
        human_evaluation_in_execution: false,
        confirmation_limit: confirmation_limit(),
    };
    if !completion.official_unchanged_by_workflow {
        bail!("el oficial cambió durante v2; no se revierte ni se oculta");
    }
    write_new_json(&run_dir.join("completion.json"), &completion)?;
    write_report(
        &run_dir,
        &selected,
        Some(&dag_tests),
        Some(&discovery),
        robustness.as_ref(),
        &completion,
    )?;
    seal(&run_dir)?;
    verify(loaded)?;
    println!("{}", run_dir.display());
    Ok(run_dir)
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
    .context("cargando train/validation sólo después de seleccionar estructuras")?;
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
    if observed.inputs.len() != 2
        || observed.inputs.iter().any(|input| {
            !matches!(
                (
                    input.split.as_str(),
                    input.path.file_name().and_then(|name| name.to_str())
                ),
                ("train", Some("observed_train.csv"))
                    | ("validation", Some("observed_validation.csv"))
            )
        })
    {
        bail!("development debe contener exclusivamente train y validation observados");
    }
    Ok(DevelopmentData {
        observed,
        declarations_sha256,
    })
}

fn v2_source_hashes(lab_root: &Path) -> Result<BTreeMap<String, String>> {
    source_hashes(
        lab_root,
        lab_root,
        &[
            "Cargo.toml",
            "Cargo.lock",
            "protocol.toml",
            "PLAN.md",
            "README.md",
            "docs/PROTOCOLO_DESCUBRIMIENTO_V2.md",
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

const UNTRACKED_CONTENT_NOT_READ: &[u8] = b"contenido_untracked_no_leido_por_alcance_v2";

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
    // status conserva las rutas untracked, pero v2 no abre su contenido: podría
    // incluir datos fuera del alcance. Los ignored tampoco se inspeccionan.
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
    {
        bail!("preregistro v2 inválido o sin autorización explícita de ejecución");
    }
    if saved.selected_dags.len() > 2 {
        bail!("el preregistro excede el máximo de dos estructuras");
    }
    validate_input_evidence(&saved.train_input, "train", "observed_train.csv")?;
    let has_development = !saved.selected_dags.is_empty();
    if has_development != saved.development_inputs.is_some()
        || has_development != saved.development_declarations_sha256.is_some()
    {
        bail!("validation y su declaración deben existir exactamente cuando hay estructuras");
    }
    if let Some(declarations) = &saved.development_declarations_sha256 {
        validate_lower_sha256(declarations, "development_declarations_sha256")?;
    }
    if let Some(inputs) = &saved.development_inputs {
        validate_development_evidence(inputs, &saved.train_input)?;
    }

    validate_lower_sha256(
        &saved.train_declarations_sha256,
        "train_declarations_sha256",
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
    match (&saved.development_inputs, development) {
        (None, None) => {
            if saved.development_declarations_sha256.is_some() {
                bail!("declaración validation inesperada sin estructuras seleccionadas");
            }
        }
        (Some(expected), Some(actual)) => {
            if actual.declarations_sha256 != saved.train_declarations_sha256
                || saved.development_declarations_sha256.as_deref()
                    != Some(actual.declarations_sha256.as_str())
                || serde_json::to_vec(&actual.observed.inputs)? != serde_json::to_vec(expected)?
                || serde_json::to_vec(&actual.observed.train)?
                    != serde_json::to_vec(&train.dataset)?
            {
                bail!("development o su declaración cambiaron respecto al preregistro");
            }
        }
        _ => bail!("presencia de validation incoherente con el preregistro"),
    }
    Ok(())
}

fn require_matching_freeze(loaded: &LoadedConfig, saved: &Preregistration) -> Result<()> {
    let registry = load_v1_exclusions(&loaded.v1_run)?;
    if saved.protocol_id != loaded.config.protocol_id
        || saved.config_sha256 != sha256_file(&loaded.config_path)?
        || saved.v2_sources != v2_source_hashes(&loaded.lab_root)?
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
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RobustnessSkipped {
    schema_version: String,
    status: String,
    placebo_model_fits: usize,
    reason: String,
    holdout_opened: bool,
    production_authorized: bool,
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
        bail!("un ledger holdout cambió o apareció: v2 no debe abrir test");
    }

    let train = load_train(loaded)?;
    if fs::read(run_dir.join("train_input.json"))? != json_bytes(&saved.train_input)? {
        bail!("train_input.json no coincide con la evidencia preregistrada");
    }
    let structures: StructureDiscovery = read_json(&run_dir.join("structure_discovery.json"))?;
    let selected: StructureSelection = read_json(&run_dir.join("structure_selection.json"))?;
    if sha256_file(&run_dir.join("structure_discovery.json"))? != saved.structure_discovery_sha256
        || sha256_file(&run_dir.join("structure_selection.json"))?
            != saved.structure_selection_sha256
        || json_bytes(&selected.selected)? != json_bytes(&saved.selected_dags)?
        || selected.all_hypotheses.len() != structures.candidates.len()
        || selected.selected_graph_sha256.len() != selected.selected.len()
        || selected.selected.len() > loaded.config.structure.max_structures
        || structures.attempted_replicates != loaded.config.structure.bootstrap_replicates
        || structures.seed != loaded.config.structure.seed
    {
        bail!("las estructuras congeladas no coinciden con el preregistro o protocolo");
    }
    let expected_status = if selected.selected.is_empty() {
        selection::NO_NEW_ADMISSIBLE_STRUCTURES_STATUS
    } else {
        selection::SELECTED_STRUCTURES_STATUS
    };
    if selected.status != expected_status {
        bail!("estado de selection incoherente con las estructuras seleccionadas");
    }

    let development = if selected.selected.is_empty() {
        if run_dir.join("development_inputs.json").exists() {
            bail!("la rama sin estructuras no puede contener development_inputs.json");
        }
        for forbidden in [
            "discovery.json",
            "dag_tests.json",
            "robustness.json",
            "robustness_skipped.json",
        ] {
            if run_dir.join(forbidden).exists() {
                bail!("artefacto {forbidden} incompatible con la rama sin estructuras");
            }
        }
        validate_loaded_inputs(&saved, &train, None)?;
        None
    } else {
        let expected_inputs = saved
            .development_inputs
            .as_ref()
            .context("faltan development_inputs preregistrados")?;
        if fs::read(run_dir.join("development_inputs.json"))? != json_bytes(expected_inputs)? {
            bail!("development_inputs.json no coincide con el preregistro");
        }
        let base = loaded.config.base_for_dags(selected.selected.clone())?;
        let development = load_development(loaded, &base, &train)?;
        validate_loaded_inputs(&saved, &train, Some(&development))?;
        Some(development)
    };

    let completion: Completion = read_json(&run_dir.join("completion.json"))?;

    validate_completion_scope(
        &completion,
        structures.candidates.len(),
        selected.selected.len(),
        &saved,
    )?;

    let mut eligible_count = 0;
    if let Some(_development) = development {
        let discovery: DiscoveryReport = read_json(&run_dir.join("discovery.json"))?;
        if discovery.dag_tests_sha256 != sha256_file(&run_dir.join("dag_tests.json"))? {
            bail!("discovery no coincide con dag_tests congelados");
        }
        let expected_candidates = selected
            .selected
            .len()
            .checked_mul(6)
            .context("desbordamiento del presupuesto CATE")?;
        if discovery.candidates.len() != expected_candidates || expected_candidates > 12 {
            bail!("discovery no conserva exactamente las 6 combinaciones por estructura");
        }
        eligible_count = discovery
            .candidates
            .iter()
            .filter(|candidate| candidate.eligible)
            .count();
        if discovery
            .candidates
            .iter()
            .any(|candidate| candidate.eligible && !candidate.finalist)
        {
            bail!("un candidato elegible no es finalista");
        }
        let expected_evaluated = discovery
            .candidates
            .iter()
            .filter(|candidate| !candidate.repeats.is_empty())
            .count();
        let expected_finalists = discovery
            .candidates
            .iter()
            .filter(|candidate| candidate.finalist)
            .count();
        let expected_status = if eligible_count == 0 {
            "completed_discovery_no_eligible_candidates"
        } else {
            "completed_discovery_with_eligible_finalists_not_confirmed"
        };
        if completion.candidate_count != discovery.candidates.len()
            || completion.evaluated_candidate_count != expected_evaluated
            || completion.finalist_count != expected_finalists
            || completion.eligible_finalist_count != eligible_count
            || completion.status != expected_status
            || !completion.validation_opened
        {
            bail!("completion no coincide con la auditoría discovery");
        }

        let robustness_path = run_dir.join("robustness.json");
        let skipped_path = run_dir.join("robustness_skipped.json");
        if robustness_path.exists() == skipped_path.exists()
            || robustness_path.exists() != (eligible_count > 0)
        {
            bail!("robustez y elegibilidad no siguen la puerta preregistrada");
        }
        if eligible_count == 0 {
            let skipped: RobustnessSkipped = read_json(&skipped_path)?;

            validate_skipped_robustness(&skipped, &completion)?;
        } else {
            let suite: RobustnessSuite = read_json(&robustness_path)?;

            let expected_fits = eligible_count
                .checked_mul(loaded.config.base.placebo_repetitions)
                .and_then(|value| value.checked_mul(2))
                .context("desbordamiento en la contabilidad de placebos")?;
            if !suite.computed_before_holdout
                || suite.reports.len() != eligible_count
                || suite.reports.iter().any(|report| {
                    report.treatment_assignment_placebo.repetitions
                        != loaded.config.base.placebo_repetitions
                        || report.permuted_outcome_control.repetitions
                            != loaded.config.base.placebo_repetitions
                })
                || completion.placebo_model_fits != expected_fits
            {
                bail!("robustez o conteo de placebos no coincide con los elegibles");
            }
        }
    } else {
        validate_no_structure_completion(&completion)?;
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
        "Corrida v2 verificada sin holdout ni autorización de producción: {}; elegibles={}",
        run_dir.display(),
        eligible_count
    );
    Ok(())
}

fn validate_completion_scope(
    completion: &Completion,
    structure_hypothesis_count: usize,
    selected_structure_count: usize,
    saved: &Preregistration,
) -> Result<()> {
    if completion.structure_hypothesis_count != structure_hypothesis_count
        || completion.selected_structure_count != selected_structure_count
        || completion.holdout_opened
        || completion.ledger_created
        || completion.production_authorized
        || !completion.official_unchanged_by_workflow
        || completion.human_evaluation_in_execution
        || completion.confirmation_limit != confirmation_limit()
        || saved.holdout_access_implemented
    {
        bail!("completion viola el alcance exploratorio v2");
    }
    Ok(())
}

fn validate_no_structure_completion(completion: &Completion) -> Result<()> {
    if completion.status != "completed_no_new_admissible_structures"
        || completion.selected_structure_count != 0
        || completion.candidate_count != 0
        || completion.evaluated_candidate_count != 0
        || completion.finalist_count != 0
        || completion.eligible_finalist_count != 0
        || completion.placebo_model_fits != 0
        || completion.validation_opened
    {
        bail!("completion incoherente con la parada sin estructuras nuevas");
    }
    Ok(())
}

fn robustness_selection(
    discovery: &DiscoveryReport,
    base: &laboratorio_cate::config::Config,
) -> Result<DevelopmentReport> {
    let median_repeat = base.repeats / 2;
    let selections = discovery
        .candidates
        .iter()
        .filter(|candidate| candidate.eligible)
        .map(|candidate| DagSelection {
            dag: candidate.spec.dag.clone(),
            selected_model: FrozenModel::Candidate {
                spec: candidate.spec.clone(),
                seed: development_seed(base, median_repeat) + 13,
            },
            eligible_candidate_count: 1,
            selection_rule: "Finalista adaptativo v2 tras todas las puertas de desarrollo; robustez condicionada, jamás selección confirmatoria.".into(),
            robustness_reference: candidate.spec.clone(),
            caveat: "Ni el PDAG temporal ni el CATE quedan identificados o validados; Manski, Rosenbaum y placebos son diagnósticos separados, no componentes del estimador ni criterios de rescate.".into(),
        })
        .collect::<Vec<_>>();
    if selections.is_empty() {
        bail!("no se puede construir robustez sin finalistas elegibles");
    }
    Ok(DevelopmentReport {
        schema_version: "2.0".into(),
        data_scope: discovery.data_scope.clone(),
        primary_metric: discovery.primary_metric.clone(),
        tie_breaker:
            "DR-loss, DR antes de IPW, ridge mayor e ID; reglas heredadas y congeladas de v1."
                .into(),
        baselines: discovery.baselines.clone(),
        candidates: Vec::new(),
        selections,
        interpretation: discovery.interpretation.clone(),
    })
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
fn write_report(
    run_dir: &Path,
    selected: &StructureSelection,
    dag_tests: Option<&DagTestSuite>,
    discovery: Option<&DiscoveryReport>,
    robustness: Option<&RobustnessSuite>,
    completion: &Completion,
) -> Result<()> {
    let mut text = String::from(
        "# Búsqueda estructural CATE v2 — informe sellado\n\n> Descubrimiento exploratorio train-first. No se abrió test, no se creó ledger, no se usaron truth/contrafactuales o PEHE y no se autoriza producción. Validation, cuando se abre, ya fue usada adaptativamente en v1 y no ofrece confirmación independiente.\n\n",
    );
    text.push_str(&format!(
        "## Estado y alcance\n\n- Estado: `{}`.\n- Hipótesis estructurales agrupadas: {}.\n- Estructuras nuevas seleccionadas: {} de un máximo de 2.\n- Candidatos CATE declarados: {} de un máximo de 12.\n- Ajustes de placebos: {}.\n- Validation abierta: {}; holdout abierto: **false**.\n\n",
        completion.status,
        completion.structure_hypothesis_count,
        completion.selected_structure_count,
        completion.candidate_count,
        completion.placebo_model_fits,
        completion.validation_opened
    ));
    text.push_str(
        "PC-stable con 100 bootstraps produce **PDAG temporal exploratorio**, no un CPDAG garantizado ni un DAG verdadero. Los padres orientados sólo generan conjuntos de ajuste candidatos; no certifican backdoor, identificación, ausencia de confusión ni CATE.\n\n",
    );
    text.push_str("## Auditoría de estructuras\n\n| Huella de grafo | Estabilidad | Decisión | DAG candidato | Motivos |\n|---|---:|---|---|---|\n");
    for audit in &selected.all_hypotheses {
        text.push_str(&format!(
            "| `{}` | {:.4} ({}/{}) | {:?} | {} | {} |\n",
            audit.hypothesis.graph_sha256,
            audit.hypothesis.stability_fraction,
            audit.hypothesis.stability_count,
            audit
                .hypothesis
                .dag
                .as_ref()
                .map(|_| "presente")
                .unwrap_or("ausente"),
            audit.decision,
            audit
                .hypothesis
                .dag
                .as_ref()
                .map(|dag| dag.name.as_str())
                .unwrap_or("NA"),
            audit.decision_reasons.join("; ")
        ));
    }
    text.push_str("\nLas dos estructuras y las 12 tuplas de v1 quedaron bloqueadas por contenido estructural antes de cualquier nuevo ajuste. Las hipótesis fuera del presupuesto conservan su auditoría.\n\n");

    match (selected.selected.is_empty(), dag_tests, discovery) {
        (true, None, None) => {
            if robustness.is_some() {
                bail!("informe sin estructuras no puede contener robustez");
            }
            text.push_str("## Parada sin estructuras nuevas\n\nNo se abrió validation, se declararon 0 candidatos CATE y se ejecutaron 0 placebos. No se sustituyeron estructuras manualmente ni se relajaron puertas para continuar.\n\n");
        }
        (false, Some(dag_tests), Some(discovery)) => {
            text.push_str("## Pruebas estructurales en train\n\n| DAG | Refutado | Estado | Motivos |\n|---|---|---|---|\n");
            for dag in &discovery.dag_screens {
                text.push_str(&format!(
                    "| {} | {} | {} | {} |\n",
                    dag.dag,
                    dag.refuted,
                    dag.status,
                    dag.reasons.join("; ")
                ));
            }
            text.push_str(&format!(
                "\nFamilia de pruebas: {}; alpha={}.\n\n",
                dag_tests.multiplicity_family, dag_tests.alpha
            ));
            text.push_str("## Candidatos IPW/DR y descartes\n\n| DAG | Learner | Ridge | Repeticiones | DR-loss | Ratio baseline | Finalista | Elegible | Estado | Motivos |\n|---|---|---:|---:|---:|---:|---|---|---|---|\n");
            for candidate in &discovery.candidates {
                text.push_str(&format_candidate(candidate));
            }
            let audit = &discovery.audit;
            text.push_str(&format!(
                "\n## Coste operacional\n\n- Matriz de referencia: {} candidato-repeticiones, {} cross-fits y {} diagnósticos de soporte sin caché.\n- Ejecutado: {} candidato-repeticiones, {} cross-fits por DAG/semilla, {} ajustes de soporte y {} segundas etapas.\n- Reutilizaciones: {} segundas etapas; cross-fits evitados: {}; soportes evitados: {}.\n- Tiempo interno: {:.3} s. El ahorro no es evidencia de superioridad científica.\n\n",
                audit.full_matrix_candidate_repeats,
                audit.full_matrix_training_crossfits,
                audit.full_matrix_support_fits,
                audit.completed_candidate_repeats,
                audit.dag_training_crossfits,
                audit.support_diagnostic_fits,
                audit.second_stage_fits,
                audit.shared_nuisance_second_stage_uses,
                audit.training_crossfits_saved_vs_full_matrix,
                audit.support_fits_saved_vs_full_matrix,
                audit.elapsed_seconds
            ));
            text.push_str("## Robustez condicionada\n\n");
            if discovery
                .candidates
                .iter()
                .any(|candidate| candidate.eligible)
            {
                let suite = robustness.context("faltan resultados de robustez para elegibles")?;
                for report in &suite.reports {
                    text.push_str(&format!(
                        "### {} — `{}`\n\n- Manski global ilustrativo: [{:.4}, {:.4}]; no es CATE.\n- Rosenbaum emparejado: p(Gamma=1)={:.6}; Gamma crítico={:?}; no selecciona modelos.\n- Placebo sharp-null de asignación: p={:?}. Control negativo computacional: p={:?}; compatible con su nulo={}.\n\n",
                        report.dag,
                        report.reference_candidate,
                        report.manski.lower,
                        report.manski.upper,
                        report.rosenbaum.gamma_at_one_p_upper,
                        report.rosenbaum.gamma_critical_alpha_0_05,
                        report.treatment_assignment_placebo.randomization_p_two_sided,
                        report.permuted_outcome_control.randomization_p_two_sided,
                        report.permuted_outcome_control.compatible_with_constructed_null
                    ));
                }
                text.push_str("Manski, Rosenbaum y placebos no entran en el CATE ni en el ranking; un buen desempeño no certifica identificación ni predicción individual.\n\n");
            } else {
                if robustness.is_some() {
                    bail!("informe sin elegibles contiene robustez inesperada");
                }
                text.push_str("**Omitida según preregistro:** 0 elegibles y 0 ajustes de placebos; ningún diagnóstico se usó para rescatar candidatos.\n\n");
            }
        }
        _ => bail!("artefactos de informe incoherentes con la selección estructural"),
    }
    text.push_str("## Conclusión en una frase\n\nV2 explora estructuras nuevas sin repetir v1 ni destruir el repositorio, pero ningún mejor resultado exploratorio constituye CATE validado, DAG confirmado o autorización de producción: la confirmación requiere datos realmente independientes y un protocolo nuevo.\n");
    let output = run_dir.join("report.md");
    write_new_bytes(&output, text.as_bytes())?;
    println!("Informe exploratorio escrito en {}", output.display());
    Ok(())
}

fn format_candidate(candidate: &CandidateRecord) -> String {
    let (repeats, loss, ratio) = candidate
        .metrics
        .as_ref()
        .map(|metrics| {
            (
                metrics.repeats_used.to_string(),
                format!("{:.4}", metrics.mean_dr_loss),
                format!("{:.4}", metrics.dr_loss_ratio_to_best_baseline),
            )
        })
        .unwrap_or_else(|| ("0".into(), "NA".into(), "NA".into()));
    format!(
        "| {} | {:?} | {:.3} | {} | {} | {} | {} | {} | {} | {} |\n",
        candidate.spec.dag,
        candidate.spec.learner,
        candidate.spec.second_stage_ridge,
        repeats,
        loss,
        ratio,
        candidate.finalist,
        candidate.eligible,
        candidate.state,
        candidate.reasons.join("; ")
    )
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
fn validate_skipped_robustness(skipped: &RobustnessSkipped, completion: &Completion) -> Result<()> {
    if skipped.schema_version != "3.0"
        || skipped.status != "skipped_no_eligible_finalists"
        || skipped.placebo_model_fits != 0
        || skipped.reason.is_empty()
        || skipped.holdout_opened
        || skipped.production_authorized
        || completion.placebo_model_fits != 0
    {
        bail!("robustness_skipped.json o placebos no son coherentes");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use tempfile::TempDir;

    fn completion_for_test() -> Completion {
        Completion {
            status: "completed_no_new_admissible_structures".into(),
            finished_at: "2026-11-18T00:00:00.000Z".into(),
            structure_hypothesis_count: 3,
            selected_structure_count: 0,
            candidate_count: 0,
            evaluated_candidate_count: 0,
            finalist_count: 0,
            eligible_finalist_count: 0,
            placebo_model_fits: 0,
            validation_opened: false,
            holdout_opened: false,
            ledger_created: false,
            production_authorized: false,
            official_unchanged_by_workflow: true,
            human_evaluation_in_execution: false,
            confirmation_limit: confirmation_limit(),
        }
    }

    #[test]
    fn execution_false_detiene_run_y_preflight_sin_crear_la_corrida() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("protocol.toml");
        let loaded = Config::load(&path).unwrap();
        assert!(!loaded.config.execution_authorized);
        let run_dir = loaded.output_root.join(&loaded.config.protocol_id);
        let existed_before = run_dir.exists();

        let preflight_error = preflight(&loaded).unwrap_err();
        let run_error = run(&loaded).unwrap_err();

        assert!(
            preflight_error
                .to_string()
                .contains("execution_authorized=false")
        );
        assert!(run_error.to_string().contains("execution_authorized=false"));
        assert_eq!(run_dir.exists(), existed_before);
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
        for name in ["discovery.json", "completion.json", MANIFEST_NAME] {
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
        assert!(bytes.ends_with(b"\n"));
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
    fn rama_sin_estructuras_exige_cero_cate_placebos_y_validation() {
        let completion = completion_for_test();
        validate_no_structure_completion(&completion).unwrap();
        let mut invalid = completion_for_test();
        invalid.validation_opened = true;
        assert!(validate_no_structure_completion(&invalid).is_err());
        let mut invalid = completion_for_test();
        invalid.placebo_model_fits = 1;
        assert!(validate_no_structure_completion(&invalid).is_err());
        let mut invalid = completion_for_test();
        invalid.candidate_count = 1;
        assert!(validate_no_structure_completion(&invalid).is_err());
    }

    #[test]
    fn rama_sin_elegibles_no_admite_placebos_ni_holdout() {
        let skipped = RobustnessSkipped {
            schema_version: "3.0".into(),
            status: "skipped_no_eligible_finalists".into(),
            placebo_model_fits: 0,
            reason: "sin elegibles".into(),
            holdout_opened: false,
            production_authorized: false,
        };
        validate_skipped_robustness(&skipped, &completion_for_test()).unwrap();
        let mut invalid = RobustnessSkipped {
            placebo_model_fits: 1,
            ..skipped
        };
        assert!(validate_skipped_robustness(&invalid, &completion_for_test()).is_err());
        invalid.placebo_model_fits = 0;
        invalid.holdout_opened = true;
        assert!(validate_skipped_robustness(&invalid, &completion_for_test()).is_err());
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
        git(&["config", "user.email", "v2-tests@example.invalid"]);
        git(&["config", "user.name", "v2 tests"]);
        fs::write(temp.path().join("tracked.txt"), b"original\n").unwrap();
        git(&["add", "tracked.txt"]);
        git(&["commit", "-q", "-m", "initial"]);
        fs::write(temp.path().join("untracked-forbidden.bin"), b"first").unwrap();

        let first = official_snapshot_at(temp.path()).unwrap();
        fs::write(temp.path().join("untracked-forbidden.bin"), b"second").unwrap();
        let second = official_snapshot_at(temp.path()).unwrap();
        assert_eq!(first, second);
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
        let v2 = v2_source_hashes(&loaded.lab_root).unwrap();
        let v1 = v1_source_hashes(&loaded.parent_lab_root).unwrap();
        for required in [
            "src/workflow.rs",
            "src/main.rs",
            "Cargo.toml",
            "Cargo.lock",
            "protocol.toml",
            "PLAN.md",
            "README.md",
            "docs/PROTOCOLO_DESCUBRIMIENTO_V2.md",
        ] {
            assert!(v2.contains_key(required), "falta {required}");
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
            assert!(
                validate_development_evidence(&invalid, &train).is_err(),
                "aceptó particiones duplicadas o incompletas"
            );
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
                "train": {
                    "file": "observed_train.csv",
                    "file_sha256": sha256_bytes(train_csv),
                    "n_rows": 4,
                },
                "validation": {
                    "file": "observed_validation.csv",
                    "file_sha256": sha256_bytes(validation_csv),
                    "n_rows": 2,
                },
                "test": {
                    "file": "observed_test.csv",
                    "file_sha256": "0".repeat(64),
                    "n_rows": 1,
                },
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
        let error = load_development(&loaded, &loaded.base, &train).unwrap_err();
        assert!(
            error.to_string().contains("train distinto"),
            "error inesperado: {error:#}"
        );
    }
}
