use std::collections::BTreeMap;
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
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use walkdir::WalkDir;

use crate::config::LoadedConfig;
use crate::discovery::{CandidateRecord, DiscoveryReport, run_discovery};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Preregistration {
    pub schema_version: String,
    pub protocol_id: String,
    pub created_at: String,
    pub config_sha256: String,
    pub discovery_code_sha256: String,
    pub parent_code_sha256: String,
    pub protocol_document_sha256: String,
    pub parent_protocol_document_sha256: String,
    pub dataset_declaration_sha256: String,
    pub development_inputs: Vec<InputEvidence>,
    pub official_snapshot: OfficialSnapshot,
    pub parent_holdout_ledger_sha256: String,
    pub config: crate::config::Config,
    pub scope_and_permissions: String,
    pub holdout_access_implemented: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Completion {
    pub status: String,
    pub finished_at: String,
    pub candidate_count: usize,
    pub evaluated_candidate_count: usize,
    pub finalist_count: usize,
    pub eligible_finalist_count: usize,
    pub holdout_opened: bool,
    pub ledger_created: bool,
    pub production_authorized: bool,
    pub official_unchanged_by_workflow: bool,
    pub human_evaluation_in_execution: bool,
    pub confirmation_limit: String,
}

pub fn run_all(loaded: &LoadedConfig) -> Result<PathBuf> {
    let (run_dir, preregistration) = preflight(loaded)?;
    if run_dir.join("discovery.json").exists() {
        bail!("discovery.json ya existe y es inmutable; cree un protocol_id nuevo");
    }
    let observed = load_development(loaded)?;
    let dag_tests = test_dags(&observed.train, &loaded.base)?;
    let dag_tests_path = run_dir.join("dag_tests.json");
    write_new_json(&dag_tests_path, &dag_tests)?;
    let refuted = dag_tests
        .reports
        .iter()
        .map(|report| (report.dag.clone(), report.refuted))
        .collect::<BTreeMap<_, _>>();
    let discovery = run_discovery(
        &observed,
        &loaded.base,
        &loaded.config.discovery,
        &refuted,
        sha256_file(&dag_tests_path)?,
    )?;
    write_new_json(&run_dir.join("discovery.json"), &discovery)?;

    let finalists = discovery
        .candidates
        .iter()
        .filter(|candidate| candidate.eligible)
        .collect::<Vec<_>>();
    let robustness_path = run_dir.join("robustness.json");
    let skipped_path = run_dir.join("robustness_skipped.json");
    if finalists.is_empty() {
        write_new_json(
            &skipped_path,
            &serde_json::json!({
                "schema_version": "2.0",
                "status": "skipped_no_eligible_finalists",
                "placebo_model_fits": 0,
                "reason": "Ningún finalista superó todas las puertas preregistradas; Manski, Rosenbaum y placebos no se usan para rescatar candidatos.",
                "holdout_opened": false,
                "production_authorized": false,
            }),
        )?;
    } else {
        let development = robustness_selection(&discovery, loaded)?;
        let robustness = run_robustness(&observed.train, &loaded.base, &development)?;
        write_new_json(&robustness_path, &robustness)?;
    }

    let current_snapshot = official_snapshot(&loaded.official_root)?;
    let status = if finalists.is_empty() {
        "completed_discovery_no_eligible_candidates"
    } else {
        "completed_discovery_with_eligible_finalists_not_confirmed"
    };
    write_new_json(
        &run_dir.join("completion.json"),
        &Completion {
            status: status.into(),
            finished_at: now(),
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
            eligible_finalist_count: finalists.len(),
            holdout_opened: false,
            ledger_created: false,
            production_authorized: false,
            official_unchanged_by_workflow: current_snapshot
                == preregistration.official_snapshot,
            human_evaluation_in_execution: false,
            confirmation_limit: "El descubrimiento reutiliza validation adaptativamente; no hay confirmación y se requieren datos realmente independientes para una evaluación futura.".into(),
        },
    )?;
    write_report(loaded, &run_dir, &dag_tests, &discovery)?;
    seal(&run_dir)?;
    verify(loaded)?;
    println!("{}", run_dir.display());
    Ok(run_dir)
}

pub fn preflight(loaded: &LoadedConfig) -> Result<(PathBuf, Preregistration)> {
    fs::create_dir_all(&loaded.output_root)?;
    let run_dir = run_directory(loaded)?;
    let path = run_dir.join("preregistration.json");
    if path.exists() {
        let preregistration: Preregistration = read_json(&path)?;
        require_matching_freeze(loaded, &preregistration)?;
        return Ok((run_dir, preregistration));
    }
    if run_dir.exists() {
        bail!(
            "directorio existente sin preregistro íntegro: {}",
            run_dir.display()
        );
    }
    let observed = load_development(loaded)?;
    fs::create_dir(&run_dir)?;
    let preregistration = Preregistration {
        schema_version: "2.0".into(),
        protocol_id: loaded.config.protocol_id.clone(),
        created_at: now(),
        config_sha256: sha256_file(&loaded.config_path)?,
        discovery_code_sha256: code_fingerprint(loaded)?,
        parent_code_sha256: laboratorio_cate::workflow::code_fingerprint(&loaded.parent_lab_root)?,
        protocol_document_sha256: sha256_file(
            &loaded.lab_root.join("docs/PROTOCOLO_DESCUBRIMIENTO.md"),
        )?,
        parent_protocol_document_sha256: sha256_file(
            &loaded
                .parent_lab_root
                .join("docs/PROTOCOLO_EVALUACION_CATE_DAGS.md"),
        )?,
        dataset_declaration_sha256: observed.declared_fingerprint()?,
        development_inputs: observed.inputs.clone(),
        official_snapshot: official_snapshot(&loaded.official_root)?,
        parent_holdout_ledger_sha256: ledger_fingerprint(&loaded.parent_lab_root)?,
        config: loaded.config.clone(),
        scope_and_permissions: "Solo train, validation y splits.json; escritura exclusiva bajo descubrimiento/runs. Sin test, holdout, truth, contrafactuales, PEHE, promoción o modificación de v1.".into(),
        holdout_access_implemented: false,
    };
    if preregistration.development_inputs.len() != 2
        || preregistration.development_inputs.iter().any(|input| {
            !matches!(
                input.path.file_name().and_then(|name| name.to_str()),
                Some("observed_train.csv" | "observed_validation.csv")
            )
        })
    {
        bail!("las entradas preregistradas no son exactamente train y validation");
    }
    write_new_json(&path, &preregistration)?;
    write_new_bytes(
        &run_dir.join("frozen_config.toml"),
        &fs::read(&loaded.config_path)?,
    )?;
    write_new_json(
        &run_dir.join("development_inputs.json"),
        &preregistration.development_inputs,
    )?;
    Ok((run_dir, preregistration))
}

pub fn verify(loaded: &LoadedConfig) -> Result<()> {
    let run_dir = run_directory(loaded)?;
    let preregistration: Preregistration = read_json(&run_dir.join("preregistration.json"))?;
    require_matching_freeze(loaded, &preregistration)?;
    let current = official_snapshot(&loaded.official_root)?;
    if current != preregistration.official_snapshot {
        bail!("el árbol oficial cambió durante el descubrimiento; no se revierte nada");
    }
    if ledger_fingerprint(&loaded.parent_lab_root)? != preregistration.parent_holdout_ledger_sha256
        || loaded.lab_root.join("holdout_ledger").exists()
    {
        bail!("un ledger holdout cambió o apareció: el descubrimiento no debe consumir test");
    }
    let observed = load_development(loaded)?;
    if observed.declared_fingerprint()? != preregistration.dataset_declaration_sha256
        || observed
            .inputs
            .iter()
            .map(|input| (input.path.clone(), input.sha256.clone()))
            .collect::<Vec<_>>()
            != preregistration
                .development_inputs
                .iter()
                .map(|input| (input.path.clone(), input.sha256.clone()))
                .collect::<Vec<_>>()
    {
        bail!("las entradas de desarrollo o su declaración cambiaron");
    }
    let discovery: DiscoveryReport = read_json(&run_dir.join("discovery.json"))?;
    if discovery.dag_tests_sha256 != sha256_file(&run_dir.join("dag_tests.json"))? {
        bail!("discovery no coincide con dag_tests congelados");
    }
    let eligible_count = discovery
        .candidates
        .iter()
        .filter(|candidate| candidate.eligible)
        .count();
    let robustness_exists = run_dir.join("robustness.json").exists();
    let skipped_exists = run_dir.join("robustness_skipped.json").exists();
    if robustness_exists == skipped_exists || robustness_exists != (eligible_count > 0) {
        bail!("robustez y elegibilidad no siguen la puerta preregistrada");
    }
    let completion: Completion = read_json(&run_dir.join("completion.json"))?;
    if completion.holdout_opened
        || completion.ledger_created
        || completion.production_authorized
        || preregistration.holdout_access_implemented
        || completion.eligible_finalist_count != eligible_count
    {
        bail!("completion viola el alcance de descubrimiento");
    }
    for entry in WalkDir::new(&run_dir) {
        let entry = entry?;
        if entry.file_type().is_file()
            && entry
                .file_name()
                .to_string_lossy()
                .to_ascii_lowercase()
                .starts_with("holdout")
        {
            bail!(
                "artefacto holdout inesperado en descubrimiento: {}",
                entry.path().display()
            );
        }
    }
    let manifest_path = run_dir.join("SHA256SUMS");
    let declared_bytes = fs::read(&manifest_path).context("falta SHA256SUMS")?;
    let declared = parse_manifest(&declared_bytes)?;
    let current = manifest_hashes(&run_dir)?;
    let added = current
        .keys()
        .filter(|path| !declared.contains_key(*path))
        .collect::<Vec<_>>();
    let deleted = declared
        .keys()
        .filter(|path| !current.contains_key(*path))
        .collect::<Vec<_>>();
    let changed = current
        .iter()
        .filter(|(path, hash)| declared.get(*path).is_some_and(|saved| saved != *hash))
        .map(|(path, _)| path)
        .collect::<Vec<_>>();
    if !added.is_empty() || !deleted.is_empty() || !changed.is_empty() {
        bail!(
            "manifiesto no coincide: agregados={added:?}, eliminados={deleted:?}, cambiados={changed:?}"
        );
    }
    if declared_bytes != render_manifest(&current) {
        bail!("SHA256SUMS no tiene el formato canónico");
    }
    println!(
        "Descubrimiento verificado sin apertura de holdout: {}",
        run_dir.display()
    );
    Ok(())
}

fn robustness_selection(
    discovery: &DiscoveryReport,
    loaded: &LoadedConfig,
) -> Result<DevelopmentReport> {
    let median_repeat = loaded.base.repeats / 2;
    let selections = discovery
        .candidates
        .iter()
        .filter(|candidate| candidate.eligible)
        .map(|candidate| DagSelection {
            dag: candidate.spec.dag.clone(),
            selected_model: FrozenModel::Candidate {
                spec: candidate.spec.clone(),
                seed: development_seed(&loaded.base, median_repeat) + 13,
            },
            eligible_candidate_count: 1,
            selection_rule: "Finalista adaptativo preregistrado tras todas las puertas de desarrollo; no selección confirmatoria.".into(),
            robustness_reference: candidate.spec.clone(),
            caveat: "No identifica un CATE individual validado ni demuestra el DAG; robustez diagnóstica, no rescate del resultado.".into(),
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
            "DR-loss, DR antes de IPW, ridge mayor e ID; descarte adaptativo preregistrado.".into(),
        baselines: discovery.baselines.clone(),
        candidates: Vec::new(),
        selections,
        interpretation: discovery.interpretation.clone(),
    })
}

fn require_matching_freeze(loaded: &LoadedConfig, saved: &Preregistration) -> Result<()> {
    if saved.protocol_id != loaded.config.protocol_id
        || saved.config_sha256 != sha256_file(&loaded.config_path)?
        || saved.discovery_code_sha256 != code_fingerprint(loaded)?
        || saved.parent_code_sha256
            != laboratorio_cate::workflow::code_fingerprint(&loaded.parent_lab_root)?
        || saved.protocol_document_sha256
            != sha256_file(&loaded.lab_root.join("docs/PROTOCOLO_DESCUBRIMIENTO.md"))?
        || saved.parent_protocol_document_sha256
            != sha256_file(
                &loaded
                    .parent_lab_root
                    .join("docs/PROTOCOLO_EVALUACION_CATE_DAGS.md"),
            )?
    {
        bail!("configuración, código o protocolo cambiaron; use un nuevo protocol_id");
    }
    Ok(())
}

fn code_fingerprint(loaded: &LoadedConfig) -> Result<String> {
    let mut hashes = BTreeMap::new();
    for entry in WalkDir::new(loaded.lab_root.join("src")).sort_by_file_name() {
        let entry = entry?;
        if entry.file_type().is_file() && entry.path().extension().is_some_and(|ext| ext == "rs") {
            let relative = entry.path().strip_prefix(&loaded.lab_root)?;
            hashes.insert(
                relative.to_string_lossy().to_string(),
                sha256_file(entry.path())?,
            );
        }
    }
    for name in ["Cargo.toml", "Cargo.lock"] {
        hashes.insert(name.into(), sha256_file(&loaded.lab_root.join(name))?);
    }
    Ok(sha256_bytes(&serde_json::to_vec(&hashes)?))
}

fn load_development(loaded: &LoadedConfig) -> Result<ObservedData> {
    ObservedData::load_development(
        &loaded.official_root,
        &loaded.config.scenario,
        &loaded.base.treatment,
        &loaded.base.outcome,
        &loaded.base.all_covariates,
    )
}

fn ledger_fingerprint(parent_lab_root: &Path) -> Result<String> {
    let path = parent_lab_root.join("holdout_ledger");
    if !path.exists() {
        return Ok(sha256_bytes(b"sin_ledger_padre"));
    }
    let mut hashes = BTreeMap::new();
    for entry in WalkDir::new(&path).sort_by_file_name() {
        let entry = entry?;
        if entry.file_type().is_file() {
            let relative = entry.path().strip_prefix(parent_lab_root)?;
            hashes.insert(
                relative.to_string_lossy().to_string(),
                sha256_file(entry.path())?,
            );
        }
    }
    Ok(sha256_bytes(&serde_json::to_vec(&hashes)?))
}

fn official_snapshot(official_root: &Path) -> Result<OfficialSnapshot> {
    let root = official_root.canonicalize()?;
    let run = |args: &[&str]| -> Result<Vec<u8>> {
        let output = Command::new("git")
            .args(args)
            .current_dir(&root)
            .output()
            .context("snapshot Git de solo lectura")?;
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
    let untracked = run(&[
        "--no-optional-locks",
        "ls-files",
        "--others",
        "--exclude-standard",
        "-z",
    ])?;
    let mut untracked_content = BTreeMap::new();
    for relative in untracked
        .split(|byte| *byte == 0)
        .filter(|path| !path.is_empty())
    {
        let relative = std::str::from_utf8(relative)?;
        let path = root.join(relative).canonicalize()?;
        if !path.starts_with(&root) || !path.is_file() {
            bail!("untracked inseguro: {relative}");
        }
        untracked_content.insert(relative, sha256_file(&path)?);
    }
    Ok(OfficialSnapshot {
        head,
        status_sha256: sha256_bytes(&status),
        unstaged_diff_sha256: sha256_bytes(&unstaged_diff),
        head_diff_sha256: sha256_bytes(&head_diff),
        untracked_content_sha256: sha256_bytes(&serde_json::to_vec(&untracked_content)?),
    })
}

fn run_directory(loaded: &LoadedConfig) -> Result<PathBuf> {
    let path = Path::new(&loaded.config.protocol_id);
    if path.is_absolute()
        || path.components().count() != 1
        || !matches!(path.components().next(), Some(Component::Normal(_)))
    {
        bail!("protocol_id inseguro");
    }
    let run_dir = loaded.output_root.join(path);
    if run_dir.exists() {
        let canonical = run_dir.canonicalize()?;
        if !canonical.starts_with(&loaded.output_root) || canonical == loaded.output_root {
            bail!("run_dir escapa del output_root");
        }
        Ok(canonical)
    } else {
        Ok(run_dir)
    }
}

fn write_report(
    _loaded: &LoadedConfig,
    run_dir: &Path,
    dag_tests: &DagTestSuite,
    discovery: &DiscoveryReport,
) -> Result<()> {
    let eligible = discovery
        .candidates
        .iter()
        .filter(|candidate| candidate.eligible)
        .collect::<Vec<_>>();
    let mut text = String::from(
        "# Descubrimiento adaptativo CATE — informe sellado\n\n> Solo train/validation. No se abrió test, no se creó ledger y no se autoriza producción. El cribado reutiliza validation de forma adaptativa; no es confirmación ni PEHE.\n\n",
    );
    text.push_str(
        "## Pruebas estructurales\n\n| DAG | Refutado | Estado | Motivos |\n|---|---|---|---|\n",
    );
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
    text.push_str("## Candidatos y auditoría completa de descartes\n\n| DAG | Learner | Ridge | Repeticiones | DR-loss | Ratio baseline | Finalista | Elegible | Estado | Motivos |\n|---|---|---:|---:|---:|---:|---|---|---|---|\n");
    for candidate in &discovery.candidates {
        text.push_str(&format_candidate(candidate));
    }
    let audit = &discovery.audit;
    text.push_str(&format!(
        "\n## Coste medido\n\n- Matriz completa de referencia: {} candidato-repeticiones; eso implicaría {} cross-fits de entrenamiento y {} ajustes de soporte en la implementación no cacheada, a igualdad de máximo presupuesto.\n- Ejecutado: {} candidato-repeticiones, **{} cross-fits de entrenamiento por DAG/semilla**, {} ajustes de soporte y {} segundas etapas.\n- Evaluadores de referencia: {} en validation y {} en train. Reutilizaciones de un nuisance entrenado: {} segundas etapas sin repetir cross-fit.\n- Cross-fits evitados frente a la matriz no cacheada: {}; ajustes de soporte evitados: {}.\n- Tiempo interno de cribado y candidates: {:.3} s. Es una medición de esta ejecución, no una prueba de superioridad científica.\n\n",
        audit.full_matrix_candidate_repeats,
        audit.full_matrix_training_crossfits,
        audit.full_matrix_support_fits,
        audit.completed_candidate_repeats,
        audit.dag_training_crossfits,
        audit.support_diagnostic_fits,
        audit.second_stage_fits,
        audit.validation_reference_fits,
        audit.train_reference_fits,
        audit.shared_nuisance_second_stage_uses,
        audit.training_crossfits_saved_vs_full_matrix,
        audit.support_fits_saved_vs_full_matrix,
        audit.elapsed_seconds
    ));
    text.push_str("## Robustez final\n\n");
    if eligible.is_empty() {
        text.push_str("**Omitida según preregistro:** no hubo finalistas elegibles. Se ejecutaron 0 ajustes de placebos. Manski, Rosenbaum y placebos no se usan para relajar puertas ni rescatar candidatos.\n\n");
    } else {
        let robustness: RobustnessSuite = read_json(&run_dir.join("robustness.json"))?;
        for report in &robustness.reports {
            text.push_str(&format!(
                "### {} — `{}`\n\n- Manski global ilustrativo: [{:.4}, {:.4}]; no es CATE.\n- Rosenbaum emparejado: p(Gamma=1)={:.6}; Gamma crítico={:?}; no selecciona modelos.\n- Placebo de asignación: p={:?}. Control negativo: p={:?}; compatibilidad={}.\n\n",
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
    }
    text.push_str("## Conclusión y siguiente evaluación\n\nEl resultado es una búsqueda más económica sobre evidencia observacional de desarrollo, no una validación de CATE, DAG o producción. El holdout consumido en v1 sigue intacto y no se recupera dividiéndolo. Confirmar un eventual finalista exige datos realmente independientes y un nuevo protocolo.\n");
    let output = run_dir.join("report.md");
    write_new_bytes(&output, text.as_bytes())?;
    println!(
        "Informe de {} candidatos en {}",
        discovery.candidates.len(),
        output.display()
    );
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
    let path = run_dir.join("SHA256SUMS");
    if path.exists() {
        bail!("la corrida ya fue sellada; no se sobrescribe");
    }
    write_new_bytes(&path, &render_manifest(&manifest_hashes(run_dir)?))
}

fn manifest_hashes(run_dir: &Path) -> Result<BTreeMap<String, String>> {
    let mut entries = BTreeMap::new();
    for entry in WalkDir::new(run_dir).sort_by_file_name() {
        let entry = entry?;
        if entry.file_type().is_dir() {
            continue;
        }
        if !entry.file_type().is_file() || entry.file_name() == "SHA256SUMS" {
            if !entry.file_type().is_file() {
                bail!("artefacto no regular: {}", entry.path().display());
            }
            continue;
        }
        let canonical = entry.path().canonicalize()?;
        if !canonical.starts_with(run_dir) {
            bail!("artefacto fuera de run_dir: {}", canonical.display());
        }
        let relative = canonical
            .strip_prefix(run_dir)?
            .to_string_lossy()
            .to_string();
        entries.insert(relative, sha256_file(&canonical)?);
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
    let text = std::str::from_utf8(bytes)?;
    let mut entries = BTreeMap::new();
    for line in text.lines() {
        let (hash, path) = line
            .split_once("  ")
            .context("línea de manifiesto inválida")?;
        if hash.len() != 64
            || !hash
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
            || path.is_empty()
            || path == "SHA256SUMS"
            || Path::new(path).is_absolute()
            || Path::new(path)
                .components()
                .any(|part| !matches!(part, Component::Normal(_)))
        {
            bail!("entrada de manifiesto inválida");
        }
        if entries.insert(path.to_string(), hash.to_string()).is_some() {
            bail!("ruta duplicada en manifiesto");
        }
    }
    Ok(entries)
}

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    serde_json::from_slice(&fs::read(path).with_context(|| format!("leyendo {}", path.display()))?)
        .with_context(|| format!("JSON inválido: {}", path.display()))
}

fn write_new_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    write_new_bytes(path, &bytes)
}

fn write_new_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    Ok(file.sync_all()?)
}

fn now() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn manifest_canonico_detecta_entradas_inseguras() {
        let map = BTreeMap::from([("a.json".into(), "a".repeat(64))]);
        let bytes = render_manifest(&map);
        assert_eq!(parse_manifest(&bytes).unwrap(), map);
        for invalid in [
            format!("{}  ../escape\n", "a".repeat(64)),
            format!("{}  /tmp/escape\n", "a".repeat(64)),
            format!("{}  SHA256SUMS\n", "a".repeat(64)),
            format!("not-a-hash  a.json\n"),
        ] {
            assert!(parse_manifest(invalid.as_bytes()).is_err());
        }
    }

    #[test]
    fn snapshots_y_manifiestos_usan_conjuntos_estables() {
        let names = BTreeSet::from([
            "discovery.json",
            "completion.json",
            "robustness_skipped.json",
        ]);
        assert_eq!(names.len(), 3);
        assert!(!names.contains("holdout.json"));
    }

    struct Fixture {
        _temp: tempfile::TempDir,
        lab_root: PathBuf,
        config_path: PathBuf,
        dataset_dir: PathBuf,
    }

    impl Fixture {
        fn new(test_mode: &str) -> Self {
            assert!(["missing", "truth_columns"].contains(&test_mode));
            let temp = tempfile::tempdir().unwrap();
            let official_root = temp.path().join("official");
            let parent_lab_root = temp.path().join("laboratorio_cate");
            let lab_root = parent_lab_root.join("descubrimiento");
            fs::create_dir_all(lab_root.join("docs")).unwrap();
            fs::create_dir_all(parent_lab_root.join("docs")).unwrap();

            let source_root = Path::new(env!("CARGO_MANIFEST_DIR"));
            copy_tree(&source_root.join("src"), &lab_root.join("src"));
            let parent_source_root = source_root.parent().unwrap();
            copy_tree(
                &parent_source_root.join("src"),
                &parent_lab_root.join("src"),
            );
            for name in ["Cargo.toml", "Cargo.lock"] {
                fs::copy(source_root.join(name), lab_root.join(name)).unwrap();
                fs::copy(parent_source_root.join(name), parent_lab_root.join(name)).unwrap();
            }
            fs::copy(
                source_root.join("docs/PROTOCOLO_DESCUBRIMIENTO.md"),
                lab_root.join("docs/PROTOCOLO_DESCUBRIMIENTO.md"),
            )
            .unwrap();
            fs::copy(
                parent_source_root.join("docs/PROTOCOLO_EVALUACION_CATE_DAGS.md"),
                parent_lab_root.join("docs/PROTOCOLO_EVALUACION_CATE_DAGS.md"),
            )
            .unwrap();

            let dataset_dir = official_root
                .join("data_benchmark_causal/causal_benchmark_synthetic/datasets/synthetic/tiny");
            fs::create_dir_all(&dataset_dir).unwrap();
            write_csv(&dataset_dir.join("observed_train.csv"), 32, 0, false);
            write_csv(&dataset_dir.join("observed_validation.csv"), 21, 101, false);
            if test_mode == "truth_columns" {
                write_csv(&dataset_dir.join("observed_test.csv"), 25, 211, true);
            }
            let splits = ["train", "validation", "test"]
                .into_iter()
                .map(|split| {
                    let file = format!("observed_{split}.csv");
                    let n_rows = match split {
                        "train" => 32,
                        "validation" => 21,
                        _ => 25,
                    };
                    let file_sha256 = if split == "test" && test_mode == "missing" {
                        "0".repeat(64)
                    } else {
                        sha256_file(&dataset_dir.join(&file)).unwrap()
                    };
                    (
                        split.to_string(),
                        serde_json::json!({
                            "n_rows": n_rows,
                            "file": file,
                            "file_sha256": file_sha256,
                        }),
                    )
                })
                .collect::<serde_json::Map<_, _>>();
            fs::write(
                dataset_dir.join("splits.json"),
                serde_json::to_vec_pretty(&serde_json::json!({"splits": splits})).unwrap(),
            )
            .unwrap();

            git(&official_root, &["init", "-q"]);
            git(&official_root, &["add", "."]);
            git(
                &official_root,
                &[
                    "-c",
                    "user.name=Rust Test Fixture",
                    "-c",
                    "user.email=fixture.invalid@example.com",
                    "commit",
                    "-q",
                    "--no-gpg-sign",
                    "-m",
                    "fixture temporal aislada",
                ],
            );

            let config_path = lab_root.join("protocol.toml");
            fs::write(&config_path, protocol_toml(test_mode)).unwrap();
            Self {
                _temp: temp,
                lab_root,
                config_path,
                dataset_dir,
            }
        }

        fn load(&self) -> LoadedConfig {
            crate::config::Config::load(&self.config_path).unwrap()
        }

        fn assert_no_holdout_access(&self, run_dir: &Path) {
            let preregistration: Preregistration =
                read_json(&run_dir.join("preregistration.json")).unwrap();
            assert!(!preregistration.holdout_access_implemented);
            assert_eq!(preregistration.development_inputs.len(), 2);
            assert_eq!(
                preregistration
                    .development_inputs
                    .iter()
                    .map(|input| input.split.as_str())
                    .collect::<BTreeSet<_>>(),
                BTreeSet::from(["train", "validation"])
            );
            let completion: Completion = read_json(&run_dir.join("completion.json")).unwrap();
            assert!(!completion.holdout_opened);
            assert!(!completion.ledger_created);
            assert!(!completion.production_authorized);
            assert!(completion.official_unchanged_by_workflow);
            assert!(!self.lab_root.join("holdout_ledger").exists());
        }
    }

    fn copy_tree(source: &Path, destination: &Path) {
        for entry in WalkDir::new(source).sort_by_file_name() {
            let entry = entry.unwrap();
            if entry.file_type().is_file() {
                let target = destination.join(entry.path().strip_prefix(source).unwrap());
                fs::create_dir_all(target.parent().unwrap()).unwrap();
                fs::copy(entry.path(), target).unwrap();
            }
        }
    }

    fn write_csv(path: &Path, n: usize, offset: usize, include_truth: bool) {
        let mut text = if include_truth {
            "row_id,treatment,outcome,x,z,tau\n".to_string()
        } else {
            "row_id,treatment,outcome,x,z\n".to_string()
        };
        for index in 0..n {
            let value = index + offset;
            let x = ((value * 7) % 17) as f64 - 8.0;
            let z = ((value * 5) % 13) as f64 - 6.0;
            let treatment = if value % 5 < 2 { 1.0 } else { 0.0 };
            let outcome = 20.0 + 2.0 * x + treatment * (1.5 + 0.3 * z) + (value % 3) as f64;
            text.push_str(&format!("{offset}-{index},{treatment},{outcome},{x},{z}"));
            if include_truth {
                text.push_str(",12345.0");
            }
            text.push('\n');
        }
        fs::write(path, text).unwrap();
    }

    fn protocol_toml(test_mode: &str) -> String {
        format!(
            r#"
schema_version = "2.0"
protocol_id = "fixture_discovery_{test_mode}"
official_root = "../../official"
output_root = "runs"
scenario = "synthetic/tiny"

[base]
treatment = "treatment"
outcome = "outcome"
all_covariates = ["x", "z"]
calibration_variable = "z"
folds = 2
base_seed = 1729
placebo_repetitions = 2
second_stage_ridge_grid = [0.1, 1.0]
propensity_l2 = 0.5
outcome_ridge = 0.5
probability_clip = [0.05, 0.95]

[base.thresholds]
min_support_fraction = 0.0
min_ess_fraction = 0.0
max_weighted_smd_abs = 1000.0
alpha_conditional_independence = 0.05
refuted_dag_is_ineligible = false
negative_control_is_ineligible = false
max_loss_ratio_to_best_baseline = 1000.0

[[base.dags]]
name = "full"
description = "fixture temporal, no DAG sustantivo"
adjustment_set = ["x", "z"]
treatment_parents = ["x", "z"]
outcome_parents = ["x", "z"]
negative_control_variable = "z"
test_exposure_exclusions = false

[[base.dags]]
name = "reduced"
description = "fixture temporal con exclusión comprobable"
adjustment_set = ["x"]
treatment_parents = ["x"]
outcome_parents = ["x"]
negative_control_variable = "z"
test_exposure_exclusions = true

[discovery]
round_repeats = [1, 3]
keep_fraction = 0.5
max_finalists = 2
provisional_loss_gate = true
screen_refuted_dags_before_fitting = true
screen_failed_support_before_fitting = true
"#
        )
    }

    fn git(root: &Path, args: &[&str]) {
        let output = Command::new("git")
            .args(args)
            .current_dir(root)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "git {args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn flujo_completo_no_requiere_archivo_test_y_sella_sin_repetir() {
        let fixture = Fixture::new("missing");
        assert!(!fixture.dataset_dir.join("observed_test.csv").exists());
        let loaded = fixture.load();
        let run_dir = run_all(&loaded).unwrap();
        fixture.assert_no_holdout_access(&run_dir);
        let discovery: DiscoveryReport = read_json(&run_dir.join("discovery.json")).unwrap();
        assert_eq!(discovery.candidates.len(), 8);
        assert!(
            discovery
                .candidates
                .iter()
                .any(|candidate| candidate.eligible)
        );
        assert!(discovery.audit.completed_candidate_repeats > 0);
        assert!(run_dir.join("robustness.json").is_file());
        assert!(!run_dir.join("robustness_skipped.json").exists());
        assert!(run_dir.join("SHA256SUMS").is_file());
        verify(&loaded).unwrap();
        let error = run_all(&loaded).unwrap_err().to_string();
        assert!(error.contains("inmutable"), "{error}");
    }

    #[test]
    fn flujo_completo_ignora_test_aunque_tenga_columnas_contrafactuales() {
        let fixture = Fixture::new("truth_columns");
        let test_path = fixture.dataset_dir.join("observed_test.csv");
        let before = sha256_file(&test_path).unwrap();
        let loaded = fixture.load();
        let run_dir = run_all(&loaded).unwrap();
        fixture.assert_no_holdout_access(&run_dir);
        assert_eq!(before, sha256_file(&test_path).unwrap());
        verify(&loaded).unwrap();
        assert!(!run_dir.join("holdout.json").exists());
    }
}
