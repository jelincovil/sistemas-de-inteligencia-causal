use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use chrono::{SecondsFormat, Utc};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use walkdir::WalkDir;

use crate::config::LoadedConfig;
use crate::dag::{DagTestSuite, test_dags};
use crate::dataset::{InputEvidence, ObservedData, sha256_bytes, sha256_file};
use crate::holdout::{HoldoutReport, PredictionRow, evaluate_once};
use crate::learners::{DagSelection, DevelopmentReport, run_development};
use crate::robustness::{RobustnessSuite, run_robustness};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OfficialSnapshot {
    pub head: String,
    pub status_sha256: String,
    pub unstaged_diff_sha256: String,
    pub head_diff_sha256: String,
    pub untracked_content_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct DevelopmentFreeze {
    pub schema_version: String,
    pub development_sha256: String,
    pub dag_tests_sha256: String,
    pub selections_sha256: String,
    pub code_sha256: String,
    pub config_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct RobustnessFreeze {
    pub schema_version: String,
    pub development_freeze_sha256: String,
    pub robustness_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Preregistration {
    pub schema_version: String,
    pub protocol_id: String,
    pub created_at: String,
    pub run_id: String,
    pub config_sha256: String,
    pub code_sha256: String,
    pub dataset_declaration_sha256: String,
    pub protocol_document_sha256: String,
    pub config: crate::config::Config,
    pub development_inputs: Vec<InputEvidence>,
    pub official_snapshot: OfficialSnapshot,
    pub test_access: String,
    pub outputs_and_permissions: String,
    pub no_truth_or_counterfactual: bool,
    pub no_automatic_official_promotion: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HoldoutAccess {
    pub schema_version: String,
    pub opened_at: String,
    pub test_identity_sha256: String,
    pub dataset_declaration_sha256: String,
    pub preregistration_sha256: String,
    pub development_sha256: String,
    pub development_freeze_sha256: String,
    pub robustness_sha256: String,
    pub robustness_freeze_sha256: String,
    pub selections_sha256: String,
    pub selections: Vec<DagSelection>,
    pub state: String,
    pub irreversible_rule: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Completion {
    pub status: String,
    pub finished_at: String,
    pub test_was_opened: bool,
    pub official_unchanged_by_workflow: bool,
    pub official_snapshot_after: OfficialSnapshot,
    pub human_evaluation_in_execution: bool,
    pub production_authorized: bool,
    pub outputs: String,
}

pub fn run_all(loaded: &LoadedConfig) -> Result<PathBuf> {
    let (run_dir, preregistration) = preflight(loaded)?;
    let context = || format!("corrida preregistrada {}", run_dir.display());
    develop(loaded).with_context(context)?;
    robustness(loaded).with_context(context)?;
    if !loaded.config.development_only {
        finalize(loaded).with_context(context)?;
    }
    report(loaded).with_context(context)?;
    seal(loaded).with_context(context)?;
    verify(loaded).with_context(context)?;
    println!("{}", run_dir.display());
    drop(preregistration);
    Ok(run_dir)
}

pub fn preflight(loaded: &LoadedConfig) -> Result<(PathBuf, Preregistration)> {
    let observed = ObservedData::load_development(
        &loaded.official_root,
        &loaded.config.scenario,
        &loaded.config.treatment,
        &loaded.config.outcome,
        &loaded.config.all_covariates,
    )?;
    fs::create_dir_all(&loaded.output_root)?;
    let run_dir = run_directory(loaded)?;
    let preregistration_path = run_dir.join("preregistration.json");
    if preregistration_path.exists() {
        let existing: Preregistration = read_json(&preregistration_path)?;
        require_matching_freeze(loaded, &existing)?;
        return Ok((run_dir, existing));
    }
    if run_dir.exists() {
        bail!(
            "el directorio de corrida existe sin preregistro íntegro: {}",
            run_dir.display()
        );
    }
    // Creación exclusiva de la corrida: nunca se sobrescribe una matriz previa.
    fs::create_dir(&run_dir)?;
    let snapshot = official_snapshot(&loaded.official_root)?;
    let code_sha256 = code_fingerprint(&loaded.lab_root)?;
    let preregistration = Preregistration {
        schema_version: "1.0".into(),
        protocol_id: loaded.config.protocol_id.clone(),
        created_at: now(),
        run_id: loaded.config.protocol_id.clone(),
        config_sha256: config_fingerprint(loaded)?,
        code_sha256,
        dataset_declaration_sha256: observed.declared_fingerprint()?,
        protocol_document_sha256: sha256_file(
            &loaded.lab_root.join("docs/PROTOCOLO_EVALUACION_CATE_DAGS.md"),
        )?,
        config: loaded.config.clone(),
        development_inputs: observed.inputs.clone(),
        official_snapshot: snapshot,
        test_access: "observed_test no se lee en preflight/develop/robustness; única apertura tras ledger atómico y selections congeladas".into(),
        outputs_and_permissions: "Escritura exclusivamente bajo laboratorio_cate/runs; oficial, datos observados, artifacts, evidencia y champion en modo read-only; sin llamadas a make demo/evidencia ni promoción".into(),
        no_truth_or_counterfactual: true,
        no_automatic_official_promotion: true,
    };
    write_new_json(&preregistration_path, &preregistration)?;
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

pub fn develop(loaded: &LoadedConfig) -> Result<()> {
    let (run_dir, _) = preflight(loaded)?;
    let development_path = run_dir.join("development.json");
    if development_path.exists() {
        bail!(
            "development ya existe y es inmutable: {}",
            development_path.display()
        );
    }
    let observed = load_development(loaded)?;
    let dag_suite = test_dags(&observed.train, &loaded.config)?;
    write_new_json(&run_dir.join("dag_tests.json"), &dag_suite)?;
    let refuted = dag_suite
        .reports
        .iter()
        .map(|report| (report.dag.clone(), report.refuted))
        .collect::<BTreeMap<_, _>>();
    let development = run_development(&observed, &loaded.config, &refuted)?;
    write_new_json(&development_path, &development)?;
    let freeze = expected_development_freeze(loaded, &run_dir, &development)?;
    write_new_json(&run_dir.join("development.freeze.json"), &freeze)?;
    println!("Desarrollo guardado en {}", development_path.display());
    Ok(())
}

pub fn robustness(loaded: &LoadedConfig) -> Result<()> {
    let (run_dir, _) = preflight(loaded)?;
    let output = run_dir.join("robustness.json");
    if output.exists() {
        bail!("robustez ya existe y es inmutable: {}", output.display());
    }
    let development: DevelopmentReport = read_json(&run_dir.join("development.json"))?;
    let development_freeze_sha256 = verify_development_freeze(loaded, &run_dir, &development)?;
    let observed = load_development(loaded)?;
    let suite = run_robustness(&observed.train, &loaded.config, &development)?;
    write_new_json(&output, &suite)?;
    let freeze = RobustnessFreeze {
        schema_version: "1.0".into(),
        development_freeze_sha256,
        robustness_sha256: sha256_file(&output)?,
    };
    write_new_json(&run_dir.join("robustness.freeze.json"), &freeze)?;
    println!("Robustez guardada en {}", output.display());
    Ok(())
}

pub fn finalize(loaded: &LoadedConfig) -> Result<()> {
    if loaded.config.development_only {
        bail!("development_only=true: no se abrirá observed_test");
    }
    let (run_dir, preregistration) = preflight(loaded)?;
    if run_dir.join("holdout.json").exists() {
        bail!("holdout ya fue evaluado; solo se permite report/verify sin releer datos");
    }
    let development_path = run_dir.join("development.json");
    let robustness_path = run_dir.join("robustness.json");
    let development: DevelopmentReport = read_json(&development_path)
        .context("antes del holdout debe existir una selección de desarrollo íntegra")?;
    let development_freeze_sha256 = verify_development_freeze(loaded, &run_dir, &development)?;
    let robustness: RobustnessSuite = read_json(&robustness_path)
        .context("antes del holdout debe completarse la robustez preregistrada")?;
    let robustness_freeze_sha256 = verify_robustness_freeze(&run_dir, &development_freeze_sha256)?;
    let abstention_reasons = robustness.holdout_abstention_reasons();
    if !abstention_reasons.is_empty() {
        write_new_json(
            &run_dir.join("abstention.json"),
            &serde_json::json!({
                "schema_version": "1.0",
                "status": "abstained_before_holdout",
                "reasons": abstention_reasons,
                "test_was_opened": false,
                "rule": "Puerta prerregistrada; no se abre observed_test ni se reoptimiza DAG, learner, semillas ni umbrales."
            }),
        )?;
        let after = official_snapshot(&loaded.official_root)?;
        write_new_json(
            &run_dir.join("completion.json"),
            &Completion {
                status: "abstained_before_holdout".into(),
                finished_at: now(),
                test_was_opened: false,
                official_unchanged_by_workflow: after == preregistration.official_snapshot,
                official_snapshot_after: after,
                human_evaluation_in_execution: false,
                production_authorized: false,
                outputs: "Abstención registrada sólo en laboratorio_cate/runs; holdout intacto y sin promoción oficial".into(),
            },
        )?;
        println!(
            "Abstención antes del holdout guardada en {}",
            run_dir.display()
        );
        return Ok(());
    }

    let observed = load_development(loaded)?;
    let dataset_fingerprint = observed.declared_fingerprint()?;
    if dataset_fingerprint != preregistration.dataset_declaration_sha256 {
        bail!("la declaración de datos difiere del preregistro");
    }
    // El preregistro usa la declaración completa; el gate sólo la identidad estable de test.
    let test_identity = observed.test_identity_fingerprint()?;
    let test_key = test_identity
        .get(..16)
        .context("identidad de test demasiado corta")?
        .to_string();
    let ledger_dir = loaded.lab_root.join("holdout_ledger");
    fs::create_dir_all(&ledger_dir)?;
    let ledger_path = ledger_dir.join(format!("USED_{test_key}.json"));
    // El bloqueo es único por escenario y test, independiente de protocol_id y output_root.
    if ledger_path.exists() {
        bail!(
            "HOLDOUT BLOQUEADO: {} ya existe. No se abre test ni se reselecciona; se necesita una evaluación independiente nueva.",
            ledger_path.display()
        );
    }
    let access = HoldoutAccess {
        schema_version: "1.0".into(),
        opened_at: now(),
        test_identity_sha256: test_identity,
        dataset_declaration_sha256: dataset_fingerprint,
        preregistration_sha256: sha256_file(&run_dir.join("preregistration.json"))?,
        development_sha256: sha256_file(&development_path)?,
        development_freeze_sha256,
        robustness_sha256: sha256_file(&robustness_path)?,
        robustness_freeze_sha256,
        selections_sha256: sha256_bytes(&serde_json::to_vec(&development.selections)?),
        selections: development.selections.clone(),
        state: "opened_before_test_read".into(),
        irreversible_rule: "Aunque falle la evaluación o escritura posterior, este archivo permanece; prohibido borrarlo para reintentar, modificar selección o volver a abrir el mismo holdout".into(),
    };
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&ledger_path)
        .with_context(|| format!("abriendo barrera irreversible {}", ledger_path.display()))?;
    serde_json::to_writer_pretty(&mut file, &access)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    // Ninguna lectura de observed_test puede ocurrir antes de esta línea.
    let (test, test_input) = observed.load_test(
        &loaded.config.treatment,
        &loaded.config.outcome,
        &loaded.config.all_covariates,
    )?;
    let (holdout, prediction_rows) = evaluate_once(
        &observed.train,
        &observed.validation,
        test,
        test_input,
        &loaded.config,
        &development,
    )?;
    write_new_json(&run_dir.join("holdout_access_copy.json"), &access)?;
    write_new_json(&run_dir.join("holdout.json"), &holdout)?;
    write_predictions(&run_dir.join("holdout_predictions.csv"), &prediction_rows)?;
    let after = official_snapshot(&loaded.official_root)?;
    // Igualdad exacta en tracked + untracked no ignorados; ignored no auditados.
    let unchanged = after == preregistration.official_snapshot;
    write_new_json(
        &run_dir.join("completion.json"),
        &Completion {
            status: "completed_one_holdout_evaluation".into(),
            finished_at: now(),
            test_was_opened: true,
            official_unchanged_by_workflow: unchanged,
            official_snapshot_after: after,
            human_evaluation_in_execution: false,
            production_authorized: false,
            outputs: "Solo laboratorio_cate/runs; sin integración/promoción oficial".into(),
        },
    )?;
    // Deja constancia absoluta en el ledger global sólo para diagnóstico; no se
    // vuelve a escribir el token necesario para imponer la barrera.
    let mut permissions = fs::metadata(&ledger_path)?.permissions();
    permissions.set_readonly(true);
    fs::set_permissions(&ledger_path, permissions)?;
    println!(
        "Evaluación única de holdout guardada en {}",
        run_dir.display()
    );
    Ok(())
}

/// Regenera el informe antes de sellar; una modificación posterior hará fallar `verify`.
pub fn report(loaded: &LoadedConfig) -> Result<PathBuf> {
    let run_dir = run_directory(loaded)?;
    let development: DevelopmentReport = read_json(&run_dir.join("development.json"))?;
    let dag: DagTestSuite = read_json(&run_dir.join("dag_tests.json"))?;
    let robustness: RobustnessSuite = read_json(&run_dir.join("robustness.json"))?;
    let holdout: Option<HoldoutReport> = if run_dir.join("holdout.json").exists() {
        Some(read_json(&run_dir.join("holdout.json"))?)
    } else {
        None
    };
    let mut markdown = String::new();
    markdown.push_str("# Informe automático del laboratorio CATE\n\n");
    markdown.push_str("> Investigación aislada, sin evaluación humana durante la ejecución. No es validación de producción, no estima PEHE sin tau observado y no autoriza promoción al prototipo oficial.\n\n");
    markdown.push_str("## Pruebas de DAG (sólo desarrollo)\n\n");
    markdown.push_str("No refutar no equivale a verificar. Las exclusiones se prueban con una batería lineal aproximada; no se escogen DAGs por el tamaño del efecto, Gamma, Manski o placebos.\n\n");
    markdown.push_str("| DAG | Tests | BH-p mínimo | Estado |\n|---|---:|---:|---|\n");
    for report in &dag.reports {
        markdown.push_str(&format!(
            "| {} | {} | {} | {} |\n",
            report.dag,
            report.omitted_exposures_tested,
            report
                .minimum_bh_adjusted_p
                .map(|p| format!("{p:.4}"))
                .unwrap_or_else(|| "NA".into()),
            report.identification_status
        ));
    }
    markdown.push_str("\n## Matriz y selección de desarrollo\n\nDR-loss/IPW-loss son pérdidas-proxy observacionales con evaluador común, no error frente al CATE real. Las compuertas exigen no refutación, soporte, ESS, SMD y mejoría frente al mejor baseline.\n\n");
    markdown.push_str("| DAG | Learner | Ridge | DR-loss | IPW-loss | Ratio baseline | Elegible | Motivos |\n|---|---|---:|---:|---:|---:|---|---|\n");
    for candidate in &development.candidates {
        markdown.push_str(&format!(
            "| {} | {:?} | {:.3} | {:.4} | {:.4} | {:.4} | {} | {} |\n",
            candidate.spec.dag,
            candidate.spec.learner,
            candidate.spec.second_stage_ridge,
            candidate.mean_dr_loss,
            candidate.mean_ipw_loss,
            candidate.dr_loss_ratio_to_best_baseline,
            candidate.eligible,
            candidate.ineligibility_reasons.join("; ")
        ));
    }
    markdown.push_str("\n### Modelos congelados para cada DAG\n\n");
    for selection in &development.selections {
        markdown.push_str(&format!(
            "- **{}**: `{}` con {} candidatos elegibles. {}\n",
            selection.dag,
            serde_json::to_string(&selection.selected_model)?,
            selection.eligible_candidate_count,
            selection.caveat
        ));
    }
    markdown.push_str("\n## Robustez, no certificado\n\n");
    for result in &robustness.reports {
        markdown.push_str(&format!(
            "### {}\n\n- Manski global ilustrativo en train: [{:.4}, {:.4}], ancho {:.4}; no es CATE.\n- Rosenbaum emparejado: {} pares y {} diferencias cero excluidas de los rangos; p(Gamma=1)={:.6}, Gamma crítico={}; no se usa como puntuación CATE.\n- Placebo sharp-null de asignación: p Monte Carlo={:?}, compatible={}; este diagnóstico no bloquea por detectar un efecto no nulo.\n- Control negativo computacional: efecto observado={:?}, p Monte Carlo={:?}, media nula {:.5} [q0.025={:.5}, q0.975={:.5}], compatible={}.\n- Decisión: {}.\n\n",
            result.dag,
            result.manski.lower,
            result.manski.upper,
            result.manski.width,
            result.rosenbaum.n_pairs,
            result.rosenbaum.n_zero_differences,
            result.rosenbaum.gamma_at_one_p_upper,
            result.rosenbaum.gamma_critical_alpha_0_05.map(|g| format!("{g:.2}")).unwrap_or_else(|| "ninguno en grid".into()),
            result.treatment_assignment_placebo.randomization_p_two_sided,
            result.treatment_assignment_placebo.compatible_with_constructed_null,
            result.permuted_outcome_control.observed_effect,
            result.permuted_outcome_control.randomization_p_two_sided,
            result.permuted_outcome_control.null_mean,
            result.permuted_outcome_control.null_quantile_0_025,
            result.permuted_outcome_control.null_quantile_0_975,
            result.permuted_outcome_control.compatible_with_constructed_null,
            result.automatic_research_decision
        ));
    }
    if let Some(holdout) = holdout {
        markdown.push_str(&format!("\n## Evaluación única de holdout\n\nArchivo `{}`, n={}, SHA-256 `{}`. Se mantienen todos los DAGs; no se reselecciona a partir de esta tabla.\n\n", holdout.input.path.display(), holdout.input.n_rows, holdout.input.sha256));
        markdown.push_str("| DAG | Modelo | Tau medio | DR-loss | Zero DR-loss | Constante DR-loss | Diferencia vs cero [IC normal 95%] | Soporte |\n|---|---|---:|---:|---:|---:|---|---:|\n");
        for result in &holdout.reports {
            markdown.push_str(&format!(
                "| {} | {:?} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} [{:.4}, {:.4}] | {:.3} |\n",
                result.dag,
                result.selected_model,
                result.mean_predicted_tau,
                result.dr_loss,
                result.zero_dr_loss,
                result.development_constant_dr_loss,
                result.dr_loss_difference_vs_zero.mean,
                result.dr_loss_difference_vs_zero.normal_95_lower,
                result.dr_loss_difference_vs_zero.normal_95_upper,
                result.support.support_fraction
            ));
        }
        markdown.push_str("\nLos IC son diferencias por unidad condicionales y descriptivos, no intervalos individuales ni prueba de superioridad causal. La calibración por terciles está en `holdout.json`.\n");
    } else {
        markdown.push_str("\n## Holdout\n\nNo abierto en esta ejecución.\n");
    }
    let output = run_dir.join("report.md");
    write_atomic(&output, markdown.as_bytes())?;
    Ok(output)
}

pub fn verify(loaded: &LoadedConfig) -> Result<()> {
    let run_dir = run_directory(loaded)?;
    let preregistration: Preregistration = read_json(&run_dir.join("preregistration.json"))?;
    require_matching_freeze(loaded, &preregistration)?;
    let current = official_snapshot(&loaded.official_root)?;
    if current != preregistration.official_snapshot {
        bail!("el árbol oficial cambió durante el workflow; no se revierte nada automáticamente");
    }
    let manifest_path = run_dir.join("SHA256SUMS");
    let declared_bytes = fs::read(&manifest_path)
        .context("falta SHA256SUMS; sella la corrida una vez al final de todas las salidas")?;
    let declared = parse_manifest(&declared_bytes)?;
    let current = manifest_hashes(&run_dir)?;
    let added: Vec<_> = current
        .keys()
        .filter(|path| !declared.contains_key(*path))
        .cloned()
        .collect();
    let deleted: Vec<_> = declared
        .keys()
        .filter(|path| !current.contains_key(*path))
        .cloned()
        .collect();
    let changed: Vec<_> = current
        .iter()
        .filter(|(path, hash)| declared.get(*path).is_some_and(|saved| saved != *hash))
        .map(|(path, _)| path.clone())
        .collect();
    if !added.is_empty() || !deleted.is_empty() || !changed.is_empty() {
        bail!(
            "SHA256SUMS no coincide: agregados={added:?}, eliminados={deleted:?}, modificados={changed:?}"
        );
    }
    if declared_bytes != render_manifest(&current) {
        bail!("SHA256SUMS tiene orden o formato no canónico");
    }
    println!(
        "Integridad verificada; manifiesto {}",
        manifest_path.display()
    );
    Ok(())
}

fn seal(loaded: &LoadedConfig) -> Result<()> {
    let run_dir = run_directory(loaded)?;
    let manifest_path = run_dir.join("SHA256SUMS");
    if manifest_path.exists() {
        bail!(
            "SHA256SUMS ya existe y no se puede sobrescribir: {}",
            manifest_path.display()
        );
    }
    let entries = manifest_hashes(&run_dir)?;
    write_new_bytes(&manifest_path, &render_manifest(&entries))?;
    Ok(())
}

fn run_directory(loaded: &LoadedConfig) -> Result<PathBuf> {
    let protocol_path = Path::new(&loaded.config.protocol_id);
    let mut components = protocol_path.components();
    if protocol_path.is_absolute()
        || !matches!(
            components.next(),
            Some(Component::Normal(component)) if component.to_str() == Some(loaded.config.protocol_id.as_str())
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
        let output_root = loaded
            .output_root
            .canonicalize()
            .context("canonicalizando output_root")?;
        let canonical = run_dir.canonicalize().context("canonicalizando run_dir")?;
        if canonical == output_root || !canonical.starts_with(&output_root) {
            bail!("run_dir escapa de output_root tras canonicalizar");
        }
        return Ok(canonical);
    }
    Ok(run_dir)
}

fn expected_development_freeze(
    loaded: &LoadedConfig,
    run_dir: &Path,
    development: &DevelopmentReport,
) -> Result<DevelopmentFreeze> {
    Ok(DevelopmentFreeze {
        schema_version: "1.0".into(),
        development_sha256: sha256_file(&run_dir.join("development.json"))?,
        dag_tests_sha256: sha256_file(&run_dir.join("dag_tests.json"))?,
        selections_sha256: sha256_bytes(&serde_json::to_vec(&development.selections)?),
        code_sha256: code_fingerprint(&loaded.lab_root)?,
        config_sha256: config_fingerprint(loaded)?,
    })
}

fn verify_development_freeze(
    loaded: &LoadedConfig,
    run_dir: &Path,
    development: &DevelopmentReport,
) -> Result<String> {
    let freeze_path = run_dir.join("development.freeze.json");
    let actual: DevelopmentFreeze =
        read_json(&freeze_path).context("falta la congelación íntegra de desarrollo")?;
    let expected = expected_development_freeze(loaded, run_dir, development)?;
    if actual != expected {
        bail!(
            "development.freeze.json no coincide con desarrollo, selección, código o configuración actuales"
        );
    }
    sha256_file(&freeze_path)
}

fn verify_robustness_freeze(run_dir: &Path, development_freeze_sha256: &str) -> Result<String> {
    let freeze_path = run_dir.join("robustness.freeze.json");
    let actual: RobustnessFreeze =
        read_json(&freeze_path).context("falta la congelación íntegra de robustez")?;
    let expected = RobustnessFreeze {
        schema_version: "1.0".into(),
        development_freeze_sha256: development_freeze_sha256.to_string(),
        robustness_sha256: sha256_file(&run_dir.join("robustness.json"))?,
    };
    if actual != expected {
        bail!("robustness.freeze.json no coincide con robustez y desarrollo congelados");
    }
    sha256_file(&freeze_path)
}

fn manifest_hashes(run_dir: &Path) -> Result<BTreeMap<String, String>> {
    let run_dir = run_dir
        .canonicalize()
        .context("canonicalizando run_dir para el manifiesto")?;
    let mut entries = BTreeMap::new();
    for entry in WalkDir::new(&run_dir).sort_by_file_name() {
        let entry = entry?;
        if entry.file_type().is_dir() {
            continue;
        }
        if !entry.file_type().is_file() {
            bail!(
                "artefacto no regular en la corrida: {}",
                entry.path().display()
            );
        }
        if entry.file_name() == "SHA256SUMS" {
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
                .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
            || path.is_empty()
            || path == "SHA256SUMS"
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
    Ok(entries)
}

fn require_matching_freeze(loaded: &LoadedConfig, existing: &Preregistration) -> Result<()> {
    if existing.config_sha256 != config_fingerprint(loaded)? {
        bail!(
            "la configuración cambió respecto al preregistro; no se sobrescribe ni se consulta holdout"
        );
    }
    if existing.code_sha256 != code_fingerprint(&loaded.lab_root)? {
        bail!(
            "el código cambió respecto al preregistro; congele una nueva evaluación independiente"
        );
    }
    if existing.protocol_id != loaded.config.protocol_id {
        bail!("protocol_id no coincide con el preregistro");
    }
    Ok(())
}

fn config_fingerprint(loaded: &LoadedConfig) -> Result<String> {
    Ok(sha256_bytes(&fs::read(&loaded.config_path)?))
}

pub fn code_fingerprint(lab_root: &Path) -> Result<String> {
    let mut hashes = BTreeMap::new();
    for entry in WalkDir::new(lab_root.join("src")).sort_by_file_name() {
        let entry = entry?;
        if entry.file_type().is_file() && entry.path().extension().is_some_and(|ext| ext == "rs") {
            let relative = entry
                .path()
                .strip_prefix(lab_root)?
                .to_string_lossy()
                .to_string();
            hashes.insert(relative, sha256_file(entry.path())?);
        }
    }
    for name in ["Cargo.toml", "Cargo.lock"] {
        hashes.insert(name.into(), sha256_file(&lab_root.join(name))?);
    }
    Ok(sha256_bytes(&serde_json::to_vec(&hashes)?))
}

fn load_development(loaded: &LoadedConfig) -> Result<ObservedData> {
    ObservedData::load_development(
        &loaded.official_root,
        &loaded.config.scenario,
        &loaded.config.treatment,
        &loaded.config.outcome,
        &loaded.config.all_covariates,
    )
}

fn official_snapshot(official_root: &Path) -> Result<OfficialSnapshot> {
    let official_root = official_root
        .canonicalize()
        .context("canonicalizando official_root para el snapshot")?;
    let run = |args: &[&str]| -> Result<Vec<u8>> {
        let output = Command::new("git")
            .args(args)
            .current_dir(&official_root)
            .output()
            .context("invocando git en modo lectura")?;
        if !output.status.success() {
            bail!(
                "git {:?} falló: {}",
                args,
                String::from_utf8_lossy(&output.stderr)
            );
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
        let relative = std::str::from_utf8(relative)
            .context("git devolvió una ruta untracked que no es UTF-8")?;
        let path = official_root
            .join(relative)
            .canonicalize()
            .with_context(|| format!("canonicalizando untracked {relative}"))?;
        if !path.starts_with(&official_root) {
            bail!("untracked escapa de official_root: {relative}");
        }
        if !path.is_file() {
            bail!("untracked no es un archivo regular: {relative}");
        }
        untracked_content.insert(relative.to_string(), sha256_file(&path)?);
    }
    // Alcance exacto: tracked + untracked no ignorados. Los archivos ignored no se leen ni auditan.
    let untracked_content_sha256 = sha256_bytes(&serde_json::to_vec(&untracked_content)?);
    Ok(OfficialSnapshot {
        head,
        status_sha256: sha256_bytes(&status),
        unstaged_diff_sha256: sha256_bytes(&unstaged_diff),
        head_diff_sha256: sha256_bytes(&head_diff),
        untracked_content_sha256,
    })
}

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    serde_json::from_slice(&fs::read(path).with_context(|| format!("leyendo {}", path.display()))?)
        .with_context(|| format!("JSON inválido en {}", path.display()))
}

fn write_new_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    write_new_bytes(path, &bytes)
}

fn write_new_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let temporary = path.with_extension("tmp");
    {
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&temporary)?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }
    fs::rename(temporary, path)?;
    Ok(())
}

fn write_predictions(path: &Path, rows: &[PredictionRow]) -> Result<()> {
    let mut writer = csv::WriterBuilder::new()
        .has_headers(true)
        .from_writer(OpenOptions::new().write(true).create_new(true).open(path)?);
    for row in rows {
        writer.serialize(row)?;
    }
    writer.flush()?;
    Ok(())
}

fn now() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tempfile::TempDir;

    static NEXT_FIXTURE: AtomicUsize = AtomicUsize::new(0);

    struct Fixture {
        _temp: TempDir,
        lab_root: PathBuf,
        config_path: PathBuf,
    }

    impl Fixture {
        fn new(protocol_id: &str, development_only: bool, test_mode: &str) -> Self {
            let temp = tempfile::tempdir().unwrap();
            let lab_root = temp.path().join("laboratorio_cate");
            let official_root = temp.path().join("official");
            fs::create_dir_all(lab_root.join("docs")).unwrap();
            fs::create_dir_all(lab_root.join("src")).unwrap();
            let source_root = Path::new(env!("CARGO_MANIFEST_DIR"));
            for entry in WalkDir::new(source_root.join("src")).sort_by_file_name() {
                let entry = entry.unwrap();
                if entry.file_type().is_file() {
                    let relative = entry.path().strip_prefix(source_root).unwrap();
                    let destination = lab_root.join(relative);
                    fs::create_dir_all(destination.parent().unwrap()).unwrap();
                    fs::copy(entry.path(), destination).unwrap();
                }
            }
            for name in ["Cargo.toml", "Cargo.lock"] {
                fs::copy(source_root.join(name), lab_root.join(name)).unwrap();
            }
            fs::copy(
                source_root.join("docs/PROTOCOLO_EVALUACION_CATE_DAGS.md"),
                lab_root.join("docs/PROTOCOLO_EVALUACION_CATE_DAGS.md"),
            )
            .unwrap();

            let dataset_dir = official_root
                .join("data_benchmark_causal/causal_benchmark_synthetic/datasets/synthetic/tiny");
            fs::create_dir_all(&dataset_dir).unwrap();
            for (split, n, offset) in [("train", 32, 0), ("validation", 21, 101), ("test", 25, 211)]
            {
                let path = dataset_dir.join(format!("observed_{split}.csv"));
                if split == "test" && test_mode == "truth_columns" {
                    write_csv(&path, n, offset, true);
                } else {
                    write_csv(&path, n, offset, false);
                }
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
                    (
                        split.to_string(),
                        serde_json::json!({
                            "n_rows": n_rows,
                            "file": file,
                            "file_sha256": sha256_file(&dataset_dir.join(&file)).unwrap(),
                        }),
                    )
                })
                .collect::<serde_json::Map<_, _>>();
            fs::write(
                dataset_dir.join("splits.json"),
                serde_json::to_vec_pretty(&serde_json::json!({ "splits": splits })).unwrap(),
            )
            .unwrap();
            if test_mode == "missing" {
                fs::remove_file(dataset_dir.join("observed_test.csv")).unwrap();
            }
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
            fs::write(&config_path, protocol_toml(protocol_id, development_only)).unwrap();
            Self {
                _temp: temp,
                lab_root,
                config_path,
            }
        }

        fn load(&self) -> LoadedConfig {
            Config::load(&self.config_path).unwrap()
        }

        fn ledger_count(&self) -> usize {
            let directory = self.lab_root.join("holdout_ledger");
            if !directory.exists() {
                return 0;
            }
            fs::read_dir(directory).unwrap().count()
        }
    }

    fn write_csv(path: &Path, n: usize, offset: usize, include_truth: bool) {
        let mut writer = csv::Writer::from_path(path).unwrap();
        if include_truth {
            writer
                .write_record(["row_id", "treatment", "outcome", "x", "z", "tau"])
                .unwrap();
        } else {
            writer
                .write_record(["row_id", "treatment", "outcome", "x", "z"])
                .unwrap();
        }
        for index in 0..n {
            let value = index + offset;
            let x = ((value * 7) % 17) as f64 - 8.0;
            let z = ((value * 5) % 13) as f64 - 6.0;
            let treatment = if value % 5 < 2 { 1.0 } else { 0.0 };
            let outcome = 20.0 + 2.0 * x + treatment * (1.5 + 0.3 * z) + (value % 3) as f64;
            let row_id = format!("{offset}-{index}");
            let mut row = vec![
                row_id,
                treatment.to_string(),
                outcome.to_string(),
                x.to_string(),
                z.to_string(),
            ];
            if include_truth {
                row.push("12345".into());
            }
            writer.write_record(row).unwrap();
        }
        writer.flush().unwrap();
    }

    fn protocol_toml(protocol_id: &str, development_only: bool) -> String {
        let failure_suffix = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
        format!(
            r#"
schema_version = "1.0"
protocol_id = "{protocol_id}-{failure_suffix}"
official_root = "../official"
output_root = "runs"
scenario = "synthetic/tiny"
treatment = "treatment"
outcome = "outcome"
all_covariates = ["x", "z"]
calibration_variable = "z"
folds = 2
repeats = 1
base_seed = 1729
placebo_repetitions = 2
development_only = {development_only}
refit_on_train_validation = true
second_stage_ridge_grid = [0.1]
propensity_l2 = 0.5
outcome_ridge = 0.5
probability_clip = [0.05, 0.95]

[thresholds]
min_support_fraction = 0.0
min_ess_fraction = 0.0
max_weighted_smd_abs = 1000.0
alpha_conditional_independence = 0.05
refuted_dag_is_ineligible = false
negative_control_is_ineligible = false
max_loss_ratio_to_best_baseline = 1000.0

[[dags]]
name = "full"
description = "fixture temporal, no DAG sustantivo"
adjustment_set = ["x", "z"]
treatment_parents = ["x", "z"]
outcome_parents = ["x", "z"]
negative_control_variable = "z"
test_exposure_exclusions = false

[[dags]]
name = "reduced"
description = "fixture temporal con exclusión comprobable"
adjustment_set = ["x"]
treatment_parents = ["x"]
outcome_parents = ["x"]
negative_control_variable = "z"
test_exposure_exclusions = true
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
    fn flujo_completo_usa_holdout_una_vez_y_sella_salidas() {
        let fixture = Fixture::new("e2e", false, "valid");
        let loaded = fixture.load();
        let run_dir = run_all(&loaded).unwrap();
        let holdout: HoldoutReport = read_json(&run_dir.join("holdout.json")).unwrap();
        assert_eq!(holdout.input.n_rows, 25);
        assert_eq!(holdout.reports.len(), 2);
        for report in &holdout.reports {
            assert_eq!(report.support.n, 25);
            assert_eq!(report.n_train_validation_for_refit, 53);
        }
        let predictions = fs::read_to_string(run_dir.join("holdout_predictions.csv")).unwrap();
        assert_eq!(predictions.lines().count(), 1 + 2 * 25);
        assert!(predictions.contains("211-0"));
        assert!(predictions.contains("211-24"));
        assert!(!predictions.contains("0-0"));
        assert_eq!(fixture.ledger_count(), 1);
        verify(&loaded).unwrap();
        let error = finalize(&loaded).unwrap_err().to_string();
        assert!(error.contains("solo se permite report/verify"));

        let mut report = OpenOptions::new()
            .append(true)
            .open(run_dir.join("report.md"))
            .unwrap();
        report.write_all(b"manipulacion de prueba\n").unwrap();
        let error = verify(&loaded).unwrap_err().to_string();
        assert!(error.contains("report.md"), "{error}");
    }

    #[test]
    fn development_only_nunca_abre_ni_exige_el_archivo_test() {
        let fixture = Fixture::new("dev-only", true, "missing");
        let loaded = fixture.load();
        let run_dir = run_all(&loaded).unwrap();
        assert!(!run_dir.join("holdout.json").exists());
        assert_eq!(fixture.ledger_count(), 0);
        let report = fs::read_to_string(run_dir.join("report.md")).unwrap();
        assert!(report.contains("No abierto en esta ejecución"));
        verify(&loaded).unwrap();
    }

    #[test]
    fn fallo_despues_del_gate_conserva_ledger_y_bloquea_segundo_intento() {
        let fixture = Fixture::new("post-gate", false, "truth_columns");
        let loaded = fixture.load();
        preflight(&loaded).unwrap();
        develop(&loaded).unwrap();
        robustness(&loaded).unwrap();
        let first = finalize(&loaded).unwrap_err().to_string();
        assert!(first.contains("columna prohibida"), "{first}");
        assert_eq!(fixture.ledger_count(), 1);
        let ledger = fixture.lab_root.join("holdout_ledger");
        let ledger_file = fs::read_dir(ledger)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let access: HoldoutAccess = read_json(&ledger_file).unwrap();
        assert_eq!(access.state, "opened_before_test_read");
        let second = finalize(&loaded).unwrap_err().to_string();
        assert!(second.contains("HOLDOUT BLOQUEADO"), "{second}");
        assert_eq!(fixture.ledger_count(), 1);
    }
}
