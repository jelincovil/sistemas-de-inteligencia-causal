//! Verificación forense, sin datos crudos ni reentrenamiento, de la corrida v3.
//!
//! La corrida original quedó sellada con un fallo de `verify`: el parser JSON
//! sin `float_roundtrip` alteraba algunos f64 al regenerar el reporte. Este
//! binario no modifica esa corrida ni cambia ninguna regla de evaluación.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use laboratorio_cate_busqueda_cate_v3::report::{self, GateSummary, ReportSummary};
use laboratorio_cate_busqueda_cate_v3::runner::{
    CandidateEvaluation, EXECUTION_EVALUATED, MetricEvaluation, MetricState, SYSTEMATIC_REPEATS,
    SystematicReport, systematic_candidate_specs,
};
use laboratorio_cate_busqueda_cate_v3::selection::SystematicCatalog;
use laboratorio_cate_busqueda_cate_v3::structure::StructureDiscovery;
use laboratorio_cate_busqueda_cate_v3::workflow::{Completion, Preregistration, RobustnessSkipped};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const CORE_GATES: [&str; 4] = ["soporte", "ess", "smd", "ratio_dr_baseline"];
const NATIVE_FAILURE: &str = "report.md no coincide con el reporte determinista esperado";
const CONCLUSION: &str = "Esta búsqueda sistemática caracteriza candidatos exploratorios sin convertir diagnósticos ni pseudo-loss reutilizado en validación causal o autorización de producción.";

#[derive(Debug, Clone, Copy)]
enum Comparison {
    AtLeast,
    AtMost,
}

#[derive(Debug, Serialize)]
struct FloatDifference {
    candidate_id: String,
    metric: String,
    original_value: f64,
    original_bits: String,
    regenerated_without_float_roundtrip_value: f64,
    regenerated_without_float_roundtrip_bits: String,
}

fn main() -> Result<()> {
    let forensic_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let lab_root = forensic_root
        .parent()
        .context("la carpeta forense no tiene directorio padre")?;
    let run = lab_root.join("busqueda_cate_v3/runs/cate_descubrimiento_ihdp_v3");
    let v3_root = lab_root.join("busqueda_cate_v3");

    // Primero el sello: si cualquier byte difiere, no se extraen conclusiones.
    let source_hashes = verify_manifest(&run)?;
    let saved: Preregistration = read_json(&run.join("preregistration.json"))?;
    let completion: Completion = read_json(&run.join("completion.json"))?;
    let systematic: SystematicReport = read_json(&run.join("systematic_report.json"))?;
    let discovery: StructureDiscovery = read_json(&run.join("structure_discovery.json"))?;
    let catalog: SystematicCatalog = read_json(&run.join("systematic_catalog.json"))?;
    let summary: ReportSummary = read_json(&run.join("report_summary.json"))?;
    let skipped: RobustnessSkipped = read_json(&run.join("robustness_skipped.json"))?;

    verify_hash_cross_references(&source_hashes, &saved, &completion)?;
    verify_v3_sources_unchanged(&v3_root, &saved)?;
    verify_scope(&completion, &skipped, systematic.candidates.len())?;
    let derived = verify_matrix_and_metrics(&systematic, &catalog, &summary)?;
    ensure!(
        completion.candidate_count == systematic.candidates.len()
            && completion.paired_comparison_count == systematic.paired.len()
            && completion.candidates_passing_core_count == derived.core_pass_candidates.len(),
        "conteos de candidatos, pares o intersección core incoherentes en completion"
    );
    verify_summary_counts(&discovery, &catalog, &systematic, &summary, &derived)?;

    // Esta llamada sólo lee la corrida. Con float_roundtrip debe reproducir
    // exactamente ambos artefactos originales; no escribe ninguno de ellos.
    report::verify_report(&run, &discovery, &catalog, Some(&systematic))
        .context("falló la reproducción byte-exacta con float_roundtrip")?;

    let float_diagnosis = diagnose_legacy_float_differences(&forensic_root, &summary)?;
    let source_report_sha256 = required_hash(&source_hashes, "systematic_report.json")?;

    let verification = json!({
        "schema_version": "1.0",
        "status": "verificacion_forense_superada__verify_nativo_original_fallido",
        "verification_kind": "coherencia_e_integridad_de_artefactos_json__sin_reentrenamiento",
        "source_run": run.display().to_string(),
        "source_systematic_report_sha256": source_report_sha256,
        "source_manifest_sha256_entries": source_hashes,
        "native_run_verification": {
            "passed": false,
            "observed_error": NATIVE_FAILURE,
            "meaning": "El comando nativo terminó con error al regenerar el reporte; esta verificación forense no lo convierte en un verify nativo superado."
        },
        "floating_point_diagnosis": {
            "cause": "serde_json sin la feature float_roundtrip cambió algunos f64 en una o dos ULP al deserializar systematic_report.json y reconstruir el resumen; los estados y las razones originales no cambiaron.",
            "evidence": "Con serde_json/float_roundtrip, report.md y report_summary.json se reproducen byte por byte desde los artefactos sellados.",
            "float_roundtrip_enabled_in_this_verifier": true,
            "original_v3_source_hashes_still_match_preregistration": true,
            "future_fix_without_rewriting_this_run": "Habilitar float_roundtrip en una versión futura, repetir pruebas y preregistrar una corrida nueva; nunca reparar esta corrida sellada.",
            "legacy_differences": float_diagnosis,
        },
        "checks": {
            "manifest_all_present_files_sha256": true,
            "preregistration_and_completion_hash_cross_references": true,
            "frozen_v3_sources_unchanged": true,
            "complete_ipw_dr_times_ridge_matrix_and_unique_ids": true,
            "three_repeats_per_candidate": true,
            "metric_gate_and_summary_values_equal_by_f64_bits": true,
            "gate_states_reconstructed_only_from_stored_values_and_preregistered_thresholds": true,
            "gate_reasons_preserve_original_value_threshold_and_result": true,
            "gate_id_lists_and_joint_intersection_match_systematic_report": true,
            "report_md_and_summary_reproduced_byte_exact_with_float_roundtrip": true,
            "model_metrics_recomputed_from_raw_data": false,
            "models_retrained_or_reselected": false,
            "csv_or_holdout_opened_by_this_verifier": false,
        },
        "counts": {
            "executable_hypotheses": catalog.executable.len(),
            "evaluated_candidates": systematic.candidates.len(),
            "paired_comparisons": systematic.paired.len(),
            "repeats_per_candidate": SYSTEMATIC_REPEATS,
            "candidates_passing_all_four_core_gates": derived.core_pass_candidates.len(),
        },
        "thresholds": {
            "soporte": "minimo_de_3_repeats >= 0.8",
            "ess": "minimo_de_3_repeats >= 0.2",
            "smd": "maximo_de_3_repeats <= 0.25",
            "ratio_dr_baseline": "ratio_serializada_de_medias <= 1",
        },
        "core_gates": derived.core_gates,
        "core_pass_candidates": derived.core_pass_candidates,
        "run_declarations_checked": {
            "placebo_model_fits": completion.placebo_model_fits,
            "holdout_opened": completion.holdout_opened,
            "production_authorized": completion.production_authorized,
            "official_unchanged_by_workflow_declaration": completion.official_unchanged_by_workflow,
        },
        "limitations": [
            "Verificación forense de integridad y coherencia interna, no una repetición computacional de nuisances, predicciones o pseudo-loss desde los CSV.",
            "La validación ya fue utilizada adaptativamente en la fase de descubrimiento; no constituye confirmación independiente.",
            "Pasar una puerta no valida CATE ni un DAG; DR/IPW pseudo-loss no es PEHE y estas puertas no prueban identificación causal.",
            "El catálogo tiene truncación declarada: los resultados cubren los 414 candidatos efectivamente explorados, no todos los DAG posibles.",
            "Manski, Rosenbaum y placebos no se ejecutaron y no rescatan ningún candidato.",
            "holdout_opened=false, production_authorized=false y official_unchanged_by_workflow=true son declaraciones de la corrida cuya coherencia se comprueba; este verificador no abrió holdout ni escribió en el oficial."
        ],
        "conclusion": CONCLUSION,
    });
    let verification_bytes = json_bytes(&verification)?;
    let markdown_bytes = render_markdown(&run, source_report_sha256, &derived).into_bytes();
    write_stable(
        &forensic_root.join("verification.json"),
        &verification_bytes,
    )?;
    write_stable(
        &forensic_root.join("core_gate_candidates.md"),
        &markdown_bytes,
    )?;

    let forensic_manifest = format!(
        "{}  verification.json\n{}  core_gate_candidates.md\n",
        sha256_bytes(&verification_bytes),
        sha256_bytes(&markdown_bytes)
    );
    write_stable(
        &forensic_root.join("FORENSIC_SHA256SUMS"),
        forensic_manifest.as_bytes(),
    )?;

    println!("Verificación forense superada; verify nativo original: FALLIDO ({NATIVE_FAILURE}).");
    for gate in CORE_GATES {
        let entry = &derived.core_gates[gate];
        println!(
            "{gate}: pasa={}, no_pasa={}, no_evaluable={}",
            entry.pasa.len(),
            entry.no_pasa.len(),
            entry.no_evaluable.len()
        );
    }
    println!(
        "Las cuatro simultáneamente: {}. Artefactos: {}",
        derived.core_pass_candidates.len(),
        forensic_root.display()
    );
    Ok(())
}

#[derive(Debug)]
struct DerivedResults {
    core_gates: BTreeMap<String, GateSummary>,
    core_pass_candidates: Vec<String>,
}

fn verify_matrix_and_metrics(
    systematic: &SystematicReport,
    catalog: &SystematicCatalog,
    summary: &ReportSummary,
) -> Result<DerivedResults> {
    ensure!(
        summary.candidates.len() == systematic.candidates.len(),
        "resumen y reporte sistemático tienen distinto número de candidatos"
    );
    let candidate_map = candidate_map(&systematic.candidates)?;
    let summary_map = summary_map(&summary.candidates)?;
    ensure!(
        candidate_map.keys().collect::<BTreeSet<_>>()
            == summary_map.keys().collect::<BTreeSet<_>>(),
        "IDs del resumen no coinciden exactamente con systematic_report"
    );

    let mut expected_ids = BTreeSet::new();
    for hypothesis in &catalog.executable {
        for spec in systematic_candidate_specs(
            &hypothesis.dag,
            &laboratorio_cate_busqueda_cate_v3::runner::SYSTEMATIC_RIDGE_GRID,
        ) {
            let id = format!("{}__{}", hypothesis.hypothesis_id, spec.id());
            ensure!(
                expected_ids.insert(id.clone()),
                "ID esperado duplicado: {id}"
            );
            let candidate = candidate_map
                .get(id.as_str())
                .with_context(|| format!("falta el candidato preregistrado {id}"))?;
            ensure!(
                candidate.hypothesis_id == hypothesis.hypothesis_id
                    && candidate.spec == spec
                    && candidate.execution_status == EXECUTION_EVALUATED
                    && candidate.repeats.len() == SYSTEMATIC_REPEATS
                    && candidate.metrics.repeats_used == SYSTEMATIC_REPEATS,
                "spec/estado/repeticiones incoherentes en {id}"
            );
            let repeat_ids = candidate
                .repeats
                .iter()
                .map(|repeat| repeat.repeat)
                .collect::<BTreeSet<_>>();
            ensure!(
                repeat_ids.len() == SYSTEMATIC_REPEATS
                    && repeat_ids.into_iter().eq(0..SYSTEMATIC_REPEATS),
                "IDs de repetición incompletos o duplicados en {id}"
            );
        }
    }
    ensure!(
        expected_ids.len() == systematic.candidates.len()
            && expected_ids == candidate_map.keys().map(|id| (*id).to_string()).collect(),
        "la matriz IPW/DR × ridge tiene IDs añadidos, ausentes o duplicados"
    );
    ensure!(
        systematic.paired.len() == catalog.executable.len() * 3,
        "número de emparejamientos IPW/DR incoherente"
    );

    for candidate in &systematic.candidates {
        let metric_and_gate = [
            (
                "soporte",
                &candidate.metrics.min_support_fraction,
                &candidate.gates.support,
                "min_support_fraction",
                ">=",
                0.8,
                Comparison::AtLeast,
            ),
            (
                "ess",
                &candidate.metrics.min_ess_fraction,
                &candidate.gates.ess,
                "min_ess_fraction",
                ">=",
                0.2,
                Comparison::AtLeast,
            ),
            (
                "smd",
                &candidate.metrics.max_weighted_smd_abs,
                &candidate.gates.smd,
                "max_weighted_smd_abs",
                "<=",
                0.25,
                Comparison::AtMost,
            ),
            (
                "ratio_dr_baseline",
                &candidate.metrics.dr_loss_ratio_to_best_baseline,
                &candidate.gates.dr_loss_ratio_to_best_baseline,
                "ratio de medias_DR_loss/mejor_baseline_DR_loss",
                "<=",
                1.0,
                Comparison::AtMost,
            ),
        ];
        for (key, metric, gate, label, operator, threshold, comparison) in metric_and_gate {
            ensure!(
                same_metric(metric, gate),
                "métrica/gate divergen por bits o razón en {}::{key}",
                candidate.candidate_id
            );
            validate_stored_gate(gate, label, operator, threshold, comparison)
                .with_context(|| format!("gate inválido en {}::{key}", candidate.candidate_id))?;
        }
        let expected_core = CORE_GATES
            .iter()
            .all(|key| gate_for(candidate, key).state == MetricState::Pasa);
        ensure!(
            candidate.passes_all_core_gates == expected_core,
            "core conjunto incoherente en {}",
            candidate.candidate_id
        );

        let candidate_summary = summary_map[candidate.candidate_id.as_str()];
        let expected_metrics = BTreeMap::from([
            ("soporte", &candidate.gates.support),
            ("ess", &candidate.gates.ess),
            ("smd", &candidate.gates.smd),
            (
                "ratio_dr_baseline",
                &candidate.gates.dr_loss_ratio_to_best_baseline,
            ),
            ("mean_dr_loss_descriptivo", &candidate.metrics.mean_dr_loss),
            (
                "mean_ipw_loss_descriptivo",
                &candidate.metrics.mean_ipw_loss,
            ),
            (
                "mean_best_baseline_dr_descriptivo",
                &candidate.metrics.mean_best_baseline_dr_loss,
            ),
            (
                "seed_stability_rmse_descriptivo",
                &candidate.metrics.seed_stability_rmse,
            ),
        ]);
        ensure!(
            candidate_summary.candidate_id == candidate.candidate_id
                && candidate_summary.hypothesis_id == candidate.hypothesis_id
                && candidate_summary.learner
                    == format!("{:?}", candidate.spec.learner).to_uppercase()
                && candidate_summary.second_stage_ridge.to_bits()
                    == candidate.spec.second_stage_ridge.to_bits()
                && candidate_summary.passes_all_core_gates == candidate.passes_all_core_gates
                && candidate_summary.metrics.len() == expected_metrics.len(),
            "identidad del candidato incoherente en report_summary: {}",
            candidate.candidate_id
        );
        for (key, expected) in expected_metrics {
            let actual = candidate_summary
                .metrics
                .get(key)
                .with_context(|| format!("falta {key} en resumen de {}", candidate.candidate_id))?;
            ensure!(
                same_metric(actual, expected),
                "valor/resumen diverge por bits en {}::{key}",
                candidate.candidate_id
            );
        }
    }

    let mut core_gates = CORE_GATES
        .into_iter()
        .map(|name| (name.to_string(), GateSummary::default()))
        .collect::<BTreeMap<_, _>>();
    let mut core_pass_candidates = Vec::new();
    for candidate in &systematic.candidates {
        for name in CORE_GATES {
            let state = gate_for(candidate, name).state;
            let target = core_gates.get_mut(name).expect("gate inicializado");
            match state {
                MetricState::Pasa => target.pasa.push(candidate.candidate_id.clone()),
                MetricState::NoPasa => target.no_pasa.push(candidate.candidate_id.clone()),
                MetricState::NoEvaluable => {
                    target.no_evaluable.push(candidate.candidate_id.clone())
                }
            }
            *target
                .state_counts
                .entry(state_name(state).to_string())
                .or_insert(0) += 1;
        }
        if candidate.passes_all_core_gates {
            core_pass_candidates.push(candidate.candidate_id.clone());
        }
    }
    for name in CORE_GATES {
        let actual = summary
            .core_gates
            .get(name)
            .with_context(|| format!("falta resumen de gate {name}"))?;
        let expected = &core_gates[name];
        ensure!(
            same_gate_summary(actual, expected),
            "listas/conteos divergentes para gate {name}"
        );
    }
    ensure!(
        summary.core_pass_candidates == core_pass_candidates,
        "la intersección core del resumen no coincide con systematic_report"
    );
    Ok(DerivedResults {
        core_gates,
        core_pass_candidates,
    })
}

fn verify_summary_counts(
    discovery: &StructureDiscovery,
    catalog: &SystematicCatalog,
    systematic: &SystematicReport,
    summary: &ReportSummary,
    derived: &DerivedResults,
) -> Result<()> {
    let expected = BTreeMap::from([
        (
            "analisis_pc_stable".to_string(),
            discovery.attempted_analyses,
        ),
        (
            "analisis_pc_completados".to_string(),
            discovery.completed_analyses,
        ),
        (
            "replicas_pc_invalidas".to_string(),
            discovery
                .attempted_analyses
                .saturating_sub(discovery.completed_analyses),
        ),
        ("pdags".to_string(), catalog.summary.pdag_count),
        ("dags".to_string(), catalog.summary.dag_count),
        ("origenes_dag".to_string(), catalog.summary.dag_origin_count),
        ("testigos".to_string(), catalog.summary.witness_count),
        (
            "testigos_z_vacio".to_string(),
            catalog.summary.empty_z_witness_count,
        ),
        (
            "testigos_z_no_vacio".to_string(),
            catalog.summary.nonempty_z_witness_count,
        ),
        (
            "hipotesis_operativas".to_string(),
            catalog.summary.operational_hypothesis_count,
        ),
        (
            "hipotesis_ejecutables".to_string(),
            catalog.executable.len(),
        ),
        (
            "pdags_truncados".to_string(),
            catalog.summary.truncated_pdag_count,
        ),
        (
            "extensiones_truncadas".to_string(),
            catalog.summary.truncated_dag_extension_count,
        ),
        ("candidatos".to_string(), systematic.candidates.len()),
        (
            "emparejamientos_ipw_dr".to_string(),
            systematic.paired.len(),
        ),
        (
            "core_pasan_las_cuatro".to_string(),
            derived.core_pass_candidates.len(),
        ),
    ]);
    ensure!(summary.counts == expected, "conteos globales incoherentes");
    ensure!(
        summary.execution_status == "matriz_sistematica_evaluada",
        "estado de ejecución inesperado en resumen"
    );
    Ok(())
}

fn validate_stored_gate(
    metric: &MetricEvaluation,
    label: &str,
    operator: &str,
    threshold: f64,
    comparison: Comparison,
) -> Result<()> {
    let Some(value) = metric.value else {
        ensure!(
            metric.state == MetricState::NoEvaluable
                && !metric.reason.trim().is_empty()
                && metric.reason.contains("no evaluable"),
            "un valor ausente sólo admite no_evaluable con razón explícita"
        );
        return Ok(());
    };
    ensure!(value.is_finite(), "valor de gate no finito");
    let passes = match comparison {
        Comparison::AtLeast => value >= threshold,
        Comparison::AtMost => value <= threshold,
    };
    let expected_state = if passes {
        MetricState::Pasa
    } else {
        MetricState::NoPasa
    };
    ensure!(
        metric.state == expected_state,
        "estado no coincide con su umbral"
    );
    // No se recalcula ninguna métrica: se comprueba que la razón conserva el
    // valor ya serializado, el umbral preregistrado y el resultado publicado.
    let expected_reason = format!(
        "gate {label}: valor observado {value} {operator} umbral {threshold}; resultado {}",
        if passes { "cumplido" } else { "no cumplido" }
    );
    ensure!(
        metric.reason == expected_reason,
        "razón de gate incoherente"
    );
    Ok(())
}

fn verify_scope(completion: &Completion, skipped: &RobustnessSkipped, n: usize) -> Result<()> {
    ensure!(
        completion.evaluated_candidate_count == n
            && completion.placebo_model_fits == 0
            && !completion.holdout_opened
            && !completion.production_authorized
            && !completion.ledger_created,
        "alcance o conteos de completion incoherentes"
    );
    ensure!(
        !skipped.manski_computed
            && !skipped.rosenbaum_computed
            && !skipped.placebo_computed
            && skipped.placebo_model_fits == 0
            && !skipped.holdout_opened
            && !skipped.production_authorized,
        "robustez omitida incoherente"
    );
    Ok(())
}

fn verify_hash_cross_references(
    hashes: &BTreeMap<String, String>,
    saved: &Preregistration,
    completion: &Completion,
) -> Result<()> {
    ensure!(
        required_hash(hashes, "structure_discovery.json")? == saved.structure_discovery_sha256
            && required_hash(hashes, "systematic_catalog.json")? == saved.systematic_catalog_sha256,
        "hashes de discovery/catálogo no coinciden con preregistration"
    );
    ensure!(
        completion.dag_tests_sha256.as_deref() == Some(required_hash(hashes, "dag_tests.json")?)
            && completion.systematic_report_sha256.as_deref()
                == Some(required_hash(hashes, "systematic_report.json")?),
        "hashes de completion no coinciden con los archivos sellados"
    );
    Ok(())
}

fn verify_v3_sources_unchanged(v3_root: &Path, saved: &Preregistration) -> Result<()> {
    for (relative, expected) in &saved.v3_sources {
        let relative_path = Path::new(relative);
        ensure!(
            !relative_path.is_absolute()
                && relative_path
                    .components()
                    .all(|component| matches!(component, Component::Normal(_))),
            "ruta de fuente congelada inválida: {relative}"
        );
        ensure!(
            sha256_file(&v3_root.join(relative_path))? == *expected,
            "fuente v3 modificada respecto al preregistro: {relative}"
        );
    }
    Ok(())
}

fn verify_manifest(run: &Path) -> Result<BTreeMap<String, String>> {
    let manifest = fs::read_to_string(run.join("SHA256SUMS"))
        .context("leyendo SHA256SUMS de la corrida sellada")?;
    let mut declared = BTreeMap::new();
    for (index, line) in manifest.lines().enumerate() {
        let fields = line.split_whitespace().collect::<Vec<_>>();
        ensure!(
            fields.len() == 2
                && fields[0].len() == 64
                && fields[0].bytes().all(|byte| byte.is_ascii_hexdigit()),
            "línea SHA256SUMS inválida: {}",
            index + 1
        );
        ensure!(
            Path::new(fields[1]).components().count() == 1
                && matches!(
                    Path::new(fields[1]).components().next(),
                    Some(Component::Normal(_))
                )
                && fields[1] != "SHA256SUMS",
            "ruta inválida en SHA256SUMS: {}",
            fields[1]
        );
        ensure!(
            declared
                .insert(fields[1].to_string(), fields[0].to_ascii_lowercase())
                .is_none(),
            "archivo duplicado en SHA256SUMS: {}",
            fields[1]
        );
    }
    let mut actual = BTreeMap::new();
    for entry in fs::read_dir(run).with_context(|| format!("listando {}", run.display()))? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        ensure!(
            file_type.is_file(),
            "entrada no regular en corrida: {:?}",
            entry.path()
        );
        let name = entry.file_name().to_string_lossy().into_owned();
        if name != "SHA256SUMS" {
            actual.insert(name.clone(), sha256_file(&entry.path())?);
        }
    }
    ensure!(
        declared == actual,
        "SHA256SUMS no cubre exactamente todos los archivos sellados o algún hash difiere"
    );
    Ok(actual)
}

fn diagnose_legacy_float_differences(root: &Path, original: &ReportSummary) -> Result<Value> {
    let legacy_path = root.join("expected/report_summary.json");
    if !legacy_path.exists() {
        return Ok(json!({
            "legacy_report_available": false,
            "note": "No se conserva la regeneración anterior sin float_roundtrip; la reproducción actual byte-exacta sí fue comprobada."
        }));
    }
    let legacy: ReportSummary = read_json(&legacy_path)?;
    let legacy_map = summary_map(&legacy.candidates)?;
    let original_map = summary_map(&original.candidates)?;
    ensure!(
        legacy_map.keys().collect::<BTreeSet<_>>() == original_map.keys().collect::<BTreeSet<_>>(),
        "la evidencia legacy no contiene los mismos candidatos"
    );
    let mut differences = 0usize;
    let mut reason_differences = 0usize;
    let mut state_differences = 0usize;
    let mut examples = Vec::new();
    for candidate in &original.candidates {
        let legacy_candidate = legacy_map[candidate.candidate_id.as_str()];
        ensure!(
            legacy_candidate.metrics.len() == candidate.metrics.len(),
            "métricas legacy incompletas"
        );
        for (name, original_metric) in &candidate.metrics {
            let legacy_metric = legacy_candidate
                .metrics
                .get(name)
                .with_context(|| format!("falta métrica legacy {name}"))?;
            if original_metric.state != legacy_metric.state {
                state_differences += 1;
            }
            if original_metric.reason != legacy_metric.reason {
                reason_differences += 1;
            }
            if !same_optional_f64(original_metric.value, legacy_metric.value) {
                differences += 1;
                if examples.len() < 3
                    && let (Some(original_value), Some(legacy_value)) =
                        (original_metric.value, legacy_metric.value)
                {
                    examples.push(FloatDifference {
                        candidate_id: candidate.candidate_id.clone(),
                        metric: name.clone(),
                        original_value,
                        original_bits: format!("{:#018x}", original_value.to_bits()),
                        regenerated_without_float_roundtrip_value: legacy_value,
                        regenerated_without_float_roundtrip_bits: format!(
                            "{:#018x}",
                            legacy_value.to_bits()
                        ),
                    });
                }
            }
        }
    }
    Ok(json!({
        "legacy_report_available": true,
        "legacy_report_path": legacy_path.display().to_string(),
        "numeric_fields_with_bit_differences": differences,
        "state_differences": state_differences,
        "reason_differences": reason_differences,
        "examples": examples,
        "note": "Las diferencias legacy se comparan por bits. La regeneración actual con float_roundtrip coincide byte por byte con la corrida, no con esta copia legacy."
    }))
}

fn render_markdown(run: &Path, source_sha256: &str, derived: &DerivedResults) -> String {
    let mut out = format!(
        "# Cuáles candidatos pasaron — verificación forense v3\n\n\
         > **Alcance:** verificación de artefactos de una corrida cuyo `verify` nativo falló con `{NATIVE_FAILURE}`. No es un `verify` nativo superado ni una validación causal.\n\n\
         - Corrida fuente, tratada como inmutable: `{}`.\n\
         - SHA-256 de `systematic_report.json`: `{source_sha256}`.\n\
         - Ni se reentrenaron modelos ni se recalcularon métricas desde CSV; no se abrió holdout ni se escribió en el prototipo oficial.\n\
         - El defecto fue de roundtrip flotante: con `serde_json/float_roundtrip`, `report.md` y `report_summary.json` se reproducen byte por byte.\n\
         - Los 414 candidatos son toda la matriz ejecutable explorada: 69 hipótesis × IPW/DR × ridge [0.1, 1, 10], con tres repeticiones por candidato.\n\
         - Las pruebas estructurales parciales, Manski, Rosenbaum y placebos no son gates ni rescates.\n\n\
         ## Respuesta exacta\n\n\
         | Puerta | Regla sobre valores serializados | pasa | no_pasa | no_evaluable |\n\
         |---|---|---:|---:|---:|\n",
        run.display()
    );
    for (name, rule) in [
        ("soporte", "mínimo de 3 repeticiones >= 0.8"),
        ("ess", "mínimo de 3 repeticiones >= 0.2"),
        ("smd", "máximo de 3 repeticiones <= 0.25"),
        (
            "ratio_dr_baseline",
            "ratio DR/mejor baseline serializada <= 1",
        ),
    ] {
        let gate = &derived.core_gates[name];
        out.push_str(&format!(
            "| {name} | {rule} | {} | {} | {} |\n",
            gate.pasa.len(),
            gate.no_pasa.len(),
            gate.no_evaluable.len()
        ));
    }
    out.push_str(&format!(
        "| **Intersección de las cuatro** | Las cuatro deben ser `pasa` | **{}** | — | — |\n\n",
        derived.core_pass_candidates.len()
    ));
    out.push_str(
        "Los IDs siguientes se derivaron directamente de `systematic_report.json` y se cotejaron con `report_summary.json`. Valor, estado y razón de cada métrica/gate coinciden por bits de `f64`, no mediante redondeo ni tolerancia.\n\n",
    );
    for name in CORE_GATES {
        out.push_str(&format!("## {name}\n\n"));
        let gate = &derived.core_gates[name];
        for (state, ids) in [
            ("pasa", &gate.pasa),
            ("no_pasa", &gate.no_pasa),
            ("no_evaluable", &gate.no_evaluable),
        ] {
            out.push_str(&format!("### {state} ({})\n\n", ids.len()));
            if ids.is_empty() {
                out.push_str("Ninguno.\n\n");
            } else {
                for id in ids {
                    out.push_str(&format!("- `{id}`\n"));
                }
                out.push('\n');
            }
        }
    }
    out.push_str(&format!(
        "## Las cuatro puertas core simultáneamente\n\n**Pasan ({})**: {}\n\n## Interpretación\n\n\
         Pasar soporte, ESS o la ratio no compensa el SMD fallido. Aunque 74 candidatos pasan individualmente la ratio DR/mejor baseline, los 414 fallan SMD; por eso la intersección es vacía. Esto describe la matriz explorada y no demuestra que otro DAG o estimador no pueda funcionar.\n\n\
         Esta verificación no recalcula los modelos desde datos, no evalúa PEHE, no confirma DAGs ni CATE y no autoriza producción. La reutilización adaptativa de validation exige un protocolo nuevo y datos realmente independientes para cualquier confirmación.\n\n{CONCLUSION}\n",
        derived.core_pass_candidates.len(),
        if derived.core_pass_candidates.is_empty() {
            "ninguno"
        } else {
            "ver lista en verification.json"
        }
    ));
    out
}

fn candidate_map(
    candidates: &[CandidateEvaluation],
) -> Result<BTreeMap<&str, &CandidateEvaluation>> {
    let mut map = BTreeMap::new();
    for candidate in candidates {
        ensure!(
            map.insert(candidate.candidate_id.as_str(), candidate)
                .is_none(),
            "candidate_id duplicado: {}",
            candidate.candidate_id
        );
    }
    Ok(map)
}

fn summary_map(
    candidates: &[laboratorio_cate_busqueda_cate_v3::report::CandidateSummary],
) -> Result<BTreeMap<&str, &laboratorio_cate_busqueda_cate_v3::report::CandidateSummary>> {
    let mut map = BTreeMap::new();
    for candidate in candidates {
        ensure!(
            map.insert(candidate.candidate_id.as_str(), candidate)
                .is_none(),
            "candidate_id duplicado en resumen: {}",
            candidate.candidate_id
        );
    }
    Ok(map)
}

fn gate_for<'a>(candidate: &'a CandidateEvaluation, name: &str) -> &'a MetricEvaluation {
    match name {
        "soporte" => &candidate.gates.support,
        "ess" => &candidate.gates.ess,
        "smd" => &candidate.gates.smd,
        "ratio_dr_baseline" => &candidate.gates.dr_loss_ratio_to_best_baseline,
        _ => panic!("gate desconocido: {name}"),
    }
}

fn same_gate_summary(left: &GateSummary, right: &GateSummary) -> bool {
    left.pasa == right.pasa
        && left.no_pasa == right.no_pasa
        && left.no_evaluable == right.no_evaluable
        && left.state_counts == right.state_counts
}

fn same_metric(left: &MetricEvaluation, right: &MetricEvaluation) -> bool {
    same_optional_f64(left.value, right.value)
        && left.state == right.state
        && left.reason == right.reason
}

fn same_optional_f64(left: Option<f64>, right: Option<f64>) -> bool {
    match (left, right) {
        (Some(left), Some(right)) => left.to_bits() == right.to_bits(),
        (None, None) => true,
        _ => false,
    }
}

fn state_name(state: MetricState) -> &'static str {
    match state {
        MetricState::Pasa => "pasa",
        MetricState::NoPasa => "no_pasa",
        MetricState::NoEvaluable => "no_evaluable",
    }
}

fn required_hash<'a>(hashes: &'a BTreeMap<String, String>, name: &str) -> Result<&'a str> {
    hashes
        .get(name)
        .map(String::as_str)
        .with_context(|| format!("falta hash de {name}"))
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

fn sha256_file(path: &Path) -> Result<String> {
    Ok(sha256_bytes(&fs::read(path).with_context(|| {
        format!("leyendo hash de {}", path.display())
    })?))
}

fn sha256_bytes(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Reejecutar es seguro: sólo acepta crear el artefacto o encontrar exactamente
/// los mismos bytes. Nunca reemplaza un resultado forense distinto.
fn write_stable(path: &Path, bytes: &[u8]) -> Result<()> {
    if path.exists() {
        let existing = fs::read(path).with_context(|| format!("leyendo {}", path.display()))?;
        if existing == bytes {
            return Ok(());
        }
        bail!(
            "no se sobrescribe un artefacto forense distinto: {}",
            path.display()
        );
    }
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("creando sin sobrescribir {}", path.display()))?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_comparison_uses_bits_not_display() {
        assert!(same_optional_f64(Some(1.0), Some(1.0)));
        assert!(!same_optional_f64(
            Some(0.9998644685656045),
            Some(0.9998644685656044)
        ));
        assert!(!same_optional_f64(Some(0.0), Some(-0.0)));
        assert!(same_optional_f64(None, None));
        assert!(!same_optional_f64(Some(0.0), None));
    }

    #[test]
    fn threshold_evaluation_does_not_tolerate_crossing() {
        let pass = MetricEvaluation {
            value: Some(0.8),
            state: MetricState::Pasa,
            reason:
                "gate min_support_fraction: valor observado 0.8 >= umbral 0.8; resultado cumplido"
                    .into(),
        };
        validate_stored_gate(
            &pass,
            "min_support_fraction",
            ">=",
            0.8,
            Comparison::AtLeast,
        )
        .unwrap();
        let mut fail = pass.clone();
        fail.state = MetricState::NoPasa;
        fail.reason =
            "gate min_support_fraction: valor observado 0.8 >= umbral 0.8; resultado no cumplido"
                .into();
        assert!(
            validate_stored_gate(
                &fail,
                "min_support_fraction",
                ">=",
                0.8,
                Comparison::AtLeast
            )
            .is_err()
        );
    }

    #[test]
    fn sha256_is_stable() {
        assert_eq!(
            sha256_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
