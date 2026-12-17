//! Reporte determinista y verificable de la búsqueda sistemática v3.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use laboratorio_cate::model::LearnerKind;
use serde::{Deserialize, Serialize};

use crate::identification::IdentificationStatus;
use crate::runner::{MetricEvaluation, MetricState, SystematicReport};
use crate::selection::SystematicCatalog;
use crate::structure::StructureDiscovery;

const CORE_GATES: [&str; 4] = ["soporte", "ess", "smd", "ratio_dr_baseline"];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReportSummary {
    pub schema_version: String,
    pub execution_status: String,
    pub counts: BTreeMap<String, usize>,
    pub candidates: Vec<CandidateSummary>,
    pub core_gates: BTreeMap<String, GateSummary>,
    pub core_pass_candidates: Vec<String>,
    pub interpretation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateSummary {
    pub candidate_id: String,
    pub hypothesis_id: String,
    pub learner: String,
    pub second_stage_ridge: f64,
    pub metrics: BTreeMap<String, MetricEvaluation>,
    pub passes_all_core_gates: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GateSummary {
    pub pasa: Vec<String>,
    pub no_pasa: Vec<String>,
    pub no_evaluable: Vec<String>,
    pub state_counts: BTreeMap<String, usize>,
}

pub fn write_report(
    run_dir: &Path,
    discovery: &StructureDiscovery,
    catalog: &SystematicCatalog,
    systematic: Option<&SystematicReport>,
) -> Result<()> {
    let (markdown, summary) = render_report(discovery, catalog, systematic)?;
    write_new(&run_dir.join("report.md"), &markdown)?;
    write_new(&run_dir.join("report_summary.json"), &summary)?;
    Ok(())
}

/// Verificación de sólo lectura: cualquier diferencia de bytes invalida el reporte.
pub fn verify_report(
    run_dir: &Path,
    discovery: &StructureDiscovery,
    catalog: &SystematicCatalog,
    systematic: Option<&SystematicReport>,
) -> Result<()> {
    let (markdown, summary) = render_report(discovery, catalog, systematic)?;
    for (name, expected) in [("report.md", markdown), ("report_summary.json", summary)] {
        let path = run_dir.join(name);
        let actual = fs::read(&path).with_context(|| format!("leyendo {}", path.display()))?;
        if actual != expected {
            bail!("{name} no coincide con el reporte determinista esperado");
        }
    }
    Ok(())
}

fn render_report(
    discovery: &StructureDiscovery,
    catalog: &SystematicCatalog,
    systematic: Option<&SystematicReport>,
) -> Result<(Vec<u8>, Vec<u8>)> {
    validate_consistency(discovery, catalog, systematic)?;
    let summary = build_summary(discovery, catalog, systematic);
    let markdown = render_markdown(discovery, catalog, systematic, &summary);
    Ok((markdown.into_bytes(), json_bytes(&summary)?))
}

fn validate_consistency(
    discovery: &StructureDiscovery,
    catalog: &SystematicCatalog,
    systematic: Option<&SystematicReport>,
) -> Result<()> {
    ensure!(
        catalog.summary.pdag_count == discovery.candidates.len()
            && catalog.pdags.len() == discovery.candidates.len(),
        "el catálogo no conserva todos los PDAG de discovery"
    );
    ensure!(
        catalog.summary.executable_hypothesis_count == catalog.executable.len(),
        "conteo de ejecutables incoherente"
    );
    let sources = catalog
        .pdags
        .iter()
        .map(|pdag| pdag.source_index)
        .collect::<BTreeSet<_>>();
    ensure!(
        sources.len() == discovery.candidates.len()
            && sources.iter().copied().eq(0..discovery.candidates.len()),
        "los índices de origen PDAG no son una cobertura uno-a-uno"
    );

    match systematic {
        None => ensure!(
            catalog.executable.is_empty(),
            "no se admite omitir resultados cuando existen hipótesis ejecutables"
        ),
        Some(report) => {
            ensure!(
                serde_json::to_value(&report.hypotheses)?
                    == serde_json::to_value(&catalog.executable)?,
                "las hipótesis ejecutadas difieren del catálogo congelado"
            );
            let expected_ids = report
                .hypotheses
                .iter()
                .flat_map(|hypothesis| {
                    crate::runner::systematic_candidate_specs(
                        &hypothesis.dag,
                        &crate::runner::SYSTEMATIC_RIDGE_GRID,
                    )
                    .into_iter()
                    .map(|spec| format!("{}__{}", hypothesis.hypothesis_id, spec.id()))
                })
                .collect::<BTreeSet<_>>();
            let actual_ids = report
                .candidates
                .iter()
                .map(|candidate| candidate.candidate_id.clone())
                .collect::<BTreeSet<_>>();
            ensure!(
                actual_ids.len() == report.candidates.len() && actual_ids == expected_ids,
                "el reporte no contiene exactamente la matriz IPW/DR × ridge"
            );
            for candidate in &report.candidates {
                ensure!(
                    candidate.repeats.len() == crate::runner::SYSTEMATIC_REPEATS
                        && candidate.metrics.repeats_used == crate::runner::SYSTEMATIC_REPEATS,
                    "repeticiones incompletas en {}",
                    candidate.candidate_id
                );
            }
        }
    }
    Ok(())
}

fn build_summary(
    discovery: &StructureDiscovery,
    catalog: &SystematicCatalog,
    systematic: Option<&SystematicReport>,
) -> ReportSummary {
    let mut counts = BTreeMap::from([
        ("analisis_pc_stable".into(), discovery.attempted_analyses),
        (
            "analisis_pc_completados".into(),
            discovery.completed_analyses,
        ),
        (
            "replicas_pc_invalidas".into(),
            discovery
                .attempted_analyses
                .saturating_sub(discovery.completed_analyses),
        ),
        ("pdags".into(), catalog.summary.pdag_count),
        ("dags".into(), catalog.summary.dag_count),
        ("origenes_dag".into(), catalog.summary.dag_origin_count),
        ("testigos".into(), catalog.summary.witness_count),
        (
            "testigos_z_vacio".into(),
            catalog.summary.empty_z_witness_count,
        ),
        (
            "testigos_z_no_vacio".into(),
            catalog.summary.nonempty_z_witness_count,
        ),
        (
            "hipotesis_operativas".into(),
            catalog.summary.operational_hypothesis_count,
        ),
        ("hipotesis_ejecutables".into(), catalog.executable.len()),
        (
            "pdags_truncados".into(),
            catalog.summary.truncated_pdag_count,
        ),
        (
            "extensiones_truncadas".into(),
            catalog.summary.truncated_dag_extension_count,
        ),
    ]);
    let mut candidates = Vec::new();
    let mut core_gates = CORE_GATES
        .into_iter()
        .map(|name| (name.to_string(), GateSummary::default()))
        .collect::<BTreeMap<_, _>>();
    let mut core_pass_candidates = Vec::new();

    if let Some(report) = systematic {
        counts.insert("candidatos".into(), report.candidates.len());
        counts.insert("emparejamientos_ipw_dr".into(), report.paired.len());
        for candidate in &report.candidates {
            let metrics = BTreeMap::from([
                ("soporte".into(), candidate.gates.support.clone()),
                ("ess".into(), candidate.gates.ess.clone()),
                ("smd".into(), candidate.gates.smd.clone()),
                (
                    "ratio_dr_baseline".into(),
                    candidate.gates.dr_loss_ratio_to_best_baseline.clone(),
                ),
                (
                    "mean_dr_loss_descriptivo".into(),
                    candidate.metrics.mean_dr_loss.clone(),
                ),
                (
                    "mean_ipw_loss_descriptivo".into(),
                    candidate.metrics.mean_ipw_loss.clone(),
                ),
                (
                    "mean_best_baseline_dr_descriptivo".into(),
                    candidate.metrics.mean_best_baseline_dr_loss.clone(),
                ),
                (
                    "seed_stability_rmse_descriptivo".into(),
                    candidate.metrics.seed_stability_rmse.clone(),
                ),
            ]);
            for gate in CORE_GATES {
                let evaluation = &metrics[gate];
                let target = &mut core_gates.get_mut(gate).expect("gate inicializado");
                let bucket = match evaluation.state {
                    MetricState::Pasa => &mut target.pasa,
                    MetricState::NoPasa => &mut target.no_pasa,
                    MetricState::NoEvaluable => &mut target.no_evaluable,
                };
                bucket.push(candidate.candidate_id.clone());
                *target
                    .state_counts
                    .entry(state_name(evaluation.state).into())
                    .or_insert(0) += 1;
            }
            if candidate.passes_all_core_gates {
                core_pass_candidates.push(candidate.candidate_id.clone());
            }
            candidates.push(CandidateSummary {
                candidate_id: candidate.candidate_id.clone(),
                hypothesis_id: candidate.hypothesis_id.clone(),
                learner: learner_name(candidate.spec.learner).into(),
                second_stage_ridge: candidate.spec.second_stage_ridge,
                metrics,
                passes_all_core_gates: candidate.passes_all_core_gates,
            });
        }
        counts.insert("core_pasan_las_cuatro".into(), core_pass_candidates.len());
    } else {
        counts.insert("candidatos".into(), 0);
        counts.insert("emparejamientos_ipw_dr".into(), 0);
        counts.insert("core_pasan_las_cuatro".into(), 0);
    }

    ReportSummary {
        schema_version: "3.0".into(),
        execution_status: if systematic.is_some() {
            "matriz_sistematica_evaluada".into()
        } else {
            "sin_hipotesis_ejecutables".into()
        },
        counts,
        candidates,
        core_gates,
        core_pass_candidates,
        interpretation: conclusion().into(),
    }
}

fn render_markdown(
    discovery: &StructureDiscovery,
    catalog: &SystematicCatalog,
    systematic: Option<&SystematicReport>,
    summary: &ReportSummary,
) -> String {
    let mut out = String::from(
        "# Búsqueda sistemática CATE v3 — reporte exploratorio\n\n\
         ## Cobertura estructural\n\n\
         Esta corrida no selecciona por estabilidad, no aplica halving y no promociona modelos.\n\n\
         | Cantidad | Valor |\n|---|---:|\n",
    );
    for (label, value) in &summary.counts {
        out.push_str(&format!("| {label} | {value} |\n"));
    }
    out.push_str(&format!(
        "\nDescubrimiento PC-stable: método `{}`; semilla {}; {} configuraciones; {} variables; {} réplicas por configuración. Los detalles por réplica quedan en `structure_discovery.json`.\n\n",
        md(&discovery.method),
        discovery.seed,
        discovery.runs.len(),
        discovery.variables.len(),
        discovery.bootstrap_replicates_per_configuration,
    ));
    out.push_str(
        "PC-stable se usa para explorar PDAG, no para demostrar un CPDAG ni identificar causalidad bajo confusión latente. La estabilidad entre bootstrap no es una probabilidad del DAG; cualquier truncación limita la cobertura y está declarada abajo.\n\n",
    );
    out.push_str(&format!(
        "\nEstados PDAG: `{}`. Estados de extensiones DAG: `{}`.\n\n",
        format_counts(&catalog.summary.pdag_status_counts),
        format_counts(&catalog.summary.dag_extension_status_counts)
    ));
    out.push_str(&format!(
        "Estados de testigos: `{}`. Estados operativos: `{}`.\n\n",
        format_counts(&catalog.summary.witness_execution_status_counts),
        format_counts(&catalog.summary.operational_execution_status_counts)
    ));
    out.push_str(
        "Las categorías no ejecutables incluyen `Z=[]`, exclusiones v1 y estados estructurales; no se reetiquetan estructuras descartadas.\n\n\
         ### Cobertura y truncación por PDAG\n\n\
         | PDAG | Origen | Estado | No dirigidas | Estados de orientación | Extensiones | Truncado | Razones |\n\
         |---|---:|---|---:|---:|---:|---|---|\n",
    );
    for pdag in &catalog.pdags {
        let id = &pdag.identification;
        out.push_str(&format!(
            "| `{}` | {} | {} | {} | {} | {} | {} | {} |\n",
            pdag.pdag_id,
            pdag.source_index,
            identification_name(id.status),
            id.undirected_edges_enumerated,
            id.orientation_states,
            id.extensions.len(),
            id.truncated,
            md(&join_nonempty(&id.reasons, &id.truncation_reasons))
        ));
    }
    out.push_str(&format!(
        "\n{}\n\n",
        "Si la orientación o el ajuste está truncado, la enumeración no es exhaustiva y los mínimos son mínimos solo entre lo explorado."
    ));

    out.push_str(
        "## Respuesta exacta: cuáles pasaron\n\n\
         Las listas contienen `candidate_id`; `ninguno` significa cero candidatos. Las puertas core no incorporan Manski, Rosenbaum, placebos ni las pruebas estructurales.\n\n",
    );
    for gate in CORE_GATES {
        let gate_summary = &summary.core_gates[gate];
        out.push_str(&format!("### {gate}\n\n"));
        for state in ["pasa", "no_pasa", "no_evaluable"] {
            let ids = match state {
                "pasa" => &gate_summary.pasa,
                "no_pasa" => &gate_summary.no_pasa,
                _ => &gate_summary.no_evaluable,
            };
            out.push_str(&format!(
                "- **{state} ({}):** {}\n",
                ids.len(),
                id_list(ids)
            ));
        }
        out.push('\n');
    }
    out.push_str(&format!(
        "### Las cuatro puertas core simultáneamente\n\n- **pasan ({}):** {}\n\n",
        summary.core_pass_candidates.len(),
        id_list(&summary.core_pass_candidates)
    ));

    if let Some(report) = systematic {
        out.push_str(
            "## Todos los candidatos y sus gates\n\n\
             Cada celda muestra `valor; estado; razón`. `no_evaluable` nunca se sustituye por NaN ni por un umbral favorable.\n\n\
             | Candidato | Learner | Ridge | Soporte | ESS | SMD | Ratio DR/baseline | Core conjunto |\n\
             |---|---|---:|---|---|---|---|---|\n",
        );
        for candidate in &report.candidates {
            let core_state = joint_core_state([
                &candidate.gates.support,
                &candidate.gates.ess,
                &candidate.gates.smd,
                &candidate.gates.dr_loss_ratio_to_best_baseline,
            ]);
            out.push_str(&format!(
                "| `{}` | {} | {} | {} | {} | {} | {} | {} |\n",
                candidate.candidate_id,
                learner_name(candidate.spec.learner),
                candidate.spec.second_stage_ridge,
                md(&metric_text(&candidate.gates.support)),
                md(&metric_text(&candidate.gates.ess)),
                md(&metric_text(&candidate.gates.smd)),
                md(&metric_text(
                    &candidate.gates.dr_loss_ratio_to_best_baseline
                )),
                state_name(core_state)
            ));
        }

        out.push_str(
            "\n## Métricas descriptivas sin gate\n\n\
             DR/IPW pseudo-loss no es PEHE. En estos campos, un estado `pasa` serializado significa solo que se calculó un valor finito, nunca aprobación causal.\n\n\
             | Candidato | DR-loss medio | IPW-loss medio | Mejor baseline DR medio | Estabilidad RMSE |\n\
             |---|---:|---:|---:|---:|\n",
        );
        for candidate in &report.candidates {
            out.push_str(&format!(
                "| `{}` | {} | {} | {} | {} |\n",
                candidate.candidate_id,
                value_text(candidate.metrics.mean_dr_loss.value),
                value_text(candidate.metrics.mean_ipw_loss.value),
                value_text(candidate.metrics.mean_best_baseline_dr_loss.value),
                value_text(candidate.metrics.seed_stability_rmse.value)
            ));
        }

        out.push_str(
            "\n## Emparejamiento IPW/DR\n\n\
             Pares `(repeat,row_index)` concatenados antes de calcular cada métrica; Spearman usa rangos medios.\n\n\
             | Hipótesis | Ridge | Pares | Pearson | Razón Pearson | Spearman | Razón Spearman | RMSE IPW-DR | Media \\|IPW-DR\\| | Mediana \\|IPW-DR\\| | Máximo \\|IPW-DR\\| |\n\
             |---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|\n",
        );
        for pair in &report.paired {
            out.push_str(&format!(
                "| `{}` | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
                pair.hypothesis_id,
                pair.second_stage_ridge,
                pair.n_pairs,
                value_text(pair.pearson),
                md(&pair.pearson_reason),
                value_text(pair.spearman),
                md(&pair.spearman_reason),
                pair.rmse_ipw_minus_dr,
                pair.mean_abs_difference,
                pair.median_abs_difference,
                pair.max_abs_difference
            ));
        }

        let audit = &report.audit;
        out.push_str("\n## Coste y cómputo compartido\n\n| Concepto | Valor |\n|---|---:|\n");
        for (label, value) in [
            (
                "repeticiones matriz completa",
                audit.full_matrix_candidate_repeats,
            ),
            (
                "crossfits matriz completa",
                audit.full_matrix_training_crossfits,
            ),
            ("soportes matriz completa", audit.full_matrix_support_fits),
            (
                "repeticiones completadas",
                audit.completed_candidate_repeats,
            ),
            ("crossfits train efectivos", audit.dag_training_crossfits),
            ("soportes efectivos", audit.support_diagnostic_fits),
            ("referencias validation", audit.validation_reference_fits),
            ("referencias train", audit.train_reference_fits),
            ("segundas etapas", audit.second_stage_fits),
            (
                "segundas etapas que comparten nuisance",
                audit.shared_nuisance_second_stage_uses,
            ),
            (
                "crossfits ahorrados",
                audit.training_crossfits_saved_vs_full_matrix,
            ),
            (
                "soportes ahorrados",
                audit.support_fits_saved_vs_full_matrix,
            ),
        ] {
            out.push_str(&format!("| {label} | {value} |\n"));
        }
        out.push_str(&format!(
            "| segundos de runner | {} |\n",
            audit.elapsed_seconds
        ));
    } else {
        out.push_str(
            "## Sin ejecución CATE\n\n\
             No hay hipótesis ejecutables nuevas con `Z` no vacío. No se abrió validation, no se ajustó CATE y, por tanto, no existen candidatos que hayan pasado métricas.\n\n",
        );
    }

    out.push_str(
        "\n## Pruebas estructurales, separadas\n\n\
         `dag_tests.json` conserva las pruebas parciales de exposiciones omitidas sobre la interfaz operativa cuando existe una rama ejecutable. No prueban todas las implicaciones de los DAG originales y no forman parte de `passes_all_core_gates`. En la rama sin ejecutables no existe esa batería.\n\n\
         ## Manski, Rosenbaum y placebos\n\n\
         No se ejecutan en esta fase sistemática: no son gates del CATE ni rescates. `robustness_skipped.json` registra la omisión preregistrada y `placebo_model_fits=0`.\n\n\
         ## Interpretación\n\n",
    );
    out.push_str(conclusion());
    out.push('\n');
    out
}

fn conclusion() -> &'static str {
    "Esta búsqueda sistemática caracteriza candidatos exploratorios sin convertir diagnósticos ni pseudo-loss reutilizado en validación causal o autorización de producción."
}

fn joint_core_state(gates: [&MetricEvaluation; 4]) -> MetricState {
    if gates.iter().all(|gate| gate.state == MetricState::Pasa) {
        MetricState::Pasa
    } else if gates.iter().any(|gate| gate.state == MetricState::NoPasa) {
        MetricState::NoPasa
    } else {
        MetricState::NoEvaluable
    }
}

fn metric_text(metric: &MetricEvaluation) -> String {
    format!(
        "{}; {}; {}",
        value_text(metric.value),
        state_name(metric.state),
        metric.reason
    )
}

fn value_text(value: Option<f64>) -> String {
    value.map_or_else(|| "no_disponible".into(), |value| value.to_string())
}

fn state_name(state: MetricState) -> &'static str {
    match state {
        MetricState::Pasa => "pasa",
        MetricState::NoPasa => "no_pasa",
        MetricState::NoEvaluable => "no_evaluable",
    }
}

fn learner_name(learner: LearnerKind) -> &'static str {
    match learner {
        LearnerKind::Ipw => "IPW",
        LearnerKind::Dr => "DR",
    }
}

fn identification_name(status: IdentificationStatus) -> &'static str {
    match status {
        IdentificationStatus::Identificado => "identificado",
        IdentificationStatus::NoIdentificado => "no_identificado",
        IdentificationStatus::Indeterminado => "indeterminado",
        IdentificationStatus::NoEjecutable => "no_ejecutable",
    }
}

fn id_list(ids: &[String]) -> String {
    if ids.is_empty() {
        "ninguno".into()
    } else {
        ids.iter()
            .map(|id| format!("`{id}`"))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

fn join_nonempty(left: &[String], right: &[String]) -> String {
    let values = left
        .iter()
        .chain(right)
        .filter(|reason| !reason.is_empty())
        .cloned()
        .collect::<Vec<_>>();
    if values.is_empty() {
        "sin razón adicional".into()
    } else {
        values.join(" | ")
    }
}

fn format_counts(counts: &BTreeMap<String, usize>) -> String {
    counts
        .iter()
        .map(|(name, count)| format!("{name}={count}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn md(value: &str) -> String {
    value.replace('|', "\\|").replace(['\r', '\n'], " ")
}

fn json_bytes<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    Ok(bytes)
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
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
    fn estados_y_valores_no_confinden_descriptivos_con_gates() {
        let metric = MetricEvaluation {
            value: None,
            state: MetricState::NoEvaluable,
            reason: "denominador nulo".into(),
        };
        assert_eq!(
            metric_text(&metric),
            "no_disponible; no_evaluable; denominador nulo"
        );
        assert_eq!(state_name(MetricState::Pasa), "pasa");
        assert!(conclusion().contains("sin convertir"));
    }

    #[test]
    fn core_conjunto_distingue_no_evaluable_de_no_pasa() {
        let metric = |state| MetricEvaluation {
            value: Some(1.0),
            state,
            reason: "fixture".into(),
        };
        assert_eq!(
            joint_core_state([
                &metric(MetricState::Pasa),
                &metric(MetricState::Pasa),
                &metric(MetricState::Pasa),
                &metric(MetricState::Pasa),
            ]),
            MetricState::Pasa
        );
        assert_eq!(
            joint_core_state([
                &metric(MetricState::Pasa),
                &metric(MetricState::NoEvaluable),
                &metric(MetricState::Pasa),
                &metric(MetricState::Pasa),
            ]),
            MetricState::NoEvaluable
        );
        assert_eq!(
            joint_core_state([
                &metric(MetricState::Pasa),
                &metric(MetricState::NoEvaluable),
                &metric(MetricState::NoPasa),
                &metric(MetricState::Pasa),
            ]),
            MetricState::NoPasa
        );
    }

    #[test]
    fn listas_vacias_responden_ninguno() {
        assert_eq!(id_list(&[]), "ninguno");
        assert_eq!(id_list(&["abc".into()]), "`abc`");
        assert_eq!(md("a|b\nc"), "a\\|b c");
    }
}
