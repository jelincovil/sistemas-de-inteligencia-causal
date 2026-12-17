//! Matriz sistemática v3: todas las hipótesis recibidas ya son ejecutables.
//!
//! El alcance es exclusivamente train/validation. No hay screening, halving,
//! selección de finalistas, holdout, robustez ni acceso a datos contrafactuales.

use std::time::Instant;

use anyhow::{Context, Result, ensure};
use laboratorio_cate::config::{Config, DagSpec};
use laboratorio_cate::dataset::{Dataset, ObservedData};
use laboratorio_cate::learners::{development_seed, reference_nuisance};
use laboratorio_cate::model::{
    LearnerKind, NuisancePrediction, SupportReport, crossfit_nuisance, fit_nuisance, mean, mse,
    support_report,
};
use serde::{Deserialize, Serialize};

use crate::identification::IdentificationStatus;
use crate::paired_metrics::{PairwiseMetrics, summarize_pairs};

pub use laboratorio_cate::learners::{BaselineRepeat, CandidateSpec};
pub use laboratorio_cate_descubrimiento::discovery::ComputeAudit;

pub const SYSTEMATIC_REPEATS: usize = 3;
pub const SYSTEMATIC_RIDGE_GRID: [f64; 3] = [0.1, 1.0, 10.0];
pub const LEARNERS_PER_HYPOTHESIS: usize = 6;
pub const EXECUTION_EVALUATED: &str = "evaluado";

const CORE_MIN_SUPPORT_FRACTION: f64 = 0.8;
const CORE_MIN_ESS_FRACTION: f64 = 0.2;
const CORE_MAX_WEIGHTED_SMD_ABS: f64 = 0.25;
const CORE_MAX_LOSS_RATIO_TO_BEST_BASELINE: f64 = 1.0;

/// El workflow convierte su selección a este slice; el runner no importa
/// `selection.rs` ni vuelve a decidir identificación o exclusiones.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutableHypothesis {
    pub hypothesis_id: String,
    pub dag: DagSpec,
    pub identification_status: IdentificationStatus,
    pub operational_note: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricState {
    Pasa,
    NoPasa,
    NoEvaluable,
}

/// `value=None` evita representar una métrica no evaluable como NaN/infinito.
/// En métricas sin gate, `Pasa` significa únicamente que el valor finito pudo
/// calcularse; no constituye aprobación causal ni de producción.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricEvaluation {
    pub value: Option<f64>,
    pub state: MetricState,
    pub reason: String,
}

/// Todos los campos incluyen su evaluación. Las cuatro métricas con gate
/// comparten exactamente el estado publicado también en `CoreGateEvaluations`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateMetrics {
    pub repeats_used: usize,
    pub mean_dr_loss: MetricEvaluation,
    pub mean_ipw_loss: MetricEvaluation,
    pub mean_best_baseline_dr_loss: MetricEvaluation,
    /// Ratio de medias, no media de ratios: mean_dr_loss /
    /// mean_best_baseline_dr_loss. None significa no evaluable.
    pub dr_loss_ratio_to_best_baseline: MetricEvaluation,
    pub min_support_fraction: MetricEvaluation,
    pub min_ess_fraction: MetricEvaluation,
    pub max_weighted_smd_abs: MetricEvaluation,
    pub seed_stability_rmse: MetricEvaluation,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoreGateEvaluations {
    pub support: MetricEvaluation,
    pub ess: MetricEvaluation,
    pub smd: MetricEvaluation,
    pub dr_loss_ratio_to_best_baseline: MetricEvaluation,
}

/// Igual que el registro de v1, salvo que la ratio por repetición puede ser
/// `None` cuando el mejor baseline tiene pérdida nula o inválida.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateRepeat {
    pub repeat: usize,
    pub seed: u64,
    pub dr_loss: f64,
    pub ipw_loss: f64,
    pub dr_loss_ratio_to_best_baseline: Option<f64>,
    pub mean_predicted_cate: f64,
    pub support: SupportReport,
    pub validation_predictions: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateEvaluation {
    pub candidate_id: String,
    pub hypothesis_id: String,
    pub spec: CandidateSpec,
    pub execution_status: String,
    pub repeats: Vec<CandidateRepeat>,
    pub metrics: CandidateMetrics,
    pub gates: CoreGateEvaluations,
    /// Solo soporte, ESS, SMD y ratio DR/mejor baseline. No incluye puertas
    /// estructurales ni ninguna noción ambigua de elegibilidad.
    pub passes_all_core_gates: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SystematicReport {
    pub schema_version: String,
    pub data_scope: String,
    pub primary_metric: String,
    pub dag_tests_sha256: String,
    pub hypotheses: Vec<ExecutableHypothesis>,
    pub baselines: Vec<BaselineRepeat>,
    pub candidates: Vec<CandidateEvaluation>,
    pub paired: Vec<PairwiseMetrics>,
    pub audit: ComputeAudit,
    pub interpretation: String,
}

/// Declara la matriz completa IPW/DR × [0.1, 1, 10], en ese orden de learner.
pub fn systematic_candidate_specs(dag: &DagSpec, ridge_grid: &[f64]) -> Vec<CandidateSpec> {
    [LearnerKind::Ipw, LearnerKind::Dr]
        .into_iter()
        .flat_map(|learner| {
            ridge_grid
                .iter()
                .map(move |&second_stage_ridge| CandidateSpec {
                    dag: dag.name.clone(),
                    learner,
                    second_stage_ridge,
                })
        })
        .collect()
}

/// Ejecuta la matriz completa recibida. Todas las entradas son hipótesis aptas;
/// no se filtra por identificación, soporte o pérdidas ni se limita el cómputo.
pub fn run_systematic(
    observed: &ObservedData,
    base: &Config,
    catalog: &[ExecutableHypothesis],
    dag_tests_sha256: String,
) -> Result<SystematicReport> {
    let started = Instant::now();
    validate_inputs(observed, base, catalog)?;

    let full_matrix_candidate_repeats =
        catalog.len() * LEARNERS_PER_HYPOTHESIS * SYSTEMATIC_REPEATS;
    let mut audit = ComputeAudit {
        full_matrix_candidate_repeats,
        full_matrix_training_crossfits: full_matrix_candidate_repeats,
        full_matrix_support_fits: full_matrix_candidate_repeats,
        ..ComputeAudit::default()
    };

    let (validation_references, baselines) =
        build_references_and_baselines(observed, base, &mut audit)?;
    let mut candidates = Vec::with_capacity(catalog.len() * LEARNERS_PER_HYPOTHESIS);
    let all_train = observed.train.indices();
    let all_validation = observed.validation.indices();

    for hypothesis in catalog {
        let specs = systematic_candidate_specs(&hypothesis.dag, &SYSTEMATIC_RIDGE_GRID);
        ensure!(
            specs.len() == LEARNERS_PER_HYPOTHESIS,
            "la matriz sistemática exige seis candidatos por hipótesis"
        );
        let mut repeats_by_candidate: Vec<Vec<CandidateRepeat>> = specs
            .iter()
            .map(|_| Vec::with_capacity(SYSTEMATIC_REPEATS))
            .collect();

        for repeat in 0..SYSTEMATIC_REPEATS {
            let candidate_seed = development_seed(base, repeat) + 13;
            // Una sola crossfit de train por hipótesis/repetición. Se conserva
            // en este bloque hasta completar los seis ajustes de segunda etapa.
            let train_nuisance = crossfit_nuisance(
                &observed.train,
                &hypothesis.dag.treatment_parents,
                &hypothesis.dag.outcome_parents,
                base.folds,
                candidate_seed,
                &base.treatment,
                &base.outcome,
                base.propensity_l2,
                base.outcome_ridge,
                base.probability_clip,
            )
            .with_context(|| {
                format!(
                    "crossfit train para hipótesis {} repeat {}",
                    hypothesis.hypothesis_id, repeat
                )
            })?;
            audit.dag_training_crossfits += 1;

            // Diagnóstico separado: ajusta en train y predice en validation.
            // No reutiliza las propensiones cross-fitted de train.
            let support = calculate_support(
                &observed.train,
                &observed.validation,
                &hypothesis.dag,
                base,
                &all_train,
                &all_validation,
            )?;
            audit.support_diagnostic_fits += 1;
            ensure!(
                support.n == observed.validation.n(),
                "soporte con n incorrecto para hipótesis {} repeat {}",
                hypothesis.hypothesis_id,
                repeat
            );

            let baseline = &baselines[repeat];
            let best_baseline = best_baseline_dr_loss(baseline)?;
            let validation_nuisance = &validation_references[repeat];
            for (candidate_index, spec) in specs.iter().enumerate() {
                let fitted =
                    laboratorio_cate_descubrimiento::discovery::fit_candidate_from_nuisance(
                        &observed.train,
                        &train_nuisance,
                        &hypothesis.dag,
                        spec.learner,
                        spec.second_stage_ridge,
                        candidate_seed,
                    )?;
                audit.second_stage_fits += 1;
                let tau = fitted.predict(&observed.validation)?;
                let dr_loss = checked_mse(&tau, &validation_nuisance.dr_pseudo, "DR loss")?;
                let ipw_loss = checked_mse(&tau, &validation_nuisance.ipw_pseudo, "IPW loss")?;
                repeats_by_candidate[candidate_index].push(CandidateRepeat {
                    repeat,
                    seed: candidate_seed,
                    dr_loss,
                    ipw_loss,
                    dr_loss_ratio_to_best_baseline: optional_loss_ratio(dr_loss, best_baseline),
                    mean_predicted_cate: checked_mean(&tau, "media de predicciones CATE")?,
                    support: support.clone(),
                    validation_predictions: tau,
                });
                audit.completed_candidate_repeats += 1;
            }
        }

        for (spec, repeats) in specs.into_iter().zip(repeats_by_candidate) {
            candidates.push(evaluate_candidate(
                &hypothesis.hypothesis_id,
                spec,
                repeats,
                &baselines,
            )?);
        }
    }

    let paired = summarize_pairs(&candidates)?;
    audit.shared_nuisance_second_stage_uses = audit
        .second_stage_fits
        .saturating_sub(audit.dag_training_crossfits);
    audit.training_crossfits_saved_vs_full_matrix = audit
        .full_matrix_training_crossfits
        .saturating_sub(audit.dag_training_crossfits);
    audit.support_fits_saved_vs_full_matrix = audit
        .full_matrix_support_fits
        .saturating_sub(audit.support_diagnostic_fits);
    audit.elapsed_seconds = started.elapsed().as_secs_f64();

    Ok(SystematicReport {
        schema_version: "3.0".into(),
        data_scope: "Solo observed_train y observed_validation; validation ya usada exploratoriamente; sin observed_test, truth, holdout ni contrafactuales.".into(),
        primary_metric: "DR-MSE medio sobre pseudo-outcomes DR cross-fitted de validation, comparado con el mejor baseline por repetición mediante ratio de medias; es un pseudo-loss exploratorio, no PEHE ni error contra el CATE verdadero.".into(),
        dag_tests_sha256,
        hypotheses: catalog.to_vec(),
        baselines,
        candidates,
        paired,
        audit,
        interpretation: "Evaluación sistemática exploratoria sobre validation ya utilizada. No es validación independiente, confirmación causal, prueba de robustez, autorización de producción ni evidencia sobre contrafactuales.".into(),
    })
}

fn validate_inputs(
    observed: &ObservedData,
    base: &Config,
    catalog: &[ExecutableHypothesis],
) -> Result<()> {
    ensure!(
        observed.train.n() > 0,
        "observed.train no puede estar vacío"
    );
    ensure!(
        observed.validation.n() > 0,
        "observed.validation no puede estar vacío"
    );
    ensure!(
        base.repeats == SYSTEMATIC_REPEATS,
        "runner sistemático v3 exige base.repeats=3"
    );
    ensure!(
        base.second_stage_ridge_grid.as_slice() == SYSTEMATIC_RIDGE_GRID.as_slice(),
        "runner sistemático v3 exige ridge grid [0.1, 1, 10]"
    );
    ensure!(
        !base.all_covariates.is_empty(),
        "all_covariates no puede estar vacío para el evaluador común"
    );
    let mut hypothesis_ids = std::collections::BTreeSet::new();
    for hypothesis in catalog {
        ensure!(
            !hypothesis.hypothesis_id.is_empty()
                && hypothesis.hypothesis_id.trim() == hypothesis.hypothesis_id,
            "hypothesis_id debe ser no vacío y sin espacios sobrantes"
        );
        ensure!(
            hypothesis_ids.insert(&hypothesis.hypothesis_id),
            "hypothesis_id duplicado: {}",
            hypothesis.hypothesis_id
        );
        ensure!(
            !hypothesis.dag.treatment_parents.is_empty()
                || !hypothesis.dag.outcome_parents.is_empty(),
            "la hipótesis {} no tiene covariables para la segunda etapa",
            hypothesis.hypothesis_id
        );
    }
    Ok(())
}

fn build_references_and_baselines(
    observed: &ObservedData,
    base: &Config,
    audit: &mut ComputeAudit,
) -> Result<(Vec<NuisancePrediction>, Vec<BaselineRepeat>)> {
    let mut validation_references = Vec::with_capacity(SYSTEMATIC_REPEATS);
    let mut baselines = Vec::with_capacity(SYSTEMATIC_REPEATS);
    let zeros = vec![0.0; observed.validation.n()];

    for repeat in 0..SYSTEMATIC_REPEATS {
        let seed = development_seed(base, repeat) + 77;
        let validation_reference = reference_nuisance(&observed.validation, base, seed)
            .with_context(|| format!("reference nuisance validation repeat {repeat}"))?;
        audit.validation_reference_fits += 1;
        let train_reference = reference_nuisance(&observed.train, base, seed)
            .with_context(|| format!("reference nuisance train repeat {repeat}"))?;
        audit.train_reference_fits += 1;

        // El ATE DR constante se estima solamente en train. Su homólogo de
        // validation se conserva como diagnóstico, nunca para ajustar el baseline.
        let train_dr_ate = checked_mean(&train_reference.dr_pseudo, "ATE DR de train")?;
        let constants = vec![train_dr_ate; observed.validation.n()];
        baselines.push(BaselineRepeat {
            repeat,
            seed,
            train_dr_ate,
            validation_dr_ate: checked_mean(
                &validation_reference.dr_pseudo,
                "ATE DR diagnóstico de validation",
            )?,
            zero_dr_loss: checked_mse(&zeros, &validation_reference.dr_pseudo, "baseline cero DR")?,
            constant_dr_loss: checked_mse(
                &constants,
                &validation_reference.dr_pseudo,
                "baseline ATE DR",
            )?,
            zero_ipw_loss: checked_mse(
                &zeros,
                &validation_reference.ipw_pseudo,
                "baseline cero IPW",
            )?,
            constant_ipw_loss: checked_mse(
                &constants,
                &validation_reference.ipw_pseudo,
                "baseline ATE DR contra IPW",
            )?,
        });
        validation_references.push(validation_reference);
    }
    Ok((validation_references, baselines))
}

fn calculate_support(
    train: &Dataset,
    validation: &Dataset,
    dag: &DagSpec,
    base: &Config,
    all_train: &[usize],
    all_validation: &[usize],
) -> Result<SupportReport> {
    let nuisance = fit_nuisance(
        train,
        validation,
        &dag.treatment_parents,
        &dag.outcome_parents,
        all_train,
        all_validation,
        &base.treatment,
        &base.outcome,
        base.propensity_l2,
        base.outcome_ridge,
        base.probability_clip,
    )?;
    support_report(
        validation,
        &base.all_covariates,
        &base.treatment,
        &nuisance.propensity_raw,
        base.probability_clip,
    )
}

fn best_baseline_dr_loss(baseline: &BaselineRepeat) -> Result<f64> {
    checked_finite(
        baseline.zero_dr_loss.min(baseline.constant_dr_loss),
        "mejor baseline DR por repetición",
    )
}

/// Devuelve None cuando la ratio no está definida; no aplica tolerancias ni
/// reemplaza el denominador por un epsilon.
fn optional_loss_ratio(numerator: f64, denominator: f64) -> Option<f64> {
    if !numerator.is_finite() || numerator < 0.0 || !denominator.is_finite() || denominator <= 0.0 {
        return None;
    }
    let ratio = numerator / denominator;
    ratio.is_finite().then_some(ratio)
}

#[derive(Debug, Clone, Copy)]
enum GateComparison {
    AtLeast,
    AtMost,
}

fn threshold_gate(
    value: Option<f64>,
    threshold: f64,
    comparison: GateComparison,
    label: &str,
    unavailable_reason: String,
) -> MetricEvaluation {
    let Some(value) = value else {
        return MetricEvaluation {
            value: None,
            state: MetricState::NoEvaluable,
            reason: unavailable_reason,
        };
    };
    if !value.is_finite() {
        return MetricEvaluation {
            value: None,
            state: MetricState::NoEvaluable,
            reason: format!("{label} produjo un valor agregado no finito"),
        };
    }
    let (passes, operator) = match comparison {
        GateComparison::AtLeast => (value >= threshold, ">="),
        GateComparison::AtMost => (value <= threshold, "<="),
    };
    MetricEvaluation {
        value: Some(value),
        state: if passes {
            MetricState::Pasa
        } else {
            MetricState::NoPasa
        },
        reason: format!(
            "gate {label}: valor observado {value} {operator} umbral {threshold}; resultado {}",
            if passes { "cumplido" } else { "no cumplido" }
        ),
    }
}

fn finite_metric(value: f64, reason: String) -> Result<MetricEvaluation> {
    checked_finite(value, "métrica agregada")?;
    Ok(MetricEvaluation {
        value: Some(value),
        state: MetricState::Pasa,
        reason,
    })
}

fn evaluate_candidate(
    hypothesis_id: &str,
    spec: CandidateSpec,
    repeats: Vec<CandidateRepeat>,
    baselines: &[BaselineRepeat],
) -> Result<CandidateEvaluation> {
    ensure!(!repeats.is_empty(), "candidato sin repeticiones");
    let candidate_id = format!("{hypothesis_id}__{}", spec.id());
    let mut dr_losses = Vec::with_capacity(repeats.len());
    let mut ipw_losses = Vec::with_capacity(repeats.len());
    let mut best_baselines = Vec::with_capacity(repeats.len());
    let mut support_fractions = Vec::with_capacity(repeats.len());
    let mut ess_fractions = Vec::with_capacity(repeats.len());
    let mut smd_abs = Vec::with_capacity(repeats.len());

    for repeat in &repeats {
        let baseline = baselines
            .iter()
            .find(|baseline| baseline.repeat == repeat.repeat)
            .with_context(|| format!("baseline ausente para repeat {}", repeat.repeat))?;
        dr_losses.push(checked_finite(repeat.dr_loss, "DR loss por repetición")?);
        ipw_losses.push(checked_finite(repeat.ipw_loss, "IPW loss por repetición")?);
        best_baselines.push(best_baseline_dr_loss(baseline)?);
        support_fractions.push(checked_finite(
            repeat.support.support_fraction,
            "support_fraction por repetición",
        )?);
        ess_fractions.push(checked_finite(
            repeat.support.ess_fraction,
            "ess_fraction por repetición",
        )?);
        smd_abs.push(checked_finite(
            repeat.support.max_weighted_smd_abs,
            "max_weighted_smd_abs por repetición",
        )?);
    }

    let mean_dr_loss = checked_mean(&dr_losses, "mean_dr_loss")?;
    let mean_ipw_loss = checked_mean(&ipw_losses, "mean_ipw_loss")?;
    let mean_best_baseline = checked_mean(&best_baselines, "mean_best_baseline_dr_loss")?;
    let min_support = support_fractions
        .into_iter()
        .reduce(f64::min)
        .context("soporte vacío")?;
    let min_ess = ess_fractions
        .into_iter()
        .reduce(f64::min)
        .context("ESS vacío")?;
    let max_smd = smd_abs.into_iter().reduce(f64::max).context("SMD vacío")?;
    let stability = seed_stability_rmse(&repeats)?;

    let support_gate = threshold_gate(
        Some(min_support),
        CORE_MIN_SUPPORT_FRACTION,
        GateComparison::AtLeast,
        "min_support_fraction",
        "soporte no disponible".into(),
    );
    let ess_gate = threshold_gate(
        Some(min_ess),
        CORE_MIN_ESS_FRACTION,
        GateComparison::AtLeast,
        "min_ess_fraction",
        "ESS no disponible".into(),
    );
    let smd_gate = threshold_gate(
        Some(max_smd),
        CORE_MAX_WEIGHTED_SMD_ABS,
        GateComparison::AtMost,
        "max_weighted_smd_abs",
        "SMD no disponible".into(),
    );
    let ratio = optional_loss_ratio(mean_dr_loss, mean_best_baseline);
    let ratio_gate = threshold_gate(
        ratio,
        CORE_MAX_LOSS_RATIO_TO_BEST_BASELINE,
        GateComparison::AtMost,
        "ratio de medias_DR_loss/mejor_baseline_DR_loss",
        format!(
            "ratio DR/mejor baseline no evaluable: media baseline={mean_best_baseline}; se requiere denominador finito > 0 y ratio finita"
        ),
    );
    let passes_all_core_gates = [&support_gate, &ess_gate, &smd_gate, &ratio_gate]
        .iter()
        .all(|gate| gate.state == MetricState::Pasa);

    Ok(CandidateEvaluation {
        candidate_id,
        hypothesis_id: hypothesis_id.into(),
        spec,
        execution_status: EXECUTION_EVALUATED.into(),
        metrics: CandidateMetrics {
            repeats_used: repeats.len(),
            mean_dr_loss: finite_metric(
                mean_dr_loss,
                "media finita de DR-MSE sobre repeats; pseudo-loss exploratorio sin gate individual".into(),
            )?,
            mean_ipw_loss: finite_metric(
                mean_ipw_loss,
                "media finita de IPW-MSE sobre repeats; pseudo-loss exploratorio sin gate individual".into(),
            )?,
            mean_best_baseline_dr_loss: finite_metric(
                mean_best_baseline,
                "media sobre repeats del mínimo entre DR-MSE del baseline cero y del ATE DR constante estimado en train".into(),
            )?,
            dr_loss_ratio_to_best_baseline: ratio_gate.clone(),
            min_support_fraction: support_gate.clone(),
            min_ess_fraction: ess_gate.clone(),
            max_weighted_smd_abs: smd_gate.clone(),
            seed_stability_rmse: finite_metric(
                stability,
                "RMSE finito de desviaciones de cada predicción respecto a su media por fila entre repeats; diagnóstico sin gate individual".into(),
            )?,
        },
        gates: CoreGateEvaluations {
            support: support_gate,
            ess: ess_gate,
            smd: smd_gate,
            dr_loss_ratio_to_best_baseline: ratio_gate,
        },
        repeats,
        passes_all_core_gates,
    })
}

/// RMSE de las desviaciones respecto a la media por fila entre repeticiones;
/// agrega todas las parejas repeat/fila en una sola población.
fn seed_stability_rmse(repeats: &[CandidateRepeat]) -> Result<f64> {
    ensure!(!repeats.is_empty(), "estabilidad sin repeticiones");
    let n_rows = repeats[0].validation_predictions.len();
    ensure!(n_rows > 0, "estabilidad con predicciones vacías");
    let mut centers = Vec::with_capacity(n_rows);
    for row in 0..n_rows {
        let values = repeats
            .iter()
            .map(|repeat| {
                ensure!(
                    repeat.validation_predictions.len() == n_rows,
                    "longitudes de predicción inconsistentes entre repeats"
                );
                checked_finite(
                    repeat.validation_predictions[row],
                    "predicción para estabilidad",
                )
            })
            .collect::<Result<Vec<_>>>()?;
        centers.push(checked_mean(&values, "media por fila entre repeats")?);
    }
    let squared_deviations = repeats
        .iter()
        .flat_map(|repeat| {
            repeat
                .validation_predictions
                .iter()
                .zip(&centers)
                .map(|(prediction, center)| (prediction - center).powi(2))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    checked_finite(
        checked_mean(&squared_deviations, "varianza de estabilidad")?.sqrt(),
        "seed_stability_rmse",
    )
}

fn checked_mean(values: &[f64], label: &str) -> Result<f64> {
    checked_finite(mean(values).with_context(|| label.to_string())?, label)
}

fn checked_mse(left: &[f64], right: &[f64], label: &str) -> Result<f64> {
    checked_finite(mse(left, right).with_context(|| label.to_string())?, label)
}

fn checked_finite(value: f64, label: &str) -> Result<f64> {
    ensure!(value.is_finite(), "{label} no es finito: {value}");
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dag() -> DagSpec {
        DagSpec {
            name: "dag_prueba".into(),
            description: "solo prueba de tipos".into(),
            adjustment_set: vec!["x".into()],
            treatment_parents: vec!["x".into()],
            outcome_parents: vec!["x".into()],
            negative_control_variable: "x".into(),
            test_exposure_exclusions: false,
        }
    }

    fn support(n: usize, repeat: usize) -> SupportReport {
        SupportReport {
            n,
            support_fraction: [0.9, 0.8, 1.0][repeat],
            ess_fraction: [0.7, 0.6, 0.8][repeat],
            max_weight: 2.0,
            weight_p95: 1.5,
            max_weighted_smd_abs: [0.1, 0.3, 0.2][repeat],
            clipping: [0.02, 0.98],
            interpretation: "fixture sintética".into(),
        }
    }

    fn baseline(repeat: usize, zero_dr: f64, constant_dr: f64) -> BaselineRepeat {
        BaselineRepeat {
            repeat,
            seed: 77 + repeat as u64,
            train_dr_ate: 0.0,
            validation_dr_ate: 0.0,
            zero_dr_loss: zero_dr,
            constant_dr_loss: constant_dr,
            zero_ipw_loss: 1.0,
            constant_ipw_loss: 1.0,
        }
    }

    fn repeat(repeat: usize, dr: f64, ipw: f64, predictions: [f64; 2]) -> CandidateRepeat {
        CandidateRepeat {
            repeat,
            seed: 13 + repeat as u64,
            dr_loss: dr,
            ipw_loss: ipw,
            dr_loss_ratio_to_best_baseline: Some(dr),
            mean_predicted_cate: (predictions[0] + predictions[1]) / 2.0,
            support: support(2, repeat),
            validation_predictions: predictions.to_vec(),
        }
    }

    #[test]
    fn ejecuta_toda_la_matriz_con_comparticion_y_semillas_del_protocolo() {
        use std::fs;
        use std::path::Path;

        fn observed(root: &Path) -> ObservedData {
            let dataset_dir = root
                .join("data_benchmark_causal/causal_benchmark_synthetic/datasets")
                .join("runner_sintetico");
            fs::create_dir_all(&dataset_dir).unwrap();
            let write_split = |split: &str, n: usize| {
                let mut csv = "row_id,d,y,x\n".to_string();
                for i in 0..n {
                    let x = i as f64 - (n as f64 - 1.0) / 2.0
                        + if split == "validation" { 0.4 } else { 0.0 };
                    let d = (i % 2) as f64;
                    let y = 0.2 + 0.35 * x + 0.75 * d + (i % 3) as f64 * 0.1;
                    csv.push_str(&format!("{split}_{i},{d},{y},{x}\n"));
                }
                let file = format!("observed_{split}.csv");
                fs::write(dataset_dir.join(&file), &csv).unwrap();
                let sha256 = laboratorio_cate::dataset::sha256_bytes(csv.as_bytes());
                (n, file, sha256)
            };
            let train = write_split("train", 12);
            let validation = write_split("validation", 8);
            let declarations = serde_json::json!({
                "splits": {
                    "train": {
                        "n_rows": train.0,
                        "file": train.1,
                        "file_sha256": train.2,
                    },
                    "validation": {
                        "n_rows": validation.0,
                        "file": validation.1,
                        "file_sha256": validation.2,
                    },
                }
            });
            fs::write(
                dataset_dir.join("splits.json"),
                serde_json::to_vec(&declarations).unwrap(),
            )
            .unwrap();
            ObservedData::load_development(root, "runner_sintetico", "d", "y", &["x".into()])
                .unwrap()
        }

        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        let observed = observed(&root);
        let base = Config {
            schema_version: "prueba".into(),
            protocol_id: "runner_sintetico".into(),
            official_root: root.clone(),
            output_root: root.join("salida_no_usada"),
            scenario: "runner_sintetico".into(),
            treatment: "d".into(),
            outcome: "y".into(),
            all_covariates: vec!["x".into()],
            calibration_variable: "x".into(),
            folds: 2,
            repeats: SYSTEMATIC_REPEATS,
            base_seed: 41,
            placebo_repetitions: 0,
            development_only: true,
            refit_on_train_validation: false,
            second_stage_ridge_grid: SYSTEMATIC_RIDGE_GRID.to_vec(),
            propensity_l2: 0.1,
            outcome_ridge: 0.1,
            probability_clip: [0.05, 0.95],
            thresholds: laboratorio_cate::config::Thresholds {
                min_support_fraction: 0.8,
                min_ess_fraction: 0.2,
                max_weighted_smd_abs: 0.25,
                alpha_conditional_independence: 0.05,
                refuted_dag_is_ineligible: true,
                negative_control_is_ineligible: false,
                max_loss_ratio_to_best_baseline: 1.0,
            },
            dags: Vec::new(),
        };
        let mut second_dag = dag();
        second_dag.name = "dag_prueba_2".into();
        second_dag.adjustment_set.clear();
        let catalog = vec![
            ExecutableHypothesis {
                hypothesis_id: "h1".into(),
                dag: dag(),
                identification_status: IdentificationStatus::Identificado,
                operational_note: "primera hipótesis sintética".into(),
            },
            ExecutableHypothesis {
                hypothesis_id: "h2".into(),
                dag: second_dag,
                identification_status: IdentificationStatus::Indeterminado,
                operational_note: "se ejecuta sin refiltrar identificación ni adjustment_set"
                    .into(),
            },
        ];

        let report = run_systematic(&observed, &base, &catalog, "hash-dags".into()).unwrap();
        assert_eq!(report.dag_tests_sha256, "hash-dags");
        assert_eq!(
            serde_json::to_value(&report.hypotheses).unwrap(),
            serde_json::to_value(&catalog).unwrap()
        );
        assert_eq!(report.candidates.len(), 2 * LEARNERS_PER_HYPOTHESIS);
        assert_eq!(report.paired.len(), 2 * SYSTEMATIC_RIDGE_GRID.len());
        assert_eq!(report.baselines.len(), SYSTEMATIC_REPEATS);

        for baseline in &report.baselines {
            assert_eq!(baseline.seed, development_seed(&base, baseline.repeat) + 77);
        }
        for hypothesis in &catalog {
            let candidates = report
                .candidates
                .iter()
                .filter(|candidate| candidate.hypothesis_id == hypothesis.hypothesis_id)
                .collect::<Vec<_>>();
            assert_eq!(candidates.len(), LEARNERS_PER_HYPOTHESIS);
            for candidate in candidates {
                assert_eq!(candidate.execution_status, EXECUTION_EVALUATED);
                assert_eq!(candidate.repeats.len(), SYSTEMATIC_REPEATS);
                assert_eq!(candidate.metrics.repeats_used, SYSTEMATIC_REPEATS);
                for repeat in &candidate.repeats {
                    assert_eq!(repeat.seed, development_seed(&base, repeat.repeat) + 13);
                    assert_eq!(repeat.validation_predictions.len(), 8);
                    assert_eq!(repeat.support.n, 8);
                }
                let evaluations = [
                    &candidate.metrics.mean_dr_loss,
                    &candidate.metrics.mean_ipw_loss,
                    &candidate.metrics.mean_best_baseline_dr_loss,
                    &candidate.metrics.dr_loss_ratio_to_best_baseline,
                    &candidate.metrics.min_support_fraction,
                    &candidate.metrics.min_ess_fraction,
                    &candidate.metrics.max_weighted_smd_abs,
                    &candidate.metrics.seed_stability_rmse,
                ];
                assert_eq!(evaluations.len(), 8);
                for evaluation in evaluations {
                    assert!(!evaluation.reason.trim().is_empty());
                    assert!(evaluation.value.is_some_and(|value| value.is_finite()));
                }
                assert_eq!(
                    candidate.passes_all_core_gates,
                    [
                        &candidate.gates.support,
                        &candidate.gates.ess,
                        &candidate.gates.smd,
                        &candidate.gates.dr_loss_ratio_to_best_baseline,
                    ]
                    .into_iter()
                    .all(|gate| gate.state == MetricState::Pasa)
                );
            }
        }
        for paired in &report.paired {
            assert_eq!(paired.n_pairs, SYSTEMATIC_REPEATS * 8);
            assert!(paired.rmse_ipw_minus_dr.is_finite());
            assert!(paired.mean_abs_difference.is_finite());
            assert!(paired.median_abs_difference.is_finite());
            assert!(paired.max_abs_difference.is_finite());
            assert!(paired.pearson.is_none_or(|value| value.is_finite()));
            assert!(paired.spearman.is_none_or(|value| value.is_finite()));
        }

        let audit = &report.audit;
        assert_eq!(audit.full_matrix_candidate_repeats, 36);
        assert_eq!(audit.completed_candidate_repeats, 36);
        assert_eq!(audit.second_stage_fits, 36);
        assert_eq!(audit.dag_training_crossfits, 6);
        assert_eq!(audit.support_diagnostic_fits, 6);
        assert_eq!(audit.validation_reference_fits, 3);
        assert_eq!(audit.train_reference_fits, 3);
        assert_eq!(audit.full_matrix_training_crossfits, 36);
        assert_eq!(audit.full_matrix_support_fits, 36);
        assert_eq!(audit.training_crossfits_saved_vs_full_matrix, 30);
        assert_eq!(audit.support_fits_saved_vs_full_matrix, 30);
        assert_eq!(audit.shared_nuisance_second_stage_uses, 30);
        assert!(report.audit.elapsed_seconds.is_finite());
        assert!(serde_json::to_string(&report).is_ok());
    }

    #[test]
    fn declara_exactamente_seis_specs_en_orden_estable() {
        let specs = systematic_candidate_specs(&dag(), &SYSTEMATIC_RIDGE_GRID);
        assert_eq!(specs.len(), 6);
        assert_eq!(specs[0].learner, LearnerKind::Ipw);
        assert_eq!(specs[0].second_stage_ridge, 0.1);
        assert_eq!(specs[2].learner, LearnerKind::Ipw);
        assert_eq!(specs[2].second_stage_ridge, 10.0);
        assert_eq!(specs[3].learner, LearnerKind::Dr);
        assert_eq!(specs[5].second_stage_ridge, 10.0);
    }

    #[test]
    fn resume_ratio_de_medias_estabilidad_y_gates_sin_perdida_de_finitud() {
        let repeats = vec![
            repeat(0, 2.0, 3.0, [0.0, 2.0]),
            repeat(1, 4.0, 5.0, [2.0, 4.0]),
            repeat(2, 6.0, 7.0, [4.0, 6.0]),
        ];
        let baselines = vec![
            baseline(0, 2.0, 4.0),
            baseline(1, 3.0, 1.0),
            baseline(2, 2.0, 2.0),
        ];
        let candidate = evaluate_candidate(
            "h1",
            CandidateSpec {
                dag: "dag_prueba".into(),
                learner: LearnerKind::Dr,
                second_stage_ridge: 1.0,
            },
            repeats,
            &baselines,
        )
        .unwrap();
        let metrics = &candidate.metrics;
        assert_eq!(metrics.mean_dr_loss.value, Some(4.0));
        assert_eq!(metrics.mean_ipw_loss.value, Some(5.0));
        assert_eq!(metrics.mean_best_baseline_dr_loss.value, Some(5.0 / 3.0));
        assert!(
            (metrics.dr_loss_ratio_to_best_baseline.value.unwrap() - 2.4).abs() < 1e-12,
            "debe ser ratio de medias, no media de ratios"
        );
        assert_eq!(metrics.min_support_fraction.value, Some(0.8));
        assert_eq!(metrics.min_ess_fraction.value, Some(0.6));
        assert_eq!(metrics.max_weighted_smd_abs.value, Some(0.3));
        assert!(
            (metrics.seed_stability_rmse.value.unwrap() - (8.0_f64 / 3.0).sqrt()).abs() < 1e-12
        );
        assert_eq!(candidate.gates.support.state, MetricState::Pasa);
        assert_eq!(candidate.gates.ess.state, MetricState::Pasa);
        assert_eq!(candidate.gates.smd.state, MetricState::NoPasa);
        assert_eq!(
            candidate.gates.dr_loss_ratio_to_best_baseline.state,
            MetricState::NoPasa
        );
        assert!(!candidate.passes_all_core_gates);
        for value in [
            metrics.mean_dr_loss.value,
            metrics.mean_ipw_loss.value,
            metrics.mean_best_baseline_dr_loss.value,
            metrics.seed_stability_rmse.value,
        ]
        .into_iter()
        .flatten()
        {
            assert!(value.is_finite());
        }
    }

    #[test]
    fn los_cuatro_limites_core_son_inclusivos_y_suficientes() {
        let mut repeats = vec![
            repeat(0, 2.0, 90.0, [0.0, 2.0]),
            repeat(1, 2.0, 91.0, [2.0, 4.0]),
            repeat(2, 2.0, 92.0, [4.0, 6.0]),
        ];
        for repeat in &mut repeats {
            repeat.support.support_fraction = 0.8;
            repeat.support.ess_fraction = 0.2;
            repeat.support.max_weighted_smd_abs = 0.25;
        }
        let baselines = vec![
            baseline(0, 2.0, 4.0),
            baseline(1, 2.0, 4.0),
            baseline(2, 2.0, 4.0),
        ];
        let candidate = evaluate_candidate(
            "h1",
            CandidateSpec {
                dag: "dag_prueba".into(),
                learner: LearnerKind::Dr,
                second_stage_ridge: 1.0,
            },
            repeats,
            &baselines,
        )
        .unwrap();

        assert_eq!(candidate.gates.support.value, Some(0.8));
        assert_eq!(candidate.gates.ess.value, Some(0.2));
        assert_eq!(candidate.gates.smd.value, Some(0.25));
        assert_eq!(
            candidate.gates.dr_loss_ratio_to_best_baseline.value,
            Some(1.0)
        );
        for gate in [
            &candidate.gates.support,
            &candidate.gates.ess,
            &candidate.gates.smd,
            &candidate.gates.dr_loss_ratio_to_best_baseline,
        ] {
            assert_eq!(gate.state, MetricState::Pasa, "{}", gate.reason);
        }
        assert!(candidate.passes_all_core_gates);
        assert_eq!(candidate.metrics.mean_ipw_loss.value, Some(91.0));
    }

    #[test]
    fn baseline_cero_hace_la_ratio_no_evaluable_sin_nan() {
        let mut repeat = repeat(0, 2.0, 3.0, [0.0, 2.0]);
        repeat.dr_loss_ratio_to_best_baseline = optional_loss_ratio(2.0, 0.0);
        assert_eq!(repeat.dr_loss_ratio_to_best_baseline, None);
        let candidate = evaluate_candidate(
            "h1",
            CandidateSpec {
                dag: "dag_prueba".into(),
                learner: LearnerKind::Dr,
                second_stage_ridge: 0.1,
            },
            vec![repeat],
            &[baseline(0, 0.0, 0.0)],
        )
        .unwrap();
        assert_eq!(
            candidate.metrics.dr_loss_ratio_to_best_baseline.state,
            MetricState::NoEvaluable
        );
        assert_eq!(candidate.metrics.dr_loss_ratio_to_best_baseline.value, None);
        assert!(
            candidate
                .metrics
                .dr_loss_ratio_to_best_baseline
                .reason
                .contains("denominador")
        );
        assert!(!candidate.passes_all_core_gates);
        assert!(
            serde_json::to_string(&candidate).is_ok(),
            "el reporte no debe depender de serializar NaN o infinito"
        );
    }
}
