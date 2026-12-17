use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use anyhow::{Result, bail};
use laboratorio_cate::config::{Config, DagSpec};
use laboratorio_cate::dataset::{Dataset, ObservedData};
use laboratorio_cate::learners::{
    BaselineRepeat, CandidateRepeat, CandidateSpec, FittedCandidate, cate_features,
    development_seed, reference_nuisance,
};
use laboratorio_cate::model::{
    LearnerKind, NuisancePrediction, RidgeModel, SupportReport, crossfit_nuisance, fit_nuisance,
    mean, mse, support_report,
};
use serde::{Deserialize, Serialize};

use crate::config::DiscoverySpec;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProvisionalMetrics {
    pub repeats_used: usize,
    pub mean_dr_loss: f64,
    pub mean_ipw_loss: f64,
    pub mean_best_baseline_dr_loss: f64,
    pub dr_loss_ratio_to_best_baseline: f64,
    pub min_support_fraction: f64,
    pub min_ess_fraction: f64,
    pub max_weighted_smd_abs: f64,
    pub seed_stability_rmse: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateRecord {
    pub candidate_id: String,
    pub spec: CandidateSpec,
    pub state: String,
    pub decision_stage: String,
    pub reasons: Vec<String>,
    pub metrics: Option<ProvisionalMetrics>,
    pub repeats: Vec<CandidateRepeat>,
    pub finalist: bool,
    pub eligible: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DagScreen {
    pub dag: String,
    pub refuted: bool,
    pub status: String,
    pub reasons: Vec<String>,
    pub support_by_repeat: Vec<SupportReport>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ComputeAudit {
    pub full_matrix_candidate_repeats: usize,
    pub full_matrix_training_crossfits: usize,
    pub full_matrix_support_fits: usize,
    pub completed_candidate_repeats: usize,
    pub dag_training_crossfits: usize,
    pub support_diagnostic_fits: usize,
    pub validation_reference_fits: usize,
    pub train_reference_fits: usize,
    pub second_stage_fits: usize,
    pub shared_nuisance_second_stage_uses: usize,
    pub training_crossfits_saved_vs_full_matrix: usize,
    pub support_fits_saved_vs_full_matrix: usize,
    pub elapsed_seconds: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveryReport {
    pub schema_version: String,
    pub data_scope: String,
    pub mode: String,
    pub primary_metric: String,
    pub schedule: DiscoverySpec,
    pub dag_tests_sha256: String,
    pub baselines: Vec<BaselineRepeat>,
    pub dag_screens: Vec<DagScreen>,
    pub candidates: Vec<CandidateRecord>,
    pub audit: ComputeAudit,
    pub interpretation: String,
}

pub fn fit_candidate_from_nuisance(
    train: &Dataset,
    nuisance: &NuisancePrediction,
    dag: &DagSpec,
    learner: LearnerKind,
    lambda: f64,
    seed: u64,
) -> Result<FittedCandidate> {
    let targets = match learner {
        LearnerKind::Ipw => &nuisance.ipw_pseudo,
        LearnerKind::Dr => &nuisance.dr_pseudo,
    };
    let feature_names = cate_features(dag);
    let x = train.matrix(&feature_names, &train.indices())?;
    let second_stage = RidgeModel::fit(&x, targets, lambda)?;
    Ok(FittedCandidate {
        spec: CandidateSpec {
            dag: dag.name.clone(),
            learner,
            second_stage_ridge: lambda,
        },
        feature_names,
        second_stage,
        seed,
    })
}

pub fn run_discovery(
    observed: &ObservedData,
    config: &Config,
    discovery: &DiscoverySpec,
    refuted_dags: &BTreeMap<String, bool>,
    dag_tests_sha256: String,
) -> Result<DiscoveryReport> {
    let started = Instant::now();
    let mut candidates = Vec::new();
    for dag in &config.dags {
        for learner in [LearnerKind::Ipw, LearnerKind::Dr] {
            for &lambda in &config.second_stage_ridge_grid {
                let spec = CandidateSpec {
                    dag: dag.name.clone(),
                    learner,
                    second_stage_ridge: lambda,
                };
                candidates.push(CandidateRecord {
                    candidate_id: spec.id(),
                    spec,
                    state: "declared".into(),
                    decision_stage: "declared_before_results".into(),
                    reasons: Vec::new(),
                    metrics: None,
                    repeats: Vec::new(),
                    finalist: false,
                    eligible: false,
                });
            }
        }
    }
    run_discovery_with_budget(
        observed,
        config,
        refuted_dags,
        dag_tests_sha256,
        discovery,
        candidates,
        started,
    )
}

fn run_discovery_with_budget(
    observed: &ObservedData,
    config: &Config,
    refuted_dags: &BTreeMap<String, bool>,
    dag_tests_sha256: String,
    discovery: &DiscoverySpec,
    mut candidates: Vec<CandidateRecord>,
    started: Instant,
) -> Result<DiscoveryReport> {
    validate_schedule(discovery, config.repeats)?;
    let train = &observed.train;
    let validation = &observed.validation;
    let mut screens = Vec::new();
    let mut active = Vec::new();
    let mut support_cache: BTreeMap<(usize, usize), SupportReport> = BTreeMap::new();
    let mut training_cache: BTreeMap<(usize, usize), NuisancePrediction> = BTreeMap::new();
    let mut validation_cache: BTreeMap<usize, NuisancePrediction> = BTreeMap::new();
    let mut baselines: BTreeMap<usize, BaselineRepeat> = BTreeMap::new();
    let mut audit = ComputeAudit {
        full_matrix_candidate_repeats: candidates.len() * config.repeats,
        ..ComputeAudit::default()
    };
    audit.full_matrix_training_crossfits = audit.full_matrix_candidate_repeats;
    audit.full_matrix_support_fits = audit.full_matrix_candidate_repeats;
    // Primera puerta: estructura y soporte antes de gastar una sola segunda etapa.
    for (dag_index, dag) in config.dags.iter().enumerate() {
        let refuted = refuted_dags.get(&dag.name).copied().unwrap_or(true);
        let mut reasons = refutation_reasons(refuted, config);
        let block_refuted = discovery.screen_refuted_dags_before_fitting
            && config.thresholds.refuted_dag_is_ineligible
            && refuted;
        let mut blocked = block_refuted;
        if !blocked {
            let support = calculate_support(train, validation, dag, config)?;
            audit.support_diagnostic_fits += 1;
            let failures = support_reasons(&support, config);
            reasons.extend(failures.clone());
            support_cache.insert((dag_index, 0), support);
            if discovery.screen_failed_support_before_fitting && !failures.is_empty() {
                blocked = true;
            }
        }
        let status = if blocked {
            "discarded_before_cate_fitting"
        } else {
            "screened_in_provisionally"
        };
        for (index, candidate) in candidates.iter_mut().enumerate() {
            if candidate.spec.dag != dag.name {
                continue;
            }
            if blocked {
                candidate.state = status.into();
                candidate.decision_stage = "initial_dag_and_support_screen".into();
                candidate.reasons = reasons.clone();
            } else {
                candidate.state = "active_round_1".into();
                candidate.decision_stage = "pilot_before_first_repeat".into();
                active.push(index);
            }
        }
        screens.push(DagScreen {
            dag: dag.name.clone(),
            refuted,
            status: if blocked {
                status.into()
            } else {
                "pilot_support_recorded".into()
            },
            reasons,
            support_by_repeat: support_cache
                .get(&(dag_index, 0))
                .cloned()
                .into_iter()
                .collect(),
        });
    }

    let mut previous_budget = 0;
    let n_rounds = discovery.round_repeats.len();
    for (round_index, &budget) in discovery.round_repeats.iter().enumerate() {
        if active.is_empty() {
            break;
        }
        for repeat in previous_budget..budget {
            let dag_indices = config
                .dags
                .iter()
                .enumerate()
                .filter_map(|(index, dag)| {
                    active
                        .iter()
                        .any(|id| candidates[*id].spec.dag == dag.name)
                        .then_some(index)
                })
                .collect::<Vec<_>>();
            for dag_index in dag_indices {
                let dag = &config.dags[dag_index];
                let ids = active
                    .iter()
                    .copied()
                    .filter(|id| candidates[*id].spec.dag == dag.name)
                    .collect::<Vec<_>>();
                if ids.is_empty() {
                    continue;
                }
                if !support_cache.contains_key(&(dag_index, repeat)) {
                    let support = calculate_support(train, validation, dag, config)?;
                    audit.support_diagnostic_fits += 1;
                    screens[dag_index].support_by_repeat.push(support.clone());
                    let failures = support_reasons(&support, config);
                    screens[dag_index].reasons.extend(failures.iter().cloned());
                    screens[dag_index].reasons = deduplicate(screens[dag_index].reasons.clone());
                    if discovery.screen_failed_support_before_fitting && !failures.is_empty() {
                        screens[dag_index].status = "discarded_support_during_expansion".into();
                        for id in &ids {
                            let candidate = &mut candidates[*id];
                            candidate.state = "discarded_support_during_expansion".into();
                            candidate.decision_stage = format!("repeat_{repeat}_support");
                            candidate.reasons.extend(failures.clone());
                        }
                        active.retain(|id| !ids.contains(id));
                        support_cache.insert((dag_index, repeat), support);
                        continue;
                    }
                    support_cache.insert((dag_index, repeat), support);
                }
                ensure_baseline(
                    train,
                    validation,
                    config,
                    repeat,
                    &mut validation_cache,
                    &mut baselines,
                    &mut audit,
                )?;
                let seed = development_seed(config, repeat) + 13;
                if !training_cache.contains_key(&(dag_index, repeat)) {
                    training_cache.insert(
                        (dag_index, repeat),
                        crossfit_nuisance(
                            train,
                            &dag.treatment_parents,
                            &dag.outcome_parents,
                            config.folds,
                            seed,
                            &config.treatment,
                            &config.outcome,
                            config.propensity_l2,
                            config.outcome_ridge,
                            config.probability_clip,
                        )?,
                    );
                    audit.dag_training_crossfits += 1;
                }
                let nuisance = &training_cache[&(dag_index, repeat)];
                let validation_nuisance = &validation_cache[&repeat];
                let baseline = &baselines[&repeat];
                let support = support_cache[&(dag_index, repeat)].clone();
                for id in ids {
                    let learner = candidates[id].spec.learner;
                    let lambda = candidates[id].spec.second_stage_ridge;
                    let fitted =
                        fit_candidate_from_nuisance(train, nuisance, dag, learner, lambda, seed)?;
                    let tau = fitted.predict(validation)?;
                    let dr_loss = mse(&tau, &validation_nuisance.dr_pseudo)?;
                    let ipw_loss = mse(&tau, &validation_nuisance.ipw_pseudo)?;
                    let best_baseline = baseline.zero_dr_loss.min(baseline.constant_dr_loss);
                    let candidate = &mut candidates[id];
                    candidate.repeats.push(CandidateRepeat {
                        repeat,
                        seed,
                        dr_loss,
                        ipw_loss,
                        dr_loss_ratio_to_best_baseline: finite_ratio(dr_loss, best_baseline)?,
                        mean_predicted_cate: mean(&tau)?,
                        support: support.clone(),
                        validation_predictions: tau,
                    });
                    candidate.state = format!("active_after_repeat_{repeat}");
                    candidate.decision_stage = format!("round_{}_repeat_{repeat}", round_index + 1);
                    candidate.metrics = Some(provisional_metrics(candidate, &baselines)?);
                    audit.second_stage_fits += 1;
                }
            }
        }
        apply_provisional_loss_gate(
            &mut candidates,
            &mut active,
            discovery.provisional_loss_gate,
            config,
            budget,
        );
        if round_index + 1 < n_rounds {
            let keep = survivor_count(active.len(), discovery.keep_fraction);
            active = retain_best(
                &mut candidates,
                active,
                keep,
                "discarded_successive_halving",
                format!("end_of_round_{}_budget_{budget}", round_index + 1),
                "Presupuesto adaptativo: ranking provisional fuera del grupo retenido; no es una refutación del DAG ni del CATE.".to_string(),
            );
        }
        previous_budget = budget;
    }

    // Sólo los finalistas completos pueden desencadenar la robustez.
    let finalist_count = active.len().min(discovery.max_finalists);
    active = retain_best(
        &mut candidates,
        active,
        finalist_count,
        "completed_not_finalist",
        "finalist_cap_after_final_budget".into(),
        "Completó el presupuesto asignado, pero quedó fuera del máximo de dos finalistas para robustez; no se reinterpreta como elegibilidad o inelegibilidad.".into(),
    );
    for id in active {
        let candidate = &mut candidates[id];
        candidate.finalist = true;
        let mut reasons = candidate.reasons.clone();
        reasons.extend(refutation_reasons(
            refuted_dags
                .get(&candidate.spec.dag)
                .copied()
                .unwrap_or(true),
            config,
        ));
        if let Some(metrics) = &candidate.metrics {
            reasons.extend(metric_gate_reasons(metrics, config));
        } else {
            reasons.push("sin repeticiones CATE evaluadas".into());
        }
        candidate.reasons = deduplicate(reasons);
        candidate.eligible =
            candidate.reasons.is_empty() && candidate.repeats.len() == config.repeats;
        if !candidate.eligible && candidate.repeats.len() != config.repeats {
            candidate.reasons.push(format!(
                "presupuesto incompleto: {} de {} repeticiones",
                candidate.repeats.len(),
                config.repeats
            ));
        }
        candidate.state = if candidate.eligible {
            "eligible_discovery_finalist".into()
        } else {
            "completed_finalist_ineligible".into()
        };
        candidate.decision_stage = "final_after_all_assigned_repeats".into();
    }

    for screen in &mut screens {
        let related = candidates
            .iter()
            .filter(|candidate| candidate.spec.dag == screen.dag)
            .collect::<Vec<_>>();
        if related.iter().any(|candidate| candidate.eligible) {
            screen.status = "retained_with_eligible_finalist".into();
        } else if related.iter().any(|candidate| candidate.finalist) {
            screen.status = "retained_without_eligible_finalist".into();
        }
    }
    audit.completed_candidate_repeats = candidates.iter().map(|c| c.repeats.len()).sum();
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
    Ok(DiscoveryReport {
        schema_version: "2.0".into(),
        data_scope: "Solo observed_train y observed_validation; ningún test, truth o contrafactual.".into(),
        mode: "screening_adaptativo_y_successive_halving_en_desarrollo; no_confirmatorio".into(),
        primary_metric: "DR-MSE en pseudo-outcomes cross-fitted de validación; no PEHE ni tau verdadero.".into(),
        schedule: discovery.clone(),
        dag_tests_sha256,
        baselines: baselines.into_values().collect(),
        dag_screens: screens,
        candidates,
        audit,
        interpretation: "El descarte temprano y la reutilización de validation son exploratorios, pueden cambiar el conjunto seleccionado frente a la matriz exhaustiva y no certifican identificación, CATE individual o producción.".into(),
    })
}

fn validate_schedule(discovery: &DiscoverySpec, configured_repeats: usize) -> Result<()> {
    if discovery.round_repeats.first() != Some(&1)
        || discovery.round_repeats.last() != Some(&configured_repeats)
        || discovery.round_repeats.windows(2).any(|w| w[0] >= w[1])
        || !discovery.keep_fraction.is_finite()
        || discovery.keep_fraction <= 0.0
        || discovery.keep_fraction > 1.0
        || discovery.max_finalists == 0
    {
        bail!("presupuesto de descubrimiento inconsistente con la configuración base");
    }
    Ok(())
}

fn calculate_support(
    train: &Dataset,
    validation: &Dataset,
    dag: &DagSpec,
    config: &Config,
) -> Result<SupportReport> {
    let nuisance = fit_nuisance(
        train,
        validation,
        &dag.treatment_parents,
        &dag.outcome_parents,
        &train.indices(),
        &validation.indices(),
        &config.treatment,
        &config.outcome,
        config.propensity_l2,
        config.outcome_ridge,
        config.probability_clip,
    )?;
    support_report(
        validation,
        &config.all_covariates,
        &config.treatment,
        &nuisance.propensity_raw,
        config.probability_clip,
    )
}

#[allow(clippy::too_many_arguments)]
fn ensure_baseline(
    train: &Dataset,
    validation: &Dataset,
    config: &Config,
    repeat: usize,
    validation_cache: &mut BTreeMap<usize, NuisancePrediction>,
    baselines: &mut BTreeMap<usize, BaselineRepeat>,
    audit: &mut ComputeAudit,
) -> Result<()> {
    if baselines.contains_key(&repeat) {
        return Ok(());
    }
    let seed = development_seed(config, repeat) + 77;
    if !validation_cache.contains_key(&repeat) {
        validation_cache.insert(repeat, reference_nuisance(validation, config, seed)?);
        audit.validation_reference_fits += 1;
    }
    let train_nuisance = reference_nuisance(train, config, seed)?;
    audit.train_reference_fits += 1;
    let constant = mean(&train_nuisance.dr_pseudo)?;
    let zeros = vec![0.0; validation.n()];
    let constants = vec![constant; validation.n()];
    let validation_nuisance = &validation_cache[&repeat];
    baselines.insert(
        repeat,
        BaselineRepeat {
            repeat,
            seed,
            train_dr_ate: constant,
            validation_dr_ate: mean(&validation_nuisance.dr_pseudo)?,
            zero_dr_loss: mse(&zeros, &validation_nuisance.dr_pseudo)?,
            constant_dr_loss: mse(&constants, &validation_nuisance.dr_pseudo)?,
            zero_ipw_loss: mse(&zeros, &validation_nuisance.ipw_pseudo)?,
            constant_ipw_loss: mse(&constants, &validation_nuisance.ipw_pseudo)?,
        },
    );
    Ok(())
}

fn provisional_metrics(
    candidate: &CandidateRecord,
    baselines: &BTreeMap<usize, BaselineRepeat>,
) -> Result<ProvisionalMetrics> {
    if candidate.repeats.is_empty() {
        bail!("no se resume un candidato sin repeticiones");
    }
    let chosen = candidate
        .repeats
        .iter()
        .map(|repeat| {
            baselines
                .get(&repeat.repeat)
                .ok_or_else(|| anyhow::anyhow!("baseline ausente para una repetición"))
        })
        .collect::<Result<Vec<_>>>()?;
    let dr = mean(
        &candidate
            .repeats
            .iter()
            .map(|repeat| repeat.dr_loss)
            .collect::<Vec<_>>(),
    )?;
    let baseline = mean(
        &chosen
            .iter()
            .map(|repeat| repeat.zero_dr_loss.min(repeat.constant_dr_loss))
            .collect::<Vec<_>>(),
    )?;
    let n_validation = candidate.repeats[0].validation_predictions.len();
    let mut centers = vec![0.0; n_validation];
    for repeat in &candidate.repeats {
        if repeat.validation_predictions.len() != n_validation {
            bail!("predicciones de longitud inconsistente");
        }
        for (index, prediction) in repeat.validation_predictions.iter().enumerate() {
            centers[index] += prediction / candidate.repeats.len() as f64;
        }
    }
    let deviations = candidate
        .repeats
        .iter()
        .flat_map(|repeat| {
            repeat
                .validation_predictions
                .iter()
                .zip(centers.iter())
                .map(|(prediction, center)| (prediction - center).powi(2))
        })
        .collect::<Vec<_>>();
    Ok(ProvisionalMetrics {
        repeats_used: candidate.repeats.len(),
        mean_dr_loss: dr,
        mean_ipw_loss: mean(
            &candidate
                .repeats
                .iter()
                .map(|repeat| repeat.ipw_loss)
                .collect::<Vec<_>>(),
        )?,
        mean_best_baseline_dr_loss: baseline,
        dr_loss_ratio_to_best_baseline: finite_ratio(dr, baseline)?,
        min_support_fraction: candidate
            .repeats
            .iter()
            .map(|repeat| repeat.support.support_fraction)
            .fold(f64::INFINITY, f64::min),
        min_ess_fraction: candidate
            .repeats
            .iter()
            .map(|repeat| repeat.support.ess_fraction)
            .fold(f64::INFINITY, f64::min),
        max_weighted_smd_abs: candidate
            .repeats
            .iter()
            .map(|repeat| repeat.support.max_weighted_smd_abs)
            .fold(0.0, f64::max),
        seed_stability_rmse: mean(&deviations)?.sqrt(),
    })
}

fn apply_provisional_loss_gate(
    candidates: &mut [CandidateRecord],
    active: &mut Vec<usize>,
    enabled: bool,
    config: &Config,
    budget: usize,
) {
    if !enabled {
        return;
    }
    let rejected = active
        .iter()
        .copied()
        .filter(|id| {
            candidates[*id].metrics.as_ref().is_some_and(|metrics| {
                metrics.dr_loss_ratio_to_best_baseline
                    > config.thresholds.max_loss_ratio_to_best_baseline
            })
        })
        .collect::<BTreeSet<_>>();
    for id in &rejected {
        let candidate = &mut candidates[*id];
        candidate.state = "discarded_provisional_loss_gate".into();
        candidate.decision_stage = format!("loss_gate_at_budget_{budget}");
        candidate
            .reasons
            .push("ratio provisional DR-loss/mejor baseline excede el umbral preregistrado".into());
    }
    active.retain(|id| !rejected.contains(id));
}

fn retain_best(
    candidates: &mut [CandidateRecord],
    mut active: Vec<usize>,
    keep: usize,
    discarded_state: &str,
    stage: String,
    reason: String,
) -> Vec<usize> {
    active.sort_by(|left, right| compare_candidates(&candidates[*left], &candidates[*right]));
    for id in active.iter().skip(keep) {
        candidates[*id].state = discarded_state.into();
        candidates[*id].decision_stage = stage.clone();
        candidates[*id].reasons.push(reason.clone());
    }
    active.truncate(keep);
    active
}

fn compare_candidates(left: &CandidateRecord, right: &CandidateRecord) -> std::cmp::Ordering {
    let left_loss = left
        .metrics
        .as_ref()
        .map(|metrics| metrics.mean_dr_loss)
        .unwrap_or(f64::INFINITY);
    let right_loss = right
        .metrics
        .as_ref()
        .map(|metrics| metrics.mean_dr_loss)
        .unwrap_or(f64::INFINITY);
    left_loss
        .total_cmp(&right_loss)
        .then_with(|| match (left.spec.learner, right.spec.learner) {
            (LearnerKind::Dr, LearnerKind::Ipw) => std::cmp::Ordering::Less,
            (LearnerKind::Ipw, LearnerKind::Dr) => std::cmp::Ordering::Greater,
            _ => std::cmp::Ordering::Equal,
        })
        .then_with(|| {
            right
                .spec
                .second_stage_ridge
                .total_cmp(&left.spec.second_stage_ridge)
        })
        .then_with(|| left.candidate_id.cmp(&right.candidate_id))
}

fn refutation_reasons(refuted: bool, config: &Config) -> Vec<String> {
    if refuted && config.thresholds.refuted_dag_is_ineligible {
        vec!["DAG refutado por la batería preregistrada con corrección FDR".into()]
    } else {
        Vec::new()
    }
}

fn support_reasons(support: &SupportReport, config: &Config) -> Vec<String> {
    let mut reasons = Vec::new();
    if support.support_fraction < config.thresholds.min_support_fraction {
        reasons.push("fracción mínima de soporte por debajo del umbral".into());
    }
    if support.ess_fraction < config.thresholds.min_ess_fraction {
        reasons.push("ESS efectivo por debajo del umbral".into());
    }
    if support.max_weighted_smd_abs > config.thresholds.max_weighted_smd_abs {
        reasons.push("SMD ponderado máximo por encima del umbral".into());
    }
    reasons
}

fn metric_gate_reasons(metrics: &ProvisionalMetrics, config: &Config) -> Vec<String> {
    let mut reasons = Vec::new();
    if metrics.min_support_fraction < config.thresholds.min_support_fraction {
        reasons.push("soporte mínimo insuficiente en las repeticiones evaluadas".into());
    }
    if metrics.min_ess_fraction < config.thresholds.min_ess_fraction {
        reasons.push("ESS mínimo insuficiente en las repeticiones evaluadas".into());
    }
    if metrics.max_weighted_smd_abs > config.thresholds.max_weighted_smd_abs {
        reasons.push("SMD ponderado máximo excede el umbral en las repeticiones evaluadas".into());
    }
    if metrics.dr_loss_ratio_to_best_baseline > config.thresholds.max_loss_ratio_to_best_baseline {
        reasons.push("no mejora el mejor baseline cero/constante bajo DR-loss".into());
    }
    reasons
}

fn finite_ratio(numerator: f64, baseline: f64) -> Result<f64> {
    if !numerator.is_finite() || numerator < 0.0 || !baseline.is_finite() || baseline <= 0.0 {
        bail!("ratio DR/baseline inválido: {numerator}/{baseline}");
    }
    let ratio = numerator / baseline;
    if !ratio.is_finite() {
        bail!("ratio DR/baseline no finito: {numerator}/{baseline}");
    }
    Ok(ratio)
}

fn deduplicate(reasons: Vec<String>) -> Vec<String> {
    reasons
        .into_iter()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn survivor_count(n: usize, fraction: f64) -> usize {
    if n == 0 {
        0
    } else {
        ((n as f64 * fraction).ceil() as usize).clamp(1, n)
    }
}

#[cfg(test)]
mod tests {
    use laboratorio_cate::learners::fit_candidate;

    use super::*;

    #[test]
    fn successive_halving_conserva_la_fraccion_antes_del_cupo_final() {
        assert_eq!(survivor_count(12, 0.5), 6);
        assert_eq!(survivor_count(6, 0.5), 3);
        assert_eq!(survivor_count(2, 0.5), 1);
        assert_eq!(survivor_count(1, 0.5), 1);
        assert_eq!(survivor_count(0, 0.5), 0);
    }

    #[test]
    fn cache_compartida_reproduce_exactamente_el_candidato_v1() {
        let n = 40;
        let x = (0..n).map(|i| (i % 9) as f64 - 4.0).collect::<Vec<_>>();
        let z = (0..n).map(|i| (i % 7) as f64 - 3.0).collect::<Vec<_>>();
        let treatment = (0..n).map(|i| f64::from(i % 3 == 0)).collect::<Vec<_>>();
        let outcome = (0..n)
            .map(|i| 5.0 + 2.0 * x[i] + treatment[i] * (1.5 + 0.25 * z[i]))
            .collect::<Vec<_>>();
        let dataset = Dataset {
            row_ids: (0..n).map(|i| i.to_string()).collect(),
            columns: BTreeMap::from([
                ("x".into(), x),
                ("z".into(), z),
                ("treatment".into(), treatment),
                ("outcome".into(), outcome),
            ]),
        };
        let dag = DagSpec {
            name: "fixture".into(),
            description: "fixture".into(),
            adjustment_set: vec!["x".into(), "z".into()],
            treatment_parents: vec!["x".into(), "z".into()],
            outcome_parents: vec!["x".into(), "z".into()],
            negative_control_variable: "z".into(),
            test_exposure_exclusions: false,
        };
        let config = Config {
            schema_version: "1.0".into(),
            protocol_id: "fixture".into(),
            official_root: ".".into(),
            output_root: "runs".into(),
            scenario: "fixture".into(),
            treatment: "treatment".into(),
            outcome: "outcome".into(),
            all_covariates: vec!["x".into(), "z".into()],
            calibration_variable: "z".into(),
            folds: 4,
            repeats: 1,
            base_seed: 123,
            placebo_repetitions: 2,
            development_only: true,
            refit_on_train_validation: false,
            second_stage_ridge_grid: vec![0.1, 1.0],
            propensity_l2: 0.1,
            outcome_ridge: 0.5,
            probability_clip: [0.02, 0.98],
            thresholds: laboratorio_cate::config::Thresholds {
                min_support_fraction: 0.8,
                min_ess_fraction: 0.2,
                max_weighted_smd_abs: 0.25,
                alpha_conditional_independence: 0.05,
                refuted_dag_is_ineligible: true,
                negative_control_is_ineligible: false,
                max_loss_ratio_to_best_baseline: 1.0,
            },
            dags: vec![dag.clone()],
        };
        let seed = development_seed(&config, 0) + 13;
        let nuisance = crossfit_nuisance(
            &dataset,
            &dag.treatment_parents,
            &dag.outcome_parents,
            config.folds,
            seed,
            &config.treatment,
            &config.outcome,
            config.propensity_l2,
            config.outcome_ridge,
            config.probability_clip,
        )
        .unwrap();
        for learner in [LearnerKind::Ipw, LearnerKind::Dr] {
            for &lambda in &config.second_stage_ridge_grid {
                let shared =
                    fit_candidate_from_nuisance(&dataset, &nuisance, &dag, learner, lambda, seed)
                        .unwrap();
                let original =
                    fit_candidate(&dataset, &dag, learner, lambda, &config, seed).unwrap();
                assert_eq!(
                    shared.predict(&dataset).unwrap(),
                    original.predict(&dataset).unwrap()
                );
            }
        }
    }

    #[test]
    fn ratios_invalidos_no_se_propagan_como_nan() {
        assert_eq!(finite_ratio(2.0, 4.0).unwrap(), 0.5);
        for (numerator, denominator) in [(1.0, 0.0), (f64::NAN, 1.0), (f64::MAX, f64::MIN_POSITIVE)]
        {
            assert!(finite_ratio(numerator, denominator).is_err());
        }
    }
}
