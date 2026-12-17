use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::config::{Config, DagSpec};
use crate::dataset::{Dataset, ObservedData};
use crate::model::{
    LearnerKind, NuisancePrediction, RidgeModel, SupportReport, crossfit_nuisance, fit_nuisance,
    mean, mse, support_report,
};

fn checked_loss_ratio(numerator: f64, denominator: f64) -> Result<f64> {
    if !numerator.is_finite() || numerator < 0.0 || !denominator.is_finite() || denominator <= 0.0 {
        bail!("ratio de pérdida no definida: candidato={numerator}, baseline={denominator}");
    }
    let ratio = numerator / denominator;
    if !ratio.is_finite() {
        bail!("ratio de pérdida no finita: candidato={numerator}, baseline={denominator}");
    }
    Ok(ratio)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CandidateSpec {
    pub dag: String,
    pub learner: LearnerKind,
    pub second_stage_ridge: f64,
}

impl CandidateSpec {
    pub fn id(&self) -> String {
        format!(
            "{}__{:?}__ridge_{}",
            self.dag, self.learner, self.second_stage_ridge
        )
        .to_lowercase()
    }
}

#[derive(Debug, Clone)]
pub struct FittedCandidate {
    pub spec: CandidateSpec,
    pub feature_names: Vec<String>,
    pub second_stage: RidgeModel,
    pub seed: u64,
}

pub fn cate_features(dag: &DagSpec) -> Vec<String> {
    dag.treatment_parents
        .iter()
        .chain(dag.outcome_parents.iter())
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

pub fn fit_candidate(
    data: &Dataset,
    dag: &DagSpec,
    learner: LearnerKind,
    lambda: f64,
    config: &Config,
    seed: u64,
) -> Result<FittedCandidate> {
    let nuisance = crossfit_nuisance(
        data,
        &dag.treatment_parents,
        &dag.outcome_parents,
        config.folds,
        seed,
        &config.treatment,
        &config.outcome,
        config.propensity_l2,
        config.outcome_ridge,
        config.probability_clip,
    )?;
    let targets = match learner {
        LearnerKind::Ipw => &nuisance.ipw_pseudo,
        LearnerKind::Dr => &nuisance.dr_pseudo,
    };
    let feature_names = cate_features(dag);
    let x = data.matrix(&feature_names, &data.indices())?;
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

impl FittedCandidate {
    pub fn predict(&self, data: &Dataset) -> Result<Vec<f64>> {
        self.second_stage
            .predict(&data.matrix(&self.feature_names, &data.indices())?)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BaselineRepeat {
    pub repeat: usize,
    pub seed: u64,
    pub train_dr_ate: f64,
    pub validation_dr_ate: f64,
    pub zero_dr_loss: f64,
    pub constant_dr_loss: f64,
    pub zero_ipw_loss: f64,
    pub constant_ipw_loss: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateRepeat {
    pub repeat: usize,
    pub seed: u64,
    pub dr_loss: f64,
    pub ipw_loss: f64,
    pub dr_loss_ratio_to_best_baseline: f64,
    pub mean_predicted_cate: f64,
    pub support: SupportReport,
    pub validation_predictions: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateSummary {
    pub candidate_id: String,
    pub spec: CandidateSpec,
    pub eligible: bool,
    pub ineligibility_reasons: Vec<String>,
    pub mean_dr_loss: f64,
    pub mean_ipw_loss: f64,
    pub dr_loss_ratio_to_best_baseline: f64,
    pub min_support_fraction: f64,
    pub min_ess_fraction: f64,
    pub max_weighted_smd_abs: f64,
    pub seed_stability_rmse: f64,
    pub repeats: Vec<CandidateRepeat>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FrozenModel {
    Candidate { spec: CandidateSpec, seed: u64 },
    ConstantAte { seed: u64 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DagSelection {
    pub dag: String,
    pub selected_model: FrozenModel,
    pub eligible_candidate_count: usize,
    pub selection_rule: String,
    pub robustness_reference: CandidateSpec,
    pub caveat: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DevelopmentReport {
    pub schema_version: String,
    pub data_scope: String,
    pub primary_metric: String,
    pub tie_breaker: String,
    pub baselines: Vec<BaselineRepeat>,
    pub candidates: Vec<CandidateSummary>,
    pub selections: Vec<DagSelection>,
    pub interpretation: String,
}

pub fn reference_nuisance(
    data: &Dataset,
    config: &Config,
    seed: u64,
) -> Result<NuisancePrediction> {
    crossfit_nuisance(
        data,
        &config.all_covariates,
        &config.all_covariates,
        config.folds,
        seed,
        &config.treatment,
        &config.outcome,
        config.propensity_l2,
        config.outcome_ridge,
        config.probability_clip,
    )
}

pub fn development_seed(config: &Config, repeat: usize) -> u64 {
    config.base_seed + repeat as u64 * 1009
}

pub fn fit_frozen_model(
    model: &FrozenModel,
    development_data: &Dataset,
    config: &Config,
) -> Result<FrozenFit> {
    match model {
        FrozenModel::Candidate { spec, seed } => {
            let dag = config
                .dags
                .iter()
                .find(|d| d.name == spec.dag)
                .ok_or_else(|| anyhow::anyhow!("DAG desconocido en modelo congelado"))?;
            Ok(FrozenFit::Candidate(fit_candidate(
                development_data,
                dag,
                spec.learner,
                spec.second_stage_ridge,
                config,
                *seed,
            )?))
        }
        FrozenModel::ConstantAte { seed } => {
            let nuisance = reference_nuisance(development_data, config, *seed)?;
            Ok(FrozenFit::Constant(mean(&nuisance.dr_pseudo)?))
        }
    }
}

#[derive(Debug, Clone)]
pub enum FrozenFit {
    Candidate(FittedCandidate),
    Constant(f64),
}

impl FrozenFit {
    pub fn predict(&self, data: &Dataset) -> Result<Vec<f64>> {
        match self {
            Self::Candidate(model) => model.predict(data),
            Self::Constant(value) => Ok(vec![*value; data.n()]),
        }
    }
}

pub fn run_development(
    observed: &ObservedData,
    config: &Config,
    refuted_dags: &BTreeMap<String, bool>,
) -> Result<DevelopmentReport> {
    let n_repeats = config.repeats;
    let validation_reference = (0..n_repeats)
        .map(|repeat| {
            reference_nuisance(
                &observed.validation,
                config,
                development_seed(config, repeat) + 77,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let train = &observed.train;
    let validation = &observed.validation;
    let zeros = vec![0.0; validation.n()];
    let mut baselines = Vec::new();
    let all_train = train.indices();
    let all_validation = validation.indices();
    for (repeat, validation_nuisance) in validation_reference.iter().enumerate() {
        let train_nuisance =
            reference_nuisance(train, config, development_seed(config, repeat) + 77)?;
        let constant = mean(&train_nuisance.dr_pseudo)?;
        let constants = vec![constant; validation.n()];
        baselines.push(BaselineRepeat {
            repeat,
            seed: development_seed(config, repeat) + 77,
            train_dr_ate: constant,
            validation_dr_ate: mean(&validation_nuisance.dr_pseudo)?,
            zero_dr_loss: mse(&zeros, &validation_nuisance.dr_pseudo)?,
            constant_dr_loss: mse(&constants, &validation_nuisance.dr_pseudo)?,
            zero_ipw_loss: mse(&zeros, &validation_nuisance.ipw_pseudo)?,
            constant_ipw_loss: mse(&constants, &validation_nuisance.ipw_pseudo)?,
        });
    }

    let mut candidates = Vec::new();
    for dag in &config.dags {
        let refuted = refuted_dags.get(&dag.name).copied().unwrap_or(true);
        for learner in [LearnerKind::Ipw, LearnerKind::Dr] {
            for &lambda in &config.second_stage_ridge_grid {
                let spec = CandidateSpec {
                    dag: dag.name.clone(),
                    learner,
                    second_stage_ridge: lambda,
                };
                let mut repeats = Vec::new();
                for repeat in 0..n_repeats {
                    let seed = development_seed(config, repeat) + 13;
                    let fitted = fit_candidate(train, dag, learner, lambda, config, seed)?;
                    let tau = fitted.predict(validation)?;
                    let validation_nuisance = &validation_reference[repeat];
                    let baseline_dr_loss = baselines[repeat]
                        .zero_dr_loss
                        .min(baselines[repeat].constant_dr_loss);
                    let support_nuisance = fit_nuisance(
                        train,
                        validation,
                        &dag.treatment_parents,
                        &dag.outcome_parents,
                        &all_train,
                        &all_validation,
                        &config.treatment,
                        &config.outcome,
                        config.propensity_l2,
                        config.outcome_ridge,
                        config.probability_clip,
                    )?;
                    let support = support_report(
                        validation,
                        &config.all_covariates,
                        &config.treatment,
                        &support_nuisance.propensity_raw,
                        config.probability_clip,
                    )?;
                    repeats.push(CandidateRepeat {
                        repeat,
                        seed,
                        dr_loss: mse(&tau, &validation_nuisance.dr_pseudo)?,
                        ipw_loss: mse(&tau, &validation_nuisance.ipw_pseudo)?,
                        dr_loss_ratio_to_best_baseline: checked_loss_ratio(
                            mse(&tau, &validation_nuisance.dr_pseudo)?,
                            baseline_dr_loss,
                        )?,
                        mean_predicted_cate: mean(&tau)?,
                        support,
                        validation_predictions: tau,
                    });
                }
                candidates.push(summarize_candidate(
                    spec, repeats, &baselines, refuted, config,
                )?);
            }
        }
    }

    let mut selections = Vec::new();
    for dag in &config.dags {
        let mut in_dag: Vec<&CandidateSummary> = candidates
            .iter()
            .filter(|candidate| candidate.spec.dag == dag.name)
            .collect();
        in_dag.sort_by(|left, right| {
            left.mean_dr_loss
                .total_cmp(&right.mean_dr_loss)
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
        });
        let robustness_reference = in_dag
            .iter()
            .find(|candidate| candidate.spec.learner == LearnerKind::Dr)
            .or_else(|| in_dag.first())
            .map(|candidate| candidate.spec.clone())
            .ok_or_else(|| anyhow::anyhow!("matriz de candidatos vacía"))?;
        let mut eligible: Vec<&&CandidateSummary> = in_dag.iter().filter(|c| c.eligible).collect();
        eligible.sort_by(|left, right| {
            left.mean_dr_loss
                .total_cmp(&right.mean_dr_loss)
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
        });
        let eligible_count = eligible.len();
        // La repetición mediana se fija por posición, nunca por su pérdida.
        let median_repeat = config.repeats / 2;
        let selected_model = if let Some(best) = eligible.first() {
            FrozenModel::Candidate {
                spec: best.spec.clone(),
                seed: development_seed(config, median_repeat) + 13,
            }
        } else {
            FrozenModel::ConstantAte {
                seed: development_seed(config, median_repeat) + 77,
            }
        };
        let caveat = if eligible_count == 0 {
            "Ningún CATE superó todas las compuertas de desarrollo: se conserva el ATE DR constante como fallback, sin convertirlo en evidencia individual.".into()
        } else {
            "Elección exclusivamente dentro de este DAG; no implica que el DAG sea verdadero ni que el CATE individual esté identificado o calibrado.".into()
        };
        selections.push(DagSelection {
            dag: dag.name.clone(),
            selected_model,
            eligible_candidate_count: eligible_count,
            selection_rule: "Entre elegibles: mínima media de DR-loss de validación con evaluador común; empate numérico por DR, mayor regularización e ID. Si ninguno es elegible, ATE DR constante. La semilla mediana se elige por posición prerregistrada.".into(),
            robustness_reference,
            caveat,
        });
    }

    Ok(DevelopmentReport {
        schema_version: "1.0".into(),
        data_scope: "Solo observed_train y observed_validation; sin truth, y0, y1, tau ni test.".into(),
        primary_metric: "Media entre repeticiones del DR-MSE sobre pseudo-outcomes AIPW cross-fitted dentro de validación; no PEHE ni error contra tau individual verdadero.".into(),
        tie_breaker: "No se comparan DAGs por conveniencia: hay una selección por DAG; regla estable predeclarada de pérdida, learner, ridge e ID.".into(),
        baselines,
        candidates,
        selections,
        interpretation: "Las pseudo-pérdidas DR/IPW son evaluadores observacionales ruidosos. La no refutación y el soporte no certifican identificación causal; sin verdad individual no se calcula PEHE.".into(),
    })
}

fn summarize_candidate(
    spec: CandidateSpec,
    repeats: Vec<CandidateRepeat>,
    baselines: &[BaselineRepeat],
    refuted: bool,
    config: &Config,
) -> Result<CandidateSummary> {
    let dr_losses: Vec<f64> = repeats.iter().map(|r| r.dr_loss).collect();
    let ipw_losses: Vec<f64> = repeats.iter().map(|r| r.ipw_loss).collect();
    let mean_dr_loss = mean(&dr_losses)?;
    let best_baseline = mean(
        &baselines
            .iter()
            .map(|b| b.zero_dr_loss.min(b.constant_dr_loss))
            .collect::<Vec<_>>(),
    )?;
    let min_support_fraction = repeats
        .iter()
        .map(|r| r.support.support_fraction)
        .fold(f64::INFINITY, f64::min);
    let min_ess_fraction = repeats
        .iter()
        .map(|r| r.support.ess_fraction)
        .fold(f64::INFINITY, f64::min);
    let max_weighted_smd_abs = repeats
        .iter()
        .map(|r| r.support.max_weighted_smd_abs)
        .fold(0.0, f64::max);
    let mut reasons = Vec::new();
    if refuted && config.thresholds.refuted_dag_is_ineligible {
        reasons.push(
            "DAG refutado por al menos una independencia condicional con FDR<=alpha en desarrollo"
                .into(),
        );
    }
    if min_support_fraction < config.thresholds.min_support_fraction {
        reasons.push("fracción mínima dentro del rango de soporte inferior al umbral".into());
    }
    if min_ess_fraction < config.thresholds.min_ess_fraction {
        reasons.push("ESS mínimo inferior al umbral".into());
    }
    if max_weighted_smd_abs > config.thresholds.max_weighted_smd_abs {
        reasons.push("SMD ponderado máximo superior al umbral".into());
    }
    let loss_ratio = checked_loss_ratio(mean_dr_loss, best_baseline)?;
    if loss_ratio > config.thresholds.max_loss_ratio_to_best_baseline {
        reasons.push(
            "no mejora la media del mejor baseline cero/constante bajo el mismo DR-loss".into(),
        );
    }
    let n_validation = repeats
        .first()
        .map(|r| r.validation_predictions.len())
        .unwrap_or(0);
    if n_validation == 0 {
        bail!("resumen de candidato sin repeticiones");
    }
    let mut per_unit_mean = vec![0.0; n_validation];
    for repeat in &repeats {
        if repeat.validation_predictions.len() != n_validation {
            bail!("predicciones de longitud inconsistente");
        }
        for (i, value) in repeat.validation_predictions.iter().enumerate() {
            per_unit_mean[i] += value / repeats.len() as f64;
        }
    }
    let squared_deviations = repeats
        .iter()
        .flat_map(|repeat| {
            repeat
                .validation_predictions
                .iter()
                .zip(per_unit_mean.iter())
                .map(|(value, center)| (value - center).powi(2))
        })
        .collect::<Vec<_>>();
    Ok(CandidateSummary {
        candidate_id: spec.id(),
        spec,
        eligible: reasons.is_empty(),
        ineligibility_reasons: reasons,
        mean_dr_loss,
        mean_ipw_loss: mean(&ipw_losses)?,
        dr_loss_ratio_to_best_baseline: loss_ratio,
        min_support_fraction,
        min_ess_fraction,
        max_weighted_smd_abs,
        seed_stability_rmse: mean(&squared_deviations)?.sqrt(),
        repeats,
    })
}

#[cfg(test)]
mod tests {
    use super::checked_loss_ratio;

    #[test]
    fn ratios_de_perdida_son_finitos_o_error_explicito() {
        assert_eq!(checked_loss_ratio(2.0, 4.0).unwrap(), 0.5);
        assert_eq!(checked_loss_ratio(0.0, 4.0).unwrap(), 0.0);
        for (numerator, denominator) in [
            (0.0, 0.0),
            (1.0, 0.0),
            (f64::NAN, 1.0),
            (1.0, f64::NAN),
            (f64::MAX, f64::MIN_POSITIVE),
        ] {
            assert!(checked_loss_ratio(numerator, denominator).is_err());
        }
    }
}
