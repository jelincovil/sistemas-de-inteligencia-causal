use serde::{Deserialize, Serialize};

use anyhow::Result;

use crate::config::Config;
use crate::dataset::{Dataset, InputEvidence};
use crate::learners::{
    DevelopmentReport, FrozenModel, development_seed, fit_frozen_model, reference_nuisance,
};
use crate::model::{SupportReport, fit_nuisance, mean, mse, support_report};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationBin {
    pub bin: usize,
    pub n: usize,
    pub min_predicted_tau: f64,
    pub max_predicted_tau: f64,
    pub mean_predicted_tau: f64,
    pub mean_crossfitted_dr_contrast: f64,
    pub support_fraction: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LossDifference {
    pub mean: f64,
    pub normal_95_lower: f64,
    pub normal_95_upper: f64,
    pub interpretation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictionRow {
    pub dag: String,
    pub model_kind: String,
    pub row_id: String,
    pub predicted_tau: f64,
    pub propensity_support_raw: f64,
    pub inside_prespecified_support: bool,
    pub evaluation_dr_pseudo: f64,
    pub evaluation_ipw_pseudo: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelHoldoutReport {
    pub dag: String,
    pub selected_model: FrozenModel,
    pub n_train_validation_for_refit: usize,
    pub selected_in_development_without_test: bool,
    pub n_holdout: usize,
    pub mean_predicted_tau: f64,
    pub sd_predicted_tau: f64,
    pub holdout_dr_ate: f64,
    pub dr_loss: f64,
    pub ipw_loss: f64,
    pub zero_dr_loss: f64,
    pub development_constant_dr_loss: f64,
    pub dr_loss_difference_vs_zero: LossDifference,
    pub dr_loss_difference_vs_development_constant: LossDifference,
    pub support: SupportReport,
    pub dr_loss_within_prespecified_support: f64,
    pub calibration_by_prediction_tertile: Vec<CalibrationBin>,
    pub non_promotion_note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HoldoutReport {
    pub schema_version: String,
    pub input: InputEvidence,
    pub tests_shares_fixed_evaluator: bool,
    pub evaluator: String,
    pub reports: Vec<ModelHoldoutReport>,
    pub interpretation: String,
}

pub fn evaluate_once(
    observed_train: &Dataset,
    observed_validation: &Dataset,
    test: Dataset,
    input: InputEvidence,
    config: &Config,
    development: &DevelopmentReport,
) -> Result<(HoldoutReport, Vec<PredictionRow>)> {
    let fit_data = if config.refit_on_train_validation {
        observed_train.concatenate(observed_validation)?
    } else {
        observed_train.clone()
    };
    let fit_indices = fit_data.indices();
    let test_indices = test.indices();
    let median_repeat = config.repeats / 2;
    let evaluation_seed = development_seed(config, median_repeat) + 77;
    let reference = reference_nuisance(&test, config, evaluation_seed)?;
    let development_reference = reference_nuisance(&fit_data, config, evaluation_seed)?;
    let development_constant = mean(&development_reference.dr_pseudo)?;
    let zero_predictions = vec![0.0; test.n()];
    let constant_predictions = vec![development_constant; test.n()];
    let zero_dr_loss = mse(&zero_predictions, &reference.dr_pseudo)?;
    let constant_dr_loss = mse(&constant_predictions, &reference.dr_pseudo)?;
    let mut reports = Vec::new();
    let mut prediction_rows = Vec::new();
    for selection in &development.selections {
        let fitted = fit_frozen_model(&selection.selected_model, &fit_data, config)?;
        let tau = fitted.predict(&test)?;
        let support_names: &[String] = match &selection.selected_model {
            FrozenModel::ConstantAte { .. } => &config.all_covariates,
            FrozenModel::Candidate { spec, .. } => {
                &config
                    .dags
                    .iter()
                    .find(|dag| dag.name == spec.dag)
                    .expect("DAG congelado validado")
                    .treatment_parents
            }
        };
        let support_nuisance = fit_nuisance(
            &fit_data,
            &test,
            support_names,
            &config.all_covariates,
            &fit_indices,
            &test_indices,
            &config.treatment,
            &config.outcome,
            config.propensity_l2,
            config.outcome_ridge,
            config.probability_clip,
        )?;
        let support = support_report(
            &test,
            &config.all_covariates,
            &config.treatment,
            &support_nuisance.propensity_raw,
            config.probability_clip,
        )?;
        let inside: Vec<usize> = support_nuisance
            .propensity_raw
            .iter()
            .enumerate()
            .filter_map(|(i, e)| {
                (*e >= config.probability_clip[0] && *e <= config.probability_clip[1]).then_some(i)
            })
            .collect();
        if inside.is_empty() {
            anyhow::bail!("ninguna observación de holdout dentro del soporte congelado");
        }
        let tau_in: Vec<f64> = inside.iter().map(|i| tau[*i]).collect();
        let dr_in: Vec<f64> = inside.iter().map(|i| reference.dr_pseudo[*i]).collect();
        let difference_zero =
            paired_loss_difference(&tau, &zero_predictions, &reference.dr_pseudo)?;
        let difference_constant =
            paired_loss_difference(&tau, &constant_predictions, &reference.dr_pseudo)?;
        let model_kind = match selection.selected_model {
            FrozenModel::Candidate { .. } => "cate_learner".to_string(),
            FrozenModel::ConstantAte { .. } => "constant_ate_fallback".to_string(),
        };
        for i in 0..test.n() {
            prediction_rows.push(PredictionRow {
                dag: selection.dag.clone(),
                model_kind: model_kind.clone(),
                row_id: test.row_ids[i].clone(),
                predicted_tau: tau[i],
                propensity_support_raw: support_nuisance.propensity_raw[i],
                inside_prespecified_support: inside.contains(&i),
                evaluation_dr_pseudo: reference.dr_pseudo[i],
                evaluation_ipw_pseudo: reference.ipw_pseudo[i],
            });
        }
        reports.push(ModelHoldoutReport {
            dag: selection.dag.clone(),
            selected_model: selection.selected_model.clone(),
            n_train_validation_for_refit: fit_data.n(),
            selected_in_development_without_test: true,
            n_holdout: test.n(),
            mean_predicted_tau: mean(&tau)?,
            sd_predicted_tau: sample_sd(&tau),
            holdout_dr_ate: mean(&reference.dr_pseudo)?,
            dr_loss: mse(&tau, &reference.dr_pseudo)?,
            ipw_loss: mse(&tau, &reference.ipw_pseudo)?,
            zero_dr_loss,
            development_constant_dr_loss: constant_dr_loss,
            dr_loss_difference_vs_zero: difference_zero,
            dr_loss_difference_vs_development_constant: difference_constant,
            dr_loss_within_prespecified_support: mse(&tau_in, &dr_in)?,
            calibration_by_prediction_tertile: calibration(
                &tau,
                &reference.dr_pseudo,
                &support_nuisance.propensity_raw,
                config.probability_clip,
            ),
            support,
            non_promotion_note: "Se evalúa sin reescoger DAG, learner, regularización, semilla, clipping ni umbrales tras ver test; no se elige ganador entre DAGs con este resultado ni se promueve al oficial.".into(),
        });
    }
    Ok((HoldoutReport {
        schema_version: "1.0".into(),
        input,
        tests_shares_fixed_evaluator: true,
        evaluator: "Nuisances de evaluación logístico/ridge con todas las covariables declaradas, cross-fitting dentro de holdout y semilla congelada; tau del candidato proviene exclusivamente de development. DR/IPW loss no es PEHE.".into(),
        reports,
        interpretation: "Una sola evaluación observacional, con IC normal descriptivo para diferencias de pérdida por unidad, no intervalos de CATE individual ni incertidumbre completa de selección/nuisance/misspecification. Mantener el multiverso por DAG y cualquier discrepancia.".into(),
    }, prediction_rows))
}

fn paired_loss_difference(
    tau: &[f64],
    comparator: &[f64],
    pseudo: &[f64],
) -> Result<LossDifference> {
    let differences: Vec<f64> = tau
        .iter()
        .zip(comparator)
        .zip(pseudo)
        .map(|((candidate, baseline), target)| {
            (candidate - target).powi(2) - (baseline - target).powi(2)
        })
        .collect();
    let center = mean(&differences)?;
    let se = sample_sd(&differences) / (differences.len() as f64).sqrt();
    Ok(LossDifference {
        mean: center,
        normal_95_lower: center - 1.96 * se,
        normal_95_upper: center + 1.96 * se,
        interpretation: "Diferencia<0 favorece al candidato sólo en esta pérdida-proxy; intervalo normal iid condicional, no incorpora toda la incertidumbre ni prueba identificación o PEHE.".into(),
    })
}

fn calibration(tau: &[f64], dr: &[f64], propensity: &[f64], clip: [f64; 2]) -> Vec<CalibrationBin> {
    let mut order: Vec<usize> = (0..tau.len()).collect();
    order.sort_by(|left, right| {
        tau[*left]
            .total_cmp(&tau[*right])
            .then_with(|| left.cmp(right))
    });
    let n_bin = (tau.len() + 2) / 3;
    order
        .chunks(n_bin)
        .enumerate()
        .map(|(bin, indices)| {
            let predicted: Vec<f64> = indices.iter().map(|i| tau[*i]).collect();
            let contrasts: Vec<f64> = indices.iter().map(|i| dr[*i]).collect();
            CalibrationBin {
                bin: bin + 1,
                n: indices.len(),
                min_predicted_tau: predicted.iter().copied().fold(f64::INFINITY, f64::min),
                max_predicted_tau: predicted.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                mean_predicted_tau: predicted.iter().sum::<f64>() / predicted.len() as f64,
                mean_crossfitted_dr_contrast: contrasts.iter().sum::<f64>()
                    / contrasts.len() as f64,
                support_fraction: indices
                    .iter()
                    .filter(|i| propensity[**i] >= clip[0] && propensity[**i] <= clip[1])
                    .count() as f64
                    / indices.len() as f64,
            }
        })
        .collect()
}

fn sample_sd(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let center = values.iter().sum::<f64>() / values.len() as f64;
    (values
        .iter()
        .map(|value| (value - center).powi(2))
        .sum::<f64>()
        / (values.len() - 1) as f64)
        .sqrt()
}
