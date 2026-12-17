use anyhow::{Result, bail};
use rand::SeedableRng;
use rand::seq::SliceRandom;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::config::Config;
use crate::dataset::Dataset;
use crate::learners::{
    DevelopmentReport, FrozenModel, development_seed, fit_candidate, reference_nuisance,
};
use crate::model::{LearnerKind, mean};
use crate::sensitivity::{
    ManskiReport, RosenbaumReport, manski_bounds, rosenbaum_nearest_neighbor,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PermutationReport {
    pub diagnostic: String,
    pub repetitions: usize,
    pub observed_effect: Option<f64>,
    pub null_mean: f64,
    pub null_sd: f64,
    pub null_quantile_0_025: f64,
    pub null_quantile_0_975: f64,
    pub randomization_p_two_sided: Option<f64>,
    pub compatible_with_constructed_null: bool,
    pub mechanism_and_limit: String,
    pub null_effects: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DagRobustness {
    pub dag: String,
    pub reference_candidate: String,
    pub reference_role: String,
    pub train_dr_ate: f64,
    pub manski: ManskiReport,
    pub rosenbaum: RosenbaumReport,
    pub treatment_assignment_placebo: PermutationReport,
    pub permuted_outcome_control: PermutationReport,
    pub holdout_abstention: bool,
    pub automatic_research_decision: String,
    pub interpretation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RobustnessSuite {
    pub reports: Vec<DagRobustness>,
    pub alpha: f64,
    pub computed_before_holdout: bool,
    pub interpretation: String,
}

impl RobustnessSuite {
    pub fn holdout_abstention_reasons(&self) -> Vec<String> {
        self.reports
            .iter()
            .filter(|report| report.holdout_abstention)
            .map(|report| {
                format!(
                    "{}: control negativo computacional incompatible con su nulo construido (p={:?})",
                    report.dag,
                    report.permuted_outcome_control.randomization_p_two_sided
                )
            })
            .collect()
    }
}

pub fn run_robustness(
    train: &Dataset,
    config: &Config,
    development: &DevelopmentReport,
) -> Result<RobustnessSuite> {
    let alpha = config.thresholds.alpha_conditional_independence;
    let y = train.column(&config.outcome)?;
    let d = train.column(&config.treatment)?;
    let lower = y.iter().copied().fold(f64::INFINITY, f64::min);
    let upper = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let manski = manski_bounds(y, d, lower, upper)?;
    let reference_nuisance = reference_nuisance(train, config, config.base_seed + 77_777)?;
    let rosenbaum_propensity = clipped_propensity_for_rosenbaum(
        &reference_nuisance.propensity_raw,
        config.probability_clip,
    )?;
    let rosenbaum = rosenbaum_nearest_neighbor(y, d, &rosenbaum_propensity)?;
    let train_ate = mean(&reference_nuisance.dr_pseudo)?;
    let mut reports = Vec::new();
    let median_repeat = config.repeats / 2;
    for selection in &development.selections {
        let dag = config
            .dags
            .iter()
            .find(|dag| dag.name == selection.dag)
            .ok_or_else(|| anyhow::anyhow!("DAG desconocido en robustez"))?;
        let reference = selection.robustness_reference.clone();
        let seed = development_seed(config, median_repeat) + 13;
        let original = fit_and_average_effect(train, config, dag, &reference, seed)?;
        let assignment = assignment_placebo(train, config, dag, &reference, seed, original, alpha)?;
        let negative_control = outcome_placebo(train, config, dag, &reference, seed, alpha)?;
        let abstain = negative_control_abstention(
            negative_control.compatible_with_constructed_null,
            config.thresholds.negative_control_is_ineligible,
        );
        reports.push(DagRobustness {
            dag: dag.name.clone(),
            reference_candidate: reference.id(),
            reference_role: match &selection.selected_model {
                FrozenModel::Candidate { spec, .. } if *spec == reference => {
                    "mismo_candidato_seleccionado_en_desarrollo".into()
                }
                _ => "referencia_DR_fijada_para_diagnóstico; no implica elegibilidad ni promoción cuando hubo fallback constante".into(),
            },
            train_dr_ate: train_ate,
            manski: manski.clone(),
            rosenbaum: rosenbaum.clone(),
            treatment_assignment_placebo: assignment,
            permuted_outcome_control: negative_control,
            holdout_abstention: abstain,
            automatic_research_decision: if abstain {
                "abstencion_automatica_antes_del_holdout_por_control_negativo; prohibido reajustar o escoger otro DAG tras este resultado".into()
            } else if config.thresholds.negative_control_is_ineligible {
                "no_abstencion_por_el_control_negativo_prerregistrado; retener_solo_como_challenger_de_laboratorio".into()
            } else {
                "diagnostico_descriptivo_sin_puerta_automatica; retener_solo_como_challenger_de_laboratorio".into()
            },
            interpretation: "Manski global usa min/max de train y no acota CATE; Rosenbaum es un contraste emparejado global distinto del DR-learner. El placebo de asignación nunca bloquea por rechazar un efecto nulo: un efecto real puede producir precisamente ese rechazo. El control negativo es computacional y su rechazo tampoco demuestra confusión sustantiva.".into(),
        });
    }
    Ok(RobustnessSuite {
        reports,
        alpha,
        computed_before_holdout: true,
        interpretation: "Robustez en paralelo a la estimación; no se suma Gamma, anchos o p-valores a la predicción ni al ranking. Sólo una incompatibilidad del control negativo puede activar abstención pre-holdout cuando se preregistra negative_control_is_ineligible=true; la puerta se aplica a toda la evaluación, sin reoptimización.".into(),
    })
}

fn assignment_placebo(
    train: &Dataset,
    config: &Config,
    dag: &crate::config::DagSpec,
    reference: &crate::learners::CandidateSpec,
    seed: u64,
    original: f64,
    alpha: f64,
) -> Result<PermutationReport> {
    let mut null_effects = Vec::with_capacity(config.placebo_repetitions);
    for repetition in 0..config.placebo_repetitions {
        let mut rng = ChaCha8Rng::seed_from_u64(
            config.base_seed + 900_001 + repetition as u64 * 71 + seed % 1000,
        );
        let mut permuted = train.clone();
        permuted.column_mut(&config.treatment)?.shuffle(&mut rng);
        null_effects.push(fit_and_average_effect(
            &permuted, config, dag, reference, seed,
        )?);
    }
    let p = permutation_p(original, &null_effects);
    permutation_report(
        "asignación_de_tratamiento_permutada_bajo_independencia_con_Y_y_X".into(),
        Some(original),
        null_effects,
        Some(p),
        p >= alpha,
        "Contraste del sharp null global y de la implementación bajo asignación permutada. Rechazar este nulo no es un fallo del learner ni evidencia de confusión: puede reflejar un efecto real. No alimenta la puerta de elegibilidad ni de holdout. El p bilateral incorpora (+1)/(R+1).".into(),
    )
}

fn outcome_placebo(
    train: &Dataset,
    config: &Config,
    dag: &crate::config::DagSpec,
    reference: &crate::learners::CandidateSpec,
    seed: u64,
    alpha: f64,
) -> Result<PermutationReport> {
    let negative_y = train.column(&dag.negative_control_variable)?.to_vec();
    let mut observed_data = train.clone();
    *observed_data.column_mut(&config.outcome)? = negative_y.clone();
    let observed = fit_and_average_effect(&observed_data, config, dag, reference, seed)?;
    let mut null_effects = Vec::with_capacity(config.placebo_repetitions);
    for repetition in 0..config.placebo_repetitions {
        let mut rng = ChaCha8Rng::seed_from_u64(
            config.base_seed + 1_900_001 + repetition as u64 * 73 + seed % 1000,
        );
        let mut permuted = train.clone();
        let mut placebo_y = negative_y.clone();
        placebo_y.shuffle(&mut rng);
        *permuted.column_mut(&config.outcome)? = placebo_y;
        null_effects.push(fit_and_average_effect(
            &permuted, config, dag, reference, seed,
        )?);
    }
    let p = permutation_p(observed, &null_effects);
    permutation_report(
        "variable_de_control_negativo_del_DAG_permutada_independientemente".into(),
        Some(observed),
        null_effects,
        Some(p),
        p >= alpha,
        "Usa DagSpec.negative_control_variable como resultado computacional, no config.calibration_variable. El p bilateral compara el efecto observado con el nulo permutado e incluye (+1)/(R+1), incluso si la dispersión es cero. La variable se declara sintética: no es un control negativo sustantivo validado; no rechazar no verifica identificación y rechazar no localiza confusión.".into(),
    )
}

fn fit_and_average_effect(
    data: &Dataset,
    config: &Config,
    dag: &crate::config::DagSpec,
    reference: &crate::learners::CandidateSpec,
    seed: u64,
) -> Result<f64> {
    if reference.learner != LearnerKind::Dr && reference.learner != LearnerKind::Ipw {
        bail!("learner de placebo no implementado");
    }
    let fitted = fit_candidate(
        data,
        dag,
        reference.learner,
        reference.second_stage_ridge,
        config,
        seed,
    )?;
    mean(&fitted.predict(data)?)
}

fn permutation_p(observed: f64, null_effects: &[f64]) -> f64 {
    let exceedances = null_effects
        .iter()
        .filter(|effect| effect.abs() >= observed.abs())
        .count();
    (exceedances + 1) as f64 / (null_effects.len() + 1) as f64
}

fn negative_control_abstention(compatible: bool, gate_enabled: bool) -> bool {
    gate_enabled && !compatible
}

fn clipped_propensity_for_rosenbaum(scores: &[f64], clip: [f64; 2]) -> Result<Vec<f64>> {
    scores
        .iter()
        .enumerate()
        .map(|(index, score)| {
            if !score.is_finite() {
                bail!("propensity_raw[{index}] no finita para Rosenbaum");
            }
            Ok(score.clamp(clip[0], clip[1]))
        })
        .collect()
}

fn permutation_report(
    diagnostic: String,
    observed_effect: Option<f64>,
    null_effects: Vec<f64>,
    randomization_p_two_sided: Option<f64>,
    compatible_with_constructed_null: bool,
    mechanism_and_limit: String,
) -> Result<PermutationReport> {
    if null_effects.is_empty() {
        bail!("placebo sin repeticiones");
    }
    let mut sorted = null_effects.clone();
    sorted.sort_by(f64::total_cmp);
    let quantile = |q: f64| sorted[(q * (sorted.len() - 1) as f64).round() as usize];
    Ok(PermutationReport {
        diagnostic,
        repetitions: sorted.len(),
        observed_effect,
        null_mean: mean(&sorted)?,
        null_sd: sample_sd(&sorted),
        null_quantile_0_025: quantile(0.025),
        null_quantile_0_975: quantile(0.975),
        randomization_p_two_sided,
        compatible_with_constructed_null,
        mechanism_and_limit,
        null_effects,
    })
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permutacion_es_bilateral_y_corrige_monte_carlo() {
        assert_eq!(permutation_p(2.0, &[0.0, 1.0, -3.0]), 0.5);
        assert_eq!(permutation_p(0.0, &[0.0, 0.0, 0.0]), 1.0);
        assert_eq!(permutation_p(10.0, &[0.0; 19]), 0.05);
    }

    #[test]
    fn asignacion_no_bloquea_y_control_negativo_respeta_su_configuracion() {
        assert!(!negative_control_abstention(false, false));
        assert!(!negative_control_abstention(true, true));
        assert!(negative_control_abstention(false, true));
    }

    #[test]
    fn rosenbaum_clipea_propension_saturada_y_rechaza_no_finitos() {
        let clipped = clipped_propensity_for_rosenbaum(&[0.0, 0.5, 1.0], [0.02, 0.98]).unwrap();
        assert_eq!(clipped, vec![0.02, 0.5, 0.98]);
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(clipped_propensity_for_rosenbaum(&[invalid], [0.02, 0.98]).is_err());
        }
    }
}
