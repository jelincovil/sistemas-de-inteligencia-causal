//! Comparación descriptiva IPW/DR emparejada por hipótesis, ridge, repeat y
//! posición de fila. No resume diferencias como tolerancias o desacuerdos.

use std::collections::BTreeMap;

use anyhow::{Context, Result, ensure};
use laboratorio_cate::model::LearnerKind;
use serde::{Deserialize, Serialize};

use crate::runner::{CandidateEvaluation, CandidateRepeat};

/// Todas las métricas se calculan sobre la concatenación de los pares
/// `(repeat, row_index)`, no promediando métricas calculadas por repeat.
/// Las razones explican tanto los valores definidos como los no definibles.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PairwiseMetrics {
    pub hypothesis_id: String,
    pub second_stage_ridge: f64,
    pub n_pairs: usize,
    pub pearson: Option<f64>,
    pub pearson_reason: String,
    pub spearman: Option<f64>,
    pub spearman_reason: String,
    pub rmse_ipw_minus_dr: f64,
    pub mean_abs_difference: f64,
    pub median_abs_difference: f64,
    pub max_abs_difference: f64,
    pub aggregation: String,
}

#[derive(Debug, Default)]
struct CandidatePair<'a> {
    ridge: f64,
    ipw: Option<&'a CandidateEvaluation>,
    dr: Option<&'a CandidateEvaluation>,
}

#[derive(Debug)]
struct Correlation {
    value: Option<f64>,
    reason: String,
}

/// Exige exactamente un IPW y un DR por `(hypothesis_id, ridge)` y alinea por
/// IDs de repeat y posición de fila dentro de cada repeat. El orden de salida
/// es determinista por hipótesis/ridge y el aplanado por repeat/fila es estable.
pub fn summarize_pairs(candidates: &[CandidateEvaluation]) -> Result<Vec<PairwiseMetrics>> {
    let mut groups: BTreeMap<(String, u64), CandidatePair<'_>> = BTreeMap::new();
    for candidate in candidates {
        let ridge = candidate.spec.second_stage_ridge;
        ensure!(ridge.is_finite(), "ridge no finito en métricas emparejadas");
        // En IEEE-754, +0 y -0 son el mismo valor numérico para emparejar.
        let normalized_ridge = if ridge == 0.0 { 0.0 } else { ridge };
        let key = (candidate.hypothesis_id.clone(), normalized_ridge.to_bits());
        let group = groups.entry(key).or_insert_with(|| CandidatePair {
            ridge,
            ..CandidatePair::default()
        });
        let slot = match candidate.spec.learner {
            LearnerKind::Ipw => &mut group.ipw,
            LearnerKind::Dr => &mut group.dr,
        };
        ensure!(
            slot.is_none(),
            "más de un candidato {:?} para hypothesis_id={} ridge={}",
            candidate.spec.learner,
            candidate.hypothesis_id,
            ridge
        );
        *slot = Some(candidate);
    }

    let mut result = Vec::with_capacity(groups.len());
    for ((hypothesis_id, _), group) in groups {
        let ipw = group.ipw.with_context(|| {
            format!(
                "falta IPW para hypothesis_id={hypothesis_id} ridge={}",
                group.ridge
            )
        })?;
        let dr = group.dr.with_context(|| {
            format!(
                "falta DR para hypothesis_id={hypothesis_id} ridge={}",
                group.ridge
            )
        })?;
        let pairs = aligned_prediction_pairs(ipw, dr)?;
        ensure!(
            !pairs.is_empty(),
            "no hay pares repeat/fila para hypothesis_id={hypothesis_id} ridge={}",
            group.ridge
        );
        let ipw_values = pairs.iter().map(|pair| pair.0).collect::<Vec<_>>();
        let dr_values = pairs.iter().map(|pair| pair.1).collect::<Vec<_>>();

        let pearson = pearson_correlation(&ipw_values, &dr_values, "IPW", "DR")?;
        let ipw_ranks = average_ranks(&ipw_values)?;
        let dr_ranks = average_ranks(&dr_values)?;
        let mut spearman = pearson_correlation(&ipw_ranks, &dr_ranks, "rango IPW", "rango DR")?;
        spearman.reason = spearman.reason.replacen("Pearson", "Spearman", 1);

        let differences = pairs
            .iter()
            .map(|(ipw, dr)| {
                let difference = ipw - dr;
                ensure!(difference.is_finite(), "diferencia IPW-DR no finita");
                Ok(difference)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut absolute = differences
            .iter()
            .map(|difference| difference.abs())
            .collect::<Vec<_>>();
        let rmse = root_mean_square(&differences)?;
        let mean_absolute = checked_mean(&absolute)?;
        absolute.sort_by(f64::total_cmp);
        let middle = absolute.len() / 2;
        let median_absolute = if absolute.len() % 2 == 1 {
            absolute[middle]
        } else {
            // Dividir antes de sumar evita overflow con dos valores finitos.
            absolute[middle - 1] / 2.0 + absolute[middle] / 2.0
        };
        let max_absolute = absolute[absolute.len() - 1];

        result.push(PairwiseMetrics {
            hypothesis_id,
            second_stage_ridge: group.ridge,
            n_pairs: pairs.len(),
            pearson: pearson.value,
            pearson_reason: pearson.reason,
            spearman: spearman.value,
            spearman_reason: spearman.reason,
            rmse_ipw_minus_dr: rmse,
            mean_abs_difference: mean_absolute,
            median_abs_difference: checked_finite(median_absolute, "mediana |IPW-DR|")?,
            max_abs_difference: checked_finite(max_absolute, "máximo |IPW-DR|")?,
            aggregation: format!(
                "{} pares emparejados (repeat,row_index), concatenados antes de Pearson, Spearman con average ranks y todas las diferencias IPW-DR",
                pairs.len()
            ),
        });
    }
    Ok(result)
}

fn repeats_by_id(candidate: &CandidateEvaluation) -> Result<BTreeMap<usize, &CandidateRepeat>> {
    let mut repeats = BTreeMap::new();
    for repeat in &candidate.repeats {
        ensure!(
            repeats.insert(repeat.repeat, repeat).is_none(),
            "repeat {} duplicado para {}",
            repeat.repeat,
            candidate.candidate_id
        );
    }
    Ok(repeats)
}

fn aligned_prediction_pairs(
    ipw: &CandidateEvaluation,
    dr: &CandidateEvaluation,
) -> Result<Vec<(f64, f64)>> {
    ensure!(
        ipw.hypothesis_id == dr.hypothesis_id
            && ipw.spec.second_stage_ridge == dr.spec.second_stage_ridge,
        "IPW y DR no pertenecen a la misma hipótesis/ridge"
    );
    let ipw_repeats = repeats_by_id(ipw)?;
    let dr_repeats = repeats_by_id(dr)?;
    ensure!(
        ipw_repeats.keys().eq(dr_repeats.keys()),
        "mismatch de repeats para hypothesis_id={} ridge={}: IPW={:?}, DR={:?}",
        ipw.hypothesis_id,
        ipw.spec.second_stage_ridge,
        ipw_repeats.keys().collect::<Vec<_>>(),
        dr_repeats.keys().collect::<Vec<_>>()
    );

    let mut pairs = Vec::new();
    for (repeat_id, ipw_repeat) in ipw_repeats {
        let dr_repeat = &dr_repeats[&repeat_id];
        ensure!(
            ipw_repeat.validation_predictions.len() == dr_repeat.validation_predictions.len(),
            "mismatch de longitudes para hypothesis_id={} ridge={} repeat={}: IPW={}, DR={}",
            ipw.hypothesis_id,
            ipw.spec.second_stage_ridge,
            repeat_id,
            ipw_repeat.validation_predictions.len(),
            dr_repeat.validation_predictions.len()
        );
        for (row, (&ipw_value, &dr_value)) in ipw_repeat
            .validation_predictions
            .iter()
            .zip(&dr_repeat.validation_predictions)
            .enumerate()
        {
            ensure!(
                ipw_value.is_finite() && dr_value.is_finite(),
                "predicción no finita en hypothesis_id={} ridge={} repeat={} row={}",
                ipw.hypothesis_id,
                ipw.spec.second_stage_ridge,
                repeat_id,
                row
            );
            pairs.push((ipw_value, dr_value));
        }
    }
    Ok(pairs)
}

/// Pearson con sumas de desviaciones poblacionales. Solo exige variación
/// estrictamente positiva; no introduce tolerancias para declarar constante.
fn pearson_correlation(
    left: &[f64],
    right: &[f64],
    left_label: &str,
    right_label: &str,
) -> Result<Correlation> {
    ensure!(
        left.len() == right.len() && !left.is_empty(),
        "longitudes inválidas para Pearson"
    );
    ensure!(
        left.iter().chain(right).all(|value| value.is_finite()),
        "valores no finitos para Pearson"
    );

    // Escalar cada vector por su máximo absoluto no altera Pearson y evita
    // overflow en medias, desviaciones y sumas. No se introduce un epsilon:
    // la ausencia de variación se detecta únicamente con sumas nulas.
    let left_scale = max_absolute(left);
    let right_scale = max_absolute(right);
    let left_normalizer = if left_scale == 0.0 { 1.0 } else { left_scale };
    let right_normalizer = if right_scale == 0.0 { 1.0 } else { right_scale };
    let left_scaled = left
        .iter()
        .map(|value| value / left_normalizer)
        .collect::<Vec<_>>();
    let right_scaled = right
        .iter()
        .map(|value| value / right_normalizer)
        .collect::<Vec<_>>();
    let left_mean = finite_sum(&left_scaled) / left.len() as f64;
    let right_mean = finite_sum(&right_scaled) / right.len() as f64;

    let mut cross = 0.0;
    let mut left_squares = 0.0;
    let mut right_squares = 0.0;
    for (&left, &right) in left_scaled.iter().zip(&right_scaled) {
        let left_deviation = left - left_mean;
        let right_deviation = right - right_mean;
        cross += left_deviation * right_deviation;
        left_squares += left_deviation * left_deviation;
        right_squares += right_deviation * right_deviation;
    }
    if !cross.is_finite() || !left_squares.is_finite() || !right_squares.is_finite() {
        return Ok(Correlation {
            value: None,
            reason: "Pearson no definido: acumulador no finito por desbordamiento numérico".into(),
        });
    }
    if left_squares == 0.0 || right_squares == 0.0 {
        let constant = match (left_squares == 0.0, right_squares == 0.0) {
            (true, true) => format!("{left_label} y {right_label} son constantes"),
            (true, false) => format!("{left_label} es constante"),
            (false, true) => format!("{right_label} es constante"),
            (false, false) => unreachable!(),
        };
        return Ok(Correlation {
            value: None,
            reason: format!(
                "Pearson no definido sobre {} pares repeat/fila: {constant}",
                left.len()
            ),
        });
    }
    let denominator = left_squares.sqrt() * right_squares.sqrt();
    let correlation = cross / denominator;
    if !correlation.is_finite() {
        return Ok(Correlation {
            value: None,
            reason: "Pearson no definido: correlación no finita por desbordamiento numérico".into(),
        });
    }
    Ok(Correlation {
        value: Some(correlation),
        reason: format!(
            "Pearson definido sobre {} pares repeat/fila; ambas sumas de desviaciones cuadráticas escaladas son positivas",
            left.len()
        ),
    })
}

/// Rangos crecientes 1-based; cada empate recibe la media de sus posiciones.
/// La igualdad numérica trata -0.0 y +0.0 como empate.
fn average_ranks(values: &[f64]) -> Result<Vec<f64>> {
    ensure!(!values.is_empty(), "no se rankea un vector vacío");
    ensure!(
        values.iter().all(|value| value.is_finite()),
        "no se rankean valores no finitos"
    );
    let mut order = (0..values.len()).collect::<Vec<_>>();
    order.sort_by(|&left, &right| {
        values[left]
            .total_cmp(&values[right])
            .then_with(|| left.cmp(&right))
    });
    let mut ranks = vec![0.0; values.len()];
    let mut start = 0;
    while start < order.len() {
        let mut end = start + 1;
        while end < order.len() && values[order[end]] == values[order[start]] {
            end += 1;
        }
        // Posiciones 1-based start+1..=end, ambos extremos inclusive.
        let average_rank = (start + end + 1) as f64 / 2.0;
        for &index in &order[start..end] {
            ranks[index] = average_rank;
        }
        start = end;
    }
    Ok(ranks)
}

fn finite_sum(values: &[f64]) -> f64 {
    values.iter().copied().sum()
}

fn max_absolute(values: &[f64]) -> f64 {
    values
        .iter()
        .fold(0.0_f64, |maximum, value| maximum.max(value.abs()))
}

fn root_mean_square(values: &[f64]) -> Result<f64> {
    ensure!(!values.is_empty(), "RMSE de una colección vacía");
    ensure!(
        values.iter().all(|value| value.is_finite()),
        "valores no finitos para RMSE"
    );
    let scale = max_absolute(values);
    if scale == 0.0 {
        return Ok(0.0);
    }
    let scaled_square_sum = values
        .iter()
        .map(|value| {
            let scaled = value / scale;
            scaled * scaled
        })
        .sum::<f64>();
    checked_finite(
        (scaled_square_sum / values.len() as f64).sqrt() * scale,
        "RMSE IPW-DR",
    )
}

fn checked_mean(values: &[f64]) -> Result<f64> {
    ensure!(!values.is_empty(), "media de una colección vacía");
    ensure!(
        values.iter().all(|value| value.is_finite()),
        "valores no finitos para media emparejada"
    );
    let scale = max_absolute(values);
    if scale == 0.0 {
        return Ok(0.0);
    }
    let scaled_mean = values.iter().map(|value| value / scale).sum::<f64>() / values.len() as f64;
    checked_finite(scaled_mean * scale, "media emparejada")
}

fn checked_finite(value: f64, label: &str) -> Result<f64> {
    ensure!(value.is_finite(), "{label} no es finita: {value}");
    Ok(value)
}

#[cfg(test)]
mod tests {
    use laboratorio_cate::learners::CandidateSpec;
    use laboratorio_cate::model::SupportReport;

    use super::*;
    use crate::runner::{
        CandidateMetrics, CoreGateEvaluations, EXECUTION_EVALUATED, MetricEvaluation, MetricState,
    };

    fn metric(value: f64) -> MetricEvaluation {
        MetricEvaluation {
            value: Some(value),
            state: MetricState::Pasa,
            reason: "fixture sintética".into(),
        }
    }

    fn evaluation(
        learner: LearnerKind,
        ridge: f64,
        repeats: Vec<(usize, Vec<f64>)>,
    ) -> CandidateEvaluation {
        let repeats = repeats
            .into_iter()
            .map(|(repeat, validation_predictions)| {
                let n = validation_predictions.len();
                let mean = if n == 0 {
                    0.0
                } else {
                    validation_predictions.iter().sum::<f64>() / n as f64
                };
                CandidateRepeat {
                    repeat,
                    seed: repeat as u64 + 13,
                    dr_loss: 0.0,
                    ipw_loss: 0.0,
                    dr_loss_ratio_to_best_baseline: Some(0.0),
                    mean_predicted_cate: mean,
                    support: SupportReport {
                        n,
                        support_fraction: 1.0,
                        ess_fraction: 1.0,
                        max_weight: 1.0,
                        weight_p95: 1.0,
                        max_weighted_smd_abs: 0.0,
                        clipping: [0.02, 0.98],
                        interpretation: "fixture sintética".into(),
                    },
                    validation_predictions,
                }
            })
            .collect();
        CandidateEvaluation {
            candidate_id: format!("h1__{learner:?}__{ridge}"),
            hypothesis_id: "h1".into(),
            spec: CandidateSpec {
                dag: "dag_prueba".into(),
                learner,
                second_stage_ridge: ridge,
            },
            execution_status: EXECUTION_EVALUATED.into(),
            repeats,
            metrics: CandidateMetrics {
                repeats_used: 0,
                mean_dr_loss: metric(0.0),
                mean_ipw_loss: metric(0.0),
                mean_best_baseline_dr_loss: metric(1.0),
                dr_loss_ratio_to_best_baseline: metric(0.0),
                min_support_fraction: metric(1.0),
                min_ess_fraction: metric(1.0),
                max_weighted_smd_abs: metric(0.0),
                seed_stability_rmse: metric(0.0),
            },
            gates: CoreGateEvaluations {
                support: metric(1.0),
                ess: metric(1.0),
                smd: metric(0.0),
                dr_loss_ratio_to_best_baseline: metric(0.0),
            },
            passes_all_core_gates: true,
        }
    }

    fn close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-12,
            "actual={actual}, expected={expected}"
        );
    }

    #[test]
    fn pearson_conocido_y_diferencias_sobre_pares_repeat_fila() {
        let candidates = vec![
            evaluation(
                LearnerKind::Ipw,
                1.0,
                vec![(0, vec![1.0, 2.0]), (2, vec![3.0, 4.0])],
            ),
            evaluation(
                LearnerKind::Dr,
                1.0,
                vec![(2, vec![4.0, 8.0]), (0, vec![2.0, 4.0])],
            ),
        ];
        let summary = summarize_pairs(&candidates).unwrap();
        assert_eq!(summary.len(), 1);
        assert_eq!(summary[0].n_pairs, 4, "debe aplanar repeat/fila");
        // La concatenación prevalece sobre la correlación perfecta dentro
        // de cada repeat por separado: 9 / sqrt(5 * 19).
        close(summary[0].pearson.unwrap(), 9.0 / 95.0_f64.sqrt());
        // Las diferencias concatenadas son -1, -2, -1, -4.
        close(summary[0].rmse_ipw_minus_dr, (22.0_f64 / 4.0).sqrt());
        close(summary[0].mean_abs_difference, 2.0);
        close(summary[0].median_abs_difference, 1.5);
        close(summary[0].max_abs_difference, 4.0);
    }

    #[test]
    fn spearman_conocido() {
        let candidates = vec![
            evaluation(LearnerKind::Ipw, 0.1, vec![(0, vec![1.0, 2.0, 3.0, 4.0])]),
            evaluation(
                LearnerKind::Dr,
                0.1,
                vec![(0, vec![10.0, 20.0, 15.0, 40.0])],
            ),
        ];
        let summary = summarize_pairs(&candidates).unwrap();
        close(summary[0].spearman.unwrap(), 0.8);
    }

    #[test]
    fn spearman_usa_average_ranks_en_empates() {
        let ranks = average_ranks(&[1.0, 1.0, 2.0, 3.0]).unwrap();
        assert_eq!(ranks, vec![1.5, 1.5, 3.0, 4.0]);
        let zero_ranks = average_ranks(&[-0.0, 0.0, 1.0]).unwrap();
        assert_eq!(zero_ranks, vec![1.5, 1.5, 3.0]);

        let candidates = vec![
            evaluation(LearnerKind::Ipw, 10.0, vec![(0, vec![1.0, 1.0, 2.0, 3.0])]),
            evaluation(LearnerKind::Dr, 10.0, vec![(0, vec![1.0, 2.0, 3.0, 4.0])]),
        ];
        let summary = summarize_pairs(&candidates).unwrap();
        close(summary[0].spearman.unwrap(), 3.0 / 10.0_f64.sqrt());
    }

    #[test]
    fn constantes_devuelven_none_con_razon_y_demas_metricas_finitas() {
        let candidates = vec![
            evaluation(LearnerKind::Ipw, 1.0, vec![(0, vec![1.0, 1.0, 1.0])]),
            evaluation(LearnerKind::Dr, 1.0, vec![(0, vec![0.0, 1.0, 2.0])]),
        ];
        let summary = summarize_pairs(&candidates).unwrap();
        assert_eq!(summary[0].pearson, None);
        assert_eq!(summary[0].spearman, None);
        assert!(summary[0].pearson_reason.contains("IPW es constante"));
        assert!(
            summary[0]
                .spearman_reason
                .contains("rango IPW es constante")
        );
        close(summary[0].rmse_ipw_minus_dr, (2.0_f64 / 3.0).sqrt());
        close(summary[0].mean_abs_difference, 2.0 / 3.0);
        close(summary[0].median_abs_difference, 1.0);
        close(summary[0].max_abs_difference, 1.0);
    }

    #[test]
    fn pearson_y_diferencias_evitan_overflow_con_resultados_finitos() {
        let pearson = pearson_correlation(
            &[f64::MAX, f64::MAX / 2.0, 0.0],
            &[1.0, 0.5, 0.0],
            "IPW",
            "DR",
        )
        .unwrap();
        close(pearson.value.unwrap(), 1.0);

        let candidates = vec![
            evaluation(LearnerKind::Ipw, 1.0, vec![(0, vec![1e308, -1e308])]),
            evaluation(LearnerKind::Dr, 1.0, vec![(0, vec![0.0, 0.0])]),
        ];
        let summary = summarize_pairs(&candidates).unwrap();
        assert_eq!(summary[0].pearson, None);
        assert_eq!(summary[0].spearman, None);
        close(summary[0].rmse_ipw_minus_dr, 1e308);
        close(summary[0].mean_abs_difference, 1e308);
        close(summary[0].median_abs_difference, 1e308);
        close(summary[0].max_abs_difference, 1e308);
    }

    #[test]
    fn detecta_mismatch_de_repeats() {
        let candidates = vec![
            evaluation(LearnerKind::Ipw, 1.0, vec![(0, vec![1.0])]),
            evaluation(LearnerKind::Dr, 1.0, vec![(1, vec![1.0])]),
        ];
        let error = summarize_pairs(&candidates).unwrap_err().to_string();
        assert!(error.contains("mismatch de repeats"), "{error}");
    }

    #[test]
    fn detecta_mismatch_de_longitudes() {
        let candidates = vec![
            evaluation(LearnerKind::Ipw, 1.0, vec![(0, vec![1.0, 2.0])]),
            evaluation(LearnerKind::Dr, 1.0, vec![(0, vec![1.0])]),
        ];
        let error = summarize_pairs(&candidates).unwrap_err().to_string();
        assert!(error.contains("mismatch de longitudes"), "{error}");
    }

    #[test]
    fn exige_exactamente_un_ipw_y_un_dr() {
        let missing_dr = vec![evaluation(LearnerKind::Ipw, 1.0, vec![(0, vec![1.0])])];
        assert!(
            summarize_pairs(&missing_dr)
                .unwrap_err()
                .to_string()
                .contains("falta DR")
        );
        let duplicate_ipw = vec![
            evaluation(LearnerKind::Ipw, 1.0, vec![(0, vec![1.0])]),
            evaluation(LearnerKind::Ipw, 1.0, vec![(0, vec![1.0])]),
            evaluation(LearnerKind::Dr, 1.0, vec![(0, vec![1.0])]),
        ];
        assert!(
            summarize_pairs(&duplicate_ipw)
                .unwrap_err()
                .to_string()
                .contains("más de un candidato Ipw")
        );
    }
}
