use anyhow::{bail, ensure};
use serde::{Deserialize, Serialize};

const ALPHA: f64 = 0.05;
const ROSENBAUM_INTERPRETATION: &str = "Sensibilidad global del contraste de rangos con signo en pares emparejados; no es un análisis DR ni un CATE y no calcula ni selecciona scores individuales. No certifica causalidad ni demuestra ausencia de confusión no medida.";

/// Cotas de identificación parcial de Manski para un ATE observacional global.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ManskiReport {
    pub n: usize,
    pub n_treated: usize,
    pub n_control: usize,
    pub outcome_lower: f64,
    pub outcome_upper: f64,
    pub lower: f64,
    pub upper: f64,
    pub width: f64,
    pub estimand: String,
    pub interpretation: String,
}

/// Calcula cotas de Manski sin asumir ignorabilidad ni otra restricción de selección.
///
/// Las medias observadas se ponderan por las proporciones de tratamiento y los
/// resultados no observados se reemplazan por `lower` o `upper`. El llamador es
/// responsable de que esas dos cotas sean válidas para el resultado.
pub fn manski_bounds(y: &[f64], d: &[f64], lower: f64, upper: f64) -> anyhow::Result<ManskiReport> {
    ensure!(
        y.len() == d.len(),
        "`y` y `d` deben tener la misma longitud ({} != {})",
        y.len(),
        d.len()
    );
    ensure!(
        y.iter().all(|value| value.is_finite()),
        "Todos los valores de `y` deben ser finitos"
    );
    ensure!(
        lower.is_finite() && upper.is_finite() && lower < upper,
        "Se requieren cotas finitas con `lower < upper`"
    );

    let n = y.len();
    let mut n_treated = 0_usize;
    let mut treated_sum = 0.0;
    let mut control_sum = 0.0;

    for (index, (&outcome, &treatment)) in y.iter().zip(d.iter()).enumerate() {
        if treatment == 1.0 {
            n_treated += 1;
            treated_sum += outcome;
        } else if treatment == 0.0 {
            control_sum += outcome;
        } else {
            bail!("`d[{index}]` debe ser exactamente 0 o 1; recibido {treatment}");
        }
    }

    let n_control = n - n_treated;
    ensure!(
        n_treated > 0,
        "Se requiere al menos una observación tratada"
    );
    ensure!(
        n_control > 0,
        "Se requiere al menos una observación de control"
    );

    let p_treated = n_treated as f64 / n as f64;
    let p_control = n_control as f64 / n as f64;
    let mean_treated = treated_sum / n_treated as f64;
    let mean_control = control_sum / n_control as f64;

    let expected_y1_lower = p_treated * mean_treated + p_control * lower;
    let expected_y1_upper = p_treated * mean_treated + p_control * upper;
    let expected_y0_lower = p_control * mean_control + p_treated * lower;
    let expected_y0_upper = p_control * mean_control + p_treated * upper;

    let ate_lower = expected_y1_lower - expected_y0_upper;
    let ate_upper = expected_y1_upper - expected_y0_lower;

    Ok(ManskiReport {
        n,
        n_treated,
        n_control,
        outcome_lower: lower,
        outcome_upper: upper,
        lower: ate_lower,
        upper: ate_upper,
        width: ate_upper - ate_lower,
        estimand: "ATE global E[Y(1) - Y(0)] con resultado acotado y selección observacional sin restricciones".to_string(),
        interpretation: "Cotas de identificación parcial de uso formativo, alcance global y propósito ilustrativo. No son un CATE ni certifican causalidad, ignorabilidad o robustez individual; su validez exige que el resultado esté entre `outcome_lower` y `outcome_upper`.".to_string(),
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GammaPoint {
    pub gamma: f64,
    pub statistic: f64,
    pub z_upper: f64,
    pub p_upper: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RosenbaumReport {
    pub n_pairs: usize,
    pub n_zero_differences: usize,
    pub calibration: String,
    pub gamma_at_one_p_upper: f64,
    pub gamma_critical_alpha_0_05: Option<f64>,
    pub grid_max_reached: bool,
    pub curve: Vec<GammaPoint>,
    pub interpretation: String,
}

/// Sensibilidad de Rosenbaum tras emparejamiento greedy por distancia de logit.
///
/// Cada tratado, en orden de fila original, toma el control disponible más
/// cercano en valor absoluto del logit; los empates los gana la fila de control
/// original más pequeña. El contraste posterior es un Wilcoxon de rangos con
/// signo sobre `y_tratado - y_control`, sin reemplazo y sin caliper.
pub fn rosenbaum_nearest_neighbor(
    y: &[f64],
    d: &[f64],
    propensity: &[f64],
) -> anyhow::Result<RosenbaumReport> {
    ensure!(
        y.len() == d.len() && y.len() == propensity.len(),
        "`y`, `d` y `propensity` deben tener la misma longitud ({}; {}; {})",
        y.len(),
        d.len(),
        propensity.len()
    );
    ensure!(
        y.iter().all(|value| value.is_finite()),
        "Todos los valores de `y` deben ser finitos"
    );

    let mut treated_indices = Vec::new();
    let mut control_indices = Vec::new();
    for (index, (&treatment, &score)) in d.iter().zip(propensity.iter()).enumerate() {
        if treatment == 1.0 {
            treated_indices.push(index);
        } else if treatment == 0.0 {
            control_indices.push(index);
        } else {
            bail!("`d[{index}]` debe ser exactamente 0 o 1; recibido {treatment}");
        }
        ensure!(
            score.is_finite() && score > 0.0 && score < 1.0,
            "`propensity[{index}]` debe ser finita y estar estrictamente entre 0 y 1"
        );
    }

    ensure!(
        !treated_indices.is_empty(),
        "Se requiere al menos una observación tratada"
    );
    ensure!(
        !control_indices.is_empty(),
        "Se requiere al menos una observación de control"
    );

    let logits: Vec<f64> = propensity
        .iter()
        .map(|score| (score / (1.0 - score)).ln())
        .collect();
    ensure!(
        logits.iter().all(|value| value.is_finite()),
        "Los logits de `propensity` deben ser finitos"
    );

    let mut control_available = vec![true; y.len()];
    let mut differences = Vec::with_capacity(treated_indices.len().min(control_indices.len()));

    for &treated_index in &treated_indices {
        let mut nearest: Option<(usize, f64)> = None;

        for &control_index in &control_indices {
            if !control_available[control_index] {
                continue;
            }

            let distance = (logits[treated_index] - logits[control_index]).abs();
            ensure!(
                distance.is_finite(),
                "Distancia de logit no finita entre las filas {treated_index} y {control_index}"
            );

            let is_better = match nearest {
                None => true,
                Some((best_index, best_distance)) => {
                    distance < best_distance
                        || (distance == best_distance && control_index < best_index)
                }
            };
            if is_better {
                nearest = Some((control_index, distance));
            }
        }

        let Some((control_index, _)) = nearest else {
            break;
        };
        control_available[control_index] = false;

        let difference = y[treated_index] - y[control_index];
        ensure!(
            difference.is_finite(),
            "Diferencia de resultado no finita para el par ({treated_index}, {control_index})"
        );
        differences.push(difference);
    }

    ensure!(
        !differences.is_empty(),
        "El emparejamiento debe producir al menos un par"
    );

    let n_pairs = differences.len();
    let n_zero_differences = differences
        .iter()
        .filter(|difference| **difference == 0.0)
        .count();

    let mut nonzero_differences: Vec<f64> = differences
        .into_iter()
        .filter(|difference| *difference != 0.0)
        .collect();

    // Sin diferencias no nulas no existe una distribución de rangos que evaluar.
    // Se conserva el número original de pares y se representa p(Gamma=1)=1.
    if nonzero_differences.is_empty() {
        return Ok(RosenbaumReport {
            n_pairs,
            n_zero_differences,
            calibration: "Todas las diferencias emparejadas son cero: p_upper(Gamma=1) se fija a 1, la curva queda vacía y no se encontró sensibilidad en la retícula.".to_string(),
            gamma_at_one_p_upper: 1.0,
            gamma_critical_alpha_0_05: None,
            grid_max_reached: false,
            curve: Vec::new(),
            interpretation: ROSENBAUM_INTERPRETATION.to_string(),
        });
    }

    nonzero_differences.sort_by(|left, right| left.abs().total_cmp(&right.abs()));

    let mut t_plus = 0.0;
    let mut all_rank_sum = 0.0;
    let mut all_rank_square_sum = 0.0;
    let mut tie_start = 0_usize;

    while tie_start < nonzero_differences.len() {
        let mut tie_end = tie_start + 1;
        while tie_end < nonzero_differences.len()
            && nonzero_differences[tie_end].abs() == nonzero_differences[tie_start].abs()
        {
            tie_end += 1;
        }

        // Las posiciones son tie_start + 1, ..., tie_end en indexación natural.
        let average_rank = (tie_start + 1 + tie_end) as f64 / 2.0;
        for difference in &nonzero_differences[tie_start..tie_end] {
            all_rank_sum += average_rank;
            all_rank_square_sum += average_rank * average_rank;
            if *difference > 0.0 {
                t_plus += average_rank;
            }
        }
        tie_start = tie_end;
    }

    ensure!(
        all_rank_sum.is_finite() && all_rank_square_sum.is_finite() && all_rank_square_sum > 0.0,
        "Las sumas de rangos deben ser finitas y la suma de cuadrados debe ser positiva"
    );

    let mut curve = Vec::with_capacity(37);
    let mut gamma_at_one_p_upper = 1.0;
    let mut gamma_critical_alpha_0_05 = None;

    // Enteros para la retícula: evita deriva por sumas repetidas de 0.25.
    for step in 0..=36_u32 {
        let gamma = 1.0 + 0.25 * step as f64;
        let expectation = gamma / (1.0 + gamma) * all_rank_sum;
        let variance = gamma / (1.0 + gamma).powi(2) * all_rank_square_sum;
        ensure!(
            variance.is_finite() && variance > 0.0,
            "Varianza no positiva o no finita en Gamma={gamma}: {variance}"
        );

        let z_upper = (t_plus - expectation) / variance.sqrt();
        ensure!(
            z_upper.is_finite(),
            "Estadístico z no finito en Gamma={gamma}"
        );
        let p_upper = normal_upper_tail(z_upper);
        ensure!(p_upper.is_finite(), "Valor p no finito en Gamma={gamma}");

        if step == 0 {
            gamma_at_one_p_upper = p_upper;
        }
        if p_upper <= ALPHA {
            gamma_critical_alpha_0_05 = Some(gamma);
        }

        curve.push(GammaPoint {
            gamma,
            statistic: t_plus,
            z_upper,
            p_upper,
        });
    }

    // Contrastar en Gamma=1 es requisito para declarar sensibilidad en la retícula.
    if gamma_at_one_p_upper > ALPHA {
        gamma_critical_alpha_0_05 = None;
    }

    let grid_max_reached = curve
        .last()
        .map(|point| point.p_upper <= ALPHA)
        .unwrap_or(false);

    let mut calibration = "Emparejamiento greedy sin reemplazo por distancia absoluta de logit y Wilcoxon de rangos con signo; aproximación normal unilateral con suma de rangos al cuadrado, retícula Gamma=1.0,...,10.0 con paso 0.25".to_string();
    if gamma_at_one_p_upper > ALPHA {
        calibration
            .push_str("; no se encontró sensibilidad en la retícula (p_upper en Gamma=1 > 0.05)");
    } else if let Some(gamma) = gamma_critical_alpha_0_05 {
        calibration.push_str(&format!("; último Gamma con p_upper <= 0.05: {gamma:.2}"));
    }

    Ok(RosenbaumReport {
        n_pairs,
        n_zero_differences,
        calibration,
        gamma_at_one_p_upper,
        gamma_critical_alpha_0_05,
        grid_max_reached,
        curve,
        interpretation: ROSENBAUM_INTERPRETATION.to_string(),
    })
}

/// Cola superior normal calculada como Q(z), sin restar una CDF próxima a 1.
fn normal_upper_tail(z: f64) -> f64 {
    (0.5 * erfc_approximation(z / std::f64::consts::SQRT_2)).clamp(0.0, 1.0)
}

/// Aproximación racional-exponencial de erfc, con error fraccional acotado
/// aproximadamente por 1.2e-7 y evaluación estable en colas.
fn erfc_approximation(x: f64) -> f64 {
    // Coeficientes en orden descendente para evaluar el polinomio por Horner.
    const COEFFICIENTS: [f64; 9] = [
        0.17087277,
        -0.82215223,
        1.48851587,
        -1.13520398,
        0.27886807,
        -0.18628806,
        0.09678418,
        0.37409196,
        1.00002368,
    ];

    let z = x.abs();
    let t = 2.0 / (2.0 + z);
    let polynomial = COEFFICIENTS.iter().fold(0.0, |accumulator, &coefficient| {
        accumulator * t + coefficient
    });
    let result = t * (-z * z - 1.26551223 + t * polynomial).exp();

    if x >= 0.0 { result } else { 2.0 - result }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-12,
            "esperado {expected}, obtenido {actual}"
        );
    }

    #[test]
    fn manski_reproduce_un_calculo_manual_con_cota_inferior_no_nula() {
        // p1=0.4, p0=0.6, m1=0.5, m0=1/3, L=-1 y U=2.
        // E[Y1] ∈ [-0.4, 1.4] y E[Y0] ∈ [-0.2, 1.0].
        let report = manski_bounds(
            &[0.0, 1.0, 1.0, 0.0, 0.0],
            &[1.0, 1.0, 0.0, 0.0, 0.0],
            -1.0,
            2.0,
        )
        .unwrap();

        assert_eq!(report.n, 5);
        assert_eq!(report.n_treated, 2);
        assert_eq!(report.n_control, 3);
        close(report.outcome_lower, -1.0);
        close(report.outcome_upper, 2.0);
        close(report.lower, -1.4);
        close(report.upper, 1.6);
        close(report.width, 3.0);
        assert!(report.interpretation.contains("No son un CATE"));
        assert!(report.interpretation.contains("certifican causalidad"));
    }

    #[test]
    fn rosenbaum_detecta_efectos_positivos_grandes_en_gamma_uno() {
        let mut y = Vec::new();
        let mut d = Vec::new();
        let mut propensity = Vec::new();
        for index in 0..8 {
            // Empates de propensity: cada tratado toma el control contiguo por índice.
            y.extend([10.0 + index as f64, 0.0]);
            d.extend([1.0, 0.0]);
            propensity.extend([0.5, 0.5]);
        }

        let report = rosenbaum_nearest_neighbor(&y, &d, &propensity).unwrap();
        assert_eq!(report.n_pairs, 8);
        assert_eq!(report.n_zero_differences, 0);
        assert_eq!(report.curve.len(), 37);
        close(report.curve[0].gamma, 1.0);
        close(report.curve[36].gamma, 10.0);

        // Ocho signos positivos: T+=36, suma de rangos al cuadrado=204.
        // En Gamma=1: E=18, Var=51 y z=18/sqrt(51).
        let at_one = &report.curve[0];
        close(at_one.statistic, 36.0);
        close(at_one.z_upper, 18.0 / 51.0_f64.sqrt());
        // Q(2.520504...) = 0.005865...; tolerancia para la aproximación erfc.
        assert!((at_one.p_upper - 0.005866).abs() < 1e-5);
        assert!(at_one.p_upper < 0.05);
        close(report.gamma_at_one_p_upper, at_one.p_upper);
        assert!(report.gamma_critical_alpha_0_05.is_some());
    }

    #[test]
    fn rosenbaum_usa_rangos_medios_y_conserva_los_pares_nulos() {
        // Diferencias: +1, -1, +2, 0. Rangos: 1.5, 1.5, 3; T+=4.5.
        // Suma de rangos=6 y suma de cuadrados=2*1.5^2+3^2=13.5.
        let y = [2.0, 1.0, 0.0, 1.0, 3.0, 1.0, 4.0, 4.0];
        let d = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let propensity = [0.5; 8];

        let report = rosenbaum_nearest_neighbor(&y, &d, &propensity).unwrap();
        assert_eq!(report.n_pairs, 4);
        assert_eq!(report.n_zero_differences, 1);
        close(report.curve[0].statistic, 4.5);
        close(report.curve[0].z_upper, 1.5 / (0.25 * 13.5_f64).sqrt());
        assert!(report.gamma_at_one_p_upper > 0.05);
        assert!(report.gamma_critical_alpha_0_05.is_none());
        assert!(report.calibration.contains("no se encontró sensibilidad"));
    }

    #[test]
    fn rosenbaum_con_todas_las_diferencias_nulas_devuelve_reporte_explicito() {
        let y = [1.0, 1.0, 2.0, 2.0, 3.0, 3.0];
        let d = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let propensity = [0.5; 6];

        let report = rosenbaum_nearest_neighbor(&y, &d, &propensity).unwrap();
        assert_eq!(report.n_pairs, 3);
        assert_eq!(report.n_zero_differences, 3);
        close(report.gamma_at_one_p_upper, 1.0);
        assert!(report.gamma_critical_alpha_0_05.is_none());
        assert!(!report.grid_max_reached);
        assert!(report.curve.is_empty());
        assert!(report.calibration.contains("p_upper(Gamma=1)"));
    }

    #[test]
    fn cola_normal_en_z_uno_es_unilateral() {
        assert!((normal_upper_tail(1.0) - 0.15865525393145707).abs() < 2e-7);
    }
}
