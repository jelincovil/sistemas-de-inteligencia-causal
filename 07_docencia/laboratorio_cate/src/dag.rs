use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::config::Config;
use crate::dataset::Dataset;
use crate::model::RidgeModel;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConditionalIndependenceTest {
    pub dag: String,
    pub omitted_exposure: String,
    pub exposure_treatment_residual_correlation: f64,
    pub exposure_outcome_residual_correlation: f64,
    pub nominal_p_exposure_treatment: f64,
    pub nominal_p_exposure_outcome: f64,
    pub nominal_p_two_sided: f64,
    pub bh_adjusted_p_all_dags: f64,
    pub refuted_at_alpha: bool,
    pub method: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DagValidationReport {
    pub dag: String,
    pub adjustment_set: Vec<String>,
    pub omitted_exposures_tested: usize,
    pub refuted: bool,
    pub minimum_bh_adjusted_p: Option<f64>,
    pub identification_status: String,
    pub power_and_scope: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DagTestSuite {
    pub alpha: f64,
    pub multiplicity_family: String,
    pub reports: Vec<DagValidationReport>,
    pub tests: Vec<ConditionalIndependenceTest>,
    pub interpretation: String,
}

pub fn test_dags(train: &Dataset, config: &Config) -> Result<DagTestSuite> {
    let mut tests = Vec::new();
    let mut exposures_by_dag = BTreeMap::new();
    for dag in &config.dags {
        let declared: BTreeSet<_> = config.all_covariates.iter().collect();
        for parent in dag
            .treatment_parents
            .iter()
            .chain(dag.outcome_parents.iter())
        {
            if !declared.contains(parent) {
                bail!("padre de DAG fuera de covariables permitidas: {parent}");
            }
            if !dag.adjustment_set.contains(parent) {
                bail!(
                    "padre {} fuera del adjustment_set del DAG {}",
                    parent,
                    dag.name
                );
            }
        }
        let omitted: Vec<String> = if dag.test_exposure_exclusions {
            config
                .all_covariates
                .iter()
                .filter(|name| !dag.adjustment_set.contains(name))
                .cloned()
                .collect()
        } else {
            Vec::new()
        };
        exposures_by_dag.insert(dag.name.clone(), omitted.clone());
        for exposure in &omitted {
            tests.push(test_exposure(
                train,
                config,
                &dag.name,
                exposure,
                &dag.adjustment_set,
            )?);
        }
    }
    adjust_bh(&mut tests);
    let alpha = config.thresholds.alpha_conditional_independence;
    for test in &mut tests {
        test.refuted_at_alpha = test.bh_adjusted_p_all_dags <= alpha;
    }
    let reports = config
        .dags
        .iter()
        .map(|dag| {
            let in_dag: Vec<_> = tests.iter().filter(|test| test.dag == dag.name).collect();
            let refuted = in_dag.iter().any(|test| test.refuted_at_alpha);
            let tested = exposures_by_dag[&dag.name].len();
            let identification_status = if refuted {
                "refutado_en_esta_bateria_y_no_elegible".to_string()
            } else if tested == 0 {
                "no_refutado_pero_sin_restricciones_omitidas_que_probar".to_string()
            } else {
                "no_refutado_en_esta_bateria_no_verificado".to_string()
            };
            DagValidationReport {
                dag: dag.name.clone(),
                adjustment_set: dag.adjustment_set.clone(),
                omitted_exposures_tested: tested,
                refuted,
                minimum_bh_adjusted_p: in_dag
                    .iter()
                    .map(|test| test.bh_adjusted_p_all_dags)
                    .reduce(f64::min),
                identification_status,
                power_and_scope: "Pruebas parciales lineales iid aproximadas sólo en train, con D binario y tamaño finito; no rechazar puede reflejar baja potencia. Ninguna prueba verifica el DAG ni ausencia de confusión no observada.".into(),
            }
        })
        .collect();
    Ok(DagTestSuite {
        alpha,
        multiplicity_family: "Simes dentro de las dos aristas de cada exposición y Benjamini-Hochberg sobre todas las exposiciones de todos los DAGs prerregistrados".into(),
        reports,
        tests,
        interpretation: "Para cada X omitida se contrastan X ⟂ D | Z y X ⟂ Y | Z residue a residue. No se elige por efecto, p-valor placebo, Gamma o estrechez de Manski; independencia no observada no demuestra la exclusión.".into(),
    })
}

fn test_exposure(
    train: &Dataset,
    config: &Config,
    dag: &str,
    exposure: &str,
    adjustment_set: &[String],
) -> Result<ConditionalIndependenceTest> {
    let indices = train.indices();
    let x = train.matrix(adjustment_set, &indices)?;
    let exposure_values = train.vector(exposure, &indices)?;
    let d = train.vector(&config.treatment, &indices)?;
    let y = train.vector(&config.outcome, &indices)?;
    // Penalización sólo numérica para estabilizar residuos lineales. No supone
    // que una regresión lineal identifique causalmente el DAG.
    let residual = |target: &[f64]| -> Result<Vec<f64>> {
        let model = RidgeModel::fit(&x, target, 1e-8)?;
        let fitted = model.predict(&x)?;
        Ok(target
            .iter()
            .zip(fitted)
            .map(|(observed, predicted)| observed - predicted)
            .collect())
    };
    let r_x = residual(&exposure_values)?;
    let r_d = residual(&d)?;
    let r_y = residual(&y)?;
    let correlation_xd = correlation(&r_x, &r_d)?;
    let correlation_xy = correlation(&r_x, &r_y)?;
    let rank = adjustment_set.len() + 1;
    let p_xd = fisher_p(correlation_xd, train.n(), rank);
    let p_xy = fisher_p(correlation_xy, train.n(), rank);
    if p_xd == 0.0 && p_xy == 0.0 {
        bail!("precisión insuficiente para contrastar exclusiones de {exposure}");
    }
    Ok(ConditionalIndependenceTest {
        dag: dag.into(),
        omitted_exposure: exposure.into(),
        exposure_treatment_residual_correlation: correlation_xd,
        exposure_outcome_residual_correlation: correlation_xy,
        nominal_p_exposure_treatment: p_xd,
        nominal_p_exposure_outcome: p_xy,
        nominal_p_two_sided: (2.0 * p_xd.min(p_xy)).min(1.0),
        bh_adjusted_p_all_dags: 1.0,
        refuted_at_alpha: false,
        method: "Dos correlaciones parciales de Pearson tras ridge numérico; Fisher-z normal aproximado bilateral y Simes (2*min p) para las dos aristas de la exposición omitida".into(),
    })
}

fn correlation(left: &[f64], right: &[f64]) -> Result<f64> {
    if left.len() != right.len() || left.len() < 4 {
        bail!("longitudes inválidas para correlación parcial");
    }
    let mean_left = left.iter().sum::<f64>() / left.len() as f64;
    let mean_right = right.iter().sum::<f64>() / right.len() as f64;
    let dot = left
        .iter()
        .zip(right)
        .map(|(a, b)| (a - mean_left) * (b - mean_right))
        .sum::<f64>();
    let denominator = left
        .iter()
        .map(|value| (value - mean_left).powi(2))
        .sum::<f64>()
        .sqrt()
        * right
            .iter()
            .map(|value| (value - mean_right).powi(2))
            .sum::<f64>()
            .sqrt();
    if denominator <= 1e-14 {
        return Ok(0.0);
    }
    Ok((dot / denominator).clamp(-1.0 + 1e-12, 1.0 - 1e-12))
}

fn fisher_p(correlation: f64, n: usize, rank: usize) -> f64 {
    if n <= rank + 3 {
        return 1.0;
    }
    let z = correlation.atanh() * ((n - rank - 3) as f64).sqrt();
    erfc(z.abs() / std::f64::consts::SQRT_2).clamp(0.0, 1.0)
}

fn adjust_bh(tests: &mut [ConditionalIndependenceTest]) {
    let m = tests.len();
    if m == 0 {
        return;
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|left, right| {
        tests[*left]
            .nominal_p_two_sided
            .total_cmp(&tests[*right].nominal_p_two_sided)
    });
    let mut next = 1.0_f64;
    for rank in (0..m).rev() {
        let index = order[rank];
        let candidate = tests[index].nominal_p_two_sided * m as f64 / (rank + 1) as f64;
        next = next.min(candidate);
        tests[index].bh_adjusted_p_all_dags = next.min(1.0);
    }
}

fn erfc(x: f64) -> f64 {
    // Aproximación de Numerical Recipes, error fraccional aproximado 1e-7;
    // suficiente para esta batería exploratoria prerregistrada.
    let z = x.abs();
    let t = 2.0 / (2.0 + z);
    let polynomial = t
        * (-z * z - 1.26551223
            + t * (1.00002368
                + t * (0.37409196
                    + t * (0.09678418
                        + t * (-0.18628806
                            + t * (0.27886807
                                + t * (-1.13520398
                                    + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
            .exp();
    if x >= 0.0 {
        polynomial
    } else {
        2.0 - polynomial
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_with_p(p: f64) -> ConditionalIndependenceTest {
        ConditionalIndependenceTest {
            dag: "a".into(),
            omitted_exposure: "x".into(),
            exposure_treatment_residual_correlation: 0.0,
            exposure_outcome_residual_correlation: 0.0,
            nominal_p_exposure_treatment: p,
            nominal_p_exposure_outcome: p,
            nominal_p_two_sided: p,
            bh_adjusted_p_all_dags: 1.0,
            refuted_at_alpha: false,
            method: String::new(),
        }
    }

    #[test]
    fn bh_es_monotono_en_el_orden_de_p() {
        let mut tests = vec![test_with_p(0.01), test_with_p(0.04), test_with_p(0.03)];
        adjust_bh(&mut tests);
        assert!((tests[0].bh_adjusted_p_all_dags - 0.03).abs() < 1e-12);
        assert!((tests[1].bh_adjusted_p_all_dags - 0.04).abs() < 1e-12);
        assert!((tests[2].bh_adjusted_p_all_dags - 0.04).abs() < 1e-12);
    }

    #[test]
    fn fisher_separa_asociacion_de_ruido() {
        assert!(fisher_p(0.3, 300, 2) < 0.05);
        assert!(fisher_p(0.0, 300, 2) > 0.05);
    }

    #[test]
    fn fisher_es_bilateral_y_reproduce_la_cola_en_z_uno() {
        assert_eq!(fisher_p(0.0, 300, 2), 1.0);
        let p = fisher_p(1.0_f64.tanh(), 6, 2);
        assert!((p - 0.31731050786291415).abs() < 2e-7);
    }

    #[test]
    fn erfc_conserva_precision_en_la_cola() {
        let expected = 2.1519736712498913e-17;
        assert!(((erfc(6.0) - expected) / expected).abs() < 2e-7);
    }
}
