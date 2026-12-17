use anyhow::{Context, Result, bail};
use nalgebra::{DMatrix, DVector};
use rand::SeedableRng;
use rand::seq::SliceRandom;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::dataset::Dataset;

#[derive(Debug, Clone)]
struct Standardizer {
    mean: Vec<f64>,
    scale: Vec<f64>,
}

impl Standardizer {
    fn fit(x: &DMatrix<f64>) -> Result<Self> {
        if x.nrows() < 2 || x.ncols() == 0 {
            bail!("se necesitan al menos dos filas y una covariable");
        }
        if x.iter().any(|v| !v.is_finite()) {
            bail!("matriz con valores no finitos");
        }
        let n = x.nrows() as f64;
        let mut mean = vec![0.0; x.ncols()];
        let mut scale = vec![0.0; x.ncols()];
        for j in 0..x.ncols() {
            mean[j] = x.column(j).iter().sum::<f64>() / n;
            let variance = x
                .column(j)
                .iter()
                .map(|v| (v - mean[j]).powi(2))
                .sum::<f64>()
                / (n - 1.0);
            scale[j] = variance.sqrt().max(1e-10);
        }
        Ok(Self { mean, scale })
    }

    fn transform(&self, x: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        if x.ncols() != self.mean.len() || x.nrows() == 0 {
            bail!("dimensión incompatible al estandarizar");
        }
        Ok(DMatrix::from_fn(x.nrows(), x.ncols(), |i, j| {
            (x[(i, j)] - self.mean[j]) / self.scale[j]
        }))
    }
}

fn intercept_design(x: &DMatrix<f64>) -> DMatrix<f64> {
    DMatrix::from_fn(x.nrows(), x.ncols() + 1, |i, j| {
        if j == 0 { 1.0 } else { x[(i, j - 1)] }
    })
}

#[derive(Debug, Clone)]
pub struct RidgeModel {
    standardizer: Standardizer,
    coefficients: DVector<f64>,
    pub lambda: f64,
}

impl RidgeModel {
    pub fn fit(x: &DMatrix<f64>, y: &[f64], lambda: f64) -> Result<Self> {
        if x.nrows() != y.len() || x.nrows() < 2 || !lambda.is_finite() || lambda <= 0.0 {
            bail!("entrada inválida para ridge");
        }
        if y.iter().any(|v| !v.is_finite()) {
            bail!("resultado no finito en ridge");
        }
        let standardizer = Standardizer::fit(x)?;
        let z = intercept_design(&standardizer.transform(x)?);
        let y = DVector::from_column_slice(y);
        let mut penalty = DMatrix::zeros(z.ncols(), z.ncols());
        for j in 1..z.ncols() {
            penalty[(j, j)] = lambda;
        }
        let normal = z.transpose() * &z + penalty;
        let rhs = z.transpose() * y;
        let coefficients = normal
            .cholesky()
            .context("matriz normal no definida positiva en ridge")?
            .solve(&rhs);
        if coefficients.iter().any(|v| !v.is_finite()) {
            bail!("coeficientes no finitos en ridge");
        }
        Ok(Self {
            standardizer,
            coefficients,
            lambda,
        })
    }

    pub fn predict(&self, x: &DMatrix<f64>) -> Result<Vec<f64>> {
        let z = intercept_design(&self.standardizer.transform(x)?);
        let values = z * &self.coefficients;
        if values.iter().any(|v| !v.is_finite()) {
            bail!("predicciones no finitas en ridge");
        }
        Ok(values.iter().copied().collect())
    }
}

#[derive(Debug, Clone)]
pub struct LogisticModel {
    standardizer: Standardizer,
    coefficients: DVector<f64>,
    pub l2: f64,
    pub iterations: usize,
}

impl LogisticModel {
    pub fn fit(x: &DMatrix<f64>, d: &[f64], l2: f64) -> Result<Self> {
        if x.nrows() != d.len() || x.nrows() < 2 || !l2.is_finite() || l2 < 0.0 {
            bail!("entrada inválida para regresión logística");
        }
        if d.iter().any(|v| *v != 0.0 && *v != 1.0)
            || d.iter().sum::<f64>() == 0.0
            || d.iter().sum::<f64>() == d.len() as f64
        {
            bail!("la regresión logística exige tratamiento binario con ambos brazos");
        }
        let standardizer = Standardizer::fit(x)?;
        let z = intercept_design(&standardizer.transform(x)?);
        let target = DVector::from_column_slice(d);
        let mut beta = DVector::zeros(z.ncols());
        let mut iterations = 0;
        for iteration in 0..100 {
            let eta = &z * &beta;
            let p = eta.map(|v| 1.0 / (1.0 + (-v).exp()));
            let mut gradient = z.transpose() * (&p - &target);
            for j in 1..beta.len() {
                gradient[j] += l2 * beta[j];
            }
            let mut weights = DMatrix::zeros(z.nrows(), z.ncols());
            for i in 0..z.nrows() {
                let w = (p[i] * (1.0 - p[i])).max(1e-10);
                for j in 0..z.ncols() {
                    weights[(i, j)] = z[(i, j)] * w;
                }
            }
            let mut hessian = z.transpose() * weights;
            for j in 1..beta.len() {
                hessian[(j, j)] += l2;
            }
            let step = hessian
                .cholesky()
                .context("Hessiano logístico singular")?
                .solve(&gradient);
            if step.iter().any(|v| !v.is_finite()) {
                bail!("paso logístico no finito");
            }
            let old_loss = logistic_loss(&z, &target, &beta, l2);
            let mut fraction = 1.0;
            let mut accepted = false;
            for _ in 0..30 {
                let proposal = &beta - &step * fraction;
                if logistic_loss(&z, &target, &proposal, l2) <= old_loss + 1e-12 {
                    let delta = (&proposal - &beta).norm();
                    beta = proposal;
                    iterations = iteration + 1;
                    accepted = true;
                    if delta < 1e-8 {
                        return Ok(Self {
                            standardizer,
                            coefficients: beta,
                            l2,
                            iterations,
                        });
                    }
                    break;
                }
                fraction *= 0.5;
            }
            if !accepted {
                bail!("el Newton logístico no encontró un paso descendente");
            }
        }
        bail!("la regresión logística no convergió en {iterations} iteraciones")
    }

    pub fn predict(&self, x: &DMatrix<f64>) -> Result<Vec<f64>> {
        let eta = intercept_design(&self.standardizer.transform(x)?) * &self.coefficients;
        Ok(eta.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect())
    }
}

fn logistic_loss(z: &DMatrix<f64>, target: &DVector<f64>, beta: &DVector<f64>, l2: f64) -> f64 {
    let eta = z * beta;
    let data_loss = eta
        .iter()
        .zip(target.iter())
        .map(|(linear, d)| linear.max(0.0) + (-linear.abs()).exp().ln_1p() - d * linear)
        .sum::<f64>();
    data_loss + 0.5 * l2 * beta.rows(1, beta.len() - 1).norm_squared()
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LearnerKind {
    Ipw,
    Dr,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NuisancePrediction {
    pub propensity_raw: Vec<f64>,
    pub propensity: Vec<f64>,
    pub mu0: Vec<f64>,
    pub mu1: Vec<f64>,
    pub dr_pseudo: Vec<f64>,
    pub ipw_pseudo: Vec<f64>,
}

pub fn make_pseudo(
    d: &[f64],
    y: &[f64],
    propensity_raw: Vec<f64>,
    mu0: Vec<f64>,
    mu1: Vec<f64>,
    clip: [f64; 2],
) -> Result<NuisancePrediction> {
    let n = d.len();
    if y.len() != n || propensity_raw.len() != n || mu0.len() != n || mu1.len() != n {
        bail!("longitudes incompatibles al construir pseudo-salidas");
    }
    if !(0.0 < clip[0] && clip[0] < clip[1] && clip[1] < 1.0) {
        bail!("rango de recorte de propensión inválido");
    }
    let mut propensity = Vec::with_capacity(n);
    let mut dr_pseudo = Vec::with_capacity(n);
    let mut ipw_pseudo = Vec::with_capacity(n);
    for i in 0..n {
        if (d[i] != 0.0 && d[i] != 1.0)
            || !y[i].is_finite()
            || !propensity_raw[i].is_finite()
            || !mu0[i].is_finite()
            || !mu1[i].is_finite()
        {
            bail!("nuisance o dato observado no finito");
        }
        let e = propensity_raw[i].clamp(clip[0], clip[1]);
        let ipw = (d[i] / e - (1.0 - d[i]) / (1.0 - e)) * y[i];
        let dr = mu1[i] - mu0[i] + d[i] / e * (y[i] - mu1[i])
            - (1.0 - d[i]) / (1.0 - e) * (y[i] - mu0[i]);
        if !ipw.is_finite() || !dr.is_finite() {
            bail!("pseudo-salida no finita");
        }
        propensity.push(e);
        ipw_pseudo.push(ipw);
        dr_pseudo.push(dr);
    }
    Ok(NuisancePrediction {
        propensity_raw,
        propensity,
        mu0,
        mu1,
        dr_pseudo,
        ipw_pseudo,
    })
}

pub fn stratified_folds(d: &[f64], k: usize, seed: u64) -> Result<Vec<Vec<usize>>> {
    if k < 2 || d.len() < k * 2 {
        bail!("no hay observaciones suficientes para los pliegues");
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut arms = [Vec::new(), Vec::new()];
    for (i, value) in d.iter().enumerate() {
        match *value {
            0.0 => arms[0].push(i),
            1.0 => arms[1].push(i),
            _ => bail!("tratamiento no binario al crear pliegues"),
        }
    }
    if arms.iter().any(|indices| indices.len() < k) {
        bail!("cada brazo necesita al menos k observaciones");
    }
    let mut folds = vec![Vec::new(); k];
    for indices in &mut arms {
        indices.shuffle(&mut rng);
        for (position, index) in indices.iter().enumerate() {
            folds[position % k].push(*index);
        }
    }
    for fold in &mut folds {
        fold.sort_unstable();
    }
    Ok(folds)
}

pub fn fit_nuisance(
    train_data: &Dataset,
    evaluation_data: &Dataset,
    treatment_names: &[String],
    outcome_names: &[String],
    train_indices: &[usize],
    evaluation_indices: &[usize],
    treatment: &str,
    outcome: &str,
    propensity_l2: f64,
    outcome_ridge: f64,
    clip: [f64; 2],
) -> Result<NuisancePrediction> {
    let x_e_train = train_data.matrix(treatment_names, train_indices)?;
    let x_e_eval = evaluation_data.matrix(treatment_names, evaluation_indices)?;
    let x_y_train = train_data.matrix(outcome_names, train_indices)?;
    let x_y_eval = evaluation_data.matrix(outcome_names, evaluation_indices)?;
    let d_train = train_data.vector(treatment, train_indices)?;
    let d_eval = evaluation_data.vector(treatment, evaluation_indices)?;
    let y_train = train_data.vector(outcome, train_indices)?;
    let y_eval = evaluation_data.vector(outcome, evaluation_indices)?;
    let propensity_model = LogisticModel::fit(&x_e_train, &d_train, propensity_l2)?;
    let propensity_raw = propensity_model.predict(&x_e_eval)?;
    let treated: Vec<usize> = d_train
        .iter()
        .enumerate()
        .filter_map(|(i, d)| if *d == 1.0 { Some(i) } else { None })
        .collect();
    let control: Vec<usize> = d_train
        .iter()
        .enumerate()
        .filter_map(|(i, d)| if *d == 0.0 { Some(i) } else { None })
        .collect();
    if treated.len() < 2 || control.len() < 2 {
        bail!("brazo insuficiente para ajustar el modelo de resultado");
    }
    let pick = |matrix: &DMatrix<f64>, indices: &[usize]| {
        DMatrix::from_fn(indices.len(), matrix.ncols(), |i, j| {
            matrix[(indices[i], j)]
        })
    };
    let y_treated: Vec<f64> = treated.iter().map(|i| y_train[*i]).collect();
    let y_control: Vec<f64> = control.iter().map(|i| y_train[*i]).collect();
    let mu1_model = RidgeModel::fit(&pick(&x_y_train, &treated), &y_treated, outcome_ridge)?;
    let mu0_model = RidgeModel::fit(&pick(&x_y_train, &control), &y_control, outcome_ridge)?;
    let mu1 = mu1_model.predict(&x_y_eval)?;
    let mu0 = mu0_model.predict(&x_y_eval)?;
    make_pseudo(&d_eval, &y_eval, propensity_raw, mu0, mu1, clip)
}

pub fn crossfit_nuisance(
    data: &Dataset,
    treatment_names: &[String],
    outcome_names: &[String],
    folds: usize,
    seed: u64,
    treatment: &str,
    outcome: &str,
    propensity_l2: f64,
    outcome_ridge: f64,
    clip: [f64; 2],
) -> Result<NuisancePrediction> {
    let indices = data.indices();
    let d = data.column(treatment)?;
    let fold_indices = stratified_folds(d, folds, seed)?;
    let mut result = make_pseudo(
        data.column(treatment)?,
        data.column(outcome)?,
        vec![0.0; data.n()],
        vec![0.0; data.n()],
        vec![0.0; data.n()],
        clip,
    )?;
    for evaluation in fold_indices {
        let training: Vec<usize> = indices
            .iter()
            .copied()
            .filter(|i| !evaluation.contains(i))
            .collect();
        let prediction = fit_nuisance(
            data,
            data,
            treatment_names,
            outcome_names,
            &training,
            &evaluation,
            treatment,
            outcome,
            propensity_l2,
            outcome_ridge,
            clip,
        )?;
        for (position, index) in evaluation.into_iter().enumerate() {
            result.propensity_raw[index] = prediction.propensity_raw[position];
            result.propensity[index] = prediction.propensity[position];
            result.mu0[index] = prediction.mu0[position];
            result.mu1[index] = prediction.mu1[position];
            result.dr_pseudo[index] = prediction.dr_pseudo[position];
            result.ipw_pseudo[index] = prediction.ipw_pseudo[position];
        }
    }
    Ok(result)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SupportReport {
    pub n: usize,
    pub support_fraction: f64,
    pub ess_fraction: f64,
    pub max_weight: f64,
    pub weight_p95: f64,
    pub max_weighted_smd_abs: f64,
    pub clipping: [f64; 2],
    pub interpretation: String,
}

pub fn support_report(
    data: &Dataset,
    covariates: &[String],
    treatment: &str,
    propensity_raw: &[f64],
    clip: [f64; 2],
) -> Result<SupportReport> {
    let d = data.column(treatment)?;
    let n = data.n();
    if propensity_raw.len() != n {
        bail!("longitud incorrecta de propensión para soporte");
    }
    let weights: Vec<f64> = d
        .iter()
        .zip(propensity_raw)
        .map(|(d, raw)| {
            let e = raw.clamp(clip[0], clip[1]);
            if *d == 1.0 { 1.0 / e } else { 1.0 / (1.0 - e) }
        })
        .collect();
    let normalized_ess = |indices: &[usize]| {
        let sum = indices.iter().map(|i| weights[*i]).sum::<f64>();
        let sum2 = indices.iter().map(|i| weights[*i].powi(2)).sum::<f64>();
        (sum * sum / sum2) / indices.len() as f64
    };
    let treated: Vec<usize> = d
        .iter()
        .enumerate()
        .filter_map(|(i, v)| (*v == 1.0).then_some(i))
        .collect();
    let control: Vec<usize> = d
        .iter()
        .enumerate()
        .filter_map(|(i, v)| (*v == 0.0).then_some(i))
        .collect();
    let all = data.indices();
    let mut max_smd: f64 = 0.0;
    for name in covariates {
        let x = data.column(name)?;
        let mean = |indices: &[usize], weighted: bool| {
            if weighted {
                let denominator = indices.iter().map(|i| weights[*i]).sum::<f64>();
                indices.iter().map(|i| weights[*i] * x[*i]).sum::<f64>() / denominator
            } else {
                indices.iter().map(|i| x[*i]).sum::<f64>() / indices.len() as f64
            }
        };
        let variance = |indices: &[usize]| {
            let m = mean(indices, false);
            indices.iter().map(|i| (x[*i] - m).powi(2)).sum::<f64>() / (indices.len() - 1) as f64
        };
        let denominator = ((variance(&treated) + variance(&control)) / 2.0).sqrt();
        let difference = (mean(&treated, true) - mean(&control, true)).abs();
        let smd = if denominator <= 1e-12 {
            if difference <= 1e-12 {
                0.0
            } else {
                f64::INFINITY
            }
        } else {
            difference / denominator
        };
        max_smd = max_smd.max(smd);
    }
    let inside = propensity_raw
        .iter()
        .filter(|e| **e >= clip[0] && **e <= clip[1])
        .count();
    let mut sorted_weights = weights.clone();
    sorted_weights.sort_by(f64::total_cmp);
    Ok(SupportReport {
        n,
        support_fraction: inside as f64 / n as f64,
        ess_fraction: normalized_ess(&all)
            .min(normalized_ess(&treated))
            .min(normalized_ess(&control)),
        max_weight: sorted_weights[sorted_weights.len() - 1],
        weight_p95: sorted_weights[(0.95 * (n - 1) as f64).round() as usize],
        max_weighted_smd_abs: max_smd,
        clipping: clip,
        interpretation: "Diagnóstico descriptivo con propensión estimada y pesos post-recorte; no prueba positividad poblacional ni intercambiabilidad.".into(),
    })
}

pub fn mean(values: &[f64]) -> Result<f64> {
    if values.is_empty() || values.iter().any(|v| !v.is_finite()) {
        bail!("media de vector vacío o no finito");
    }
    Ok(values.iter().sum::<f64>() / values.len() as f64)
}

pub fn mse(left: &[f64], right: &[f64]) -> Result<f64> {
    if left.len() != right.len() || left.is_empty() {
        bail!("longitudes incompatibles en MSE");
    }
    mean(
        &left
            .iter()
            .zip(right)
            .map(|(a, b)| (a - b).powi(2))
            .collect::<Vec<_>>(),
    )
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    fn aligned_dataset(row_prefix: &str, x: &[f64], d: &[f64], y: &[f64]) -> Dataset {
        Dataset {
            row_ids: (0..x.len()).map(|i| format!("{row_prefix}-{i}")).collect(),
            columns: BTreeMap::from([
                ("x".into(), x.to_vec()),
                ("treatment".into(), d.to_vec()),
                ("outcome".into(), y.to_vec()),
            ]),
        }
    }

    #[test]
    fn fit_nuisance_evalua_el_dataset_de_evaluacion_no_un_prefijo_de_train() {
        let train = aligned_dataset(
            "train",
            &[-4.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0],
            &[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        );
        let evaluation = aligned_dataset(
            "eval",
            &[
                -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0,
            ],
            &[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            &[
                100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0, 180.0, 190.0, 200.0, 210.0,
            ],
        );
        let names = vec!["x".to_string()];
        let clip = [0.02, 0.98];
        let prediction = fit_nuisance(
            &train,
            &evaluation,
            &names,
            &names,
            &train.indices(),
            &evaluation.indices(),
            "treatment",
            "outcome",
            0.1,
            0.1,
            clip,
        )
        .unwrap();
        assert_eq!(prediction.dr_pseudo.len(), evaluation.n());
        let expected = make_pseudo(
            evaluation.column("treatment").unwrap(),
            evaluation.column("outcome").unwrap(),
            prediction.propensity_raw.clone(),
            prediction.mu0.clone(),
            prediction.mu1.clone(),
            clip,
        )
        .unwrap();
        for (actual, expected) in [
            (&prediction.dr_pseudo, &expected.dr_pseudo),
            (&prediction.ipw_pseudo, &expected.ipw_pseudo),
        ] {
            for (actual, expected) in actual.iter().zip(expected) {
                assert!((actual - expected).abs() < 1e-12);
            }
        }
        assert!(prediction.ipw_pseudo[0].abs() > 1.0);
    }
    use super::*;

    #[test]
    fn ridge_reproduce_una_superficie() {
        let x = DMatrix::from_row_slice(4, 1, &[0.0, 1.0, 2.0, 3.0]);
        let model = RidgeModel::fit(&x, &[1.0, 3.0, 5.0, 7.0], 1e-8).unwrap();
        let prediction = model.predict(&x).unwrap();
        for (observed, expected) in prediction.iter().zip([1.0, 3.0, 5.0, 7.0]) {
            assert!((observed - expected).abs() < 1e-5);
        }
    }

    #[test]
    fn logistic_separa_un_caso_simple() {
        let x = DMatrix::from_row_slice(8, 1, &[-4.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0]);
        let d = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let model = LogisticModel::fit(&x, &d, 0.1).unwrap();
        let p = model.predict(&x).unwrap();
        assert!(p[0] < 0.1 && p[7] > 0.9);
    }

    #[test]
    fn pseudo_dr_es_correcta_en_dos_casos() {
        let result = make_pseudo(
            &[1.0, 0.0],
            &[7.0, 3.0],
            vec![0.25, 0.4],
            vec![2.0, 1.0],
            vec![5.0, 4.0],
            [0.01, 0.99],
        )
        .unwrap();
        // DR tratado: (5-2) + 4*(7-5) = 11. IPW tratado: 28.
        assert!((result.dr_pseudo[0] - 11.0).abs() < 1e-12);
        assert!((result.ipw_pseudo[0] - 28.0).abs() < 1e-12);
        // DR control: (4-1) - (3-1)/0.6 = -1/3. IPW control: -5.
        assert!((result.dr_pseudo[1] + 1.0 / 3.0).abs() < 1e-12);
        assert!((result.ipw_pseudo[1] + 5.0).abs() < 1e-12);
    }

    #[test]
    fn folds_son_completos_y_disjuntos() {
        let d = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
        let folds = stratified_folds(&d, 3, 7).unwrap();
        let mut all: Vec<usize> = folds.concat();
        all.sort_unstable();
        assert_eq!(all, (0..d.len()).collect::<Vec<_>>());
        assert!(folds.iter().all(|fold| fold.iter().any(|i| d[*i] == 1.0)));
    }
}
