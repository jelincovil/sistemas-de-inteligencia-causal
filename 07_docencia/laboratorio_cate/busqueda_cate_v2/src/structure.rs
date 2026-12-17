use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context, Result, bail};
use laboratorio_cate::{config::DagSpec, dataset::Dataset, model::RidgeModel};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const RIDGE_LAMBDA: f64 = 1e-8;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StructureSpec {
    pub bootstrap_replicates: usize,
    pub seed: u64,
    pub alpha: f64,
    pub max_conditioning_set: usize,
    pub max_structures: usize,
}

impl StructureSpec {
    pub fn validate(&self) -> Result<()> {
        if self.bootstrap_replicates == 0 {
            bail!("bootstrap_replicates debe ser mayor que cero");
        }
        if !self.alpha.is_finite() || !(0.0..1.0).contains(&self.alpha) {
            bail!("alpha debe ser finito y cumplir 0 < alpha < 1");
        }
        if self.max_structures != 2 {
            bail!("max_structures debe ser exactamente 2 para la selección posterior");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructureDiscovery {
    pub schema_version: String,
    pub data_scope: String,
    pub method: String,
    pub variables: Vec<String>,
    pub alpha: f64,
    pub configured_max_conditioning_set: usize,
    pub effective_max_conditioning_set: usize,
    pub attempted_replicates: usize,
    pub completed_replicates: usize,
    pub bootstrap_replicates: usize,
    pub seed: u64,
    pub replicate_trace: Vec<BootstrapTrace>,
    pub skipped_low_df_tests: usize,
    pub candidates: Vec<StructuralHypothesis>,
    pub interpretation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BootstrapTrace {
    pub replicate: usize,
    pub status: String,
    pub graph_sha256: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructuralHypothesis {
    pub graph_sha256: String,
    pub stability_count: usize,
    pub stability_fraction: f64,
    pub admissible_replicates: usize,
    pub inadmissible_replicates: usize,
    pub directed_edges: Vec<String>,
    pub undirected_edges: Vec<String>,
    pub dag: Option<DagSpec>,
    pub inadmissibility_reasons: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Edge {
    left: usize,
    right: usize,
}

impl Edge {
    fn new(left: usize, right: usize) -> Self {
        Self {
            left: left.min(right),
            right: left.max(right),
        }
    }
}

#[derive(Debug, Clone)]
struct Pdag {
    variables: Vec<String>,
    edges: BTreeSet<Edge>,
    separating_sets: BTreeMap<Edge, BTreeSet<usize>>,
    directed: BTreeMap<Edge, (usize, usize)>,
    orientation_conflicts: Vec<String>,
    skipped_low_df_tests: usize,
}

impl Pdag {
    fn complete(variables: Vec<String>) -> Self {
        let mut edges = BTreeSet::new();
        for left in 0..variables.len() {
            for right in left + 1..variables.len() {
                edges.insert(Edge::new(left, right));
            }
        }
        Self {
            variables,
            edges,
            separating_sets: BTreeMap::new(),
            directed: BTreeMap::new(),
            orientation_conflicts: Vec::new(),
            skipped_low_df_tests: 0,
        }
    }

    fn adjacency(&self) -> Vec<BTreeSet<usize>> {
        let mut adjacency = vec![BTreeSet::new(); self.variables.len()];
        for edge in &self.edges {
            adjacency[edge.left].insert(edge.right);
            adjacency[edge.right].insert(edge.left);
        }
        adjacency
    }

    fn directed_edges(&self) -> Vec<String> {
        let mut edges: Vec<_> = self
            .directed
            .values()
            .map(|&(source, target)| {
                format!("{}->{}", self.variables[source], self.variables[target])
            })
            .collect();
        edges.sort();
        edges
    }

    fn undirected_edges(&self) -> Vec<String> {
        self.edges
            .iter()
            .filter(|edge| !self.directed.contains_key(edge))
            .map(|edge| {
                format!(
                    "{}--{}",
                    self.variables[edge.left], self.variables[edge.right]
                )
            })
            .collect()
    }
}

#[derive(Serialize)]
struct CanonicalGraph<'a> {
    variables: &'a [String],
    directed_edges: &'a [String],
    undirected_edges: &'a [String],
}

struct CandidateAccumulator {
    stability_count: usize,
    admissible_replicates: usize,
    inadmissible_replicates: usize,
    directed_edges: Vec<String>,
    undirected_edges: Vec<String>,
    dag: Option<DagSpec>,
    inadmissibility_reasons: Vec<String>,
}

struct DagDerivation {
    dag: Option<DagSpec>,
    reasons: Vec<String>,
}

pub fn discover_structures(
    train: &Dataset,
    all_covariates: &[String],
    treatment: &str,
    outcome: &str,
    calibration_variable: &str,
    spec: &StructureSpec,
) -> Result<StructureDiscovery> {
    let variables = validate_inputs(
        train,
        all_covariates,
        treatment,
        outcome,
        calibration_variable,
        spec,
    )?;
    let projected = Dataset {
        row_ids: train.row_ids.clone(),
        columns: variables
            .iter()
            .map(|name| {
                Ok((
                    name.clone(),
                    train
                        .column(name)
                        .with_context(|| format!("proyectando columna permitida {name}"))?
                        .to_vec(),
                ))
            })
            .collect::<Result<BTreeMap<_, _>>>()?,
    };
    let train = &projected;
    let treatment_index = variables
        .iter()
        .position(|name| name == treatment)
        .expect("tratamiento validado");
    let outcome_index = variables
        .iter()
        .position(|name| name == outcome)
        .expect("outcome validado");

    let mut rng = ChaCha8Rng::seed_from_u64(spec.seed);
    let mut groups: BTreeMap<String, CandidateAccumulator> = BTreeMap::new();
    let mut replicate_trace = Vec::with_capacity(spec.bootstrap_replicates);
    let mut completed_replicates = 0;
    let mut skipped_low_df_tests = 0;
    for replicate in 0..spec.bootstrap_replicates {
        let sampled_indices = bootstrap_indices(train.n(), &mut rng);
        let bootstrap = bootstrap_dataset(train, &sampled_indices);
        let mut graph = match pc_stable(&bootstrap, variables.clone(), spec) {
            Ok(graph) => graph,
            Err(error) => {
                replicate_trace.push(BootstrapTrace {
                    replicate,
                    status: "invalid_numerical_replicate".into(),
                    graph_sha256: None,
                    error: Some(format!("{error:#}")),
                });
                continue;
            }
        };
        apply_temporal_orientation(&mut graph, treatment_index, outcome_index);
        skipped_low_df_tests += graph.skipped_low_df_tests;
        completed_replicates += 1;

        let directed_edges = graph.directed_edges();
        let undirected_edges = graph.undirected_edges();
        let canonical = CanonicalGraph {
            variables: &graph.variables,
            directed_edges: &directed_edges,
            undirected_edges: &undirected_edges,
        };
        let identity = serde_json::to_string(&canonical)?;
        let graph_sha256 = sha256_hex(identity.as_bytes());
        replicate_trace.push(BootstrapTrace {
            replicate,
            status: "completed".into(),
            graph_sha256: Some(graph_sha256.clone()),
            error: None,
        });

        // Una réplica posterior inadmisible invalida al grupo completo, aunque
        // una realización anterior del mismo PDAG hubiera producido un DagSpec.
        let derived = derive_dag(
            &graph,
            treatment_index,
            outcome_index,
            calibration_variable,
            &graph_sha256,
        );
        let is_admissible = derived.dag.is_some();
        if let Some(candidate) = groups.get_mut(&identity) {
            candidate.stability_count += 1;
            if !is_admissible {
                candidate.dag = None;
            }
            candidate.inadmissibility_reasons.extend(derived.reasons);
            if is_admissible {
                candidate.admissible_replicates += 1;
            } else {
                candidate.inadmissible_replicates += 1;
            }
            continue;
        }

        groups.insert(
            identity,
            CandidateAccumulator {
                stability_count: 1,
                admissible_replicates: usize::from(is_admissible),
                inadmissible_replicates: usize::from(!is_admissible),
                directed_edges,
                undirected_edges,
                dag: derived.dag,
                inadmissibility_reasons: derived.reasons,
            },
        );
    }

    // Todos los PDAG se conservan antes de que selection aplique el máximo dos.
    let mut candidates: Vec<_> = groups
        .into_iter()
        .map(|(identity, mut candidate)| {
            candidate.inadmissibility_reasons.sort();
            candidate.inadmissibility_reasons.dedup();
            StructuralHypothesis {
                graph_sha256: sha256_hex(identity.as_bytes()),
                stability_count: candidate.stability_count,
                stability_fraction: candidate.stability_count as f64
                    / spec.bootstrap_replicates as f64,
                admissible_replicates: candidate.admissible_replicates,
                inadmissible_replicates: candidate.inadmissible_replicates,
                directed_edges: candidate.directed_edges,
                undirected_edges: candidate.undirected_edges,
                dag: candidate.dag,
                inadmissibility_reasons: candidate.inadmissibility_reasons,
            }
        })
        .collect();
    candidates.sort_by(|left, right| {
        right
            .stability_count
            .cmp(&left.stability_count)
            .then_with(|| left.graph_sha256.cmp(&right.graph_sha256))
            .then_with(|| left.directed_edges.cmp(&right.directed_edges))
            .then_with(|| left.undirected_edges.cmp(&right.undirected_edges))
    });

    let effective_max_conditioning_set = spec
        .max_conditioning_set
        .min(variables.len().saturating_sub(2));
    Ok(StructureDiscovery {
        schema_version: "1.0".into(),
        data_scope: "exclusivamente_el_dataset_train_recibido_en_memoria_y_proyectado_a_variables_permitidas".into(),
        method: "PC-stable bootstrap sobre covariables, treatment y outcome; correlaciones parciales de Pearson residualizadas con ridge lambda=1e-8 tras reescalar condicionantes y objetivo; Fisher-z normal bilateral aproximado; p-valores nominales; restricciones temporales y v-structures compatibles aplicadas en lote; sin reglas de Meek; PDAG temporal exploratorio, no CPDAG garantizado; réplicas numéricas inválidas registradas y no imputadas como independencia".into(),
        variables,
        alpha: spec.alpha,
        configured_max_conditioning_set: spec.max_conditioning_set,
        effective_max_conditioning_set,
        attempted_replicates: spec.bootstrap_replicates,
        completed_replicates,
        bootstrap_replicates: spec.bootstrap_replicates,
        seed: spec.seed,
        replicate_trace,
        skipped_low_df_tests,
        candidates,
        interpretation: "Las frecuencias bootstrap usan como denominador todas las réplicas intentadas y miden estabilidad de muestreo, no veracidad causal. Las hipótesis dependen de Markov, fidelidad, ausencia de confusores latentes, linealidad de las residualizaciones y aproximaciones de tamaño finito. Cualquier identificación queda condicionada a esos supuestos y no está probada; la ausencia de Meek y los conflictos de orientación pueden dejar ambigüedad adicional. La unión de padres orientados es un conjunto de ajuste candidato, no una prueba general de criterio backdoor. Una réplica inválida no se cuenta como evidencia de independencia ni se sustituye por otra semilla.".into(),
    })
}

fn validate_inputs(
    train: &Dataset,
    all_covariates: &[String],
    treatment: &str,
    outcome: &str,
    calibration_variable: &str,
    spec: &StructureSpec,
) -> Result<Vec<String>> {
    spec.validate()?;
    if train.n() < 4 {
        bail!("train debe contener al menos cuatro observaciones");
    }
    if train.row_ids.iter().any(|row_id| row_id.trim().is_empty()) {
        bail!("train contiene un row_id vacío");
    }
    let unique_ids: BTreeSet<_> = train.row_ids.iter().collect();
    if unique_ids.len() != train.row_ids.len() {
        bail!("train contiene row_id duplicados");
    }

    validate_column_name(treatment)?;
    validate_column_name(outcome)?;
    validate_column_name(calibration_variable)?;
    if treatment == outcome {
        bail!("treatment y outcome deben ser variables distintas");
    }
    let mut covariates = BTreeSet::new();
    for name in all_covariates {
        validate_column_name(name)?;
        if name == treatment || name == outcome {
            bail!("variable con roles duplicados: {name}");
        }
        if !covariates.insert(name.clone()) {
            bail!("covariable duplicada: {name}");
        }
    }
    if !covariates.contains(calibration_variable) {
        bail!("calibration_variable debe pertenecer a all_covariates");
    }

    let mut variables: Vec<_> = covariates.into_iter().collect();
    variables.push(treatment.to_string());
    variables.push(outcome.to_string());
    variables.sort();
    for name in &variables {
        let values = train.column(name)?;
        if values.len() != train.n() {
            bail!("longitud inconsistente en la columna {name}");
        }
        if values.iter().any(|value| !value.is_finite()) {
            bail!("valor no finito en la columna permitida {name}");
        }
        if values.iter().all(|value| *value == values[0]) {
            bail!("columna constante no admisible: {name}");
        }
    }
    let treatment_values = train.column(treatment)?;
    if treatment_values
        .iter()
        .any(|value| *value != 0.0 && *value != 1.0)
    {
        bail!("treatment debe ser binario para el descubrimiento estructural");
    }
    if treatment_values.iter().all(|value| *value == 0.0)
        || treatment_values.iter().all(|value| *value == 1.0)
    {
        bail!("treatment debe contener ambos brazos");
    }
    Ok(variables)
}

fn validate_column_name(name: &str) -> Result<()> {
    let normalized = name.to_ascii_lowercase();
    if name.trim().is_empty() || name.trim() != name {
        bail!("nombre de columna vacío o con espacios extremos");
    }
    if name.contains("->") || name.contains("--") || name.chars().any(char::is_control) {
        bail!("nombre de columna incompatible con aristas canónicas: {name}");
    }
    if matches!(
        normalized.as_str(),
        "y0" | "y1" | "tau" | "interventions" | "score_post"
    ) || normalized.starts_with("truth_")
    {
        bail!("columna no permitida para descubrimiento observado: {name}");
    }
    Ok(())
}

fn bootstrap_indices(n: usize, rng: &mut ChaCha8Rng) -> Vec<usize> {
    (0..n).map(|_| rng.gen_range(0..n)).collect()
}

fn bootstrap_dataset(train: &Dataset, indices: &[usize]) -> Dataset {
    Dataset {
        row_ids: indices
            .iter()
            .map(|&index| train.row_ids[index].clone())
            .collect(),
        columns: train
            .columns
            .iter()
            .map(|(name, values)| {
                (
                    name.clone(),
                    indices.iter().map(|&index| values[index]).collect(),
                )
            })
            .collect(),
    }
}

fn pc_stable(train: &Dataset, variables: Vec<String>, spec: &StructureSpec) -> Result<Pdag> {
    let mut graph = Pdag::complete(variables);
    let maximum_level = spec
        .max_conditioning_set
        .min(graph.variables.len().saturating_sub(2));
    let indices = train.indices();

    for level in 0..=maximum_level {
        let adjacency = graph.adjacency();
        let level_edges: Vec<_> = graph.edges.iter().copied().collect();
        for edge in level_edges {
            if !graph.edges.contains(&edge) {
                continue;
            }
            let mut separating_set = None;
            'orientations: for (left, right) in [(edge.left, edge.right), (edge.right, edge.left)] {
                let candidates: Vec<_> = adjacency[left]
                    .iter()
                    .copied()
                    .filter(|&neighbor| neighbor != right)
                    .collect();
                for subset in conditioning_subsets(&candidates, level) {
                    match partial_independence_p(
                        train,
                        &graph.variables,
                        &indices,
                        left,
                        right,
                        &subset,
                    )? {
                        Some(p_value) if p_value > spec.alpha => {
                            separating_set = Some(subset.into_iter().collect::<BTreeSet<_>>());
                            break 'orientations;
                        }
                        Some(_) => {}
                        None => graph.skipped_low_df_tests += 1,
                    }
                }
            }
            if let Some(separating_set) = separating_set {
                graph.edges.remove(&edge);
                graph.separating_sets.insert(edge, separating_set);
            }
        }
    }
    Ok(graph)
}

fn conditioning_subsets(pool: &[usize], size: usize) -> Vec<Vec<usize>> {
    let mut ordered = pool.to_vec();
    ordered.sort_unstable();
    ordered.dedup();
    let mut result = Vec::new();
    let mut current = Vec::with_capacity(size);
    collect_subsets(&ordered, size, 0, &mut current, &mut result);
    result
}

fn collect_subsets(
    pool: &[usize],
    size: usize,
    start: usize,
    current: &mut Vec<usize>,
    result: &mut Vec<Vec<usize>>,
) {
    if current.len() == size {
        result.push(current.clone());
        return;
    }
    let needed = size - current.len();
    if pool.len().saturating_sub(start) < needed {
        return;
    }
    for index in start..=pool.len() - needed {
        current.push(pool[index]);
        collect_subsets(pool, size, index + 1, current, result);
        current.pop();
    }
}

fn partial_independence_p(
    train: &Dataset,
    variables: &[String],
    indices: &[usize],
    left: usize,
    right: usize,
    conditioning: &[usize],
) -> Result<Option<f64>> {
    if indices.len() <= conditioning.len() + 3 {
        return Ok(None);
    }

    let left_values = train.vector(&variables[left], indices)?;
    let right_values = train.vector(&variables[right], indices)?;
    let correlation = if conditioning.is_empty() {
        pearson_correlation(&left_values, &right_values)?
    } else {
        let conditioning_names: Vec<_> = conditioning
            .iter()
            .map(|&index| variables[index].clone())
            .collect();
        let left_residual = ridge_residual(train, &conditioning_names, indices, &left_values)?;
        let right_residual = ridge_residual(train, &conditioning_names, indices, &right_values)?;
        pearson_correlation(&left_residual, &right_residual)?
    };
    Ok(Some(fisher_two_sided_p(
        correlation,
        train.n(),
        conditioning.len(),
    )))
}

fn ridge_residual(
    train: &Dataset,
    conditioning_names: &[String],
    indices: &[usize],
    target: &[f64],
) -> Result<Vec<f64>> {
    // Reescalar antes del modelo compartido evita depender de unidades o de su
    // umbral interno para varianzas pequeñas; la correlación no cambia por ello.
    let mut normalized_train = train.clone();
    for name in conditioning_names {
        let column = normalized_train.column_mut(name)?;
        let values = indices
            .iter()
            .map(|&index| column[index])
            .collect::<Vec<_>>();
        let (mean, scale) = location_scale(&values)?;
        for &index in indices {
            column[index] = (column[index] - mean) / scale;
        }
    }
    let (target_mean, target_scale) = location_scale(target)?;
    let normalized_target = target
        .iter()
        .map(|value| (value - target_mean) / target_scale)
        .collect::<Vec<_>>();
    let design = normalized_train.matrix(conditioning_names, indices)?;
    let model = RidgeModel::fit(&design, &normalized_target, RIDGE_LAMBDA)?;
    let fitted = model.predict(&design)?;
    Ok(normalized_target
        .iter()
        .zip(fitted)
        .map(|(observed, predicted)| observed - predicted)
        .collect())
}

fn location_scale(values: &[f64]) -> Result<(f64, f64)> {
    if values.len() < 2 || values.iter().any(|value| !value.is_finite()) {
        bail!("no se puede estimar media y escala con la entrada recibida");
    }
    let mut mean = 0.0;
    let mut m2 = 0.0;
    for (index, value) in values.iter().enumerate() {
        let delta = value - mean;
        mean += delta / (index + 1) as f64;
        m2 += delta * (value - mean);
    }
    let variance = m2 / (values.len() - 1) as f64;
    if !mean.is_finite() || !variance.is_finite() || variance < 0.0 {
        bail!("media o varianza no finita en PC-stable");
    }
    let scale = variance.sqrt();
    if !scale.is_finite() || scale == 0.0 {
        bail!("columna o residual degenerado con varianza cero");
    }
    Ok((mean, scale))
}

fn pearson_correlation(left: &[f64], right: &[f64]) -> Result<f64> {
    if left.len() != right.len() || left.len() < 4 {
        bail!("longitudes inválidas para correlación de Pearson");
    }
    let (left_mean, left_scale) = location_scale(left)?;
    let (right_mean, right_scale) = location_scale(right)?;
    let left_norm = (left.len() as f64 - 1.0).sqrt() * left_scale;
    let right_norm = (right.len() as f64 - 1.0).sqrt() * right_scale;
    if !left_norm.is_finite() || !right_norm.is_finite() || left_norm == 0.0 || right_norm == 0.0 {
        bail!("correlación parcial degenerada por residual constante o escala excesiva");
    }
    let correlation = left
        .iter()
        .zip(right)
        .map(|(a, b)| ((a - left_mean) / left_norm) * ((b - right_mean) / right_norm))
        .sum::<f64>();
    if !correlation.is_finite() || correlation.abs() > 1.0 + 1e-10 {
        bail!("correlación fuera de rango o no finita por escala numérica: {correlation}");
    }
    // Solo acota redondeo pequeño y mantiene atanh definido; no oculta NaN,
    // infinito, varianza cero ni un coeficiente materialmente inválido.
    Ok(correlation.clamp(-1.0 + 1e-12, 1.0 - 1e-12))
}

fn fisher_two_sided_p(correlation: f64, n: usize, conditioning_size: usize) -> f64 {
    let z = correlation.atanh() * ((n - conditioning_size - 3) as f64).sqrt();
    erfc(z.abs() / std::f64::consts::SQRT_2).clamp(0.0, 1.0)
}

fn erfc(value: f64) -> f64 {
    // Aproximación de Numerical Recipes: evita rebasamientos catastróficos.
    let z = value.abs();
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
    if value >= 0.0 {
        polynomial
    } else {
        2.0 - polynomial
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Covariate,
    Treatment,
    Outcome,
}

fn apply_temporal_orientation(graph: &mut Pdag, treatment: usize, outcome: usize) {
    let roles: Vec<_> = (0..graph.variables.len())
        .map(|index| {
            if index == treatment {
                Role::Treatment
            } else if index == outcome {
                Role::Outcome
            } else {
                Role::Covariate
            }
        })
        .collect();

    for &edge in &graph.edges {
        let direction = match (roles[edge.left], roles[edge.right]) {
            (Role::Covariate, Role::Treatment | Role::Outcome)
            | (Role::Treatment | Role::Outcome, Role::Covariate) => {
                Some(if roles[edge.left] == Role::Covariate {
                    (edge.left, edge.right)
                } else {
                    (edge.right, edge.left)
                })
            }
            (Role::Treatment, Role::Outcome) => Some((edge.left, edge.right)),
            (Role::Outcome, Role::Treatment) => Some((edge.right, edge.left)),
            _ => None,
        };
        if let Some((source, target)) = direction
            && background_allows(roles[source], roles[target])
        {
            graph.directed.insert(edge, (source, target));
        }
    }
    apply_vstructures(graph, &roles);
}

fn background_allows(source: Role, target: Role) -> bool {
    matches!(
        (source, target),
        (Role::Covariate, Role::Covariate)
            | (Role::Covariate, Role::Treatment)
            | (Role::Covariate, Role::Outcome)
            | (Role::Treatment, Role::Outcome)
    )
}

fn apply_vstructures(graph: &mut Pdag, roles: &[Role]) {
    let adjacency = graph.adjacency();
    let mut proposed: BTreeMap<Edge, (usize, usize)> = BTreeMap::new();
    let mut conflicting_edges = BTreeSet::new();
    let mut conflicts = BTreeSet::new();

    for (center, adjacent) in adjacency.iter().enumerate() {
        let neighbors: Vec<_> = adjacent.iter().copied().collect();

        for left in 0..neighbors.len() {
            for right in left + 1..neighbors.len() {
                let a = neighbors[left];
                let b = neighbors[right];
                if graph.edges.contains(&Edge::new(a, b)) {
                    continue;
                }
                let Some(separating_set) = graph.separating_sets.get(&Edge::new(a, b)) else {
                    continue;
                };
                if separating_set.contains(&center) {
                    continue;
                }

                let triple = (a.min(b), center, a.max(b));
                let compatible = [(a, center), (b, center)].iter().all(|&(source, target)| {
                    if !background_allows(roles[source], roles[target]) {
                        return false;
                    }
                    graph
                        .directed
                        .get(&Edge::new(source, target))
                        .is_none_or(|&direction| direction == (source, target))
                });
                if !compatible {
                    conflicts.insert(format!(
                        "v-structure incompatible con el fondo o una orientación previa: {}-{}-{}",
                        graph.variables[triple.0],
                        graph.variables[triple.1],
                        graph.variables[triple.2]
                    ));
                    continue;
                }
                for (source, target) in [(a, center), (b, center)] {
                    let edge = Edge::new(source, target);
                    if graph.directed.contains_key(&edge) {
                        continue;
                    }
                    if proposed
                        .get(&edge)
                        .is_some_and(|&direction| direction != (source, target))
                    {
                        conflicting_edges.insert(edge);
                    } else {
                        proposed.insert(edge, (source, target));
                    }
                }
            }
        }
    }

    for (edge, direction) in proposed {
        if !conflicting_edges.contains(&edge) {
            graph.directed.insert(edge, direction);
        }
    }
    graph.orientation_conflicts.extend(conflicts);
    graph
        .orientation_conflicts
        .extend(conflicting_edges.iter().map(|edge| {
            format!(
                "orientaciones de v-structures contradictorias en {}--{}",
                graph.variables[edge.left], graph.variables[edge.right]
            )
        }));
    graph.orientation_conflicts.sort();
}

fn derive_dag(
    graph: &Pdag,
    treatment: usize,
    outcome: usize,
    calibration_variable: &str,
    graph_sha256: &str,
) -> DagDerivation {
    let mut reasons = graph.orientation_conflicts.clone();
    for &edge in &graph.edges {
        if (edge.left == treatment
            || edge.right == treatment
            || edge.left == outcome
            || edge.right == outcome)
            && !graph.directed.contains_key(&edge)
        {
            reasons.push(format!(
                "arista incidente a treatment/outcome sin orientación: {}--{}",
                graph.variables[edge.left], graph.variables[edge.right]
            ));
        }
    }
    if has_directed_cycle(graph) {
        reasons.push("el subgrafo orientado contiene un ciclo".into());
    }

    let treatment_parents = directed_covariate_parents(graph, treatment, treatment, outcome);
    let outcome_parents = directed_covariate_parents(graph, outcome, treatment, outcome);
    if treatment_parents.is_empty() {
        reasons.push("treatment_parents vacío: ridge requiere al menos una covariable".into());
    }
    if outcome_parents.is_empty() {
        reasons.push("outcome_parents vacío: ridge requiere al menos una covariable".into());
    }
    if calibration_variable == graph.variables[treatment]
        || calibration_variable == graph.variables[outcome]
        || !graph
            .variables
            .iter()
            .any(|name| name == calibration_variable)
    {
        reasons.push("calibration_variable incompatible con los roles descubiertos".into());
    }
    reasons.sort();
    reasons.dedup();
    if !reasons.is_empty() {
        return DagDerivation { dag: None, reasons };
    }

    let adjustment_set: Vec<_> = treatment_parents
        .iter()
        .chain(outcome_parents.iter())
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    DagDerivation {
        dag: Some(DagSpec {
            name: format!("structure_{}", &graph_sha256[..16]),
            description: "Hipótesis exploratoria de un PDAG temporal; unión de padres orientados como ajuste candidato, no identificación backdoor probada".into(),
            adjustment_set,
            treatment_parents,
            outcome_parents,
            negative_control_variable: calibration_variable.into(),
            test_exposure_exclusions: true,
        }),
        reasons: Vec::new(),
    }
}

fn directed_covariate_parents(
    graph: &Pdag,
    target: usize,
    treatment: usize,
    outcome: usize,
) -> Vec<String> {
    graph
        .directed
        .values()
        .filter(|&&(_, parent_target)| parent_target == target)
        .map(|&(source, _)| source)
        .filter(|&source| source != treatment && source != outcome)
        .map(|source| graph.variables[source].clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn has_directed_cycle(graph: &Pdag) -> bool {
    fn visit(node: usize, adjacency: &[Vec<usize>], state: &mut [u8]) -> bool {
        if state[node] == 1 {
            return true;
        }
        if state[node] == 2 {
            return false;
        }
        state[node] = 1;
        for &neighbor in &adjacency[node] {
            if visit(neighbor, adjacency, state) {
                return true;
            }
        }
        state[node] = 2;
        false
    }

    let mut adjacency = vec![Vec::new(); graph.variables.len()];
    for &(source, target) in graph.directed.values() {
        adjacency[source].push(target);
    }
    for neighbors in &mut adjacency {
        neighbors.sort_unstable();
    }
    let mut state = vec![0; graph.variables.len()];
    (0..graph.variables.len()).any(|node| visit(node, &adjacency, &mut state))
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> StructureSpec {
        StructureSpec {
            bootstrap_replicates: 3,
            seed: 20261118,
            alpha: 0.1,
            max_conditioning_set: 1,
            max_structures: 2,
        }
    }

    fn synthetic_dataset() -> Dataset {
        let n = 18;
        let row_ids: Vec<_> = (0..n).map(|index| format!("row_{index:02}")).collect();
        let x: Vec<_> = (0..n)
            .map(|index| index as f64 * 0.25 + ((index * 7) % 5) as f64 * 0.3)
            .collect();
        let z: Vec<_> = (0..n)
            .map(|index| ((index * 5) % 17) as f64 * 0.2 + (index % 3) as f64 * 0.07)
            .collect();
        let d: Vec<_> = (0..n)
            .map(|index| if (index * 7) % n < n / 2 { 0.0 } else { 1.0 })
            .collect();
        let y: Vec<_> = (0..n)
            .map(|index| {
                0.4 * x[index] - 0.2 * z[index] + d[index] + ((index * 11) % 19) as f64 * 0.11
            })
            .collect();
        Dataset {
            row_ids,
            columns: BTreeMap::from([
                ("x".into(), x),
                ("z".into(), z),
                ("d".into(), d),
                ("y".into(), y),
            ]),
        }
    }

    fn covariates() -> Vec<String> {
        vec!["x".into(), "z".into()]
    }

    #[test]
    fn misma_entrada_y_semilla_producen_el_mismo_json() {
        let train = synthetic_dataset();
        let first = discover_structures(&train, &covariates(), "d", "y", "z", &spec()).unwrap();
        let second = discover_structures(&train, &covariates(), "d", "y", "z", &spec()).unwrap();
        assert_eq!(
            serde_json::to_string(&first).unwrap(),
            serde_json::to_string(&second).unwrap()
        );
        assert_eq!(first.attempted_replicates, 3);
        assert_eq!(first.replicate_trace.len(), 3);
        assert_eq!(first.completed_replicates, 3);
    }

    #[test]
    fn bootstrap_preserva_n_y_permite_remuestreo_con_reemplazo() {
        let train = synthetic_dataset();
        let sampled = bootstrap_dataset(&train, &[0, 0, 3, 1]);
        assert_eq!(sampled.n(), 4);
        assert_eq!(sampled.row_ids, ["row_00", "row_00", "row_03", "row_01"]);
        assert_eq!(
            sampled.column("x").unwrap()[0],
            sampled.column("x").unwrap()[1]
        );
        assert!(sampled.columns.values().all(|values| values.len() == 4));

        let mut rng = ChaCha8Rng::seed_from_u64(17);
        let indices = bootstrap_indices(12, &mut rng);
        assert_eq!(indices.len(), 12);
        assert!(indices.iter().all(|&index| index < 12));
    }

    #[test]
    fn fondo_temporal_nunca_invierte_los_roles() {
        let variables = vec!["a".into(), "b".into(), "d".into(), "y".into()];
        let mut graph = Pdag::complete(variables);
        apply_temporal_orientation(&mut graph, 2, 3);
        for (&edge, &(source, target)) in &graph.directed {
            let source_name = graph.variables[source].as_str();
            let target_name = graph.variables[target].as_str();
            assert!(!(matches!(source_name, "d" | "y") && matches!(target_name, "a" | "b")));
            assert!(!(source_name == "y" && target_name == "d"));
            if matches!(source_name, "a" | "b") && matches!(target_name, "d" | "y") {
                assert!(graph.edges.contains(&edge));
            }
        }
        for &edge in &graph.edges {
            if [edge.left, edge.right].contains(&2) || [edge.left, edge.right].contains(&3) {
                assert!(graph.directed.contains_key(&edge));
            }
        }
    }

    #[test]
    fn constantes_no_finitos_y_duplicados_fallan_explicitamente() {
        let mut constant = synthetic_dataset();
        constant.columns.insert("x".into(), vec![1.0; constant.n()]);
        let error = discover_structures(&constant, &covariates(), "d", "y", "z", &spec())
            .unwrap_err()
            .to_string();
        assert!(error.contains("constante"));

        let mut non_finite = synthetic_dataset();
        non_finite.columns.get_mut("z").unwrap()[2] = f64::NAN;
        let error = discover_structures(&non_finite, &covariates(), "d", "y", "z", &spec())
            .unwrap_err()
            .to_string();
        assert!(error.contains("no finito"));

        let duplicated = vec!["x".to_string(), "x".to_string(), "z".to_string()];
        let error = discover_structures(&synthetic_dataset(), &duplicated, "d", "y", "z", &spec())
            .unwrap_err()
            .to_string();
        assert!(error.contains("duplicada"));
    }

    #[test]
    fn descubrimiento_proyecta_solo_variables_permitidas() {
        let mut train = synthetic_dataset();
        train
            .columns
            .insert("columna_ajena".into(), vec![f64::NAN; train.n()]);
        let discovery = discover_structures(&train, &covariates(), "d", "y", "z", &spec()).unwrap();
        assert_eq!(discovery.variables, ["d", "x", "y", "z"]);
        assert!(!discovery.variables.contains(&"columna_ajena".to_string()));
    }

    #[test]
    fn subconjuntos_de_pc_son_lexicograficos_y_deterministas() {
        let first = conditioning_subsets(&[3, 1, 2, 0], 2);
        let second = conditioning_subsets(&[3, 1, 2, 0], 2);
        assert_eq!(first, second);
        assert_eq!(
            first,
            vec![
                vec![0, 1],
                vec![0, 2],
                vec![0, 3],
                vec![1, 2],
                vec![1, 3],
                vec![2, 3],
            ]
        );
        assert_eq!(conditioning_subsets(&[2, 1], 0), vec![Vec::<usize>::new()]);
        assert!(conditioning_subsets(&[1], 2).is_empty());
    }

    #[test]
    fn correlacion_es_invariante_a_escala_y_rechaza_degeneracion() {
        let left = [1e-7, -2e-7, 3e-7, 5e-7, 8e-7, 13e-7];
        let right = [2e12, -1e12, 7e12, 3e12, 11e12, 5e12];
        let correlation = pearson_correlation(&left, &right).unwrap();
        let scaled_left = left.map(|value| value * 1e9 + 2.0);
        let scaled_right = right.map(|value| value * 1e-9 - 3.0);
        let scaled = pearson_correlation(&scaled_left, &scaled_right).unwrap();
        assert!((correlation - scaled).abs() < 1e-10);
        assert!(pearson_correlation(&[1.0; 6], &right).is_err());
        let mut invalid = right;
        invalid[2] = f64::NAN;
        assert!(pearson_correlation(&left, &invalid).is_err());
    }

    #[test]
    fn prueba_sin_grados_de_libertad_se_reporta_como_omitida() {
        let train = synthetic_dataset();
        let variables = vec!["x".into(), "y".into()];
        let result = partial_independence_p(&train, &variables, &[0, 1, 2, 3], 0, 1, &[0]).unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn dag_excluye_roles_de_outcome_parents_y_ordena_ajuste() {
        let variables = vec!["a".into(), "b".into(), "d".into(), "y".into()];
        let mut graph = Pdag::complete(variables);
        graph.edges = BTreeSet::from([
            Edge::new(0, 1),
            Edge::new(0, 2),
            Edge::new(1, 3),
            Edge::new(2, 3),
        ]);
        graph.directed = BTreeMap::from([
            (Edge::new(0, 2), (0, 2)),
            (Edge::new(1, 3), (1, 3)),
            (Edge::new(2, 3), (2, 3)),
        ]);
        let hash = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let derived = derive_dag(&graph, 2, 3, "b", hash);
        let dag = derived.dag.unwrap();
        assert_eq!(dag.treatment_parents, ["a"]);
        assert_eq!(dag.outcome_parents, ["b"]);
        assert_eq!(dag.adjustment_set, ["a", "b"]);
        assert_eq!(dag.name, "structure_0123456789abcdef");
        assert!(derived.reasons.is_empty());
    }
}
