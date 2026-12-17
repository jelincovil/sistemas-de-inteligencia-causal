use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context, Result, bail};
use laboratorio_cate::{dataset::Dataset, model::RidgeModel};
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
    pub alphas: Vec<f64>,
    pub max_conditioning_sets: Vec<usize>,
}

impl StructureSpec {
    pub fn validate(&self) -> Result<()> {
        if self.bootstrap_replicates == 0 {
            bail!("bootstrap_replicates debe ser mayor que cero");
        }
        if self.alphas.is_empty()
            || self
                .alphas
                .iter()
                .any(|alpha| !alpha.is_finite() || !(0.0..1.0).contains(alpha))
        {
            bail!("alphas debe ser no vacío y todos sus valores deben cumplir 0 < alpha < 1");
        }
        if self.max_conditioning_sets.is_empty() {
            bail!("max_conditioning_sets no puede estar vacío");
        }
        let alphas = self
            .alphas
            .iter()
            .map(|value| value.to_bits())
            .collect::<BTreeSet<_>>();
        if alphas.len() != self.alphas.len() {
            bail!("alphas no puede contener configuraciones duplicadas");
        }
        let depths = self.max_conditioning_sets.iter().collect::<BTreeSet<_>>();
        if depths.len() != self.max_conditioning_sets.len() {
            bail!("max_conditioning_sets no puede contener configuraciones duplicadas");
        }
        if !self.alphas.windows(2).all(|pair| pair[0] < pair[1]) {
            bail!("alphas debe estar ordenado");
        }
        if !self
            .max_conditioning_sets
            .windows(2)
            .all(|pair| pair[0] < pair[1])
        {
            bail!("max_conditioning_sets debe estar ordenado");
        }
        Ok(())
    }

    pub fn analyses(&self) -> usize {
        self.bootstrap_replicates * self.alphas.len() * self.max_conditioning_sets.len()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct StructureOccurrence {
    pub config_index: usize,
    pub alpha: f64,
    pub max_conditioning_set: usize,
    pub replicate: usize,
    pub seed: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructureRunSummary {
    pub config_index: usize,
    pub alpha: f64,
    pub configured_max_conditioning_set: usize,
    pub effective_max_conditioning_set: usize,
    pub attempted_replicates: usize,
    pub completed_replicates: usize,
    pub invalid_replicates: usize,
    pub seed_first_replicate: u64,
    pub skipped_low_df_tests: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructureDiscovery {
    pub schema_version: String,
    pub data_scope: String,
    pub method: String,
    pub variables: Vec<String>,
    pub bootstrap_replicates_per_configuration: usize,
    pub attempted_analyses: usize,
    pub completed_analyses: usize,
    pub seed: u64,
    pub runs: Vec<StructureRunSummary>,
    pub replicate_trace: Vec<BootstrapTrace>,
    pub candidates: Vec<StructuralHypothesis>,
    pub interpretation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BootstrapTrace {
    pub occurrence: StructureOccurrence,
    pub status: String,
    pub graph_sha256: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructuralHypothesis {
    pub graph_sha256: String,
    pub occurrences: Vec<StructureOccurrence>,
    pub stability_count: usize,
    pub stability_fraction: f64,
    pub directed_edges: Vec<String>,
    pub undirected_edges: Vec<String>,
    pub orientation_conflicts: Vec<String>,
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
    occurrences: Vec<StructureOccurrence>,
    directed_edges: Vec<String>,
    undirected_edges: Vec<String>,
    orientation_conflicts: BTreeSet<String>,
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

    let mut groups: BTreeMap<String, CandidateAccumulator> = BTreeMap::new();
    let mut replicate_trace = Vec::with_capacity(spec.analyses());
    let mut runs = Vec::new();
    let mut completed_analyses = 0;
    let mut config_index = 0;
    for &alpha in &spec.alphas {
        for &max_conditioning_set in &spec.max_conditioning_sets {
            let seed_first_replicate = analysis_seed(spec.seed, config_index, 0);
            let mut run = StructureRunSummary {
                config_index,
                alpha,
                configured_max_conditioning_set: max_conditioning_set,
                effective_max_conditioning_set: max_conditioning_set
                    .min(variables.len().saturating_sub(2)),
                attempted_replicates: spec.bootstrap_replicates,
                completed_replicates: 0,
                invalid_replicates: 0,
                seed_first_replicate,
                skipped_low_df_tests: 0,
            };
            for replicate in 0..spec.bootstrap_replicates {
                let occurrence = StructureOccurrence {
                    config_index,
                    alpha,
                    max_conditioning_set,
                    replicate,
                    seed: analysis_seed(spec.seed, config_index, replicate),
                };
                let mut rng = ChaCha8Rng::seed_from_u64(occurrence.seed);
                let sampled_indices = bootstrap_indices(train.n(), &mut rng);
                let bootstrap = bootstrap_dataset(train, &sampled_indices);
                let mut graph =
                    match pc_stable(&bootstrap, variables.clone(), alpha, max_conditioning_set) {
                        Ok(graph) => graph,
                        Err(error) => {
                            run.invalid_replicates += 1;
                            replicate_trace.push(BootstrapTrace {
                                occurrence,
                                status: "invalid_numerical_replicate".into(),
                                graph_sha256: None,
                                error: Some(format!("{error:#}")),
                            });
                            continue;
                        }
                    };
                apply_temporal_orientation(&mut graph, treatment_index, outcome_index);
                run.skipped_low_df_tests += graph.skipped_low_df_tests;
                run.completed_replicates += 1;
                completed_analyses += 1;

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
                    occurrence: occurrence.clone(),
                    status: "completed".into(),
                    graph_sha256: Some(graph_sha256.clone()),
                    error: None,
                });
                let orientation_conflicts = graph.orientation_conflicts.clone();
                // Los conflictos son diagnósticos, no parte de la identidad del PDAG:
                // se agregan sin dividir el grafo ni descartar ninguna ocurrencia.
                let candidate = groups
                    .entry(identity)
                    .or_insert_with(|| CandidateAccumulator {
                        occurrences: Vec::new(),
                        directed_edges,
                        undirected_edges,
                        orientation_conflicts: BTreeSet::new(),
                    });
                candidate.occurrences.push(occurrence);
                candidate
                    .orientation_conflicts
                    .extend(orientation_conflicts);
            }
            runs.push(run);
            config_index += 1;
        }
    }

    let mut candidates: Vec<_> = groups
        .into_iter()
        .map(|(identity, candidate)| {
            let stability_count = candidate.occurrences.len();
            StructuralHypothesis {
                graph_sha256: sha256_hex(identity.as_bytes()),
                occurrences: candidate.occurrences,
                stability_count,
                stability_fraction: stability_count as f64 / spec.analyses() as f64,
                directed_edges: candidate.directed_edges,
                undirected_edges: candidate.undirected_edges,
                orientation_conflicts: candidate.orientation_conflicts.into_iter().collect(),
            }
        })
        .collect();
    candidates.sort_by(|left, right| left.graph_sha256.cmp(&right.graph_sha256));

    Ok(StructureDiscovery {
        schema_version: "3.0".into(),
        data_scope: "exclusivamente_el_dataset_train_recibido_en_memoria_y_proyectado_a_variables_permitidas".into(),
        method: format!(
            "{} análisis PC-stable: {} bootstraps por cada combinación de alpha={:?} y max_conditioning_set={:?}; correlaciones parciales de Pearson con ridge numérico; Fisher-z normal aproximado; restricciones temporales y v-structures compatibles; PDAG exploratorio, no CPDAG garantizado",
            spec.analyses(),
            spec.bootstrap_replicates,
            spec.alphas,
            spec.max_conditioning_sets
        ),
        variables,
        bootstrap_replicates_per_configuration: spec.bootstrap_replicates,
        attempted_analyses: spec.analyses(),
        completed_analyses,
        seed: spec.seed,
        runs,
        replicate_trace,
        candidates,
        interpretation: format!(
            "Se conserva cada PDAG por contenido con todas sus ocurrencias. La frecuencia entre {} análisis describe estabilidad de muestreo, no veracidad causal ni probabilidad del DAG. No se deriva un único DAG desde padres orientados y no se descarta un grupo por otra réplica: la identificación backdoor se realiza después sobre cada extensión DAG compatible verificable. Las conclusiones dependen de Markov, fidelidad, ausencia de confusores latentes, aproximaciones lineales y potencia finita.",
            spec.analyses()
        ),
    })
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut encoded = String::with_capacity(digest.len() * 2);
    for byte in digest {
        encoded.push_str(&format!("{byte:02x}"));
    }
    encoded
}

fn analysis_seed(base: u64, config_index: usize, replicate: usize) -> u64 {
    base + config_index as u64 * 1_000_003 + replicate as u64 * 1009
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

fn pc_stable(
    train: &Dataset,
    variables: Vec<String>,
    alpha: f64,
    max_conditioning_set: usize,
) -> Result<Pdag> {
    let mut graph = Pdag::complete(variables);
    let maximum_level = max_conditioning_set.min(graph.variables.len().saturating_sub(2));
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
                        Some(p_value) if p_value > alpha => {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> StructureSpec {
        StructureSpec {
            bootstrap_replicates: 2,
            seed: 20261118,
            alphas: vec![0.1],
            max_conditioning_sets: vec![1],
        }
    }

    fn synthetic_dataset() -> Dataset {
        let n = 18;
        let row_ids = (0..n).map(|index| format!("row_{index:02}")).collect();
        let x = (0..n)
            .map(|index| index as f64 * 0.25 + ((index * 7) % 5) as f64 * 0.3)
            .collect::<Vec<_>>();
        let z = (0..n)
            .map(|index| ((index * 5) % 17) as f64 * 0.2 + (index % 3) as f64 * 0.07)
            .collect::<Vec<_>>();
        let d = (0..n)
            .map(|index| if (index * 7) % n < n / 2 { 0.0 } else { 1.0 })
            .collect::<Vec<_>>();
        let y = (0..n)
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
    fn rejilla_conserva_configuracion_replica_y_pdag() {
        let train = synthetic_dataset();
        let spec = StructureSpec {
            alphas: vec![0.05, 0.1],
            max_conditioning_sets: vec![0, 1],
            ..spec()
        };
        let first = discover_structures(&train, &covariates(), "d", "y", "z", &spec).unwrap();
        let second = discover_structures(&train, &covariates(), "d", "y", "z", &spec).unwrap();
        assert_eq!(
            serde_json::to_string(&first).unwrap(),
            serde_json::to_string(&second).unwrap()
        );
        assert_eq!(first.attempted_analyses, 8);
        assert_eq!(first.replicate_trace.len(), 8);
        assert_eq!(first.runs.len(), 4);
        assert!(first.runs.iter().all(|run| run.attempted_replicates == 2));
        assert!(first.candidates.iter().all(|candidate| {
            candidate.stability_count == candidate.occurrences.len()
                && !candidate.occurrences.is_empty()
        }));
        assert!(
            first
                .replicate_trace
                .iter()
                .any(|trace| trace.occurrence.alpha == 0.05)
        );
        assert!(
            first
                .replicate_trace
                .iter()
                .any(|trace| trace.occurrence.alpha == 0.1)
        );
    }

    #[test]
    fn sha256_hex_coincide_con_un_vector_estandar() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn validate_rechaza_configs_desordenadas_sin_panico() {
        let unordered_alphas = StructureSpec {
            alphas: vec![0.05, 0.01],
            ..spec()
        };
        assert!(unordered_alphas.validate().is_err());

        let unordered_depths = StructureSpec {
            max_conditioning_sets: vec![2, 1],
            ..spec()
        };
        assert!(unordered_depths.validate().is_err());
    }

    #[test]
    fn semillas_se_derivan_sin_reutilizar_una_replica_entre_configuraciones() {
        assert_eq!(analysis_seed(100, 0, 0), 100);
        assert_ne!(analysis_seed(100, 0, 0), analysis_seed(100, 1, 0));
        assert_ne!(analysis_seed(100, 0, 0), analysis_seed(100, 0, 1));
    }

    #[test]
    fn bootstrap_preserva_n_y_permite_remuestreo_con_reemplazo() {
        let train = synthetic_dataset();
        let sampled = bootstrap_dataset(&train, &[0, 0, 3, 1]);
        assert_eq!(sampled.n(), 4);
        assert_eq!(sampled.row_ids, ["row_00", "row_00", "row_03", "row_01"]);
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
            assert!(graph.edges.contains(&edge));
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
        assert!(
            discover_structures(&synthetic_dataset(), &duplicated, "d", "y", "z", &spec()).is_err()
        );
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
        assert_eq!(first, conditioning_subsets(&[3, 1, 2, 0], 2));
        assert_eq!(first.len(), 6);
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
    }
}
