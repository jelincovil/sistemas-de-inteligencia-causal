//! Identificación backdoor para extensiones DAG de un PDAG temporal exploratorio.
//!
//! Este módulo no supone que el PDAG sea un CPDAG ni que sus extensiones sean
//! Markov-equivalentes. Solo enumera DAGs acíclicos que conservan el esqueleto,
//! las flechas fijadas y las restricciones temporales declaradas.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IdentificationSpec {
    pub max_undirected_edges: usize,
    pub max_orientation_states: usize,
    pub max_dags_per_pdag: usize,
    pub max_adjustment_states_per_dag: usize,
    pub max_adjustment_sets_per_dag: usize,
}

impl Default for IdentificationSpec {
    fn default() -> Self {
        Self {
            max_undirected_edges: 20,
            max_orientation_states: 50_000,
            max_dags_per_pdag: 128,
            max_adjustment_states_per_dag: 50_000,
            max_adjustment_sets_per_dag: 128,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdentificationStatus {
    Identificado,
    NoIdentificado,
    Indeterminado,
    NoEjecutable,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IdentificationCoverage {
    pub orientation_enumeration_complete: bool,
    pub emitted_dags_adjustment_search_complete: bool,
    pub all_extensions_minimal_sets_complete: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DagIdentification {
    pub dag_sha256: String,
    pub directed_edges: Vec<String>,
    pub treatment_parents: Vec<String>,
    pub outcome_parents: Vec<String>,
    pub status: IdentificationStatus,
    /// Pa(D), excluyendo roles D/Y; en el dominio temporal coincide con Pa(D).
    pub treatment_parent_adjustment_set: Vec<String>,
    pub treatment_parent_adjustment_verified: bool,
    /// Testigos explícitamente verificados: Pa(D) y los mínimos encontrados.
    /// No pretende enumerar todos los conjuntos válidos no mínimos.
    pub adjustment_sets: Vec<Vec<String>>,
    /// Si la búsqueda está truncada, son mínimos entre lo explorado, no una
    /// certificación de minimalidad o exhaustividad sobre todo el espacio.
    pub minimal_adjustment_sets: Vec<Vec<String>>,
    pub adjustment_search_complete: bool,
    pub minimal_adjustment_sets_complete: bool,
    pub adjustment_states: usize,
    pub truncated: bool,
    pub truncation_reasons: Vec<String>,
    /// Compatibilidad observada con el downstream, nunca estado causal.
    pub downstream_executable: bool,
    pub downstream_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PdagIdentification {
    pub schema_version: String,
    pub method: String,
    pub variables: Vec<String>,
    pub treatment: String,
    pub outcome: String,
    pub spec: IdentificationSpec,
    pub status: IdentificationStatus,
    pub coverage: IdentificationCoverage,
    pub truncated: bool,
    pub reasons: Vec<String>,
    pub truncation_reasons: Vec<String>,
    pub undirected_edges_enumerated: usize,
    pub orientation_states: usize,
    pub extensions: Vec<DagIdentification>,
    pub interpretation: String,
}

#[derive(Debug, Clone)]
struct Dag {
    out: Vec<u64>,
}

impl Dag {
    fn new(n: usize) -> Self {
        Self { out: vec![0; n] }
    }

    fn n(&self) -> usize {
        self.out.len()
    }

    fn has_arc(&self, source: usize, target: usize) -> bool {
        self.out[source] & bit(target) != 0
    }

    fn insert_arc(&mut self, source: usize, target: usize) {
        self.out[source] |= bit(target);
    }

    fn remove_arc(&mut self, source: usize, target: usize) {
        self.out[source] &= !bit(target);
    }

    fn arcs(&self) -> Vec<(usize, usize)> {
        let mut arcs = Vec::new();
        for source in 0..self.n() {
            for_each_bit(self.out[source], |target| arcs.push((source, target)));
        }
        arcs
    }

    fn parents_mask(&self, target: usize) -> u64 {
        let mut parents = 0;
        for source in 0..self.n() {
            if self.has_arc(source, target) {
                parents |= bit(source);
            }
        }
        parents
    }

    fn descendants_mask(&self, source: usize) -> u64 {
        let mut seen = 0;
        let mut stack = Vec::new();
        for_each_bit(self.out[source], |child| stack.push(child));
        while let Some(node) = stack.pop() {
            if seen & bit(node) != 0 {
                continue;
            }
            seen |= bit(node);
            for_each_bit(self.out[node], |child| stack.push(child));
        }
        seen
    }

    fn has_directed_path(&self, source: usize, target: usize) -> bool {
        if source == target {
            return true;
        }
        let mut seen = 0;
        let mut stack = vec![source];
        while let Some(node) = stack.pop() {
            if seen & bit(node) != 0 {
                continue;
            }
            seen |= bit(node);
            for_each_bit(self.out[node], |next| {
                if next == target || seen & bit(next) == 0 {
                    stack.push(next);
                }
            });
            if seen & bit(target) != 0 || stack.contains(&target) {
                return true;
            }
        }
        false
    }

    fn is_acyclic(&self) -> bool {
        let mut indegree: Vec<usize> = (0..self.n())
            .map(|target| self.parents_mask(target).count_ones() as usize)
            .collect();
        let mut queue = VecDeque::new();
        for (node, &degree) in indegree.iter().enumerate() {
            if degree == 0 {
                queue.push_back(node);
            }
        }
        let mut visited = 0;
        while let Some(node) = queue.pop_front() {
            visited += 1;
            for_each_bit(self.out[node], |target| {
                indegree[target] -= 1;
                if indegree[target] == 0 {
                    queue.push_back(target);
                }
            });
        }
        visited == self.n()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    Covariate,
    Treatment,
    Outcome,
}

fn role(node: usize, treatment: usize, outcome: usize) -> Role {
    if node == treatment {
        Role::Treatment
    } else if node == outcome {
        Role::Outcome
    } else {
        Role::Covariate
    }
}

fn background_allows(source: usize, target: usize, treatment: usize, outcome: usize) -> bool {
    matches!(
        (
            role(source, treatment, outcome),
            role(target, treatment, outcome)
        ),
        (Role::Covariate, Role::Covariate)
            | (Role::Covariate, Role::Treatment)
            | (Role::Covariate, Role::Outcome)
            | (Role::Treatment, Role::Outcome)
    )
}

fn temporal_orientation(
    left: usize,
    right: usize,
    treatment: usize,
    outcome: usize,
) -> Option<(usize, usize)> {
    match (
        role(left, treatment, outcome),
        role(right, treatment, outcome),
    ) {
        (Role::Covariate, Role::Covariate) => None,
        (Role::Covariate, Role::Treatment | Role::Outcome) => Some((left, right)),
        (Role::Treatment | Role::Outcome, Role::Covariate) => Some((right, left)),
        (Role::Treatment, Role::Outcome) => Some((left, right)),
        (Role::Outcome, Role::Treatment) => Some((right, left)),
        _ => None,
    }
}

#[derive(Debug, Clone)]
struct MixedGraph {
    variables: Vec<String>,
    treatment: usize,
    outcome: usize,
    fixed: Dag,
    undirected: Vec<(usize, usize)>,
}

fn parse_named_edge<'a>(raw: &'a str, separator: &str) -> Result<(&'a str, &'a str)> {
    let Some((left, right)) = raw.split_once(separator) else {
        bail!("arista inválida {raw:?}; se esperaba separador {separator:?}");
    };
    ensure!(
        !left.is_empty() && !right.is_empty(),
        "arista con extremo vacío: {raw:?}"
    );
    Ok((left, right))
}

#[allow(clippy::too_many_arguments)]
fn parse_mixed_graph(
    variables: &[String],
    directed_edges: &[String],
    undirected_edges: &[String],
    treatment: &str,
    outcome: &str,
) -> Result<MixedGraph> {
    ensure!(treatment != outcome, "treatment y outcome deben diferir");
    ensure!(
        variables.len() <= 64,
        "la representación bitset admite como máximo 64 nodos"
    );
    let mut unique = BTreeSet::new();
    for name in variables {
        validate_variable_name(name)?;
        ensure!(unique.insert(name.as_str()), "variable duplicada: {name}");
    }
    ensure!(unique.contains(treatment), "treatment no declarado");
    ensure!(unique.contains(outcome), "outcome no declarado");

    let mut variables = variables.to_vec();
    variables.sort();
    let indices: BTreeMap<&str, usize> = variables
        .iter()
        .enumerate()
        .map(|(index, name)| (name.as_str(), index))
        .collect();
    let treatment = indices[treatment];
    let outcome = indices[outcome];

    let mut parsed_arcs = Vec::with_capacity(directed_edges.len());
    let mut parsed_pairs = Vec::with_capacity(undirected_edges.len());
    let mut seen_pairs = BTreeMap::new();
    for raw in directed_edges {
        let (left, right) = parse_named_edge(raw, "->")?;
        let source = *indices
            .get(left)
            .ok_or_else(|| anyhow::anyhow!("variable no declarada en {raw:?}: {left}"))?;
        let target = *indices
            .get(right)
            .ok_or_else(|| anyhow::anyhow!("variable no declarada en {raw:?}: {right}"))?;
        ensure!(source != target, "autoarista no permitida: {raw}");
        ensure!(
            background_allows(source, target, treatment, outcome),
            "flecha incompatible con el fondo temporal: {raw}"
        );
        let pair = (source.min(target), source.max(target));
        ensure!(
            seen_pairs.insert(pair, "directed").is_none(),
            "par con aristas duplicadas o incompatibles: {raw}"
        );
        parsed_arcs.push((source, target));
    }
    for raw in undirected_edges {
        let (left, right) = parse_named_edge(raw, "--")?;
        let left = *indices
            .get(left)
            .ok_or_else(|| anyhow::anyhow!("variable no declarada en {raw:?}: {left}"))?;
        let right = *indices
            .get(right)
            .ok_or_else(|| anyhow::anyhow!("variable no declarada en {raw:?}: {right}"))?;
        ensure!(left != right, "autoarista no permitida: {raw}");
        let pair = (left.min(right), left.max(right));
        ensure!(
            seen_pairs.insert(pair, "undirected").is_none(),
            "par con aristas duplicadas o incompatibles: {raw}"
        );
        parsed_pairs.push(pair);
    }

    let mut fixed = Dag::new(variables.len());
    for (source, target) in parsed_arcs {
        fixed.insert_arc(source, target);
    }
    let mut undirected = Vec::new();
    for (left, right) in parsed_pairs {
        if let Some((source, target)) = temporal_orientation(left, right, treatment, outcome) {
            fixed.insert_arc(source, target);
        } else {
            undirected.push((left, right));
        }
    }
    undirected.sort_unstable();
    undirected.dedup();

    Ok(MixedGraph {
        variables,
        treatment,
        outcome,
        fixed,
        undirected,
    })
}

fn validate_variable_name(name: &str) -> Result<()> {
    ensure!(!name.trim().is_empty(), "nombre de variable vacío");
    ensure!(
        name.trim() == name,
        "nombre con espacios extremos: {name:?}"
    );
    ensure!(
        !name.contains("->") && !name.contains("--") && !name.chars().any(char::is_control),
        "nombre incompatible con aristas canónicas: {name:?}"
    );
    Ok(())
}

struct OrientationRun {
    dags: Vec<Dag>,
    states: usize,
    complete: bool,
    stop_requested: bool,
    truncation_reasons: Vec<String>,
}

fn enumerate_orientations(graph: &MixedGraph, spec: &IdentificationSpec) -> OrientationRun {
    let mut run = OrientationRun {
        dags: Vec::new(),
        states: 0,
        complete: true,
        stop_requested: false,
        truncation_reasons: Vec::new(),
    };
    if graph.undirected.len() > spec.max_undirected_edges {
        run.complete = false;
        run.stop_requested = true;
        run.truncation_reasons.push(format!(
            "max_undirected_edges: actual={} limit={}",
            graph.undirected.len(),
            spec.max_undirected_edges
        ));
        return run;
    }
    let mut partial = graph.fixed.clone();
    enumerate_orientation_dfs(0, graph, spec, &mut partial, &mut run);
    run
}

fn enumerate_orientation_dfs(
    index: usize,
    graph: &MixedGraph,
    spec: &IdentificationSpec,
    partial: &mut Dag,
    run: &mut OrientationRun,
) {
    if run.stop_requested {
        return;
    }
    if run.states >= spec.max_orientation_states {
        run.complete = false;
        run.stop_requested = true;
        run.truncation_reasons.push(format!(
            "max_orientation_states: limit={}",
            spec.max_orientation_states
        ));
        return;
    }
    run.states += 1;

    if index == graph.undirected.len() {
        if run.dags.len() >= spec.max_dags_per_pdag {
            run.complete = false;
            run.stop_requested = true;
            run.truncation_reasons.push(format!(
                "max_dags_per_pdag: limit={}",
                spec.max_dags_per_pdag
            ));
            return;
        }
        debug_assert!(partial.is_acyclic());
        run.dags.push(partial.clone());
        return;
    }

    let (left, right) = graph.undirected[index];
    for (source, target) in [(left, right), (right, left)] {
        if run.stop_requested {
            break;
        }
        if !background_allows(source, target, graph.treatment, graph.outcome) {
            continue;
        }
        // Un ciclo nuevo que use source→target requiere target↝source.
        if partial.has_directed_path(target, source) {
            continue;
        }
        partial.insert_arc(source, target);
        enumerate_orientation_dfs(index + 1, graph, spec, partial, run);
        partial.remove_arc(source, target);
    }
}

#[derive(Debug, Clone)]
struct ActiveTrail {
    states: Vec<(usize, usize)>,
}

impl ActiveTrail {
    fn noncollider_blockers(&self, dag: &Dag, eligible: u64, conditioning: u64) -> Vec<usize> {
        if self.states.is_empty() {
            return Vec::new();
        }
        let mut vertices = Vec::with_capacity(self.states.len() + 1);
        vertices.push(self.states[0].0);
        vertices.extend(self.states.iter().map(|state| state.1));
        if vertices.len() < 3 {
            return Vec::new();
        }
        let mut blockers = BTreeSet::new();
        for position in 1..vertices.len() - 1 {
            let previous = vertices[position - 1];
            let current = vertices[position];
            let next = vertices[position + 1];
            let collider = dag.has_arc(previous, current) && dag.has_arc(next, current);
            if !collider && eligible & bit(current) != 0 && conditioning & bit(current) == 0 {
                blockers.insert(current);
            }
        }
        blockers.into_iter().collect()
    }
}

#[derive(Debug, Clone)]
struct BackdoorOracle {
    graph: Dag,
    neighbors: Vec<u64>,
    ancestors_inclusive: Vec<u64>,
}

impl BackdoorOracle {
    fn new(original: &Dag, treatment: usize) -> Self {
        let mut graph = original.clone();
        // G_backdoor elimina TODAS las salientes de D, incluidas las mediadas.
        graph.out[treatment] = 0;
        let parents: Vec<u64> = (0..graph.n())
            .map(|target| graph.parents_mask(target))
            .collect();
        let neighbors: Vec<u64> = (0..graph.n())
            .map(|node| graph.out[node] | parents[node])
            .collect();
        let ancestors_inclusive = ancestor_masks(&parents);
        Self {
            graph,
            neighbors,
            ancestors_inclusive,
        }
    }

    fn active_trail(&self, start: usize, goal: usize, conditioning: u64) -> Option<ActiveTrail> {
        let n = self.graph.n();
        let mut conditioned_ancestors = 0;
        for_each_bit(conditioning, |node| {
            conditioned_ancestors |= self.ancestors_inclusive[node];
        });

        let mut visited = vec![false; n * n];
        let mut predecessor = vec![usize::MAX; n * n];
        let mut queue = VecDeque::new();
        for_each_bit(self.neighbors[start], |next| {
            let state = start * n + next;
            visited[state] = true;
            queue.push_back((start, next));
        });

        while let Some((previous, current)) = queue.pop_front() {
            if current == goal {
                let mut states = vec![(previous, current)];
                let mut state = previous * n + current;
                while predecessor[state] != usize::MAX {
                    state = predecessor[state];
                    states.push((state / n, state % n));
                }
                states.reverse();
                return Some(ActiveTrail { states });
            }

            let arrow_on_arrival = self.graph.has_arc(previous, current);
            for_each_bit(self.neighbors[current] & !bit(previous), |next| {
                let arrow_on_departure = self.graph.has_arc(next, current);
                let collider = arrow_on_arrival && arrow_on_departure;
                let open = if collider {
                    conditioned_ancestors & bit(current) != 0
                } else {
                    conditioning & bit(current) == 0
                };
                if !open {
                    return;
                }
                let state = current * n + next;
                if visited[state] {
                    return;
                }
                visited[state] = true;
                predecessor[state] = previous * n + current;
                queue.push_back((current, next));
            });
        }
        None
    }
}

fn ancestor_masks(parents: &[u64]) -> Vec<u64> {
    let mut result = vec![0; parents.len()];
    for (start, ancestors) in result.iter_mut().enumerate() {
        let mut seen = 0;
        let mut stack = vec![start];
        while let Some(node) = stack.pop() {
            if seen & bit(node) != 0 {
                continue;
            }
            seen |= bit(node);
            for_each_bit(parents[node], |parent| stack.push(parent));
        }
        *ancestors = seen;
    }
    result
}

struct AdjustmentRun {
    parent_mask: u64,
    parent_verified: bool,
    minimal: BTreeSet<u64>,
    states: usize,
    complete: bool,
    truncation_reasons: Vec<String>,
}

fn analyze_adjustments(
    dag: &Dag,
    treatment: usize,
    outcome: usize,
    covariates: u64,
    spec: &IdentificationSpec,
) -> AdjustmentRun {
    let descendants = dag.descendants_mask(treatment);
    let eligible = covariates & !descendants;
    let oracle = BackdoorOracle::new(dag, treatment);
    let parent_mask = dag.parents_mask(treatment) & covariates;
    let parent_verified = valid_adjustment(&oracle, treatment, outcome, eligible, parent_mask);
    let mut run = AdjustmentRun {
        parent_mask,
        parent_verified,
        minimal: BTreeSet::new(),
        states: 0,
        complete: true,
        truncation_reasons: Vec::new(),
    };

    let mut seen = BTreeSet::new();
    let mut todo = vec![0_u64];
    while let Some(conditioning) = todo.pop() {
        if !seen.insert(conditioning) {
            continue;
        }
        if run.states >= spec.max_adjustment_states_per_dag {
            run.complete = false;
            run.truncation_reasons.push(format!(
                "max_adjustment_states_per_dag: limit={}",
                spec.max_adjustment_states_per_dag
            ));
            break;
        }
        run.states += 1;

        if run
            .minimal
            .iter()
            .any(|&valid| valid != conditioning && valid & !conditioning == 0)
        {
            continue;
        }

        let trail = oracle.active_trail(treatment, outcome, conditioning);
        let Some(trail) = trail else {
            if run.minimal.iter().any(|&valid| valid & !conditioning == 0) {
                continue;
            }
            let mut next = run.minimal.clone();
            next.retain(|&valid| conditioning & !valid != 0);
            next.insert(conditioning);
            // El presupuesto detiene la búsqueda, pero no borra un testigo
            // constructivamente verificado: se conserva también el testigo que
            // activa el límite y la cobertura incompleta queda separada.
            run.minimal = next;
            if run.minimal.len() > spec.max_adjustment_sets_per_dag {
                run.complete = false;
                run.truncation_reasons.push(format!(
                    "max_adjustment_sets_per_dag: limit={}",
                    spec.max_adjustment_sets_per_dag
                ));
                break;
            }
            // Ningún superset propio de un conjunto válido puede ser mínimo.
            continue;
        };

        let blockers = trail.noncollider_blockers(&oracle.graph, eligible, conditioning);
        for blocker in blockers.into_iter().rev() {
            todo.push(conditioning | bit(blocker));
        }
    }
    run
}

fn valid_adjustment(
    oracle: &BackdoorOracle,
    treatment: usize,
    outcome: usize,
    eligible: u64,
    conditioning: u64,
) -> bool {
    conditioning & !eligible == 0
        && oracle
            .active_trail(treatment, outcome, conditioning)
            .is_none()
}

fn analyze_dag(graph: &MixedGraph, dag: &Dag, spec: &IdentificationSpec) -> DagIdentification {
    let covariates = (0..dag.n()).fold(0_u64, |mask, node| {
        if node == graph.treatment || node == graph.outcome {
            mask
        } else {
            mask | bit(node)
        }
    });
    let adjustments = analyze_adjustments(dag, graph.treatment, graph.outcome, covariates, spec);
    let treatment_parent_mask = dag.parents_mask(graph.treatment);
    let outcome_parent_mask = dag.parents_mask(graph.outcome);

    let mut verified = BTreeSet::new();
    if adjustments.parent_verified {
        verified.insert(adjustments.parent_mask);
    }
    verified.extend(adjustments.minimal.iter().copied());
    let downstream_executable = verified.iter().any(|&mask| mask != 0);
    let status = if adjustments.parent_verified || !adjustments.minimal.is_empty() {
        IdentificationStatus::Identificado
    } else if adjustments.complete {
        IdentificationStatus::NoIdentificado
    } else {
        IdentificationStatus::Indeterminado
    };
    let mut sorted_minimal: Vec<u64> = adjustments.minimal.iter().copied().collect();
    sort_masks(&mut sorted_minimal);
    let mut sorted_verified: Vec<u64> = verified.into_iter().collect();
    sort_masks(&mut sorted_verified);

    DagIdentification {
        dag_sha256: dag_sha256(&graph.variables, dag),
        directed_edges: named_arcs(&graph.variables, dag),
        treatment_parents: mask_names(&graph.variables, treatment_parent_mask),
        outcome_parents: mask_names(&graph.variables, outcome_parent_mask),
        status,
        treatment_parent_adjustment_set: mask_names(&graph.variables, adjustments.parent_mask),
        treatment_parent_adjustment_verified: adjustments.parent_verified,
        adjustment_sets: sorted_verified
            .iter()
            .map(|&mask| mask_names(&graph.variables, mask))
            .collect(),
        minimal_adjustment_sets: sorted_minimal
            .iter()
            .map(|&mask| mask_names(&graph.variables, mask))
            .collect(),
        adjustment_search_complete: adjustments.complete,
        minimal_adjustment_sets_complete: adjustments.complete,
        adjustment_states: adjustments.states,
        truncated: !adjustments.complete,
        truncation_reasons: adjustments.truncation_reasons,
        downstream_executable,
        downstream_reason: (!downstream_executable).then(|| {
            "downstream requiere Z no vacío; este reporte no contiene un testigo no vacío verificado"
                .into()
        }),
    }
}

fn sort_masks(masks: &mut [u64]) {
    masks.sort_by_key(|mask| (mask.count_ones(), *mask));
}

fn mask_names(variables: &[String], mask: u64) -> Vec<String> {
    let mut names = Vec::new();
    for_each_bit(mask, |node| names.push(variables[node].clone()));
    names
}

fn named_arcs(variables: &[String], dag: &Dag) -> Vec<String> {
    dag.arcs()
        .into_iter()
        .map(|(source, target)| format!("{}->{}", variables[source], variables[target]))
        .collect()
}

fn dag_sha256(variables: &[String], dag: &Dag) -> String {
    let arcs = dag.arcs();
    let mut canonical = String::from("identification-dag-v1\n");
    canonical.push_str(&variables.len().to_string());
    canonical.push('\n');
    for name in variables {
        canonical.push_str(&name.len().to_string());
        canonical.push(':');
        canonical.push_str(name);
        canonical.push('\n');
    }
    canonical.push_str(&arcs.len().to_string());
    canonical.push('\n');
    for (source, target) in arcs {
        canonical.push_str(&source.to_string());
        canonical.push_str("->");
        canonical.push_str(&target.to_string());
        canonical.push('\n');
    }
    let digest = Sha256::digest(canonical.as_bytes());
    let mut hexadecimal = String::with_capacity(64);
    for byte in digest {
        write!(&mut hexadecimal, "{byte:02x}").expect("escritura en String no falla");
    }
    hexadecimal
}

fn base_report(graph: &MixedGraph, spec: &IdentificationSpec) -> PdagIdentification {
    PdagIdentification {
        schema_version: "1.0".into(),
        method: "extensiones acíclicas compatibles con un PDAG temporal exploratorio; verificación backdoor mediante eliminación de todas las salientes de D y Bayes-ball; mínimos por ramificación sobre trails activos".into(),
        variables: graph.variables.clone(),
        treatment: graph.variables[graph.treatment].clone(),
        outcome: graph.variables[graph.outcome].clone(),
        spec: spec.clone(),
        status: IdentificationStatus::Indeterminado,
        coverage: IdentificationCoverage {
            orientation_enumeration_complete: false,
            emitted_dags_adjustment_search_complete: false,
            all_extensions_minimal_sets_complete: false,
        },
        truncated: false,
        reasons: Vec::new(),
        truncation_reasons: Vec::new(),
        undirected_edges_enumerated: graph.undirected.len(),
        orientation_states: 0,
        extensions: Vec::new(),
        interpretation: "No se afirma CPDAG, Markov-equivalencia, veracidad causal ni ausencia de confusión latente. identificado es existencial dentro de las extensiones efectivamente analizadas. no_identificado se limita al ajuste backdoor buscado. Un Z=[] válido es identificación positiva; downstream_executable es una bandera independiente.".into(),
    }
}

/// Analiza extensiones DAG válidas del PDAG temporal sin leer datos.
///
/// Las aristas indeterminadas incidentes a D/Y se orientan por el fondo temporal;
/// solo covariable--covariable entra en la enumeración combinatoria. Cada `Z`
/// serializado ha sido verificado explícitamente en el DAG correspondiente.
pub fn analyze_pdag(
    variables: &[String],
    directed_edges: &[String],
    undirected_edges: &[String],
    treatment: &str,
    outcome: &str,
    spec: &IdentificationSpec,
) -> Result<PdagIdentification> {
    let graph = parse_mixed_graph(
        variables,
        directed_edges,
        undirected_edges,
        treatment,
        outcome,
    )?;
    let mut report = base_report(&graph, spec);

    if !graph.fixed.is_acyclic() {
        report.status = IdentificationStatus::NoEjecutable;
        report
            .reasons
            .push("directed_cycle_before_orientation_enumeration".into());
        return Ok(report);
    }

    let orientations = enumerate_orientations(&graph, spec);
    report.orientation_states = orientations.states;
    report.coverage.orientation_enumeration_complete = orientations.complete;
    report.truncated = !orientations.complete;
    report.truncation_reasons = orientations.truncation_reasons;

    if orientations.dags.is_empty() && orientations.complete {
        report.status = IdentificationStatus::NoEjecutable;
        report
            .reasons
            .push("no_consistent_acyclic_dag_extension".into());
        return Ok(report);
    }

    for dag in &orientations.dags {
        let analysis = analyze_dag(&graph, dag, spec);
        report.truncated |= analysis.truncated;
        for reason in &analysis.truncation_reasons {
            report
                .truncation_reasons
                .push(format!("dag={}: {reason}", &analysis.dag_sha256[..16]));
        }
        report.extensions.push(analysis);
    }

    report.coverage.emitted_dags_adjustment_search_complete = !report.extensions.is_empty()
        && report
            .extensions
            .iter()
            .all(|dag| dag.adjustment_search_complete);
    report.coverage.all_extensions_minimal_sets_complete =
        orientations.complete && report.coverage.emitted_dags_adjustment_search_complete;

    report.status = if report
        .extensions
        .iter()
        .any(|dag| dag.status == IdentificationStatus::Identificado)
    {
        IdentificationStatus::Identificado
    } else if orientations.complete
        && !report.extensions.is_empty()
        && report
            .extensions
            .iter()
            .all(|dag| dag.adjustment_search_complete)
    {
        IdentificationStatus::NoIdentificado
    } else {
        IdentificationStatus::Indeterminado
    };
    Ok(report)
}

fn bit(node: usize) -> u64 {
    1_u64 << node
}

fn for_each_bit(mut mask: u64, mut visit: impl FnMut(usize)) {
    while mask != 0 {
        let node = mask.trailing_zeros() as usize;
        visit(node);
        mask &= mask - 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> IdentificationSpec {
        IdentificationSpec {
            max_undirected_edges: 20,
            max_orientation_states: 100_000,
            max_dags_per_pdag: 256,
            max_adjustment_states_per_dag: 100_000,
            max_adjustment_sets_per_dag: 256,
        }
    }

    fn strings(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_string()).collect()
    }

    fn run(
        variables: &[&str],
        directed: &[(&str, &str)],
        undirected: &[(&str, &str)],
        spec: &IdentificationSpec,
    ) -> PdagIdentification {
        let variables = strings(variables);
        let directed: Vec<String> = directed
            .iter()
            .map(|(source, target)| format!("{source}->{target}"))
            .collect();
        let undirected: Vec<String> = undirected
            .iter()
            .map(|(left, right)| format!("{left}--{right}"))
            .collect();
        analyze_pdag(
            &variables,
            &directed,
            &undirected,
            "treatment",
            "outcome",
            spec,
        )
        .unwrap()
    }

    fn raw_dag(variables: &[&str], arcs: &[(&str, &str)]) -> (Vec<String>, Dag, usize, usize, u64) {
        let mut variables = strings(variables);
        variables.sort();
        let indices: BTreeMap<&str, usize> = variables
            .iter()
            .enumerate()
            .map(|(index, name)| (name.as_str(), index))
            .collect();
        let treatment = indices["treatment"];
        let outcome = indices["outcome"];
        let mut dag = Dag::new(variables.len());
        for &(source, target) in arcs {
            dag.insert_arc(indices[source], indices[target]);
        }
        assert!(dag.is_acyclic());
        let covariates = (0..variables.len()).fold(0_u64, |mask, node| {
            if node == treatment || node == outcome {
                mask
            } else {
                mask | bit(node)
            }
        });
        (variables, dag, treatment, outcome, covariates)
    }

    fn named_mask(variables: &[String], names: &[&str]) -> u64 {
        names.iter().fold(0_u64, |mask, name| {
            let index = variables
                .iter()
                .position(|candidate| candidate == name)
                .unwrap();
            mask | bit(index)
        })
    }

    fn accepts(
        variables: &[String],
        dag: &Dag,
        treatment: usize,
        outcome: usize,
        covariates: u64,
        names: &[&str],
    ) -> bool {
        let eligible = covariates & !dag.descendants_mask(treatment);
        let oracle = BackdoorOracle::new(dag, treatment);
        valid_adjustment_with_endpoints(
            &oracle,
            treatment,
            outcome,
            eligible,
            named_mask(variables, names),
        )
    }

    #[test]
    fn confounder_exige_x_y_pa_d_es_testigo() {
        let report = run(
            &["x", "treatment", "outcome"],
            &[
                ("x", "treatment"),
                ("x", "outcome"),
                ("treatment", "outcome"),
            ],
            &[],
            &spec(),
        );
        assert_eq!(report.status, IdentificationStatus::Identificado);
        assert!(report.coverage.all_extensions_minimal_sets_complete);
        assert_eq!(report.extensions.len(), 1);
        let dag = &report.extensions[0];
        assert!(dag.treatment_parent_adjustment_verified);
        assert_eq!(dag.treatment_parent_adjustment_set, strings(&["x"]));
        assert_eq!(dag.minimal_adjustment_sets, vec![strings(&["x"])]);
        assert!(dag.downstream_executable);
        assert_eq!(dag.dag_sha256.len(), 64);
    }

    #[test]
    fn cadena_elimina_salientes_y_vacio_es_valido() {
        let variables = &["m", "treatment", "outcome"];
        let arcs = &[("treatment", "m"), ("m", "outcome")];
        let (names, dag, treatment, outcome, _) = raw_dag(variables, arcs);
        let graph = MixedGraph {
            variables: names,
            treatment,
            outcome,
            fixed: dag.clone(),
            undirected: Vec::new(),
        };
        let analysis = analyze_dag(&graph, &dag, &spec());
        assert_eq!(analysis.status, IdentificationStatus::Identificado);
        assert_eq!(
            analysis.treatment_parent_adjustment_set,
            Vec::<String>::new()
        );
        assert_eq!(analysis.minimal_adjustment_sets, vec![Vec::<String>::new()]);
        assert!(analysis.adjustment_sets.contains(&Vec::<String>::new()));
        assert!(!analysis.downstream_executable);
        assert!(analysis.dag_sha256.len() == 64);
        assert_eq!(analysis.outcome_parents, strings(&["m"]));
    }

    #[test]
    fn collider_cerrado_sin_z_y_abierto_al_condicionar_c() {
        let variables = &["a", "c", "treatment", "outcome"];
        let arcs = &[
            ("a", "treatment"),
            ("a", "c"),
            ("outcome", "c"),
            ("treatment", "outcome"),
        ];
        let (names, dag, treatment, outcome, covariates) = raw_dag(variables, arcs);
        assert!(accepts(&names, &dag, treatment, outcome, covariates, &[]));
        assert!(!accepts(
            &names,
            &dag,
            treatment,
            outcome,
            covariates,
            &["c"]
        ));
        assert!(accepts(
            &names,
            &dag,
            treatment,
            outcome,
            covariates,
            &["a"]
        ));

        // El fixture viola outcome->covariable del fondo temporal; el oráculo
        // se prueba directamente sin analyze_pdag.
    }

    #[test]
    fn descendiente_de_treatment_queda_excluido_aunque_separe() {
        let variables = &["m", "treatment", "outcome"];
        let arcs = &[("treatment", "m"), ("m", "outcome")];
        let (names, dag, treatment, outcome, covariates) = raw_dag(variables, arcs);
        assert!(accepts(&names, &dag, treatment, outcome, covariates, &[]));
        assert!(!accepts(
            &names,
            &dag,
            treatment,
            outcome,
            covariates,
            &["m"]
        ));
    }

    #[test]
    fn ciclo_fijo_es_no_ejecutable() {
        let report = run(
            &["a", "b", "c", "treatment", "outcome"],
            &[("a", "b"), ("b", "c"), ("c", "a")],
            &[],
            &spec(),
        );
        assert_eq!(report.status, IdentificationStatus::NoEjecutable);
        assert!(report.extensions.is_empty());
        assert!(!report.truncated);
        assert!(report.reasons.iter().any(|reason| reason.contains("cycle")));
    }

    #[test]
    fn m_bias_vacio_es_valido_y_c_abre_el_trail() {
        let variables = &["a", "b", "c", "treatment", "outcome"];
        let arcs = &[
            ("a", "treatment"),
            ("a", "c"),
            ("b", "c"),
            ("b", "outcome"),
            ("treatment", "outcome"),
        ];
        let (names, dag, treatment, outcome, covariates) = raw_dag(variables, arcs);
        assert!(accepts(&names, &dag, treatment, outcome, covariates, &[]));
        assert!(!accepts(
            &names,
            &dag,
            treatment,
            outcome,
            covariates,
            &["c"]
        ));
        assert!(accepts(
            &names,
            &dag,
            treatment,
            outcome,
            covariates,
            &["a"]
        ));
        assert!(accepts(
            &names,
            &dag,
            treatment,
            outcome,
            covariates,
            &["b"]
        ));

        let report = run(variables, arcs, &[], &spec());
        let extension = &report.extensions[0];
        assert_eq!(
            extension.minimal_adjustment_sets,
            vec![Vec::<String>::new()]
        );
        assert_eq!(extension.treatment_parent_adjustment_set, strings(&["a"]));
        assert!(extension.downstream_executable);
    }

    #[test]
    fn budget_de_orientaciones_es_indeterminado_no_no_identificado() {
        let mut budget = spec();
        budget.max_orientation_states = 0;
        let report = run(
            &["a", "b", "treatment", "outcome"],
            &[],
            &[("a", "b")],
            &budget,
        );
        assert_eq!(report.status, IdentificationStatus::Indeterminado);
        assert!(report.truncated);
        assert!(!report.coverage.orientation_enumeration_complete);
        assert!(report.extensions.is_empty());
    }

    #[test]
    fn budget_de_dags_conserva_positivo_y_marca_cobertura_parcial() {
        let mut budget = spec();
        budget.max_dags_per_pdag = 1;
        let report = run(
            &["a", "b", "treatment", "outcome"],
            &[],
            &[("a", "b")],
            &budget,
        );
        assert_eq!(report.status, IdentificationStatus::Identificado);
        assert!(report.truncated);
        assert!(!report.coverage.orientation_enumeration_complete);
        assert_eq!(report.extensions.len(), 1);
        assert!(report.extensions[0].treatment_parent_adjustment_verified);
    }

    #[test]
    fn budget_de_ajuste_no_oculta_el_testigo_parental() {
        let mut budget = spec();
        budget.max_adjustment_states_per_dag = 0;
        let report = run(
            &["x", "treatment", "outcome"],
            &[
                ("x", "treatment"),
                ("x", "outcome"),
                ("treatment", "outcome"),
            ],
            &[],
            &budget,
        );
        assert_eq!(report.status, IdentificationStatus::Identificado);
        let dag = &report.extensions[0];
        assert!(dag.truncated);
        assert!(!dag.minimal_adjustment_sets_complete);
        assert_eq!(dag.adjustment_sets, vec![strings(&["x"])]);
    }

    #[test]
    fn budget_de_sets_conserva_constructivamente_el_testigo_que_supera_el_limite() {
        let variables = &["a", "b", "treatment", "outcome"];
        let arcs = &[
            ("a", "treatment"),
            ("a", "b"),
            ("b", "outcome"),
            ("treatment", "outcome"),
        ];
        let (names, dag, treatment, outcome, covariates) = raw_dag(variables, arcs);
        let mut budget = spec();
        budget.max_adjustment_sets_per_dag = 0;

        let adjustments = analyze_adjustments(&dag, treatment, outcome, covariates, &budget);

        assert_eq!(adjustments.minimal.len(), 1);
        let retained = *adjustments.minimal.iter().next().unwrap();
        assert_ne!(retained, 0);
        let eligible = covariates & !dag.descendants_mask(treatment);
        let oracle = BackdoorOracle::new(&dag, treatment);
        assert!(valid_adjustment(
            &oracle, treatment, outcome, eligible, retained
        ));
        assert!(!adjustments.complete);
        assert!(
            adjustments
                .truncation_reasons
                .iter()
                .any(|reason| reason.contains("max_adjustment_sets_per_dag"))
        );

        let graph = MixedGraph {
            variables: names,
            treatment,
            outcome,
            fixed: dag.clone(),
            undirected: Vec::new(),
        };
        let analysis = analyze_dag(&graph, &dag, &budget);
        assert_eq!(analysis.status, IdentificationStatus::Identificado);
        assert!(!analysis.adjustment_sets.is_empty());
        assert!(
            analysis
                .adjustment_sets
                .contains(&mask_names(&graph.variables, retained))
        );
        assert!(analysis.truncated);
        assert!(!analysis.adjustment_search_complete);
        assert!(!analysis.minimal_adjustment_sets_complete);
    }

    #[test]
    fn cross_check_minimos_contra_busqueda_exhaustiva_en_pequenos_dags() {
        type DagFixture<'a> = (&'a [&'a str], &'a [(&'a str, &'a str)]);
        let fixtures: Vec<DagFixture<'_>> = vec![
            (
                &["x", "treatment", "outcome"],
                &[
                    ("x", "treatment"),
                    ("x", "outcome"),
                    ("treatment", "outcome"),
                ],
            ),
            (
                &["m", "treatment", "outcome"],
                &[("treatment", "m"), ("m", "outcome")],
            ),
            (
                &["a", "c", "treatment", "outcome"],
                &[
                    ("a", "treatment"),
                    ("a", "c"),
                    ("outcome", "c"),
                    ("treatment", "outcome"),
                ],
            ),
            (
                &["a", "b", "c", "treatment", "outcome"],
                &[
                    ("a", "treatment"),
                    ("a", "c"),
                    ("b", "c"),
                    ("b", "outcome"),
                    ("treatment", "outcome"),
                ],
            ),
        ];

        for (variables, arcs) in fixtures {
            let (names, dag, treatment, outcome, covariates) = raw_dag(variables, arcs);
            let eligible = covariates & !dag.descendants_mask(treatment);
            let nodes: Vec<usize> = (0..dag.n())
                .filter(|node| eligible & bit(*node) != 0)
                .collect();
            assert!(nodes.len() <= 10);
            let oracle = BackdoorOracle::new(&dag, treatment);
            let mut naive_valid = BTreeSet::new();
            for subset in 0_u64..(1_u64 << nodes.len()) {
                let mut conditioning = 0;
                for (position, &node) in nodes.iter().enumerate() {
                    if subset & (1_u64 << position) != 0 {
                        conditioning |= bit(node);
                    }
                }
                if valid_adjustment_with_endpoints(
                    &oracle,
                    treatment,
                    outcome,
                    eligible,
                    conditioning,
                ) {
                    naive_valid.insert(conditioning);
                }
            }
            let mut expected: Vec<u64> = naive_valid
                .iter()
                .copied()
                .filter(|candidate| {
                    !naive_valid
                        .iter()
                        .any(|other| other != candidate && other & !*candidate == 0)
                })
                .collect();
            sort_masks(&mut expected);

            let adjustments = analyze_adjustments(&dag, treatment, outcome, covariates, &spec());
            assert!(adjustments.complete);
            let mut actual: Vec<u64> = adjustments.minimal.into_iter().collect();
            sort_masks(&mut actual);
            assert_eq!(actual, expected, "fixture con variables {names:?}");
        }
    }

    fn valid_adjustment_with_endpoints(
        oracle: &BackdoorOracle,
        start: usize,
        goal: usize,
        eligible: u64,
        conditioning: u64,
    ) -> bool {
        conditioning & !eligible == 0 && oracle.active_trail(start, goal, conditioning).is_none()
    }
}
