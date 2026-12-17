use std::collections::{BTreeMap, BTreeSet};

use anyhow::Result;
use laboratorio_cate::{config::DagSpec, model::LearnerKind};
use serde::{Deserialize, Serialize};

use crate::{
    exclusions::{ExclusionRegistry, structure_fingerprint},
    structure::{StructuralHypothesis, StructureDiscovery},
};

pub const STRUCTURE_SELECTION_SCHEMA_VERSION: &str = "1.0";
pub const SELECTED_STRUCTURES_STATUS: &str = "structures_selected";
pub const NO_NEW_ADMISSIBLE_STRUCTURES_STATUS: &str = "no_new_admissible_structures";
pub const MAX_SELECTED_STRUCTURES: usize = 2;

const LEARNERS: [LearnerKind; 2] = [LearnerKind::Ipw, LearnerKind::Dr];
const RIDGE_GRID: [f64; 3] = [0.1, 1.0, 10.0];

const SELECTION_CRITERION: &str = "Se auditan todas las hipótesis antes de aplicar cualquier límite. Son inelegibles: graph_sha256 distinto de 64 caracteres hexadecimales minúsculos; stability_count cero o mayor que attempted_replicates; admissible_replicates + inadmissible_replicates distinto de stability_count; stability_fraction distinta de stability_count / attempted_replicates; dag ausente; dag.presente con inadmissibility_reasons no vacías o con cualquier réplica inadmisible; DagSpec internamente inconsistente o sin la configuración de calibración requerida; cualquier exclusión devuelta por ExclusionRegistry para IPW/DR y ridge 0.1/1/10; y una colisión interna posterior de la huella canónica completa. La huella estructural proviene de exclusions::structure_fingerprint e ignora nombre, descripción, learner, ridge y semilla. Las hipótesis elegibles se ordenan por stability_count DESC y graph_sha256 ASC, con desempates estructurales deterministas únicamente cuando esas dos claves coinciden. Se seleccionan como máximo dos y las demás elegibles quedan not_selected por presupuesto, conservando el orden de estabilidad. Si no queda ninguna se devuelve no_new_admissible_structures; no hay sustituciones manuales.";

const SELECTION_CAVEAT: &str = "La selección es exploratoria: la estabilidad bootstrap no demuestra veracidad causal y las hipótesis proceden de un PDAG temporal exploratorio, no de un CPDAG garantizado. Cada DagSpec seleccionado conserva negative_control_variable como su variable de calibración y test_exposure_exclusions=true. Esta última opción activa conscientemente pruebas de covariables omitidas en las exclusiones de exposición; tales pruebas no derivan un CPDAG, no prueban la estructura causal ni demuestran ausencia de confusión o validez CATE. No se sustituyen estructuras manualmente.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StructureDecision {
    Selected,
    Ineligible,
    NotSelected,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructuralHypothesisAudit {
    #[serde(flatten)]
    pub hypothesis: StructuralHypothesis,
    pub structural_fingerprint: Option<String>,
    pub decision: StructureDecision,
    pub decision_reasons: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructureSelection {
    pub schema_version: String,
    pub status: String,
    pub all_hypotheses: Vec<StructuralHypothesisAudit>,
    pub selected: Vec<DagSpec>,
    pub selected_graph_sha256: Vec<String>,
    pub selection_criterion: String,
    pub caveat: String,
}

#[derive(Debug)]
struct DagExclusionAudit {
    structural_fingerprint: String,
    exclusion_reasons: Vec<String>,
}

#[derive(Debug)]
struct PendingAudit {
    source_index: usize,
    audit: StructuralHypothesisAudit,
}

/// Selecciona como máximo dos estructuras nuevas después de auditarlas todas.
///
/// El registro decide las colisiones con v1 por contenido estructural. Los seis
/// pares learner/ridge se consultan siempre: IPW o DR pueden reutilizarse en una
/// estructura nueva, pero no vuelven admisible una estructura ya excluida.
pub fn select_structures(
    discovery: &StructureDiscovery,
    registry: &ExclusionRegistry,
) -> Result<StructureSelection> {
    select_structures_with(discovery, |dag| {
        let structural_fingerprint = structure_fingerprint(dag)?;
        let mut exclusion_reasons = Vec::new();
        for learner in LEARNERS {
            for ridge in RIDGE_GRID {
                if let Some(reason) = registry.exclusion_reason(dag, learner, ridge) {
                    exclusion_reasons.push(format!(
                        "exclusion_registry[learner={learner:?},ridge={ridge}]: {reason}"
                    ));
                }
            }
        }
        Ok(DagExclusionAudit {
            structural_fingerprint,
            exclusion_reasons,
        })
    })
}

/// Núcleo inyectable: permite probar toda la selección sin abrir artefactos v1.
/// La envoltura pública es la única vía de producción y siempre usa el registro.
fn select_structures_with<F>(
    discovery: &StructureDiscovery,
    mut audit_dag: F,
) -> Result<StructureSelection>
where
    F: FnMut(&DagSpec) -> Result<DagExclusionAudit>,
{
    let mut pending = Vec::with_capacity(discovery.candidates.len());

    // Esta pasada no decide el presupuesto: incluso una hipótesis que finalmente
    // quede fuera del top dos recibe validación, huella y consulta de exclusiones.
    for (source_index, hypothesis) in discovery.candidates.iter().enumerate() {
        let (dag_audit, audit_error) = match hypothesis.dag.as_ref() {
            Some(dag) => match audit_dag(dag) {
                Ok(audit) => (Some(audit), None),
                Err(error) => (None, Some(format!("{error:#}"))),
            },
            None => (None, None),
        };
        let structural_fingerprint = dag_audit
            .as_ref()
            .map(|audit| audit.structural_fingerprint.clone());
        let mut reasons = validate_hypothesis(discovery, hypothesis);
        if let Some(error) = audit_error {
            reasons.push(format!("structural_dag_audit_failed: {error}"));
        }

        if structural_fingerprint
            .as_deref()
            .is_some_and(|fingerprint| fingerprint.is_empty())
        {
            reasons.push("empty_structural_fingerprint".into());
        }
        if let Some(audit) = dag_audit {
            reasons.extend(audit.exclusion_reasons);
        }
        normalize_reasons(&mut reasons);

        pending.push(PendingAudit {
            source_index,
            audit: StructuralHypothesisAudit {
                hypothesis: hypothesis.clone(),
                structural_fingerprint,
                decision: StructureDecision::Ineligible,
                decision_reasons: reasons,
            },
        });
    }

    pending.sort_by(compare_pending);

    // Los representantes se fijan tras el orden canónico, antes del presupuesto.
    // Una colisión posterior se descarta aunque el representante también sea
    // inelegible: no se cambia silenciosamente de representante estructural.
    let mut first_graph_by_fingerprint: BTreeMap<String, String> = BTreeMap::new();
    for item in &mut pending {
        let Some(fingerprint) = item.audit.structural_fingerprint.as_ref() else {
            continue;
        };
        if fingerprint.is_empty() {
            continue;
        }
        if let Some(first_graph) = first_graph_by_fingerprint.get(fingerprint) {
            let graph = first_graph.clone();
            item.audit.decision_reasons.push(format!(
                "duplicate_structural_fingerprint: canonical representative graph_sha256={graph}"
            ));
        } else {
            first_graph_by_fingerprint.insert(
                fingerprint.clone(),
                item.audit.hypothesis.graph_sha256.clone(),
            );
        }
    }

    let mut selected = Vec::with_capacity(MAX_SELECTED_STRUCTURES);
    let mut selected_graph_sha256 = Vec::with_capacity(MAX_SELECTED_STRUCTURES);
    for item in &mut pending {
        normalize_reasons(&mut item.audit.decision_reasons);
        if !item.audit.decision_reasons.is_empty() {
            item.audit.decision = StructureDecision::Ineligible;
            continue;
        }

        if selected.len() == MAX_SELECTED_STRUCTURES {
            item.audit.decision = StructureDecision::NotSelected;
            item.audit.decision_reasons.push(format!(
                "selection_budget_exceeded: stability_count={} and graph_sha256={} rank below the two selected admissible structures",
                item.audit.hypothesis.stability_count, item.audit.hypothesis.graph_sha256
            ));
            continue;
        }

        let Some(dag) = item.audit.hypothesis.dag.clone() else {
            // validate_hypothesis ya añade esta razón; se mantiene defensa extra
            // para no convertir nunca un dag ausente en una selección implícita.
            item.audit.decision_reasons.push("dag_absent".into());
            continue;
        };
        item.audit.decision = StructureDecision::Selected;
        item.audit.decision_reasons.push(format!(
            "selected_by_stability_rank_{}_within_max_structures_2",
            selected.len() + 1
        ));
        selected.push(dag);
        selected_graph_sha256.push(item.audit.hypothesis.graph_sha256.clone());
    }

    let status = if selected.is_empty() {
        NO_NEW_ADMISSIBLE_STRUCTURES_STATUS
    } else {
        SELECTED_STRUCTURES_STATUS
    };
    Ok(StructureSelection {
        schema_version: STRUCTURE_SELECTION_SCHEMA_VERSION.into(),
        status: status.into(),
        all_hypotheses: pending.into_iter().map(|item| item.audit).collect(),
        selected,
        selected_graph_sha256,
        selection_criterion: SELECTION_CRITERION.into(),
        caveat: SELECTION_CAVEAT.into(),
    })
}

fn compare_pending(left: &PendingAudit, right: &PendingAudit) -> std::cmp::Ordering {
    right
        .audit
        .hypothesis
        .stability_count
        .cmp(&left.audit.hypothesis.stability_count)
        .then_with(|| {
            left.audit
                .hypothesis
                .graph_sha256
                .cmp(&right.audit.hypothesis.graph_sha256)
        })
        .then_with(|| {
            left.audit
                .hypothesis
                .directed_edges
                .cmp(&right.audit.hypothesis.directed_edges)
        })
        .then_with(|| {
            left.audit
                .hypothesis
                .undirected_edges
                .cmp(&right.audit.hypothesis.undirected_edges)
        })
        .then_with(|| {
            left.audit
                .structural_fingerprint
                .cmp(&right.audit.structural_fingerprint)
        })
        // Solo conserva estabilidad ante hipótesis indistinguibles por todas las
        // claves estructurales anteriores; dag.name nunca define identidad.
        .then_with(|| left.source_index.cmp(&right.source_index))
}

fn validate_hypothesis(
    discovery: &StructureDiscovery,
    hypothesis: &StructuralHypothesis,
) -> Vec<String> {
    let mut reasons = Vec::new();
    if !is_lowercase_sha256(&hypothesis.graph_sha256) {
        reasons.push("invalid_graph_sha256: expected 64 lowercase hexadecimal characters".into());
    }
    if hypothesis.stability_count == 0 {
        reasons.push("invalid_stability_count: grouped hypothesis has zero replicates".into());
    }
    if hypothesis.stability_count > discovery.attempted_replicates {
        reasons.push("invalid_stability_count: exceeds attempted_replicates".into());
    }
    if hypothesis
        .admissible_replicates
        .checked_add(hypothesis.inadmissible_replicates)
        != Some(hypothesis.stability_count)
    {
        reasons.push(
            "inconsistent_replicate_counts: admissible_replicates + inadmissible_replicates != stability_count"
                .into(),
        );
    }
    if discovery.attempted_replicates == 0 {
        reasons.push(
            "invalid_stability_fraction: attempted_replicates is zero and is not a valid denominator"
                .into(),
        );
    } else {
        let expected = hypothesis.stability_count as f64 / discovery.attempted_replicates as f64;
        if hypothesis.stability_fraction.to_bits() != expected.to_bits() {
            reasons.push(
                "inconsistent_stability_fraction: expected exact stability_count / attempted_replicates"
                    .into(),
            );
        }
    }
    if hypothesis.inadmissible_replicates > 0 {
        reasons.push(format!(
            "inadmissible_replicates_present: {} replica(s) make the whole grouped structure ineligible",
            hypothesis.inadmissible_replicates
        ));
    }
    for reason in &hypothesis.inadmissibility_reasons {
        reasons.push(format!("inadmissibility_reasons_present: {reason}"));
    }

    let Some(dag) = hypothesis.dag.as_ref() else {
        reasons.push("dag_absent".into());
        return reasons;
    };
    if hypothesis.inadmissible_replicates > 0 || !hypothesis.inadmissibility_reasons.is_empty() {
        reasons.push(
            "inconsistent_dag_retention: dag must be absent when any grouped replicate is inadmissible"
                .into(),
        );
    }
    if hypothesis.admissible_replicates == 0 {
        reasons.push("inconsistent_dag_retention: dag exists without admissible replicates".into());
    }
    reasons.extend(validate_dag(discovery, dag));
    reasons
}

fn validate_dag(discovery: &StructureDiscovery, dag: &DagSpec) -> Vec<String> {
    let mut reasons = Vec::new();
    let variables: BTreeSet<_> = discovery.variables.iter().map(String::as_str).collect();
    for (field, values) in [
        ("adjustment_set", &dag.adjustment_set),
        ("treatment_parents", &dag.treatment_parents),
        ("outcome_parents", &dag.outcome_parents),
    ] {
        let unique: BTreeSet<_> = values.iter().map(String::as_str).collect();
        if unique.len() != values.len() {
            reasons.push(format!("inconsistent_dag_{field}: duplicate variables"));
        }
        if values
            .iter()
            .any(|name| name.is_empty() || !variables.contains(name.as_str()))
        {
            reasons.push(format!(
                "inconsistent_dag_{field}: empty or undeclared discovery variable"
            ));
        }
    }
    if dag.treatment_parents.is_empty() {
        reasons.push("inconsistent_dag_treatment_parents: empty parent set".into());
    }
    if dag.outcome_parents.is_empty() {
        reasons.push("inconsistent_dag_outcome_parents: empty parent set".into());
    }

    let expected_adjustment: BTreeSet<_> = dag
        .treatment_parents
        .iter()
        .chain(&dag.outcome_parents)
        .map(String::as_str)
        .collect();
    let actual_adjustment: BTreeSet<_> = dag.adjustment_set.iter().map(String::as_str).collect();
    if actual_adjustment != expected_adjustment {
        reasons.push(
            "inconsistent_dag_adjustment_set: differs from the union of treatment and outcome parents"
                .into(),
        );
    }
    if dag.negative_control_variable.is_empty()
        || !variables.contains(dag.negative_control_variable.as_str())
    {
        reasons.push(
            "inconsistent_dag_negative_control_variable: calibration variable must be declared in discovery.variables"
                .into(),
        );
    }
    if !dag.test_exposure_exclusions {
        reasons.push(
            "inconsistent_dag_test_exposure_exclusions: discovered DagSpec must retain true".into(),
        );
    }
    reasons
}

fn is_lowercase_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .as_bytes()
            .iter()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
}

fn normalize_reasons(reasons: &mut Vec<String>) {
    reasons.sort();
    reasons.dedup();
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    fn dag(name: &str) -> DagSpec {
        dag_with_parents(name, &["cal", "x"], &["cal", "z"])
    }

    fn dag_with_parents(
        name: &str,
        treatment_parents: &[&str],
        outcome_parents: &[&str],
    ) -> DagSpec {
        let adjustment_set = treatment_parents
            .iter()
            .chain(outcome_parents.iter())
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(str::to_string)
            .collect();
        DagSpec {
            name: name.into(),
            description: "synthetic hypothesis".into(),
            adjustment_set,
            treatment_parents: treatment_parents
                .iter()
                .map(|name| (*name).to_string())
                .collect(),
            outcome_parents: outcome_parents
                .iter()
                .map(|name| (*name).to_string())
                .collect(),
            negative_control_variable: "cal".into(),
            test_exposure_exclusions: true,
        }
    }

    fn hypothesis(
        hash: &str,
        stability_count: usize,
        dag: Option<DagSpec>,
    ) -> StructuralHypothesis {
        let admissible_replicates = if dag.is_some() { stability_count } else { 0 };
        let inadmissible_replicates = stability_count - admissible_replicates;
        // La mayoría de casos usa una letra como abreviatura de un hash SHA-256.
        let graph_sha256 = if hash.len() == 1 {
            hash.repeat(64)
        } else {
            hash.to_string()
        };
        StructuralHypothesis {
            graph_sha256,

            stability_count,
            stability_fraction: stability_count as f64 / 10.0,
            admissible_replicates,
            inadmissible_replicates,
            directed_edges: vec![format!("x->{hash}")],
            undirected_edges: Vec::new(),
            dag,
            inadmissibility_reasons: Vec::new(),
        }
    }

    fn discovery(candidates: Vec<StructuralHypothesis>) -> StructureDiscovery {
        StructureDiscovery {
            schema_version: "1.0".into(),
            data_scope: "synthetic_only".into(),
            method: "synthetic".into(),
            variables: vec![
                "cal".into(),
                "outcome".into(),
                "treatment".into(),
                "x".into(),
                "z".into(),
            ],
            alpha: 0.05,
            configured_max_conditioning_set: 2,
            effective_max_conditioning_set: 2,
            attempted_replicates: 10,
            completed_replicates: 10,
            bootstrap_replicates: 10,
            seed: 7,
            replicate_trace: Vec::new(),
            skipped_low_df_tests: 0,
            candidates,
            interpretation: "synthetic tests only".into(),
        }
    }

    fn select_without_v1(discovery: &StructureDiscovery) -> StructureSelection {
        select_with_v1(discovery, &[]).0
    }

    fn select_with_v1(
        discovery: &StructureDiscovery,
        v1_dags: &[DagSpec],
    ) -> (StructureSelection, usize) {
        let blocked = v1_dags
            .iter()
            .map(structure_fingerprint)
            .collect::<Result<BTreeSet<_>>>()
            .unwrap();
        let calls = Cell::new(0);
        let selection = select_structures_with(discovery, |dag| {
            calls.set(calls.get() + 1);
            let fingerprint = structure_fingerprint(dag)?;
            let exclusion_reasons = if blocked.contains(&fingerprint) {
                vec!["v1_structure_collision".into()]
            } else {
                Vec::new()
            };
            Ok(DagExclusionAudit {
                structural_fingerprint: fingerprint,
                exclusion_reasons,
            })
        })
        .unwrap();
        (selection, calls.get())
    }

    fn audit_for<'a>(
        selection: &'a StructureSelection,
        hash: &str,
    ) -> &'a StructuralHypothesisAudit {
        selection
            .all_hypotheses
            .iter()
            .find(|audit| audit.hypothesis.graph_sha256 == hash)
            .unwrap()
    }

    fn has_reason(audit: &StructuralHypothesisAudit, needle: &str) -> bool {
        audit
            .decision_reasons
            .iter()
            .any(|reason| reason.contains(needle))
    }

    #[test]
    fn v1_structure_is_blocked_by_content_despite_rename_and_new_graph_hash() {
        let old = dag("old_v1_name");
        let mut renamed = old.clone();
        renamed.name = "cosmetically_new_name".into();
        renamed.description = "renaming does not change structure".into();
        let discovery = discovery(vec![hypothesis("a", 8, Some(renamed))]);

        let (selection, calls) = select_with_v1(&discovery, &[old]);

        assert_eq!(calls, 1);
        assert_eq!(selection.status, NO_NEW_ADMISSIBLE_STRUCTURES_STATUS);
        assert!(selection.selected.is_empty());
        assert!(selection.selected_graph_sha256.is_empty());
        let audit = audit_for(&selection, &"a".repeat(64));
        assert_eq!(audit.decision, StructureDecision::Ineligible);
        assert!(has_reason(audit, "v1_structure_collision"));
        assert_eq!(
            audit.structural_fingerprint,
            Some(structure_fingerprint(&audit.hypothesis.dag.clone().unwrap()).unwrap())
        );
    }

    #[test]
    fn internal_duplicate_uses_complete_canonical_content_not_field_order() {
        let first = dag("first_representative");
        let mut reordered = first.clone();
        reordered.name = "renamed_duplicate".into();
        reordered.adjustment_set.reverse();
        reordered.treatment_parents.reverse();
        reordered.outcome_parents.reverse();
        let first_hash = "b".repeat(64);
        let duplicate_hash = "a".repeat(64);
        let discovery = discovery(vec![
            hypothesis(&duplicate_hash, 5, Some(reordered)),
            hypothesis(&first_hash, 6, Some(first)),
        ]);

        let selection = select_without_v1(&discovery);

        assert_eq!(selection.selected_graph_sha256, vec![first_hash.clone()]);
        assert_eq!(selection.all_hypotheses.len(), 2);
        assert_eq!(
            selection.all_hypotheses[0].hypothesis.graph_sha256,
            first_hash
        );
        let duplicate = audit_for(&selection, &duplicate_hash);
        assert_eq!(duplicate.decision, StructureDecision::Ineligible);
        assert!(has_reason(duplicate, "duplicate_structural_fingerprint"));
        assert_eq!(
            duplicate.structural_fingerprint,
            selection.all_hypotheses[0].structural_fingerprint
        );
        assert_eq!(selection.selected[0].negative_control_variable, "cal");
        assert!(selection.selected[0].test_exposure_exclusions);
    }

    #[test]
    fn maximum_two_is_deterministic_count_desc_then_hash_asc_and_audits_all() {
        let candidates = vec![
            hypothesis("c", 7, Some(dag_with_parents("c", &["x"], &["z"]))),
            hypothesis("a", 7, Some(dag("a"))),
            hypothesis("d", 6, Some(dag_with_parents("d", &["z"], &["x"]))),
            hypothesis("b", 7, Some(dag_with_parents("b", &["cal"], &["cal", "z"]))),
        ];
        let (selection, calls) = select_with_v1(&discovery(candidates.clone()), &[]);
        let expected = vec!["a".repeat(64), "b".repeat(64)];

        assert_eq!(calls, 4, "budget must not truncate registry audits");
        assert_eq!(selection.status, SELECTED_STRUCTURES_STATUS);
        assert_eq!(selection.selected_graph_sha256, expected);
        assert_eq!(selection.all_hypotheses.len(), 4);
        let ordered_hashes: Vec<_> = selection
            .all_hypotheses
            .iter()
            .map(|audit| audit.hypothesis.graph_sha256.clone())
            .collect();
        assert_eq!(
            ordered_hashes,
            vec![
                "a".repeat(64),
                "b".repeat(64),
                "c".repeat(64),
                "d".repeat(64)
            ]
        );
        assert_eq!(
            audit_for(&selection, &"c".repeat(64)).decision,
            StructureDecision::NotSelected
        );
        assert!(has_reason(
            audit_for(&selection, &"c".repeat(64)),
            "selection_budget_exceeded"
        ));
        assert!(has_reason(
            audit_for(&selection, &"d".repeat(64)),
            "selection_budget_exceeded"
        ));

        let reversed = discovery(candidates.into_iter().rev().collect());
        let repeated = select_without_v1(&reversed);
        assert_eq!(repeated.selected_graph_sha256, expected);
        let first_names: Vec<_> = selection.selected.iter().map(|dag| &dag.name).collect();
        let second_names: Vec<_> = repeated.selected.iter().map(|dag| &dag.name).collect();
        assert_eq!(first_names, second_names);

        let json = serde_json::to_value(&selection).unwrap();
        assert_eq!(json["schema_version"], "1.0");
        assert_eq!(json["all_hypotheses"].as_array().unwrap().len(), 4);
        assert!(json["all_hypotheses"][0]["graph_sha256"].is_string());
        assert!(json["selection_criterion"].is_string());
        assert!(json["caveat"].is_string());
    }

    #[test]
    fn invalid_accounting_hash_and_any_inadmissible_replicate_are_audited() {
        let mut count_mismatch = hypothesis("b", 4, Some(dag("count_mismatch")));
        count_mismatch.admissible_replicates = 3;
        let mut fraction_mismatch = hypothesis("c", 3, Some(dag("fraction_mismatch")));
        fraction_mismatch.stability_fraction = 0.5;
        let mut one_bad_replicate = hypothesis("d", 2, Some(dag("one_bad_replicate")));
        one_bad_replicate.admissible_replicates = 1;
        one_bad_replicate.inadmissible_replicates = 1;
        let mut retained_reasons = hypothesis("f", 1, Some(dag("retained_reasons")));
        retained_reasons.admissible_replicates = 0;
        retained_reasons.inadmissible_replicates = 1;
        retained_reasons.inadmissibility_reasons = vec!["ambiguous orientation".into()];
        let zero_stability = hypothesis("g", 0, Some(dag("zero_stability")));
        let discovery = discovery(vec![
            hypothesis("A", 5, Some(dag("uppercase_hash"))),
            count_mismatch,
            fraction_mismatch,
            one_bad_replicate,
            hypothesis("e", 1, None),
            retained_reasons,
            zero_stability,
        ]);

        let (selection, calls) = select_with_v1(&discovery, &[]);

        assert_eq!(calls, 6);
        assert_eq!(selection.all_hypotheses.len(), 7);
        assert_eq!(selection.status, NO_NEW_ADMISSIBLE_STRUCTURES_STATUS);
        assert!(selection.all_hypotheses.iter().all(|audit| {
            audit.decision == StructureDecision::Ineligible && !audit.decision_reasons.is_empty()
        }));
        assert!(has_reason(
            audit_for(&selection, &"A".repeat(64)),
            "invalid_graph_sha256"
        ));
        assert!(has_reason(
            audit_for(&selection, &"b".repeat(64)),
            "inconsistent_replicate_counts"
        ));
        assert!(has_reason(
            audit_for(&selection, &"c".repeat(64)),
            "inconsistent_stability_fraction"
        ));
        assert!(has_reason(
            audit_for(&selection, &"d".repeat(64)),
            "inadmissible_replicates_present"
        ));
        assert!(has_reason(
            audit_for(&selection, &"e".repeat(64)),
            "dag_absent"
        ));
        assert!(has_reason(
            audit_for(&selection, &"f".repeat(64)),
            "ambiguous orientation"
        ));
        assert!(has_reason(
            audit_for(&selection, &"g".repeat(64)),
            "invalid_stability_count"
        ));
    }

    #[test]
    fn dag_configuration_is_checked_and_valid_configuration_is_preserved() {
        let mut false_exposure_test =
            dag_with_parents("false_exposure_test", &["cal"], &["cal", "z"]);
        false_exposure_test.test_exposure_exclusions = false;
        let mut unknown_calibration = dag_with_parents("unknown_calibration", &["z"], &["x"]);
        unknown_calibration.negative_control_variable = "not_declared".into();
        let discovery = discovery(vec![
            hypothesis("a", 5, Some(false_exposure_test)),
            hypothesis("b", 4, Some(dag("valid"))),
            hypothesis("c", 3, Some(unknown_calibration)),
        ]);

        let (selection, calls) = select_with_v1(&discovery, &[]);

        assert_eq!(calls, 3);
        assert_eq!(selection.selected_graph_sha256, vec!["b".repeat(64)]);
        assert!(has_reason(
            audit_for(&selection, &"a".repeat(64)),
            "inconsistent_dag_test_exposure_exclusions"
        ));
        assert!(has_reason(
            audit_for(&selection, &"c".repeat(64)),
            "inconsistent_dag_negative_control_variable"
        ));
        assert_eq!(selection.selected[0].negative_control_variable, "cal");
        assert!(selection.selected[0].test_exposure_exclusions);
        assert!(selection.caveat.contains("covariables omitidas"));
        assert!(selection.caveat.contains("CPDAG"));
        assert!(selection.caveat.contains("calibración"));
    }

    #[test]
    fn malformed_dag_fingerprint_is_audited_without_stopping_remaining_candidates() {
        let mut malformed = dag("malformed");
        malformed.treatment_parents = vec!["cal".into(), "cal".into()];
        let discovery = discovery(vec![
            hypothesis("a", 5, Some(malformed)),
            hypothesis("b", 4, Some(dag("valid_after_malformed"))),
        ]);

        let (selection, calls) = select_with_v1(&discovery, &[]);

        assert_eq!(calls, 2);
        assert_eq!(selection.all_hypotheses.len(), 2);
        assert_eq!(selection.selected_graph_sha256, vec!["b".repeat(64)]);
        let malformed = audit_for(&selection, &"a".repeat(64));
        assert_eq!(malformed.decision, StructureDecision::Ineligible);
        assert!(malformed.structural_fingerprint.is_none());
        assert!(has_reason(malformed, "structural_dag_audit_failed"));
        assert!(has_reason(malformed, "covariables duplicadas"));
    }

    #[test]
    fn empty_discovery_returns_no_new_without_manual_substitute() {
        let selection = select_without_v1(&discovery(Vec::new()));

        assert_eq!(selection.status, NO_NEW_ADMISSIBLE_STRUCTURES_STATUS);
        assert!(selection.selected.is_empty());
        assert!(selection.selected_graph_sha256.is_empty());
        assert!(selection.all_hypotheses.is_empty());
        assert!(
            selection
                .selection_criterion
                .contains("no hay sustituciones manuales")
        );
    }
}
