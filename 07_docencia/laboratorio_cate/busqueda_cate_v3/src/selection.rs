//! Catálogo sistemático PDAG -> identificación -> DAG -> Z -> hipótesis operativa.
//!
//! No hay selección por estabilidad ni presupuesto de dos estructuras. La
//! exhaustividad está limitada únicamente por las coberturas y truncaciones
//! explícitas de `identification.rs`; nunca se convierten en una afirmación de
//! enumeración completa.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use anyhow::{Result, bail, ensure};
use laboratorio_cate::{config::DagSpec, model::LearnerKind};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    exclusions::ExclusionRegistry,
    identification::{
        DagIdentification, IdentificationSpec, IdentificationStatus, PdagIdentification,
        analyze_pdag,
    },
    runner::ExecutableHypothesis,
    structure::{StructuralHypothesis, StructureDiscovery},
};

pub const SYSTEMATIC_CATALOG_SCHEMA_VERSION: &str = "3.0";
pub const CATALOG_BUILT_STATUS: &str = "catalogo_construido";
pub const CATALOG_TRUNCATED_STATUS: &str = "catalogo_construido_con_truncacion";
pub const EXECUTABLE_STATUS: &str = "ejecutable";
pub const EMPTY_Z_STATUS: &str = "no_ejecutable_z_vacio";
pub const V1_EXCLUDED_STATUS: &str = "no_ejecutable_excluido_v1";

const LEARNERS: [LearnerKind; 2] = [LearnerKind::Ipw, LearnerKind::Dr];
const RIDGE_GRID: [f64; 3] = [0.1, 1.0, 10.0];

const OPERATIONAL_NOTE: &str = "Z es un testigo backdoor explícitamente verificado en cada DAG de origen. adjustment_set, treatment_parents y outcome_parents se fijan todos a Z únicamente como interfaz común de nuisances y features CATE; no afirman que esas variables sean los padres gráficos reales de D o Y. Los padres verdaderos permanecen en DagCatalogEntry y en la identificación del PDAG de origen. negative_control_variable es la variable de calibración y test_exposure_exclusions=true conserva las pruebas de exclusión de exposición; ninguna opción prueba el DAG ni elimina confusión latente.";

const CATALOG_METHOD: &str = "Catálogo exhaustivo sobre todas las entradas StructureDiscovery.candidates, sin filtrar ni ordenar por estabilidad: analyze_pdag para cada PDAG; deduplicación de extensiones DAG por contenido completo conservando todos los orígenes; cada DagIdentification.adjustment_sets explícitamente verificado (Pa(D) y mínimos encontrados) produce un testigo (DAG,Z), deduplicado sin perder tipos, orígenes, cobertura ni truncación. Z=[] queda identificado pero no ejecutable. Todo Z no vacío genera una sola especificación operativa canónica por Z compartida entre DAGs. Cada operacional audita las seis tuplas IPW/DR × ridge [0.1,1,10] contra ExclusionRegistry; cualquier exclusión bloquea toda la estructura operacional. Solo estructuras nuevas con Z no vacío entran en executable. Los identificadores usan SHA-256 completo y toda colisión de contenido es un error, nunca una sobrescritura.";

const CATALOG_CAVEAT: &str = "Catálogo estructural exploratorio: no inventa verdad causal ni demuestra CPDAG, Markov-equivalencia, ausencia de confusores latentes o validez CATE. La confusión latente no modelada puede invalidar cualquier identificación observada. NoIdentificado significa únicamente que no se encontró un ajuste backdoor observado dentro de la búsqueda efectivamente completada; no prueba no identificabilidad causal general. Si la orientación o el ajuste están truncados, los mínimos son solo mínimos entre lo explorado y no se afirma enumeración completa. La estabilidad bootstrap describe muestreo, no probabilidad de verdad del grafo. Los campos treatment_parents/outcome_parents de una hipótesis operativa son una interfaz de nuisances/features CATE, no los padres causales reales; estos últimos se conservan por separado en DagCatalogEntry. executable significa nuevo frente a v1 y dotado de Z no vacío verificado, no confirmación, robustez ni autorización de producción.";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SystematicCatalog {
    pub schema_version: String,
    pub status: String,
    pub method: String,
    pub pdags: Vec<PdagCatalogEntry>,
    pub dags: Vec<DagCatalogEntry>,
    pub witnesses: Vec<AdjustmentWitness>,
    pub operational_hypotheses: Vec<OperationalHypothesis>,
    pub executable: Vec<ExecutableHypothesis>,
    pub summary: CatalogSummary,
    pub caveat: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PdagCatalogEntry {
    /// Identidad SHA-256 completa del contenido gráfico, independiente de estabilidad.
    pub pdag_id: String,
    /// Posición original solo para trazabilidad; nunca para seleccionar o filtrar.
    pub source_index: usize,
    pub structure: StructuralHypothesis,
    pub identification: PdagIdentification,
}

/// Origen completo de una extensión. `source_index` distingue incluso entradas
/// PDAG duplicadas en la entrada; ninguna ocurrencia de origen se sobrescribe.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DagOrigin {
    pub pdag_id: String,
    pub pdag_graph_sha256: String,
    pub pdag_source_index: usize,
    pub extension_index: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DagCatalogEntry {
    pub dag_sha256: String,
    pub variables: Vec<String>,
    pub directed_edges: Vec<String>,
    /// Padres gráficos verdaderos de la extensión, no la interfaz operativa Z.
    pub treatment_parents: Vec<String>,
    /// Padres gráficos verdaderos de la extensión, no la interfaz operativa Z.
    pub outcome_parents: Vec<String>,
    pub origins: Vec<DagOrigin>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WitnessType {
    TreatmentParents,
    Minimal,
    /// Defensa de esquema para un testigo explícito que no venga clasificado
    /// como Pa(D) o mínimo por una futura versión de identificación.
    ExplicitlyVerified,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WitnessOrigin {
    pub dag_origin: DagOrigin,
    pub witness_types: Vec<WitnessType>,
    pub adjustment_search_complete: bool,
    pub minimal_adjustment_sets_complete: bool,
    pub truncated: bool,
    pub truncation_reasons: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdjustmentWitness {
    pub witness_id: String,
    pub dag_sha256: String,
    pub z: Vec<String>,
    /// Vacío únicamente para Z=[], que no tiene DagSpec operativo downstream.
    pub operational_hypothesis_id: String,
    pub execution_status: String,
    pub reasons: Vec<String>,
    pub witness_types: Vec<WitnessType>,
    /// Trazabilidad y cobertura por cada aparición del mismo (DAG,Z).
    pub origins: Vec<WitnessOrigin>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExclusionTupleAudit {
    pub learner: LearnerKind,
    pub second_stage_ridge: f64,
    /// None significa que esa tupla concreta no está excluida; no elimina la
    /// obligación de auditar las otras cinco tuplas de la estructura.
    pub exclusion_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OperationalHypothesis {
    pub hypothesis_id: String,
    /// Especificación operativa: los tres conjuntos de variables son Z por
    /// contrato downstream, no una afirmación sobre padres gráficos reales.
    pub dag: DagSpec,
    pub origin_witness_ids: Vec<String>,
    pub execution_status: String,
    pub reasons: Vec<String>,
    /// Siempre seis entradas, en orden IPW/DR × [0.1,1,10].
    pub exclusion_audit: Vec<ExclusionTupleAudit>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogSummary {
    pub pdag_count: usize,
    pub dag_count: usize,
    pub dag_origin_count: usize,
    pub witness_count: usize,
    pub empty_z_witness_count: usize,
    pub nonempty_z_witness_count: usize,
    pub operational_hypothesis_count: usize,
    pub executable_hypothesis_count: usize,
    pub v1_excluded_operational_hypothesis_count: usize,
    pub audited_exclusion_tuple_count: usize,
    pub excluded_exclusion_tuple_count: usize,
    pub truncated_pdag_count: usize,
    pub truncated_dag_extension_count: usize,
    pub pdag_status_counts: BTreeMap<String, usize>,
    pub dag_extension_status_counts: BTreeMap<String, usize>,
    pub witness_execution_status_counts: BTreeMap<String, usize>,
    pub operational_execution_status_counts: BTreeMap<String, usize>,
    pub all_pdag_orientation_enumeration_complete: bool,
    pub all_emitted_dag_adjustment_searches_complete: bool,
    pub all_extensions_minimal_sets_complete: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct CanonicalPdag {
    variables: Vec<String>,
    directed_edges: Vec<String>,
    undirected_edges: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct CanonicalDag {
    variables: Vec<String>,
    directed_edges: Vec<String>,
    treatment_parents: Vec<String>,
    outcome_parents: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct CanonicalWitness {
    dag_sha256: String,
    z: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct CanonicalOperation {
    adjustment_set: Vec<String>,
    treatment_parents: Vec<String>,
    outcome_parents: Vec<String>,
    negative_control_variable: String,
    test_exposure_exclusions: bool,
}

#[derive(Debug)]
struct WitnessDraft {
    witness_id: String,
    dag_sha256: String,
    z: Vec<String>,
    witness_types: BTreeSet<WitnessType>,
    origins: Vec<WitnessOrigin>,
}

/// Construye el catálogo con el registro v1 real, sin abrir datos ni ejecutar CATE.
pub fn build_catalog(
    discovery: &StructureDiscovery,
    registry: &ExclusionRegistry,
    treatment: &str,
    outcome: &str,
    calibration_variable: &str,
    spec: &IdentificationSpec,
) -> Result<SystematicCatalog> {
    build_catalog_with(
        discovery,
        treatment,
        outcome,
        calibration_variable,
        spec,
        |dag, learner, ridge| registry.exclusion_reason(dag, learner, ridge),
    )
}

/// Núcleo inyectable para pruebas de contenido v1 sin abrir sus artefactos.
/// La envoltura pública de producción siempre delega en `ExclusionRegistry`.
fn build_catalog_with<F>(
    discovery: &StructureDiscovery,
    treatment: &str,
    outcome: &str,
    calibration_variable: &str,
    spec: &IdentificationSpec,
    mut exclusion_reason: F,
) -> Result<SystematicCatalog>
where
    F: FnMut(&DagSpec, LearnerKind, f64) -> Option<String>,
{
    ensure!(
        !calibration_variable.is_empty()
            && calibration_variable.trim() == calibration_variable
            && discovery
                .variables
                .iter()
                .any(|name| name == calibration_variable),
        "calibration_variable debe estar declarada en discovery.variables"
    );
    ensure!(
        calibration_variable != treatment && calibration_variable != outcome,
        "calibration_variable no puede compartir el rol treatment/outcome"
    );

    let mut ordered_pdags: Vec<_> = discovery.candidates.iter().enumerate().collect();
    ordered_pdags.sort_by(|(left_index, left), (right_index, right)| {
        left.graph_sha256
            .cmp(&right.graph_sha256)
            .then_with(|| left.directed_edges.cmp(&right.directed_edges))
            .then_with(|| left.undirected_edges.cmp(&right.undirected_edges))
            .then_with(|| left.orientation_conflicts.cmp(&right.orientation_conflicts))
            .then_with(|| left_index.cmp(right_index))
    });

    let mut pdags = Vec::with_capacity(ordered_pdags.len());
    let mut pdag_identities: BTreeMap<String, CanonicalPdag> = BTreeMap::new();
    let mut dag_identities: BTreeMap<String, CanonicalDag> = BTreeMap::new();
    let mut dag_entries: BTreeMap<String, DagCatalogEntry> = BTreeMap::new();
    let mut witness_drafts: BTreeMap<(String, Vec<String>), WitnessDraft> = BTreeMap::new();
    let mut witness_identities: BTreeMap<String, CanonicalWitness> = BTreeMap::new();

    for (source_index, structure) in ordered_pdags {
        let canonical_pdag = CanonicalPdag {
            variables: discovery.variables.clone(),
            directed_edges: structure.directed_edges.clone(),
            undirected_edges: structure.undirected_edges.clone(),
        };
        let pdag_id = content_id("cate.pdag.v3", &canonical_pdag)?;
        register_id(
            &mut pdag_identities,
            pdag_id.clone(),
            canonical_pdag,
            "PDAG",
        )?;

        let identification = analyze_pdag(
            &discovery.variables,
            &structure.directed_edges,
            &structure.undirected_edges,
            treatment,
            outcome,
            spec,
        )?;

        for (extension_index, extension) in identification.extensions.iter().enumerate() {
            let origin = DagOrigin {
                pdag_id: pdag_id.clone(),
                pdag_graph_sha256: structure.graph_sha256.clone(),
                pdag_source_index: source_index,
                extension_index,
            };
            let canonical_dag = canonical_dag(&identification.variables, extension);
            register_id(
                &mut dag_identities,
                extension.dag_sha256.clone(),
                canonical_dag.clone(),
                "DAG",
            )?;
            let dag_entry = dag_entries
                .entry(extension.dag_sha256.clone())
                .or_insert_with(|| DagCatalogEntry {
                    dag_sha256: extension.dag_sha256.clone(),
                    variables: canonical_dag.variables.clone(),
                    directed_edges: canonical_dag.directed_edges.clone(),
                    treatment_parents: canonical_dag.treatment_parents.clone(),
                    outcome_parents: canonical_dag.outcome_parents.clone(),
                    origins: Vec::new(),
                });
            dag_entry.origins.push(origin.clone());

            collect_extension_witnesses(
                extension,
                origin,
                &mut witness_drafts,
                &mut witness_identities,
            )?;
        }
        pdags.push(PdagCatalogEntry {
            pdag_id,
            source_index,
            structure: structure.clone(),
            identification,
        });
    }

    let mut operational_by_z: BTreeMap<Vec<String>, usize> = BTreeMap::new();
    let mut operational_hypotheses = Vec::new();
    let mut operational_identities: BTreeMap<String, CanonicalOperation> = BTreeMap::new();
    let unique_nonempty_z: BTreeSet<Vec<String>> = witness_drafts
        .values()
        .filter(|witness| !witness.z.is_empty())
        .map(|witness| witness.z.clone())
        .collect();

    for z in unique_nonempty_z {
        let canonical_operation = CanonicalOperation {
            adjustment_set: z.clone(),
            treatment_parents: z.clone(),
            outcome_parents: z.clone(),
            negative_control_variable: calibration_variable.to_string(),
            test_exposure_exclusions: true,
        };
        let hypothesis_id = content_id("cate.operational-hypothesis.v3", &canonical_operation)?;
        register_id(
            &mut operational_identities,
            hypothesis_id.clone(),
            canonical_operation.clone(),
            "hipótesis operativa",
        )?;
        let dag = DagSpec {
            name: hypothesis_id.clone(),
            description: OPERATIONAL_NOTE.into(),
            adjustment_set: canonical_operation.adjustment_set,
            treatment_parents: canonical_operation.treatment_parents,
            outcome_parents: canonical_operation.outcome_parents,
            negative_control_variable: canonical_operation.negative_control_variable,
            test_exposure_exclusions: canonical_operation.test_exposure_exclusions,
        };

        // Nunca se hace short-circuit: una estructura completa queda bloqueada
        // si cualquiera de las seis tuplas aplica, pero las seis se conservan.
        let mut exclusion_audit = Vec::with_capacity(6);
        let mut reasons = Vec::new();
        for learner in LEARNERS {
            for ridge in RIDGE_GRID {
                let tuple_reason = exclusion_reason(&dag, learner, ridge);
                if let Some(reason) = &tuple_reason {
                    reasons.push(format!(
                        "exclusion_registry[learner={},ridge={ridge}]: {reason}",
                        learner_name(learner)
                    ));
                }
                exclusion_audit.push(ExclusionTupleAudit {
                    learner,
                    second_stage_ridge: ridge,
                    exclusion_reason: tuple_reason,
                });
            }
        }
        normalize(&mut reasons);
        let execution_status = if reasons.is_empty() {
            reasons.push(
                "Z no vacío explícitamente verificado y seis tuplas IPW/DR×ridge sin exclusiones v1"
                    .into(),
            );
            EXECUTABLE_STATUS
        } else {
            V1_EXCLUDED_STATUS
        };
        let index = operational_hypotheses.len();
        operational_by_z.insert(z, index);
        operational_hypotheses.push(OperationalHypothesis {
            hypothesis_id,
            dag,
            origin_witness_ids: Vec::new(),
            execution_status: execution_status.into(),
            reasons,
            exclusion_audit,
        });
    }

    let mut witnesses = Vec::with_capacity(witness_drafts.len());
    for draft in witness_drafts.into_values() {
        let (operational_hypothesis_id, execution_status, reasons) = if draft.z.is_empty() {
            (
                String::new(),
                EMPTY_Z_STATUS.into(),
                vec![
                    "Z=[] está identificado por verificación backdoor explícita; no es NoIdentificado"
                        .into(),
                    "El runner requiere covariables para nuisances/features; no se crea hipótesis operativa ni entrada executable para Z vacío"
                        .into(),
                ],
            )
        } else {
            let operational = &mut operational_hypotheses[operational_by_z[&draft.z]];
            operational
                .origin_witness_ids
                .push(draft.witness_id.clone());
            (
                operational.hypothesis_id.clone(),
                operational.execution_status.clone(),
                operational.reasons.clone(),
            )
        };
        let mut origins = draft.origins;
        normalize(&mut origins);
        let witness_types = draft.witness_types.into_iter().collect();
        witnesses.push(AdjustmentWitness {
            witness_id: draft.witness_id,
            dag_sha256: draft.dag_sha256,
            z: draft.z,
            operational_hypothesis_id,
            execution_status,
            reasons,
            witness_types,
            origins,
        });
    }
    witnesses.sort_by(|left, right| left.witness_id.cmp(&right.witness_id));

    for operational in &mut operational_hypotheses {
        normalize(&mut operational.origin_witness_ids);
    }
    operational_hypotheses.sort_by(|left, right| left.hypothesis_id.cmp(&right.hypothesis_id));

    let executable: Vec<_> = operational_hypotheses
        .iter()
        .filter(|operational| operational.execution_status == EXECUTABLE_STATUS)
        .map(|operational| ExecutableHypothesis {
            hypothesis_id: operational.hypothesis_id.clone(),
            dag: operational.dag.clone(),
            identification_status: IdentificationStatus::Identificado,
            operational_note: OPERATIONAL_NOTE.into(),
        })
        .collect();
    let mut dags: Vec<_> = dag_entries.into_values().collect();
    for dag in &mut dags {
        normalize(&mut dag.origins);
    }
    dags.sort_by(|left, right| left.dag_sha256.cmp(&right.dag_sha256));

    let status = if pdags.iter().any(|pdag| pdag.identification.truncated) {
        CATALOG_TRUNCATED_STATUS
    } else {
        CATALOG_BUILT_STATUS
    };
    let summary = summarize(
        &pdags,
        &dags,
        &witnesses,
        &operational_hypotheses,
        &executable,
    );

    Ok(SystematicCatalog {
        schema_version: SYSTEMATIC_CATALOG_SCHEMA_VERSION.into(),
        status: status.into(),
        method: CATALOG_METHOD.into(),
        pdags,
        dags,
        witnesses,
        operational_hypotheses,
        executable,
        summary,
        caveat: CATALOG_CAVEAT.into(),
    })
}

fn collect_extension_witnesses(
    extension: &DagIdentification,
    dag_origin: DagOrigin,
    drafts: &mut BTreeMap<(String, Vec<String>), WitnessDraft>,
    identities: &mut BTreeMap<String, CanonicalWitness>,
) -> Result<()> {
    let parent_z = extension
        .treatment_parent_adjustment_verified
        .then(|| canonical_variables(&extension.treatment_parent_adjustment_set))
        .transpose()?;
    let minimal_z: BTreeSet<Vec<String>> = extension
        .minimal_adjustment_sets
        .iter()
        .map(|z| canonical_variables(z))
        .collect::<Result<_>>()?;

    for raw_z in &extension.adjustment_sets {
        let z = canonical_variables(raw_z)?;
        let mut witness_types = BTreeSet::new();
        if parent_z.as_ref() == Some(&z) {
            witness_types.insert(WitnessType::TreatmentParents);
        }
        if minimal_z.contains(&z) {
            witness_types.insert(WitnessType::Minimal);
        }
        if witness_types.is_empty() {
            witness_types.insert(WitnessType::ExplicitlyVerified);
        }
        let key = (extension.dag_sha256.clone(), z.clone());
        let canonical_witness = CanonicalWitness {
            dag_sha256: extension.dag_sha256.clone(),
            z: z.clone(),
        };
        let witness_id = content_id("cate.adjustment-witness.v3", &canonical_witness)?;
        let draft = drafts.entry(key).or_insert_with(|| WitnessDraft {
            witness_id: witness_id.clone(),
            dag_sha256: extension.dag_sha256.clone(),
            z: z.clone(),
            witness_types: BTreeSet::new(),
            origins: Vec::new(),
        });
        ensure!(
            draft.witness_id == witness_id,
            "colisión de índice canónico para testigo {}",
            witness_id
        );
        register_id(
            identities,
            witness_id,
            canonical_witness,
            "testigo de ajuste",
        )?;
        let mut origin_types = witness_types.clone();
        draft.witness_types.extend(witness_types);
        let origin = WitnessOrigin {
            dag_origin: dag_origin.clone(),
            witness_types: origin_types.iter().copied().collect(),
            adjustment_search_complete: extension.adjustment_search_complete,
            minimal_adjustment_sets_complete: extension.minimal_adjustment_sets_complete,
            truncated: extension.truncated,
            truncation_reasons: extension.truncation_reasons.clone(),
        };
        origin_types.clear();
        if let Some(existing) = draft
            .origins
            .iter_mut()
            .find(|existing| existing.dag_origin == dag_origin)
        {
            // Conserva cobertura estática y fusiona tipos de testigo sin perder
            // ninguna razón si una entrada repite exactamente el mismo origen.
            existing.witness_types.extend(origin.witness_types);
            normalize(&mut existing.witness_types);
            existing
                .truncation_reasons
                .extend(origin.truncation_reasons);
            normalize(&mut existing.truncation_reasons);
            existing.adjustment_search_complete &= origin.adjustment_search_complete;
            existing.minimal_adjustment_sets_complete &= origin.minimal_adjustment_sets_complete;
            existing.truncated |= origin.truncated;
        } else {
            draft.origins.push(origin);
        }
    }
    Ok(())
}

fn canonical_dag(variables: &[String], extension: &DagIdentification) -> CanonicalDag {
    CanonicalDag {
        variables: variables.to_vec(),
        directed_edges: extension.directed_edges.clone(),
        treatment_parents: extension.treatment_parents.clone(),
        outcome_parents: extension.outcome_parents.clone(),
    }
}

fn canonical_variables(values: &[String]) -> Result<Vec<String>> {
    let unique: BTreeSet<_> = values.iter().cloned().collect();
    ensure!(
        unique.len() == values.len(),
        "un testigo Z contiene variables duplicadas"
    );
    ensure!(
        unique
            .iter()
            .all(|name| !name.is_empty() && name.trim() == name),
        "un testigo Z contiene nombres vacíos o con espacios extremos"
    );
    Ok(unique.into_iter().collect())
}

fn register_id<T: PartialEq>(
    identities: &mut BTreeMap<String, T>,
    id: String,
    content: T,
    kind: &str,
) -> Result<()> {
    if let Some(previous) = identities.get(&id) {
        if previous != &content {
            bail!("colisión SHA-256 de {kind}: id={id}; se detiene en lugar de sobrescribir");
        }
        return Ok(());
    }
    identities.insert(id, content);
    Ok(())
}

fn content_id<T: Serialize>(domain: &str, content: &T) -> Result<String> {
    let canonical = serde_json::to_vec(&(domain, content))?;
    let digest = Sha256::digest(canonical);
    let mut hexadecimal = String::with_capacity(64);
    for byte in digest {
        write!(&mut hexadecimal, "{byte:02x}").expect("escritura en String no falla");
    }
    Ok(hexadecimal)
}

fn learner_name(learner: LearnerKind) -> &'static str {
    match learner {
        LearnerKind::Ipw => "ipw",
        LearnerKind::Dr => "dr",
    }
}

fn identification_status_name(status: IdentificationStatus) -> &'static str {
    match status {
        IdentificationStatus::Identificado => "identificado",
        IdentificationStatus::NoIdentificado => "no_identificado",
        IdentificationStatus::Indeterminado => "indeterminado",
        IdentificationStatus::NoEjecutable => "no_ejecutable",
    }
}

fn increment(counts: &mut BTreeMap<String, usize>, key: impl Into<String>) {
    *counts.entry(key.into()).or_insert(0) += 1;
}

fn summarize(
    pdags: &[PdagCatalogEntry],
    dags: &[DagCatalogEntry],
    witnesses: &[AdjustmentWitness],
    operational_hypotheses: &[OperationalHypothesis],
    executable: &[ExecutableHypothesis],
) -> CatalogSummary {
    let mut summary = CatalogSummary {
        pdag_count: pdags.len(),
        dag_count: dags.len(),
        dag_origin_count: dags.iter().map(|dag| dag.origins.len()).sum(),
        witness_count: witnesses.len(),
        empty_z_witness_count: witnesses
            .iter()
            .filter(|witness| witness.z.is_empty())
            .count(),
        nonempty_z_witness_count: witnesses
            .iter()
            .filter(|witness| !witness.z.is_empty())
            .count(),
        operational_hypothesis_count: operational_hypotheses.len(),
        executable_hypothesis_count: executable.len(),
        v1_excluded_operational_hypothesis_count: operational_hypotheses
            .iter()
            .filter(|hypothesis| hypothesis.execution_status == V1_EXCLUDED_STATUS)
            .count(),
        audited_exclusion_tuple_count: operational_hypotheses
            .iter()
            .map(|hypothesis| hypothesis.exclusion_audit.len())
            .sum(),
        excluded_exclusion_tuple_count: operational_hypotheses
            .iter()
            .flat_map(|hypothesis| &hypothesis.exclusion_audit)
            .filter(|audit| audit.exclusion_reason.is_some())
            .count(),
        truncated_pdag_count: pdags
            .iter()
            .filter(|pdag| pdag.identification.truncated)
            .count(),
        truncated_dag_extension_count: pdags
            .iter()
            .flat_map(|pdag| &pdag.identification.extensions)
            .filter(|dag| dag.truncated)
            .count(),
        pdag_status_counts: BTreeMap::new(),
        dag_extension_status_counts: BTreeMap::new(),
        witness_execution_status_counts: BTreeMap::new(),
        operational_execution_status_counts: BTreeMap::new(),
        all_pdag_orientation_enumeration_complete: !pdags.is_empty()
            && pdags.iter().all(|pdag| {
                pdag.identification
                    .coverage
                    .orientation_enumeration_complete
            }),
        all_emitted_dag_adjustment_searches_complete: !pdags.is_empty()
            && pdags.iter().all(|pdag| {
                pdag.identification
                    .coverage
                    .emitted_dags_adjustment_search_complete
            }),
        all_extensions_minimal_sets_complete: !pdags.is_empty()
            && pdags.iter().all(|pdag| {
                pdag.identification
                    .coverage
                    .all_extensions_minimal_sets_complete
            }),
    };
    for pdag in pdags {
        increment(
            &mut summary.pdag_status_counts,
            identification_status_name(pdag.identification.status),
        );
        for dag in &pdag.identification.extensions {
            increment(
                &mut summary.dag_extension_status_counts,
                identification_status_name(dag.status),
            );
        }
    }
    for witness in witnesses {
        increment(
            &mut summary.witness_execution_status_counts,
            witness.execution_status.clone(),
        );
    }
    for operational in operational_hypotheses {
        increment(
            &mut summary.operational_execution_status_counts,
            operational.execution_status.clone(),
        );
    }
    summary
}

fn normalize<T: Ord>(values: &mut Vec<T>) {
    values.sort();
    values.dedup();
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;
    use crate::{
        exclusions::structure_fingerprint,
        structure::{StructureOccurrence, StructureRunSummary},
    };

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

    fn structure(
        hash: char,
        directed: &[&str],
        undirected: &[&str],
        stability_count: usize,
    ) -> StructuralHypothesis {
        let occurrences = (0..stability_count)
            .map(|replicate| StructureOccurrence {
                config_index: 0,
                alpha: 0.05,
                max_conditioning_set: 2,
                replicate,
                seed: 1_000 + replicate as u64,
            })
            .collect();
        StructuralHypothesis {
            graph_sha256: hash.to_string().repeat(64),
            occurrences,
            stability_count,
            stability_fraction: stability_count as f64 / 10.0,
            directed_edges: strings(directed),
            undirected_edges: strings(undirected),
            orientation_conflicts: Vec::new(),
        }
    }

    fn discovery(candidates: Vec<StructuralHypothesis>) -> StructureDiscovery {
        StructureDiscovery {
            schema_version: "3.0".into(),
            data_scope: "synthetic_graphs_only".into(),
            method: "synthetic".into(),
            variables: strings(&["a", "b", "cal", "outcome", "treatment", "x"]),
            bootstrap_replicates_per_configuration: 10,
            attempted_analyses: 10,
            completed_analyses: 10,
            seed: 7,
            runs: Vec::<StructureRunSummary>::new(),
            replicate_trace: Vec::new(),
            candidates,
            interpretation: "solo tests estructurales sintéticos".into(),
        }
    }

    fn build_without_exclusions<F>(
        discovery: &StructureDiscovery,
        spec: &IdentificationSpec,
        mut exclusion: F,
    ) -> SystematicCatalog
    where
        F: FnMut(&DagSpec, LearnerKind, f64) -> Option<String>,
    {
        build_catalog_with(
            discovery,
            "treatment",
            "outcome",
            "cal",
            spec,
            |dag, learner, ridge| exclusion(dag, learner, ridge),
        )
        .unwrap()
    }

    fn empty_graph(hash: char, stability: usize) -> StructuralHypothesis {
        structure(hash, &[], &[], stability)
    }

    fn chain_graph(hash: char, undirected: bool) -> StructuralHypothesis {
        let fixed = ["a->treatment", "b->outcome", "treatment->outcome"];
        if undirected {
            structure(hash, &fixed, &["a--b"], 2)
        } else {
            let mut directed = fixed.to_vec();
            directed.push("a->b");
            structure(hash, &directed, &[], 2)
        }
    }

    fn operational_for_z<'a>(
        catalog: &'a SystematicCatalog,
        z: &[&str],
    ) -> &'a OperationalHypothesis {
        catalog
            .operational_hypotheses
            .iter()
            .find(|hypothesis| hypothesis.dag.adjustment_set == strings(z))
            .unwrap()
    }

    #[test]
    fn z_vacio_es_identificado_pero_no_ejecutable() {
        let catalog =
            build_without_exclusions(&discovery(vec![empty_graph('a', 1)]), &spec(), |_, _, _| {
                None
            });

        assert_eq!(catalog.witnesses.len(), 1);
        let witness = &catalog.witnesses[0];
        assert!(witness.z.is_empty());
        assert_eq!(witness.execution_status, EMPTY_Z_STATUS);
        assert!(witness.operational_hypothesis_id.is_empty());
        assert!(witness.witness_types.contains(&WitnessType::Minimal));
        assert_eq!(
            catalog.pdags[0].identification.status,
            IdentificationStatus::Identificado
        );
        assert!(catalog.operational_hypotheses.is_empty());
        assert!(catalog.executable.is_empty());
        assert_eq!(catalog.summary.empty_z_witness_count, 1);
        assert_eq!(catalog.summary.audited_exclusion_tuple_count, 0);
        assert!(catalog.caveat.contains("confusión latente no modelada"));
        assert!(catalog.caveat.contains("NoIdentificado"));
        assert!(catalog.caveat.contains("backdoor observado"));
    }

    #[test]
    fn minimo_no_vacio_admite_z_que_no_contiene_todos_los_padres() {
        let catalog = build_without_exclusions(
            &discovery(vec![chain_graph('a', false)]),
            &spec(),
            |_, _, _| None,
        );

        assert_eq!(catalog.dags.len(), 1);
        let dag = &catalog.dags[0];
        assert_eq!(dag.treatment_parents, strings(&["a"]));
        assert_eq!(dag.outcome_parents, strings(&["b", "treatment"]));
        let alternative = operational_for_z(&catalog, &["b"]);
        assert!(!alternative.dag.adjustment_set.contains(&"a".into()));
        assert_eq!(alternative.dag.treatment_parents, strings(&["b"]));
        assert_eq!(alternative.dag.outcome_parents, strings(&["b"]));
        assert_eq!(alternative.dag.negative_control_variable, "cal");
        assert!(alternative.dag.test_exposure_exclusions);
        assert_eq!(alternative.execution_status, EXECUTABLE_STATUS);
        assert!(alternative.dag.description.contains("no afirman"));
        assert_eq!(
            catalog.executable.len(),
            2,
            "Z={{a}} y Z={{b}} son admisibles"
        );
        assert!(catalog.executable.iter().all(|hypothesis| {
            hypothesis.identification_status == IdentificationStatus::Identificado
                && hypothesis.operational_note.contains("interfaz común")
        }));
        assert!(catalog.witnesses.iter().any(|witness| {
            witness.z == strings(&["b"]) && witness.witness_types.contains(&WitnessType::Minimal)
        }));
    }

    #[test]
    fn misma_z_entre_dags_comparte_operacional_y_conserva_todos_los_origenes() {
        // La extensión a->b del PDAG parcial reproduce el DAG fijo; además
        // aparece b->a. Hay dos DAGs únicos y tres orígenes PDAG/extensión.
        let catalog = build_without_exclusions(
            &discovery(vec![chain_graph('b', false), chain_graph('a', true)]),
            &spec(),
            |_, _, _| None,
        );

        assert_eq!(catalog.pdags.len(), 2);
        assert_eq!(catalog.dags.len(), 2);
        assert_eq!(catalog.summary.dag_origin_count, 3);
        assert_eq!(catalog.witnesses.len(), 4);
        assert_eq!(catalog.operational_hypotheses.len(), 2);
        assert_eq!(catalog.executable.len(), 2);
        for z in [&["a"][..], &["b"][..]] {
            let operational = operational_for_z(&catalog, z);
            assert_eq!(operational.origin_witness_ids.len(), 2);
            assert_eq!(
                operational
                    .origin_witness_ids
                    .iter()
                    .collect::<BTreeSet<_>>()
                    .len(),
                2
            );
        }
        assert_eq!(
            catalog.pdags[0].structure.graph_sha256,
            "a".repeat(64),
            "el orden depende del hash, no de estabilidad"
        );
        assert!(catalog.dags.iter().any(|dag| dag.origins.len() == 2));
    }

    #[test]
    fn exclusion_v1_por_contenido_bloquea_estructura_y_audita_las_seis_tuplas() {
        let confounder = structure(
            'c',
            &["x->treatment", "x->outcome", "treatment->outcome"],
            &[],
            1,
        );
        let mut blocked_dag = DagSpec {
            name: "nombre_v1_irrelevante".into(),
            description: "el contenido, no el nombre, define la exclusión".into(),
            adjustment_set: strings(&["x"]),
            treatment_parents: strings(&["x"]),
            outcome_parents: strings(&["x"]),
            negative_control_variable: "cal".into(),
            test_exposure_exclusions: true,
        };
        blocked_dag.name = "otro_nombre_cosa_mético".into();
        let blocked_fingerprint = structure_fingerprint(&blocked_dag).unwrap();
        let calls = Cell::new(0usize);
        let discovery = discovery(vec![
            empty_graph('a', 1),
            confounder,
            chain_graph('b', false),
        ]);
        let catalog = build_without_exclusions(&discovery, &spec(), |dag, _, _| {
            calls.set(calls.get() + 1);
            (structure_fingerprint(dag).unwrap() == blocked_fingerprint)
                .then(|| "estructura completa ya explorada en v1".into())
        });

        assert_eq!(calls.get(), 18, "tres Z no vacías × seis tuplas");
        let blocked = operational_for_z(&catalog, &["x"]);
        assert_eq!(blocked.execution_status, V1_EXCLUDED_STATUS);
        assert_eq!(blocked.exclusion_audit.len(), 6);
        assert!(
            blocked
                .exclusion_audit
                .iter()
                .all(|audit| audit.exclusion_reason.is_some())
        );
        assert_eq!(blocked.reasons.len(), 6);
        assert!(catalog.witnesses.iter().any(|witness| {
            witness.z == strings(&["x"]) && witness.execution_status == V1_EXCLUDED_STATUS
        }));
        assert_eq!(catalog.executable.len(), 2);
        assert!(
            catalog
                .executable
                .iter()
                .all(|hypothesis| hypothesis.dag.adjustment_set != strings(&["x"]))
        );
        assert_eq!(catalog.summary.audited_exclusion_tuple_count, 18);
        assert_eq!(catalog.summary.excluded_exclusion_tuple_count, 6);
        assert_eq!(catalog.summary.v1_excluded_operational_hypothesis_count, 1);
    }

    #[test]
    fn truncacion_conserva_testigo_y_cobertura_sin_afirmar_exhaustividad() {
        let mut budget = spec();
        budget.max_dags_per_pdag = 1;
        let catalog = build_without_exclusions(
            &discovery(vec![chain_graph('a', true)]),
            &budget,
            |_, _, _| None,
        );

        let identification = &catalog.pdags[0].identification;
        assert!(identification.truncated);
        assert!(!identification.coverage.orientation_enumeration_complete);
        assert!(!identification.coverage.all_extensions_minimal_sets_complete);
        assert_eq!(identification.extensions.len(), 1);
        assert_eq!(catalog.status, CATALOG_TRUNCATED_STATUS);
        assert_eq!(catalog.summary.truncated_pdag_count, 1);
        assert!(!catalog.summary.all_extensions_minimal_sets_complete);
        assert_eq!(
            catalog.witnesses.len(),
            2,
            "Pa(D) y el mínimo alternativo se conservan en la extensión emitida"
        );
        assert_eq!(catalog.executable.len(), 2);
        assert!(
            catalog
                .witnesses
                .iter()
                .flat_map(|witness| &witness.origins)
                .any(|origin| {
                    origin.truncated == identification.extensions[0].truncated
                        && origin.minimal_adjustment_sets_complete
                })
        );
        assert!(catalog.caveat.contains("no se afirma enumeración completa"));
    }

    #[test]
    fn todos_los_pdags_se_analiza_sin_filtro_de_estabilidad_y_conservan_diagnosticos() {
        let mut conflicted = empty_graph('c', 1);
        conflicted.orientation_conflicts = strings(&["conflicto de orientación sintético"]);
        let candidates = vec![chain_graph('b', false), empty_graph('a', 1), conflicted];
        let catalog = build_without_exclusions(
            &discovery(candidates.into_iter().rev().collect()),
            &spec(),
            |_, _, _| None,
        );

        assert_eq!(catalog.pdags.len(), 3);
        let hashes: Vec<_> = catalog
            .pdags
            .iter()
            .map(|pdag| pdag.structure.graph_sha256.clone())
            .collect();
        assert_eq!(hashes, vec!["a".repeat(64), "b".repeat(64), "c".repeat(64)]);
        assert_eq!(catalog.pdags[2].structure.occurrences.len(), 1);
        assert_eq!(
            catalog.pdags[2].structure.orientation_conflicts,
            strings(&["conflicto de orientación sintético"])
        );
        assert!(
            catalog
                .method
                .contains("sin filtrar ni ordenar por estabilidad")
        );
    }

    #[test]
    fn catalogo_serde_conserva_api_estados_cobertura_y_trazabilidad() {
        let catalog = build_without_exclusions(
            &discovery(vec![empty_graph('a', 1), chain_graph('b', false)]),
            &spec(),
            |_, _, _| None,
        );
        let value = serde_json::to_value(&catalog).unwrap();
        for field in [
            "schema_version",
            "status",
            "method",
            "pdags",
            "dags",
            "witnesses",
            "operational_hypotheses",
            "executable",
            "summary",
            "caveat",
        ] {
            assert!(value.get(field).is_some(), "falta el campo {field}");
        }
        assert!(value["pdags"][0]["structure"]["graph_sha256"].is_string());
        assert!(value["pdags"][0]["identification"]["coverage"].is_object());
        assert!(value["dags"][0]["origins"][0]["pdag_source_index"].is_number());
        assert!(value["witnesses"][0]["origins"][0]["dag_origin"]["pdag_id"].is_string());
        assert!(value["operational_hypotheses"][0]["exclusion_audit"].is_array());
        assert!(value["summary"]["witness_execution_status_counts"].is_object());

        let decoded: SystematicCatalog = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(serde_json::to_value(decoded).unwrap(), value);
    }

    #[test]
    fn colision_de_id_con_contenido_distinto_es_error_no_sobrescritura() {
        let mut identities = BTreeMap::new();
        register_id(
            &mut identities,
            "id".into(),
            CanonicalWitness {
                dag_sha256: "a".into(),
                z: Vec::new(),
            },
            "testigo",
        )
        .unwrap();
        let error = register_id(
            &mut identities,
            "id".into(),
            CanonicalWitness {
                dag_sha256: "b".into(),
                z: Vec::new(),
            },
            "testigo",
        )
        .unwrap_err();
        assert!(error.to_string().contains("colisión"));
        assert_eq!(identities["id"].dag_sha256, "a");
    }
}
