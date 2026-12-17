use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use laboratorio_cate::config::{Config as BaseConfig, DagSpec};
use laboratorio_cate::dataset::{Dataset, sha256_bytes, sha256_file};
use laboratorio_cate::learners::{CandidateSpec, fit_candidate, reference_nuisance};
use laboratorio_cate::model::{LearnerKind, mean};
use laboratorio_cate::robustness::PermutationReport;
use laboratorio_cate::sensitivity::{RosenbaumReport, rosenbaum_nearest_neighbor};
use laboratorio_cate_busqueda_cate_v3::config::Config as V3Config;
use laboratorio_cate_busqueda_cate_v3::runner::{
    CandidateEvaluation, CoreGateEvaluations, ExecutableHypothesis, MetricState, SystematicReport,
};
use laboratorio_cate_busqueda_cate_v3::selection::{DagCatalogEntry, SystematicCatalog};
use laboratorio_cate_busqueda_cate_v3::structure::StructureDiscovery;
use laboratorio_cate_busqueda_cate_v3::train_data::load_train_only;
use rand::SeedableRng;
use rand::seq::SliceRandom;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

const EXPECTED_PROTOCOL_ID: &str = "comparacion_ipw_dml_v1";
const EXPECTED_CANDIDATE_ID: &str = "013c78e42c819c7a5d1d5db39659546cbe90cd3cfa091a754e60b34fc58ae54a__013c78e42c819c7a5d1d5db39659546cbe90cd3cfa091a754e60b34fc58ae54a__dr__ridge_0.1";
const EXPECTED_IPW_CANDIDATE_ID: &str = "013c78e42c819c7a5d1d5db39659546cbe90cd3cfa091a754e60b34fc58ae54a__013c78e42c819c7a5d1d5db39659546cbe90cd3cfa091a754e60b34fc58ae54a__ipw__ridge_0.1";
const EXPECTED_HYPOTHESIS_ID: &str =
    "013c78e42c819c7a5d1d5db39659546cbe90cd3cfa091a754e60b34fc58ae54a";
const EXPECTED_SOURCE_DAG: &str =
    "13c0888a3f22b422ef8e38bbeb1f0c2ff443c14f6e9108401d4fd4747d376035";
const ARTIFACT_NAMES: [&str; 6] = [
    "comparison.md",
    "dr_candidate.json",
    "robustness.json",
    "model_spec.json",
    "source_manifest.json",
    "report.md",
];
const LOCAL_FILES: [&str; 6] = [
    "Cargo.toml",
    "Cargo.lock",
    "README.md",
    "protocol.toml",
    "src/lib.rs",
    "src/main.rs",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Protocol {
    pub schema_version: String,
    pub protocol_id: String,
    pub execution_authorized: bool,
    pub status: String,
    pub promotion: String,
    pub candidate_id: String,
    pub hypothesis_id: String,
    pub source_dag_sha256: String,
    pub learner: String,
    pub second_stage_ridge: f64,
    pub median_repeat: usize,
    pub placebo_repetitions: usize,
    pub alpha: f64,
    pub eligible_all_core_gates: bool,
    pub production_authorized: bool,
    pub holdout_opened: bool,
    pub official_promoted: bool,
    pub negative_control_is_ineligible: bool,
    pub source: SourceSpec,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceSpec {
    pub frozen_config: PathBuf,
    pub systematic_report: PathBuf,
    pub systematic_catalog: PathBuf,
    pub structure_discovery: PathBuf,
    pub manski_result: PathBuf,
    pub ipw_robustness: PathBuf,
    pub sha256: SourceHashes,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceHashes {
    pub frozen_config: String,
    pub systematic_report: String,
    pub systematic_catalog: String,
    pub structure_discovery: String,
    pub manski_result: String,
    pub train: String,
    pub ipw_robustness: String,
}

#[derive(Debug, Clone)]
pub struct LoadedProtocol {
    pub protocol: Protocol,
    pub protocol_path: PathBuf,
    pub package_root: PathBuf,
    pub lab_root: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SourceEntry {
    pub declared_path: String,
    pub resolved_path: String,
    pub sha256: String,
}

#[derive(Debug, Clone)]
struct Provenance {
    base: BaseConfig,
    official_root: PathBuf,
    hypothesis: ExecutableHypothesis,
    candidate: CandidateEvaluation,
    source_dag: DagCatalogEntry,
    manski: ManskiResult,
    ipw_reference: RobustnessRecord,
    sources: BTreeMap<String, SourceEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManskiResult {
    pub schema_version: String,
    pub status: String,
    pub candidate_id: String,
    pub source_dag_sha256: String,
    pub input: String,
    pub input_sha256: String,
    pub method: String,
    pub n: usize,
    pub n_treated: usize,
    pub p_treated: f64,
    pub mean_y_d1: f64,
    pub mean_y_d0: f64,
    pub support_y: [f64; 2],
    pub support_source: String,
    pub e_y1: [f64; 2],
    pub e_y0: [f64; 2],
    pub ate: [f64; 2],
    pub width: f64,
    pub includes_zero: bool,
    pub point_identified: bool,
    pub uses_candidate_model: bool,
    pub changes_previous_gates: bool,
    pub holdout_opened: bool,
    pub cate_bound: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChampionRecord {
    pub schema_version: String,
    pub protocol_id: String,
    pub status: String,
    pub promotion: String,
    pub candidate_id: String,
    pub hypothesis_id: String,
    pub source_dag_sha256: String,
    pub spec: CandidateSpec,
    pub median_repeat: usize,
    pub median_seed: u64,
    pub core_gates: CoreGateEvaluations,
    pub core_gate_pass_count: usize,
    pub passes_all_core_gates: bool,
    pub eligible_all_core_gates: bool,
    pub production_authorized: bool,
    pub holdout_opened: bool,
    pub official_promoted: bool,
    pub robustness_role: String,
    pub upstream_validation_was_adaptive: bool,
    pub independent_confirmation: bool,
    pub interpretation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RobustnessRecord {
    pub schema_version: String,
    pub protocol_id: String,
    pub candidate_id: String,
    pub status: String,
    pub alpha: f64,
    pub median_repeat: usize,
    pub candidate_seed: u64,
    pub rosenbaum_reference_seed: u64,
    pub reference_dr_ate: f64,
    pub manski: ManskiResult,
    pub rosenbaum: RosenbaumReport,
    pub treatment_assignment_placebo: PermutationReport,
    pub negative_control_outcome_placebo: PermutationReport,
    pub negative_control_is_ineligible: bool,
    pub diagnostics_change_core_gates: bool,
    pub holdout_opened: bool,
    pub interpretation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PredictionSummary {
    pub n: usize,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub sample_sd: f64,
    pub sha256_f64_le: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FitConfiguration {
    pub folds: usize,
    pub propensity_l2: f64,
    pub outcome_ridge: f64,
    pub probability_clip: [f64; 2],
    pub base_seed: u64,
    pub median_repeat: usize,
    pub candidate_seed: u64,
    pub second_stage_ridge: f64,
    pub deterministic_refit: String,
    pub serialized_model_coefficients: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSpecRecord {
    pub schema_version: String,
    pub candidate_id: String,
    pub hypothesis: ExecutableHypothesis,
    pub source_graph: DagCatalogEntry,
    pub fitted_spec: CandidateSpec,
    pub feature_names: Vec<String>,
    pub fit_configuration: FitConfiguration,
    pub train_prediction_summary: PredictionSummary,
    pub interpretation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DataProvenance {
    pub split: String,
    pub path: String,
    pub declarations_sha256: String,
    pub n_rows: usize,
    pub n_treated: usize,
    pub sha256: String,
    pub validation_read_by_this_package: bool,
    pub test_read_by_this_package: bool,
    pub counterfactuals_read_by_this_package: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceManifest {
    pub schema_version: String,
    pub protocol_id: String,
    pub package_root: String,
    pub official_root: String,
    pub official_writes: bool,
    pub data: DataProvenance,
    pub sources: BTreeMap<String, SourceEntry>,
    pub package_files: BTreeMap<String, String>,
}

#[derive(Debug, Clone)]
struct GeneratedArtifacts {
    robustness: RobustnessRecord,
    files: BTreeMap<String, Vec<u8>>,
}

pub fn load_protocol(path: &Path) -> Result<LoadedProtocol> {
    let protocol_path = path
        .canonicalize()
        .with_context(|| format!("canonicalizando {}", path.display()))?;
    ensure!(
        protocol_path.file_name().and_then(|name| name.to_str()) == Some("protocol.toml"),
        "el protocolo debe llamarse protocol.toml"
    );
    let package_root = protocol_path
        .parent()
        .context("protocolo sin paquete padre")?
        .canonicalize()
        .context("canonicalizando paquete")?;
    ensure!(
        package_root.file_name().and_then(|name| name.to_str()) == Some(EXPECTED_PROTOCOL_ID),
        "el paquete debe ser {EXPECTED_PROTOCOL_ID}"
    );
    let lab_root = package_root
        .parent()
        .context("paquete sin laboratorio padre")?
        .canonicalize()
        .context("canonicalizando laboratorio")?;
    ensure!(
        lab_root.file_name().and_then(|name| name.to_str()) == Some("laboratorio_cate"),
        "el paquete debe estar directamente bajo laboratorio_cate"
    );
    let protocol: Protocol = toml::from_str(
        &fs::read_to_string(&protocol_path)
            .with_context(|| format!("leyendo {}", protocol_path.display()))?,
    )
    .context("parseando protocol.toml con esquema estricto")?;
    validate_protocol_values(&protocol)?;
    Ok(LoadedProtocol {
        protocol,
        protocol_path,
        package_root,
        lab_root,
    })
}

fn validate_protocol_values(protocol: &Protocol) -> Result<()> {
    ensure!(
        protocol.schema_version == "1.0",
        "schema_version debe ser 1.0"
    );
    ensure!(
        protocol.protocol_id == EXPECTED_PROTOCOL_ID,
        "protocol_id inesperado"
    );
    ensure!(
        protocol.status == "paired_experimental_comparison",
        "status inseguro"
    );
    ensure!(
        protocol.promotion == "none_same_dag_no_reselection",
        "promotion debe bloquear toda promoción y reselección"
    );
    ensure!(
        protocol.candidate_id == EXPECTED_CANDIDATE_ID
            && protocol.hypothesis_id == EXPECTED_HYPOTHESIS_ID
            && protocol.source_dag_sha256 == EXPECTED_SOURCE_DAG,
        "el candidato, hipótesis o DAG difieren del protocolo congelado"
    );
    ensure!(
        protocol.learner == "dr"
            && protocol.second_stage_ridge == 0.1
            && protocol.median_repeat == 1
            && protocol.placebo_repetitions == 20
            && protocol.alpha == 0.05,
        "learner, ridge, repetición, placebos o alpha difieren del protocolo"
    );
    ensure!(
        !protocol.eligible_all_core_gates
            && !protocol.production_authorized
            && !protocol.holdout_opened
            && !protocol.official_promoted
            && !protocol.negative_control_is_ineligible,
        "los estados obligatorios de no elegibilidad/no promoción fueron alterados"
    );
    Ok(())
}

pub fn validate_protocol_and_sources(loaded: &LoadedProtocol) -> Result<()> {
    let provenance = load_provenance(loaded)?;
    let repeat = provenance
        .candidate
        .repeats
        .iter()
        .find(|repeat| repeat.repeat == loaded.protocol.median_repeat)
        .context("falta la repetición mediana congelada")?;
    ensure!(
        repeat.seed == candidate_seed(provenance.base.base_seed, loaded.protocol.median_repeat),
        "semilla mediana distinta de la fijada en v3"
    );
    package_file_hashes(&loaded.package_root)?;
    Ok(())
}

pub fn generate(loaded: &LoadedProtocol, output: &Path) -> Result<()> {
    // Esta puerta precede a toda lectura de train o ajuste experimental.
    ensure!(
        loaded.protocol.execution_authorized,
        "execution_authorized=false: generación rechazada antes de leer datos experimentales"
    );
    let output = resolve_output_dir(output, &loaded.package_root)?;
    let provenance = load_provenance(loaded)?;
    let generated = compute_artifacts(loaded, &provenance)?;
    write_artifacts(&generated.files, &loaded.package_root, &output)?;
    println!(
        "comparación DR/AIPW generada en {}; Rosenbaum p(Gamma=1)={}, Gamma crítico={:?}; SMD y DR/baseline=no_pasa; producción=false",
        output.display(),
        generated.robustness.rosenbaum.gamma_at_one_p_upper,
        generated.robustness.rosenbaum.gamma_critical_alpha_0_05
    );
    Ok(())
}

fn compute_artifacts(
    loaded: &LoadedProtocol,
    provenance: &Provenance,
) -> Result<GeneratedArtifacts> {
    let protocol = &loaded.protocol;
    let train = load_train_only(
        &provenance.official_root,
        &provenance.base.scenario,
        &provenance.base.treatment,
        &provenance.base.outcome,
        &provenance.base.all_covariates,
    )?;
    ensure!(
        train.input.sha256 == protocol.source.sha256.train
            && train.input.n_rows == 448
            && train
                .dataset
                .column(&provenance.base.treatment)?
                .iter()
                .sum::<f64>()
                == 191.0,
        "train no coincide con n, tratados o SHA-256 congelados"
    );
    ensure!(
        provenance.manski.input_sha256 == train.input.sha256
            && provenance.manski.n == train.dataset.n()
            && provenance.manski.n_treated == 191,
        "Manski no corresponde al train congelado"
    );

    let seed = candidate_seed(provenance.base.base_seed, protocol.median_repeat);
    let fitted = fit_candidate(
        &train.dataset,
        &provenance.hypothesis.dag,
        LearnerKind::Dr,
        protocol.second_stage_ridge,
        &provenance.base,
        seed,
    )?;
    ensure!(
        fitted.spec == provenance.candidate.spec && fitted.seed == seed,
        "el ajuste no reproduce la especificación congelada"
    );
    let train_predictions = fitted.predict(&train.dataset)?;
    let observed_effect = mean(&train_predictions)?;
    let prediction_summary = prediction_summary(&train_predictions)?;

    let rosenbaum_seed = provenance.base.base_seed + 77_777;
    let reference = reference_nuisance(&train.dataset, &provenance.base, rosenbaum_seed)?;
    let clipped = reference
        .propensity_raw
        .iter()
        .map(|score| {
            score.clamp(
                provenance.base.probability_clip[0],
                provenance.base.probability_clip[1],
            )
        })
        .collect::<Vec<_>>();
    let rosenbaum = rosenbaum_nearest_neighbor(
        train.dataset.column(&provenance.base.outcome)?,
        train.dataset.column(&provenance.base.treatment)?,
        &clipped,
    )?;
    let assignment = assignment_placebo(
        &train.dataset,
        &provenance.base,
        &provenance.hypothesis.dag,
        seed,
        observed_effect,
        protocol.alpha,
    )?;
    let negative_control = outcome_placebo(
        &train.dataset,
        &provenance.base,
        &provenance.hypothesis.dag,
        seed,
        protocol.alpha,
    )?;

    let champion = ChampionRecord {
        schema_version: "1.0".into(),
        protocol_id: protocol.protocol_id.clone(),
        status: protocol.status.clone(),
        promotion: protocol.promotion.clone(),
        candidate_id: protocol.candidate_id.clone(),
        hypothesis_id: protocol.hypothesis_id.clone(),
        source_dag_sha256: protocol.source_dag_sha256.clone(),
        spec: provenance.candidate.spec.clone(),
        median_repeat: protocol.median_repeat,
        median_seed: seed,
        core_gates: provenance.candidate.gates.clone(),
        core_gate_pass_count: core_gate_pass_count(&provenance.candidate.gates),
        passes_all_core_gates: provenance.candidate.passes_all_core_gates,
        eligible_all_core_gates: protocol.eligible_all_core_gates,
        production_authorized: protocol.production_authorized,
        holdout_opened: protocol.holdout_opened,
        official_promoted: protocol.official_promoted,
        robustness_role: "posthoc_diagnostic_not_a_gate_or_rescue".into(),
        upstream_validation_was_adaptive: true,
        independent_confirmation: false,
        interpretation: "Complemento DR/AIPW (Double ML) pareado, sin nueva selección: conserva 2/4 puertas y los fallos SMD y DR/baseline. Manski, Rosenbaum y placebos no rescatan al candidato, no validan CATE y no autorizan holdout, promoción ni producción.".into(),
    };
    let robustness = RobustnessRecord {
        schema_version: "1.0".into(),
        protocol_id: protocol.protocol_id.clone(),
        candidate_id: protocol.candidate_id.clone(),
        status: "posthoc_diagnostic_not_a_gate_or_rescue".into(),
        alpha: protocol.alpha,
        median_repeat: protocol.median_repeat,
        candidate_seed: seed,
        rosenbaum_reference_seed: rosenbaum_seed,
        reference_dr_ate: mean(&reference.dr_pseudo)?,
        manski: provenance.manski.clone(),
        rosenbaum,
        treatment_assignment_placebo: assignment,
        negative_control_outcome_placebo: negative_control,
        negative_control_is_ineligible: protocol.negative_control_is_ineligible,
        diagnostics_change_core_gates: false,
        holdout_opened: false,
        interpretation: "Diagnósticos post hoc en train. Manski es ATE global ilustrativo; Rosenbaum es otro contraste emparejado. Rechazar el sharp null de asignación no es fallo del learner ni evidencia de confusión. bw es control negativo computacional/sintético, no sustantivo validado. Ningún resultado cambia las puertas ni autoriza producción.".into(),
    };
    let model_spec = ModelSpecRecord {
        schema_version: "1.0".into(),
        candidate_id: protocol.candidate_id.clone(),
        hypothesis: provenance.hypothesis.clone(),
        source_graph: provenance.source_dag.clone(),
        fitted_spec: fitted.spec.clone(),
        feature_names: fitted.feature_names.clone(),
        fit_configuration: FitConfiguration {
            folds: provenance.base.folds,
            propensity_l2: provenance.base.propensity_l2,
            outcome_ridge: provenance.base.outcome_ridge,
            probability_clip: provenance.base.probability_clip,
            base_seed: provenance.base.base_seed,
            median_repeat: protocol.median_repeat,
            candidate_seed: seed,
            second_stage_ridge: protocol.second_stage_ridge,
            deterministic_refit: "fit_candidate(train, operational_dag, dr_aipw_cross_fitted, 0.1, base_config, candidate_seed); predicciones CATE sobre train".into(),
            serialized_model_coefficients: false,
        },
        train_prediction_summary: prediction_summary,
        interpretation: "Se conserva especificación y digest reproducible, no coeficientes privados. La interfaz operativa Z no equivale a los padres gráficos reales; el DAG no está probado.".into(),
    };
    let data = DataProvenance {
        split: train.input.split.clone(),
        path: train.input.path.display().to_string(),
        declarations_sha256: train.declarations_sha256,
        n_rows: train.input.n_rows,
        n_treated: 191,
        sha256: train.input.sha256,
        validation_read_by_this_package: false,
        test_read_by_this_package: false,
        counterfactuals_read_by_this_package: false,
    };
    let source_manifest = SourceManifest {
        schema_version: "1.0".into(),
        protocol_id: protocol.protocol_id.clone(),
        package_root: loaded.package_root.display().to_string(),
        official_root: provenance.official_root.display().to_string(),
        official_writes: false,
        data,
        sources: provenance.sources.clone(),
        package_files: package_file_hashes(&loaded.package_root)?,
    };
    let report = report_markdown(&champion, &robustness);
    let comparison = comparison_markdown(&provenance.ipw_reference, &robustness);

    let mut files = BTreeMap::new();
    files.insert("comparison.md".into(), comparison.into_bytes());
    files.insert("dr_candidate.json".into(), json_bytes(&champion)?);
    files.insert("robustness.json".into(), json_bytes(&robustness)?);
    files.insert("model_spec.json".into(), json_bytes(&model_spec)?);
    files.insert("source_manifest.json".into(), json_bytes(&source_manifest)?);
    files.insert("report.md".into(), report.into_bytes());
    Ok(GeneratedArtifacts { robustness, files })
}

fn load_provenance(loaded: &LoadedProtocol) -> Result<Provenance> {
    let protocol = &loaded.protocol;
    let frozen = read_source(
        loaded,
        "frozen_config",
        &protocol.source.frozen_config,
        &protocol.source.sha256.frozen_config,
    )?;
    let report = read_source(
        loaded,
        "systematic_report",
        &protocol.source.systematic_report,
        &protocol.source.sha256.systematic_report,
    )?;
    let catalog = read_source(
        loaded,
        "systematic_catalog",
        &protocol.source.systematic_catalog,
        &protocol.source.sha256.systematic_catalog,
    )?;
    let structure = read_source(
        loaded,
        "structure_discovery",
        &protocol.source.structure_discovery,
        &protocol.source.sha256.structure_discovery,
    )?;
    let manski = read_source(
        loaded,
        "manski_result",
        &protocol.source.manski_result,
        &protocol.source.sha256.manski_result,
    )?;
    let ipw_robustness = read_source(
        loaded,
        "ipw_robustness",
        &protocol.source.ipw_robustness,
        &protocol.source.sha256.ipw_robustness,
    )?;
    let sources = [
        &frozen,
        &report,
        &catalog,
        &structure,
        &manski,
        &ipw_robustness,
    ]
    .into_iter()
    .map(|source| (source.0.clone(), source.1.clone()))
    .collect::<BTreeMap<_, _>>();

    let v3_config: V3Config = toml::from_slice(&frozen.2).context("parseando frozen_config v3")?;
    let report: SystematicReport =
        serde_json::from_slice(&report.2).context("parseando systematic_report")?;
    let catalog: SystematicCatalog =
        serde_json::from_slice(&catalog.2).context("parseando systematic_catalog")?;
    let structure: StructureDiscovery =
        serde_json::from_slice(&structure.2).context("parseando structure_discovery")?;
    let manski: ManskiResult =
        serde_json::from_slice(&manski.2).context("parseando manski_result")?;
    let ipw_reference: RobustnessRecord =
        serde_json::from_slice(&ipw_robustness.2).context("parseando la referencia IPW sellada")?;
    ensure!(
        ipw_reference.candidate_id == EXPECTED_IPW_CANDIDATE_ID
            && ipw_reference.candidate_seed
                == candidate_seed(v3_config.base.base_seed, protocol.median_repeat),
        "la referencia IPW no corresponde al candidato y semilla pareados"
    );

    let matching = report
        .candidates
        .iter()
        .filter(|candidate| candidate.candidate_id == protocol.candidate_id)
        .collect::<Vec<_>>();
    ensure!(
        matching.len() == 1,
        "el candidato no aparece exactamente una vez"
    );
    let candidate = matching[0].clone();
    validate_candidate(&candidate, protocol)?;

    let hypotheses = report
        .hypotheses
        .iter()
        .filter(|hypothesis| hypothesis.hypothesis_id == protocol.hypothesis_id)
        .collect::<Vec<_>>();
    ensure!(
        hypotheses.len() == 1,
        "la hipótesis no aparece exactamente una vez"
    );
    let hypothesis = hypotheses[0].clone();
    ensure!(
        hypothesis.dag.name == candidate.spec.dag
            && candidate.hypothesis_id == hypothesis.hypothesis_id,
        "hipótesis y candidato no comparten la interfaz operativa"
    );
    ensure!(
        catalog.executable.iter().any(|entry| {
            entry.hypothesis_id == hypothesis.hypothesis_id && entry.dag.name == hypothesis.dag.name
        }),
        "la hipótesis no figura como ejecutable en el catálogo"
    );

    let dags = catalog
        .dags
        .iter()
        .filter(|dag| dag.dag_sha256 == protocol.source_dag_sha256)
        .collect::<Vec<_>>();
    ensure!(
        dags.len() == 1,
        "el DAG gráfico no aparece exactamente una vez"
    );
    let source_dag = dags[0].clone();
    ensure!(
        !source_dag.origins.is_empty()
            && source_dag.treatment_parents == vec!["bw", "pen", "preterm"]
            && source_dag.outcome_parents == vec!["b.head", "bw", "nnhealth", "treatment"],
        "padres gráficos u orígenes del DAG difieren de los congelados"
    );
    for origin in &source_dag.origins {
        let structural = structure
            .candidates
            .get(origin.pdag_source_index)
            .with_context(|| format!("origen PDAG {} fuera de rango", origin.pdag_source_index))?;
        ensure!(
            structural.graph_sha256 == origin.pdag_graph_sha256,
            "el origen del DAG no coincide con structure_discovery"
        );
    }
    validate_manski(&manski, protocol)?;

    let base = v3_config.base_for_dags(vec![hypothesis.dag.clone()])?;
    ensure!(
        base.placebo_repetitions == protocol.placebo_repetitions
            && base.thresholds.alpha_conditional_independence == protocol.alpha
            && base.thresholds.negative_control_is_ineligible
                == protocol.negative_control_is_ineligible,
        "placebos, alpha o compuerta negativa difieren entre v3 y este protocolo"
    );
    let official_root = loaded
        .lab_root
        .join("busqueda_cate_v3")
        .join(&v3_config.official_root)
        .canonicalize()
        .context("canonicalizando official_root desde frozen_config")?;
    let expected_official = loaded
        .lab_root
        .parent()
        .context("laboratorio sin directorio padre")?
        .join("prototipo_ml_causal")
        .canonicalize()
        .context("canonicalizando oficial esperado")?;
    ensure!(
        official_root == expected_official,
        "official_root inesperado"
    );

    Ok(Provenance {
        base,
        official_root,
        hypothesis,
        candidate,
        source_dag,
        manski,
        ipw_reference,
        sources,
    })
}

fn validate_candidate(candidate: &CandidateEvaluation, protocol: &Protocol) -> Result<()> {
    ensure!(
        candidate.hypothesis_id == protocol.hypothesis_id
            && candidate.spec.learner == LearnerKind::Dr
            && candidate.spec.second_stage_ridge == protocol.second_stage_ridge
            && candidate.execution_status == "evaluado"
            && candidate.repeats.len() == 3
            && !candidate.passes_all_core_gates,
        "la evaluación conservada no coincide con el candidato congelado"
    );
    ensure!(
        candidate.gates.support.state == MetricState::Pasa
            && candidate.gates.ess.state == MetricState::Pasa
            && candidate.gates.smd.state == MetricState::NoPasa
            && candidate.gates.dr_loss_ratio_to_best_baseline.state == MetricState::NoPasa
            && core_gate_pass_count(&candidate.gates) == 2,
        "deben conservarse exactamente dos puertas aprobadas, con SMD y DR/baseline no_pasa"
    );
    Ok(())
}

fn validate_manski(manski: &ManskiResult, protocol: &Protocol) -> Result<()> {
    ensure!(
        manski.candidate_id == EXPECTED_IPW_CANDIDATE_ID
            && manski.source_dag_sha256 == protocol.source_dag_sha256
            && manski.input == "observed_train.csv"
            && manski.input_sha256 == protocol.source.sha256.train
            && manski.n == 448
            && manski.n_treated == 191
            && manski.includes_zero
            && !manski.point_identified
            && !manski.uses_candidate_model
            && !manski.changes_previous_gates
            && !manski.holdout_opened
            && !manski.cate_bound,
        "Manski cambió de alcance, candidato o estados de seguridad"
    );
    ensure!(
        manski.ate[0] <= 0.0
            && manski.ate[1] >= 0.0
            && manski.width == manski.ate[1] - manski.ate[0],
        "cotas Manski inconsistentes"
    );
    Ok(())
}

fn read_source(
    loaded: &LoadedProtocol,
    name: &str,
    declared_path: &Path,
    expected_sha256: &str,
) -> Result<(String, SourceEntry, Vec<u8>)> {
    let path = loaded
        .package_root
        .join(declared_path)
        .canonicalize()
        .with_context(|| format!("canonicalizando fuente {name}: {}", declared_path.display()))?;
    ensure!(
        path.starts_with(&loaded.lab_root),
        "la fuente {name} escapa de laboratorio_cate"
    );
    let bytes = fs::read(&path).with_context(|| format!("leyendo fuente {name}"))?;
    let actual = sha256_bytes(&bytes);
    ensure!(
        actual == expected_sha256,
        "SHA-256 inesperado en {name}: {actual} != {expected_sha256}"
    );
    Ok((
        name.to_string(),
        SourceEntry {
            declared_path: declared_path.display().to_string(),
            resolved_path: path.display().to_string(),
            sha256: actual,
        },
        bytes,
    ))
}

pub fn candidate_seed(base_seed: u64, median_repeat: usize) -> u64 {
    base_seed + median_repeat as u64 * 1009 + 13
}

fn assignment_placebo(
    train: &Dataset,
    config: &BaseConfig,
    dag: &DagSpec,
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
        null_effects.push(fit_and_average_effect(&permuted, config, dag, seed)?);
    }
    let p = permutation_p(original, &null_effects);
    permutation_report(
        "asignación_de_tratamiento_permutada_bajo_independencia_con_Y_y_X".into(),
        original,
        null_effects,
        p,
        alpha,
        "Contraste del sharp null global y de la implementación bajo asignación permutada. Rechazar este nulo no es un fallo del learner ni evidencia de confusión: puede reflejar un efecto real. No alimenta la puerta de elegibilidad ni de holdout. El p bilateral incorpora (+1)/(R+1).".into(),
    )
}

fn outcome_placebo(
    train: &Dataset,
    config: &BaseConfig,
    dag: &DagSpec,
    seed: u64,
    alpha: f64,
) -> Result<PermutationReport> {
    let negative_y = train.column(&dag.negative_control_variable)?.to_vec();
    let mut observed_data = train.clone();
    *observed_data.column_mut(&config.outcome)? = negative_y.clone();
    let observed = fit_and_average_effect(&observed_data, config, dag, seed)?;
    let mut null_effects = Vec::with_capacity(config.placebo_repetitions);
    for repetition in 0..config.placebo_repetitions {
        let mut rng = ChaCha8Rng::seed_from_u64(
            config.base_seed + 1_900_001 + repetition as u64 * 73 + seed % 1000,
        );
        let mut permuted = train.clone();
        let mut placebo_y = negative_y.clone();
        placebo_y.shuffle(&mut rng);
        *permuted.column_mut(&config.outcome)? = placebo_y;
        null_effects.push(fit_and_average_effect(&permuted, config, dag, seed)?);
    }
    let p = permutation_p(observed, &null_effects);
    permutation_report(
        "variable_de_control_negativo_del_DAG_permutada_independientemente".into(),
        observed,
        null_effects,
        p,
        alpha,
        "Usa DagSpec.negative_control_variable como resultado computacional, no config.calibration_variable. El p bilateral compara el efecto observado con el nulo permutado e incluye (+1)/(R+1), incluso si la dispersión es cero. La variable se declara sintética: no es un control negativo sustantivo validado; no rechazar no verifica identificación y rechazar no localiza confusión.".into(),
    )
}

fn fit_and_average_effect(
    data: &Dataset,
    config: &BaseConfig,
    dag: &DagSpec,
    seed: u64,
) -> Result<f64> {
    let fitted = fit_candidate(data, dag, LearnerKind::Dr, 0.1, config, seed)?;
    mean(&fitted.predict(data)?)
}

pub fn permutation_p(observed: f64, null_effects: &[f64]) -> f64 {
    let exceedances = null_effects
        .iter()
        .filter(|effect| effect.abs() >= observed.abs())
        .count();
    (exceedances + 1) as f64 / (null_effects.len() + 1) as f64
}

fn permutation_report(
    diagnostic: String,
    observed: f64,
    null_effects: Vec<f64>,
    p: f64,
    alpha: f64,
    mechanism_and_limit: String,
) -> Result<PermutationReport> {
    ensure!(!null_effects.is_empty(), "placebo sin repeticiones");
    let mut sorted = null_effects.clone();
    sorted.sort_by(f64::total_cmp);
    let quantile = |q: f64| sorted[(q * (sorted.len() - 1) as f64).round() as usize];
    Ok(PermutationReport {
        diagnostic,
        repetitions: sorted.len(),
        observed_effect: Some(observed),
        null_mean: mean(&sorted)?,
        null_sd: sample_sd(&sorted),
        null_quantile_0_025: quantile(0.025),
        null_quantile_0_975: quantile(0.975),
        randomization_p_two_sided: Some(p),
        compatible_with_constructed_null: p >= alpha,
        mechanism_and_limit,
        null_effects,
    })
}

pub fn sample_sd(values: &[f64]) -> f64 {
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

fn prediction_summary(values: &[f64]) -> Result<PredictionSummary> {
    ensure!(!values.is_empty(), "predicciones vacías");
    ensure!(values.iter().all(|v| v.is_finite()), "predicción no finita");
    let mut bytes = Vec::with_capacity(size_of_val(values));
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    Ok(PredictionSummary {
        n: values.len(),
        min: values.iter().copied().fold(f64::INFINITY, f64::min),
        max: values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        mean: mean(values)?,
        sample_sd: sample_sd(values),
        sha256_f64_le: sha256_bytes(&bytes),
    })
}

pub fn core_gate_pass_count(gates: &CoreGateEvaluations) -> usize {
    [
        &gates.support,
        &gates.ess,
        &gates.smd,
        &gates.dr_loss_ratio_to_best_baseline,
    ]
    .into_iter()
    .filter(|gate| gate.state == MetricState::Pasa)
    .count()
}

fn package_file_hashes(package_root: &Path) -> Result<BTreeMap<String, String>> {
    LOCAL_FILES
        .into_iter()
        .map(|name| {
            let path = package_root.join(name);
            ensure!(path.is_file(), "falta archivo local requerido: {name}");
            Ok((name.to_string(), sha256_file(&path)?))
        })
        .collect()
}

fn json_bytes<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    Ok(bytes)
}

fn report_markdown(champion: &ChampionRecord, robustness: &RobustnessRecord) -> String {
    let assignment = &robustness.treatment_assignment_placebo;
    let negative = &robustness.negative_control_outcome_placebo;
    let critical = robustness
        .rosenbaum
        .gamma_critical_alpha_0_05
        .map_or("no alcanzado".to_string(), |gamma| format!("{gamma:.2}"));
    format!(
        "# Comparación pareada — brazo DR-learner / Double ML\n\n\
Candidato `{}`. Estado `{}`; promoción `{}`. **No autorizado para producción, holdout ni promoción oficial.**\n\n\
## Puertas heredadas de v3\n\n\
- Soporte: `{:.16}` — pasa.\n\
- ESS: `{:.16}` — pasa.\n\
- SMD ponderado máximo: `{:.16}` — **no pasa** (umbral 0.25).\n\
- DR/mejor baseline: `{:.16}` — **no pasa** (debe ser <= 1).\n\n\
Total: **{}/4 puertas**. El brazo DR se fijó únicamente para completar la comparación pareada solicitada; no hubo reselección. Validation ya fue adaptativa en v3 y esto no es confirmación independiente.\n\n\
## Manski reutilizado\n\n\
ATE global en `[{:.16}, {:.16}]`, ancho `{:.16}`; incluye cero. Soporte observado `[{:.16}, {:.16}]`, n={}, tratados={}. No es cota CATE, no usa el modelo y no cambia las puertas.\n\n\
## Rosenbaum\n\n\
Pares: {} (diferencias cero: {}). p unilateral en Gamma=1: `{:.16}`. Último Gamma con p<=0.05: {}. Se alcanzó el máximo de la retícula manteniendo p<=0.05: {}. Semilla de referencia: {}. La curva completa está en `robustness.json`.\n\n\
## Placebos con 20 repeticiones\n\n\
| Diagnóstico | Efecto observado | Media nula | SD nula | IC empírico q0.025/q0.975 | p bilateral | Compatible con nulo construido |\n\
|---|---:|---:|---:|---:|---:|---|\n\
| Asignación de tratamiento | {:.16} | {:.16} | {:.16} | [{:.16}, {:.16}] | {:.16} | {} |\n\
| Resultado de control negativo (`bw`) | {:.16} | {:.16} | {:.16} | [{:.16}, {:.16}] | {:.16} | {} |\n\n\
El p usa `(excedencias+1)/(20+1)`. Rechazar el sharp null de asignación no es un fallo del learner ni prueba confusión. `bw` es un control computacional/sintético, no sustantivo validado.\n\n\
## Conclusión\n\n\
Se cierra esta configuración como **referencia experimental reproducible**, conservando los fallos SMD y DR/baseline; Manski, Rosenbaum y los placebos son diagnósticos, no certifican identificación ni CATE y no habilitan producción.\n",
        champion.candidate_id,
        champion.status,
        champion.promotion,
        gate_value(&champion.core_gates.support),
        gate_value(&champion.core_gates.ess),
        gate_value(&champion.core_gates.smd),
        gate_value(&champion.core_gates.dr_loss_ratio_to_best_baseline),
        champion.core_gate_pass_count,
        robustness.manski.ate[0],
        robustness.manski.ate[1],
        robustness.manski.width,
        robustness.manski.support_y[0],
        robustness.manski.support_y[1],
        robustness.manski.n,
        robustness.manski.n_treated,
        robustness.rosenbaum.n_pairs,
        robustness.rosenbaum.n_zero_differences,
        robustness.rosenbaum.gamma_at_one_p_upper,
        critical,
        robustness.rosenbaum.grid_max_reached,
        robustness.rosenbaum_reference_seed,
        observed(assignment),
        assignment.null_mean,
        assignment.null_sd,
        assignment.null_quantile_0_025,
        assignment.null_quantile_0_975,
        p_value(assignment),
        assignment.compatible_with_constructed_null,
        observed(negative),
        negative.null_mean,
        negative.null_sd,
        negative.null_quantile_0_025,
        negative.null_quantile_0_975,
        p_value(negative),
        negative.compatible_with_constructed_null,
    )
}

fn gate_value(gate: &laboratorio_cate_busqueda_cate_v3::runner::MetricEvaluation) -> f64 {
    gate.value
        .expect("las puertas del candidato congelado son evaluables")
}

fn observed(report: &PermutationReport) -> f64 {
    report
        .observed_effect
        .expect("placebo con efecto observado")
}

fn p_value(report: &PermutationReport) -> f64 {
    report
        .randomization_p_two_sided
        .expect("placebo con p bilateral")
}

fn comparison_markdown(ipw: &RobustnessRecord, dml: &RobustnessRecord) -> String {
    let a = &ipw.treatment_assignment_placebo;
    let b = &dml.treatment_assignment_placebo;
    let an = &ipw.negative_control_outcome_placebo;
    let bn = &dml.negative_control_outcome_placebo;
    let gamma = dml
        .rosenbaum
        .gamma_critical_alpha_0_05
        .map_or("no alcanzado".to_string(), |value| format!("{value:.2}"));
    format!(
        "# Comparación pareada IPW-learner y DR-learner / Double ML\n\n\
Mismo DAG operativo, `observed_train.csv`, lambda de segunda etapa 0.1 y semilla 20262139. No hay reselección, holdout ni producción.\n\n\
## Métodos CATE ejecutados\n\n\
- **IPW-learner:** pseudo-resultado por ponderación de probabilidad inversa y segunda etapa ridge.\n\
- **DR-learner/AIPW (Double ML):** pseudo-resultado doblemente robusto con propensity logístico, resultados ridge y nuisances con cross-fitting de 5 folds, seguido de segunda etapa ridge.\n\n\
| Métrica | IPW-learner | DR/AIPW (Double ML) |\n\
|---|---:|---:|\n\
| Media CATE en train | {:.16} | {:.16} |\n\
| Puertas núcleo heredadas | 3/4 | 2/4 |\n\
| SMD | no pasa | no pasa |\n\
| DR/mejor baseline | pasa | no pasa |\n\
| Placebo asignación: efecto observado | {:.16} | {:.16} |\n\
| Placebo asignación: media nula | {:.16} | {:.16} |\n\
| Placebo asignación: SD nula | {:.16} | {:.16} |\n\
| Placebo asignación: p bilateral | {:.16} | {:.16} |\n\
| Control negativo `bw`: efecto observado | {:.16} | {:.16} |\n\
| Control negativo `bw`: media nula | {:.16} | {:.16} |\n\
| Control negativo `bw`: SD nula | {:.16} | {:.16} |\n\
| Control negativo `bw`: p bilateral | {:.16} | {:.16} |\n\n\
## Diagnósticos compartidos, no estimadores CATE\n\n\
- Manski ATE global: `[{:.16}, {:.16}]`; ancho `{:.16}`; incluye cero: `{}`.\n\
- Rosenbaum: {} pares; p(Gamma=1) = `{:.16}`; Gamma crítico = {}.\n\n\
IPW conserva 3/4 puertas con fallo SMD; DR conserva 2/4 con fallos SMD y DR/baseline. Los placebos no certifican identificación. **No se declara ganador ni se autoriza producción.**\n",
        observed(a),
        observed(b),
        observed(a),
        observed(b),
        a.null_mean,
        b.null_mean,
        a.null_sd,
        b.null_sd,
        p_value(a),
        p_value(b),
        observed(an),
        observed(bn),
        an.null_mean,
        bn.null_mean,
        an.null_sd,
        bn.null_sd,
        p_value(an),
        p_value(bn),
        dml.manski.ate[0],
        dml.manski.ate[1],
        dml.manski.width,
        dml.manski.includes_zero,
        dml.rosenbaum.n_pairs,
        dml.rosenbaum.gamma_at_one_p_upper,
        gamma,
    )
}

fn write_artifacts(
    files: &BTreeMap<String, Vec<u8>>,
    package_root: &Path,
    output: &Path,
) -> Result<()> {
    fs::create_dir_all(output).with_context(|| format!("creando {}", output.display()))?;
    for name in ARTIFACT_NAMES {
        write_create_new(&output.join(name), &files[name])?;
    }
    let mut seals = BTreeMap::new();
    for name in ARTIFACT_NAMES {
        seals.insert(format!("artifact:{name}"), sha256_bytes(&files[name]));
    }
    for (name, hash) in package_file_hashes(package_root)? {
        seals.insert(format!("package:{name}"), hash);
    }
    let mut sums = String::new();
    for (name, hash) in seals {
        sums.push_str(&format!("{hash}  {name}\n"));
    }
    write_create_new(&output.join("SHA256SUMS"), sums.as_bytes())?;
    Ok(())
}

pub fn write_create_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("creando sin sobrescribir {}", path.display()))?;
    file.write_all(bytes)
        .with_context(|| format!("escribiendo {}", path.display()))?;
    file.sync_all()
        .with_context(|| format!("sincronizando {}", path.display()))?;
    Ok(())
}

pub fn verify(loaded: &LoadedProtocol, output: &Path) -> Result<()> {
    let output = resolve_output_dir(output, &loaded.package_root)?;
    let provenance = load_provenance(loaded)?;
    let champion: ChampionRecord = read_json(&output.join("dr_candidate.json"))?;
    let robustness: RobustnessRecord = read_json(&output.join("robustness.json"))?;
    let model: ModelSpecRecord = read_json(&output.join("model_spec.json"))?;
    let manifest: SourceManifest = read_json(&output.join("source_manifest.json"))?;
    validate_record_states(
        loaded,
        provenance.base.base_seed,
        &champion,
        &robustness,
        &model,
        &manifest,
    )?;
    verify_seals(loaded, &output)?;
    println!(
        "verificación correcta: DR/AIPW {}, {}/4 puertas, SMD=no_pasa, DR/baseline=no_pasa, producción=false",
        champion.candidate_id, champion.core_gate_pass_count
    );
    Ok(())
}

fn validate_record_states(
    loaded: &LoadedProtocol,
    base_seed: u64,
    champion: &ChampionRecord,
    robustness: &RobustnessRecord,
    model: &ModelSpecRecord,
    manifest: &SourceManifest,
) -> Result<()> {
    let protocol = &loaded.protocol;
    ensure!(
        champion.protocol_id == protocol.protocol_id
            && champion.status == protocol.status
            && champion.promotion == protocol.promotion
            && champion.candidate_id == protocol.candidate_id
            && champion.hypothesis_id == protocol.hypothesis_id
            && champion.source_dag_sha256 == protocol.source_dag_sha256
            && champion.spec.learner == LearnerKind::Dr
            && champion.spec.second_stage_ridge == protocol.second_stage_ridge
            && champion.median_repeat == protocol.median_repeat
            && champion.median_seed == candidate_seed(base_seed, protocol.median_repeat)
            && champion.core_gate_pass_count == 2
            && !champion.passes_all_core_gates
            && !champion.eligible_all_core_gates
            && !champion.production_authorized
            && !champion.holdout_opened
            && !champion.official_promoted
            && champion.upstream_validation_was_adaptive
            && !champion.independent_confirmation
            && champion.core_gates.smd.state == MetricState::NoPasa
            && champion.core_gates.dr_loss_ratio_to_best_baseline.state == MetricState::NoPasa,
        "dr_candidate.json no conserva identidad, SMD o estados de seguridad"
    );
    ensure!(
        robustness.candidate_id == protocol.candidate_id
            && robustness.protocol_id == protocol.protocol_id
            && robustness.alpha == protocol.alpha
            && robustness.median_repeat == protocol.median_repeat
            && robustness.candidate_seed == champion.median_seed
            && robustness.rosenbaum_reference_seed == base_seed + 77_777
            && robustness.treatment_assignment_placebo.repetitions == protocol.placebo_repetitions
            && robustness.negative_control_outcome_placebo.repetitions
                == protocol.placebo_repetitions
            && !robustness.negative_control_is_ineligible
            && !robustness.diagnostics_change_core_gates
            && !robustness.holdout_opened
            && robustness.manski.includes_zero
            && !robustness.manski.cate_bound
            && robustness.manski.input_sha256 == protocol.source.sha256.train,
        "robustness.json no conserva protocolo o alcance"
    );
    ensure!(
        model.candidate_id == protocol.candidate_id
            && model.hypothesis.hypothesis_id == protocol.hypothesis_id
            && model.source_graph.dag_sha256 == protocol.source_dag_sha256
            && model.fit_configuration.candidate_seed == champion.median_seed
            && !model.fit_configuration.serialized_model_coefficients
            && model.train_prediction_summary.n == manifest.data.n_rows,
        "model_spec.json no conserva el ajuste o DAG"
    );
    ensure!(
        manifest.protocol_id == protocol.protocol_id
            && !manifest.official_writes
            && !manifest.data.validation_read_by_this_package
            && !manifest.data.test_read_by_this_package
            && !manifest.data.counterfactuals_read_by_this_package
            && manifest.data.sha256 == protocol.source.sha256.train
            && manifest.data.n_rows == 448
            && manifest.data.n_treated == 191,
        "source_manifest.json permite acceso o escritura no autorizados"
    );
    let expected_sources = expected_source_hashes(protocol);
    for (name, hash) in expected_sources {
        let entry = manifest
            .sources
            .get(name)
            .context("fuente ausente en manifest")?;
        ensure!(
            &entry.sha256 == hash,
            "hash de fuente {name} alterado en manifest"
        );
        let resolved = Path::new(&entry.resolved_path);
        ensure!(
            sha256_file(resolved)? == *hash,
            "fuente {name} cambió desde el sello"
        );
    }
    ensure!(
        manifest.package_files == package_file_hashes(&loaded.package_root)?,
        "código/protocolo local difiere del source_manifest"
    );
    Ok(())
}

fn expected_source_hashes(protocol: &Protocol) -> BTreeMap<&str, &String> {
    BTreeMap::from([
        ("frozen_config", &protocol.source.sha256.frozen_config),
        (
            "systematic_report",
            &protocol.source.sha256.systematic_report,
        ),
        (
            "systematic_catalog",
            &protocol.source.sha256.systematic_catalog,
        ),
        (
            "structure_discovery",
            &protocol.source.sha256.structure_discovery,
        ),
        ("manski_result", &protocol.source.sha256.manski_result),
        ("ipw_robustness", &protocol.source.sha256.ipw_robustness),
    ])
}

fn verify_seals(loaded: &LoadedProtocol, output: &Path) -> Result<()> {
    let raw = fs::read_to_string(output.join("SHA256SUMS")).context("leyendo SHA256SUMS")?;
    let mut seals = BTreeMap::new();
    for line in raw.lines() {
        let mut fields = line.splitn(2, "  ");
        let hash = fields.next().context("línea de sello vacía")?;
        let name = fields.next().context("sello sin ruta lógica")?;
        ensure!(hash.len() == 64 && !name.is_empty(), "sello mal formado");
        ensure!(
            seals.insert(name, hash).is_none(),
            "sello duplicado: {name}"
        );
    }
    ensure!(
        seals.len() == ARTIFACT_NAMES.len() + LOCAL_FILES.len(),
        "número inesperado de entradas en SHA256SUMS"
    );
    for (logical, expected) in seals {
        let (path, actual) = if let Some(name) = logical.strip_prefix("artifact:") {
            ensure!(
                ARTIFACT_NAMES.contains(&name),
                "artefacto no permitido: {name}"
            );
            (output.join(name), sha256_file(&output.join(name))?)
        } else if let Some(name) = logical.strip_prefix("package:") {
            ensure!(
                LOCAL_FILES.contains(&name),
                "archivo local no permitido: {name}"
            );
            (
                loaded.package_root.join(name),
                sha256_file(&loaded.package_root.join(name))?,
            )
        } else {
            bail!("ruta de sello sin ámbito package/artifact: {logical}");
        };
        ensure!(
            path.is_file() && actual == expected,
            "SHA256SUMS no coincide: {logical}"
        );
    }
    Ok(())
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T> {
    serde_json::from_slice(&fs::read(path).with_context(|| format!("leyendo {}", path.display()))?)
        .with_context(|| format!("parseando {}", path.display()))
}

pub fn resolve_output_dir(output: &Path, package_root: &Path) -> Result<PathBuf> {
    let joined = if output.is_absolute() {
        output.to_path_buf()
    } else {
        std::env::current_dir()
            .context("obteniendo directorio actual")?
            .join(output)
    };
    let resolved = resolve_from_existing_ancestor(&joined)?;
    validate_output_resolved(&resolved, package_root)?;
    if resolved.exists() {
        ensure!(resolved.is_dir(), "output existe y no es directorio");
    }
    Ok(resolved)
}

fn resolve_from_existing_ancestor(path: &Path) -> Result<PathBuf> {
    for component in path.components() {
        ensure!(
            !matches!(component, Component::ParentDir),
            "output no puede contener '..'"
        );
    }
    if path.exists() {
        return path.canonicalize().context("canonicalizando output");
    }
    let mut existing = path;
    let mut suffix = Vec::new();
    while !existing.exists() {
        let name = existing.file_name().context("output sin nombre final")?;
        suffix.push(name.to_os_string());
        existing = existing.parent().context("output sin ancestro existente")?;
    }
    let mut resolved = existing
        .canonicalize()
        .context("canonicalizando ancestro")?;
    for part in suffix.into_iter().rev() {
        resolved.push(part);
    }
    Ok(resolved)
}

pub fn validate_output_resolved(output: &Path, package_root: &Path) -> Result<()> {
    let target = package_root.join("target");
    ensure!(
        output == package_root || (output.starts_with(&target) && output != target),
        "output solo puede ser el paquete inicial o un descendiente de target para reproducibilidad"
    );
    let official = package_root
        .parent()
        .and_then(Path::parent)
        .map(|root| root.join("prototipo_ml_causal"))
        .context("no se pudo derivar la raíz oficial")?;
    ensure!(
        output != official && !output.starts_with(&official),
        "output no puede escribir en el prototipo oficial"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn p_es_bilateral_y_aplica_correccion_monte_carlo() {
        assert_eq!(permutation_p(2.0, &[0.0, 1.0, -3.0]), 0.5);
        assert_eq!(permutation_p(0.0, &[0.0, 0.0, 0.0]), 1.0);
        assert_eq!(permutation_p(10.0, &[0.0; 19]), 0.05);
    }

    #[test]
    fn semillas_son_las_prerregistradas() {
        assert_eq!(candidate_seed(20_261_117, 1), 20_262_139);
        assert_eq!(20_261_117_u64 + 77_777, 20_338_894);
        assert_eq!(20_261_117_u64 + 900_001 + 71 + 139, 21_161_328);
        assert_eq!(20_261_117_u64 + 1_900_001 + 73 + 139, 22_161_330);
    }

    #[test]
    fn resumen_usa_sd_muestral_y_digest_estable() {
        let summary = prediction_summary(&[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(summary.n, 3);
        assert_eq!(summary.min, 1.0);
        assert_eq!(summary.max, 3.0);
        assert_eq!(summary.mean, 2.0);
        assert_eq!(summary.sample_sd, 1.0);
        assert_eq!(summary.sha256_f64_le.len(), 64);
    }

    #[test]
    fn cuantiles_usan_indice_redondeado_de_robustness() {
        let report = permutation_report(
            "test".into(),
            2.0,
            vec![5.0, 1.0, 4.0, 2.0, 3.0],
            0.5,
            0.05,
            "test".into(),
        )
        .unwrap();
        assert_eq!(report.null_quantile_0_025, 1.0);
        assert_eq!(report.null_quantile_0_975, 5.0);
        assert_eq!(report.null_mean, 3.0);
        assert!((report.null_sd - 2.5_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn protocolo_real_conserva_estados_bloqueados_y_es_estricto() {
        let loaded = load_protocol(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("protocol.toml")
                .as_path(),
        )
        .unwrap();
        assert!(!loaded.protocol.eligible_all_core_gates);
        assert!(!loaded.protocol.production_authorized);
        assert!(!loaded.protocol.holdout_opened);
        assert!(!loaded.protocol.official_promoted);
        assert!(!loaded.protocol.negative_control_is_ineligible);
        let unknown = toml::from_str::<Protocol>(&format!(
            "{}\nunknown_posthoc_field = true\n",
            fs::read_to_string(&loaded.protocol_path).unwrap()
        ));
        assert!(unknown.is_err());
    }

    #[test]
    fn output_solo_paquete_o_reproducibilidad_nunca_oficial() {
        let package = Path::new("/tmp/curso/laboratorio_cate/comparacion_ipw_dml_v1");
        assert!(validate_output_resolved(package, package).is_ok());
        assert!(validate_output_resolved(&package.join("target/reproducibility"), package).is_ok());
        assert!(validate_output_resolved(&package.join("target"), package).is_err());
        assert!(validate_output_resolved(Path::new("/tmp/otro"), package).is_err());
        assert!(
            validate_output_resolved(
                Path::new("/tmp/curso/prototipo_ml_causal/artifacts"),
                package
            )
            .is_err()
        );
    }

    #[test]
    fn create_new_no_sobrescribe() {
        let temp = TempDir::new().unwrap();
        let path = temp.path().join("artifact.json");
        write_create_new(&path, b"original").unwrap();
        assert!(write_create_new(&path, b"reemplazo").is_err());
        assert_eq!(fs::read(&path).unwrap(), b"original");
    }
}
