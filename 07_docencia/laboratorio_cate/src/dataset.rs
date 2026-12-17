use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dataset {
    pub row_ids: Vec<String>,
    pub columns: BTreeMap<String, Vec<f64>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InputEvidence {
    pub split: String,
    pub path: PathBuf,
    pub n_rows: usize,
    pub sha256: String,
}

#[derive(Debug, Deserialize)]
struct SplitDeclarations {
    splits: BTreeMap<String, SplitDeclaration>,
}

#[derive(Debug, Deserialize)]
struct SplitDeclaration {
    n_rows: usize,
    file: String,
    file_sha256: String,
}

#[derive(Debug)]
pub struct ObservedData {
    pub train: Dataset,
    pub validation: Dataset,
    pub dataset_dir: PathBuf,
    declarations: SplitDeclarations,
    pub inputs: Vec<InputEvidence>,
}

impl Dataset {
    fn read(path: &Path, split: &str) -> Result<Self> {
        let mut reader = csv::ReaderBuilder::new()
            .has_headers(true)
            .from_path(path)
            .with_context(|| format!("abriendo {}", path.display()))?;
        let headers = reader.headers()?.clone();
        if headers.iter().any(|h| h.trim().is_empty()) {
            bail!("{} contiene encabezados vacíos", path.display());
        }
        let forbidden = ["y0", "y1", "tau", "interventions", "score_post"];
        for header in headers.iter() {
            if forbidden.contains(&header) || header.starts_with("truth_") {
                bail!("columna prohibida en una entrada observada: {header}");
            }
        }
        if !headers.iter().any(|h| h == "row_id") {
            bail!("falta row_id en {}", path.display());
        }
        let mut columns: BTreeMap<String, Vec<f64>> = headers
            .iter()
            .filter(|h| *h != "row_id")
            .map(|h| (h.to_string(), Vec::new()))
            .collect();
        let mut row_ids = Vec::new();
        let mut unique_ids = BTreeSet::new();
        for record in reader.records() {
            let record = record?;
            if record.len() != headers.len() {
                bail!("registro con longitud inconsistente en {}", path.display());
            }
            for (index, header) in headers.iter().enumerate() {
                let value = &record[index];
                if header == "row_id" {
                    if !unique_ids.insert(value.to_string()) {
                        bail!("row_id duplicado en {split}: {value}");
                    }
                    row_ids.push(value.to_string());
                } else {
                    let parsed: f64 = value.parse().with_context(|| {
                        format!("valor no numérico en {split}, columna {header}: {value}")
                    })?;
                    if !parsed.is_finite() {
                        bail!("valor no finito en {split}, columna {header}");
                    }
                    columns
                        .get_mut(header)
                        .expect("columna inicializada")
                        .push(parsed);
                }
            }
        }
        if row_ids.is_empty() {
            bail!("{split} no contiene observaciones");
        }
        let data = Self { row_ids, columns };
        Ok(data)
    }

    pub fn n(&self) -> usize {
        self.row_ids.len()
    }

    pub fn column(&self, name: &str) -> Result<&[f64]> {
        self.columns
            .get(name)
            .map(Vec::as_slice)
            .with_context(|| format!("columna ausente: {name}"))
    }

    pub fn column_mut(&mut self, name: &str) -> Result<&mut Vec<f64>> {
        self.columns
            .get_mut(name)
            .with_context(|| format!("columna ausente: {name}"))
    }

    pub fn validate_schema(
        &self,
        treatment: &str,
        outcome: &str,
        all_covariates: &[String],
    ) -> Result<()> {
        let d = self.column(treatment)?;
        self.column(outcome)?;
        if d.iter().any(|v| *v != 0.0 && *v != 1.0) {
            bail!("el tratamiento no es binario");
        }
        if d.iter().fold(0.0, |acc, v| acc + v) <= 0.0
            || d.iter().fold(0.0, |acc, v| acc + v) >= d.len() as f64
        {
            bail!("se requieren ambos brazos de tratamiento");
        }
        for name in all_covariates {
            self.column(name)?;
        }
        Ok(())
    }

    pub fn matrix(&self, names: &[String], indices: &[usize]) -> Result<DMatrix<f64>> {
        if names.is_empty() || indices.is_empty() {
            bail!("matriz de diseño vacía");
        }
        let mut data = Vec::with_capacity(indices.len() * names.len());
        let mut columns = Vec::with_capacity(names.len());
        for name in names {
            columns.push(self.column(name)?);
        }
        for &index in indices {
            if index >= self.n() {
                bail!("índice fuera de rango: {index}");
            }
            for column in &columns {
                data.push(column[index]);
            }
        }
        Ok(DMatrix::from_row_slice(indices.len(), names.len(), &data))
    }

    pub fn vector(&self, name: &str, indices: &[usize]) -> Result<Vec<f64>> {
        let column = self.column(name)?;
        indices
            .iter()
            .map(|i| {
                column
                    .get(*i)
                    .copied()
                    .with_context(|| format!("índice fuera de rango: {i}"))
            })
            .collect()
    }

    pub fn indices(&self) -> Vec<usize> {
        (0..self.n()).collect()
    }

    pub fn concatenate(&self, other: &Self) -> Result<Self> {
        if self.columns.keys().collect::<Vec<_>>() != other.columns.keys().collect::<Vec<_>>() {
            bail!("los esquemas de las particiones no coinciden");
        }
        let mut result = self.clone();
        result.row_ids.extend(other.row_ids.iter().cloned());
        let unique: BTreeSet<_> = result.row_ids.iter().collect();
        if unique.len() != result.row_ids.len() {
            bail!("row_id duplicado al concatenar train y validation");
        }
        for (name, values) in &mut result.columns {
            values.extend(other.columns[name].iter().copied());
        }
        Ok(result)
    }
}

impl ObservedData {
    pub fn load_development(
        official_root: &Path,
        scenario: &str,
        treatment: &str,
        outcome: &str,
        covariates: &[String],
    ) -> Result<Self> {
        let dataset_dir = official_root
            .join("data_benchmark_causal/causal_benchmark_synthetic/datasets")
            .join(scenario)
            .canonicalize()
            .context("canonicalizando el escenario observado")?;
        if !dataset_dir.starts_with(official_root) {
            bail!("el escenario escapa del directorio oficial");
        }
        let declarations: SplitDeclarations =
            serde_json::from_str(&fs::read_to_string(dataset_dir.join("splits.json"))?)
                .context("leyendo exclusivamente metadatos de splits")?;
        let mut inputs = Vec::new();
        let train = load_checked(&dataset_dir, &declarations, "train", &mut inputs)?;
        let validation = load_checked(&dataset_dir, &declarations, "validation", &mut inputs)?;
        assert_disjoint_row_ids(&train, &validation, "train", "validation")?;
        for (name, data) in [("train", &train), ("validation", &validation)] {
            data.validate_schema(treatment, outcome, covariates)
                .with_context(|| format!("esquema en {name}"))?;
        }
        if declarations.splits.get("train").map(|s| &s.file)
            != Some(&"observed_train.csv".to_string())
        {
            bail!("el nombre declarado de train no es observed_train.csv");
        }
        Ok(Self {
            train,
            validation,
            dataset_dir,
            declarations,
            inputs,
        })
    }

    pub fn load_test(
        &self,
        treatment: &str,
        outcome: &str,
        covariates: &[String],
    ) -> Result<(Dataset, InputEvidence)> {
        let mut evidence = Vec::new();
        let test = load_checked(&self.dataset_dir, &self.declarations, "test", &mut evidence)?;
        assert_disjoint_row_ids(&self.train, &test, "train", "test")?;
        assert_disjoint_row_ids(&self.validation, &test, "validation", "test")?;
        test.validate_schema(treatment, outcome, covariates)?;
        Ok((test, evidence.remove(0)))
    }

    pub fn test_identity_fingerprint(&self) -> Result<String> {
        let dataset_dir = self
            .dataset_dir
            .canonicalize()
            .context("canonicalizando dataset_dir para la identidad del holdout")?;
        let declaration = self
            .declarations
            .splits
            .get("test")
            .context("falta declaración de test")?;
        let identity = serde_json::json!({
            "dataset_dir": dataset_dir,
            "test": {
                "file": declaration.file,
                "file_sha256": declaration.file_sha256,
                "n_rows": declaration.n_rows,
            }
        });
        Ok(hash_hex(&Sha256::digest(serde_json::to_vec(&identity)?)))
    }

    pub fn declared_fingerprint(&self) -> Result<String> {
        let mut hasher = Sha256::new();
        for split in ["train", "validation", "test"] {
            let declaration = self
                .declarations
                .splits
                .get(split)
                .with_context(|| format!("falta declaración de {split}"))?;
            hasher.update(split.as_bytes());
            hasher.update(declaration.file.as_bytes());
            hasher.update(declaration.file_sha256.as_bytes());
            hasher.update(declaration.n_rows.to_string().as_bytes());
        }
        Ok(hash_hex(&hasher.finalize()))
    }
}

fn assert_disjoint_row_ids(
    left: &Dataset,
    right: &Dataset,
    left_name: &str,
    right_name: &str,
) -> Result<()> {
    let left_ids: BTreeSet<&str> = left.row_ids.iter().map(String::as_str).collect();
    if let Some(row_id) = right
        .row_ids
        .iter()
        .find(|row_id| left_ids.contains(row_id.as_str()))
    {
        bail!("row_id solapado entre {left_name} y {right_name}: {row_id}");
    }
    Ok(())
}

fn load_checked(
    dataset_dir: &Path,
    declarations: &SplitDeclarations,
    split: &str,
    inputs: &mut Vec<InputEvidence>,
) -> Result<Dataset> {
    if !["train", "validation", "test"].contains(&split) {
        bail!("partición no admitida: {split}");
    }
    let declaration = declarations
        .splits
        .get(split)
        .with_context(|| format!("falta split {split}"))?;
    let expected_name = format!("observed_{split}.csv");
    if declaration.file != expected_name {
        bail!(
            "nombre de archivo inesperado para {split}: {}",
            declaration.file
        );
    }
    let path = dataset_dir.join(&declaration.file).canonicalize()?;
    if !path.starts_with(dataset_dir) {
        bail!("la partición escapa del directorio del escenario");
    }
    let observed_sha = sha256_file(&path)?;
    if observed_sha != declaration.file_sha256 {
        bail!("SHA-256 no coincide en {split}");
    }
    let data = Dataset::read(&path, split)?;
    if data.n() != declaration.n_rows {
        bail!("n_rows no coincide en {split}");
    }
    inputs.push(InputEvidence {
        split: split.to_string(),
        path,
        n_rows: data.n(),
        sha256: observed_sha,
    });
    Ok(data)
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("leyendo {}", path.display()))?;
    Ok(hash_hex(&Sha256::digest(&bytes)))
}

fn hash_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    hash_hex(&Sha256::digest(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn dataset_with_ids(row_ids: &[&str]) -> Dataset {
        Dataset {
            row_ids: row_ids.iter().map(|id| (*id).to_string()).collect(),
            columns: BTreeMap::new(),
        }
    }

    #[test]
    fn row_ids_de_particiones_deben_ser_disjuntos() {
        let train = dataset_with_ids(&["a", "b"]);
        let validation = dataset_with_ids(&["c"]);
        assert!(assert_disjoint_row_ids(&train, &validation, "train", "validation").is_ok());
        let solapada = dataset_with_ids(&["b", "d"]);
        let error = assert_disjoint_row_ids(&train, &solapada, "train", "validation").unwrap_err();
        assert!(error.to_string().contains("row_id solapado"));
        assert!(error.to_string().contains("b"));
    }

    #[test]
    fn identidad_test_es_estable_ante_cambios_de_desarrollo() {
        let temp = tempfile::tempdir().unwrap();
        let declarations = SplitDeclarations {
            splits: ["train", "validation", "test"]
                .into_iter()
                .map(|split| {
                    (
                        split.to_string(),
                        SplitDeclaration {
                            n_rows: 1,
                            file: format!("observed_{split}.csv"),
                            file_sha256: format!("{split}-sha"),
                        },
                    )
                })
                .collect(),
        };
        let development = dataset_with_ids(&["dev"]);
        let mut observed = ObservedData {
            train: development.clone(),
            validation: development,
            dataset_dir: temp.path().to_path_buf(),
            declarations,
            inputs: Vec::new(),
        };
        let declared_before = observed.declared_fingerprint().unwrap();
        let identity_before = observed.test_identity_fingerprint().unwrap();
        observed
            .declarations
            .splits
            .get_mut("train")
            .unwrap()
            .n_rows = 999;
        observed
            .declarations
            .splits
            .get_mut("validation")
            .unwrap()
            .file_sha256 = "changed".into();
        assert_ne!(observed.declared_fingerprint().unwrap(), declared_before);
        assert_eq!(
            observed.test_identity_fingerprint().unwrap(),
            identity_before
        );
        observed
            .declarations
            .splits
            .get_mut("test")
            .unwrap()
            .file_sha256 = "changed".into();
        assert_ne!(
            observed.test_identity_fingerprint().unwrap(),
            identity_before
        );
    }

    #[test]
    fn rechaza_columnas_de_verdad() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "row_id,treatment,outcome,tau").unwrap();
        writeln!(file, "1,1,3.0,2.0").unwrap();
        let result = Dataset::read(file.path(), "train");
        assert!(result.is_err());
    }
}
