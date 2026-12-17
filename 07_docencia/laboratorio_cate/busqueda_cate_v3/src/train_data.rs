use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, bail};
use laboratorio_cate::dataset::sha256_bytes;
use serde::Deserialize;

#[derive(Debug)]
pub struct TrainData {
    pub dataset: laboratorio_cate::dataset::Dataset,
    pub input: laboratorio_cate::dataset::InputEvidence,
    pub declarations_sha256: String,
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

/// Carga exclusivamente la partición observada de entrenamiento de un escenario.
pub fn load_train_only(
    official_root: &Path,
    scenario: &str,
    treatment: &str,
    outcome: &str,
    covariates: &[String],
) -> anyhow::Result<TrainData> {
    validate_scenario(scenario)?;
    let expected_headers = expected_headers(treatment, outcome, covariates)?;

    let official_root = official_root
        .canonicalize()
        .context("canonicalizando la raíz oficial")?;
    let datasets_root = official_root
        .join("data_benchmark_causal/causal_benchmark_synthetic/datasets")
        .canonicalize()
        .context("canonicalizando el directorio de escenarios")?;
    if !datasets_root.starts_with(&official_root) {
        bail!("el directorio de escenarios escapa de la raíz oficial");
    }

    let dataset_dir = datasets_root
        .join(scenario)
        .canonicalize()
        .context("canonicalizando el escenario observado")?;
    if !dataset_dir.starts_with(&datasets_root) {
        bail!("el escenario escapa del directorio oficial");
    }

    let (declarations_path, declaration_bytes) = read_under(&dataset_dir, "splits.json")?;
    let declarations_sha256 = sha256_bytes(&declaration_bytes);
    let declarations: SplitDeclarations = serde_json::from_slice(&declaration_bytes)
        .with_context(|| format!("parseando {}", declarations_path.display()))?;
    let declaration = declarations
        .splits
        .get("train")
        .context("falta la declaración de train")?;
    if declaration.file != "observed_train.csv" {
        bail!(
            "nombre de archivo inesperado para train: {}; se exige observed_train.csv",
            declaration.file
        );
    }
    validate_declared_sha256(&declaration.file_sha256)?;

    // Sólo se canonicaliza y lee esta partición; validation/test nunca se resuelven.
    let (train_path, train_bytes) = read_under(&dataset_dir, "observed_train.csv")?;
    let observed_sha256 = sha256_bytes(&train_bytes);
    if observed_sha256 != declaration.file_sha256 {
        bail!("SHA-256 no coincide en train");
    }

    let dataset = parse_train_csv(
        &train_bytes,
        treatment,
        outcome,
        covariates,
        &expected_headers,
    )?;
    if dataset.n() != declaration.n_rows {
        bail!(
            "n_rows no coincide en train: declarado {}, observado {}",
            declaration.n_rows,
            dataset.n()
        );
    }
    dataset
        .validate_schema(treatment, outcome, covariates)
        .context("esquema en train")?;

    let input = laboratorio_cate::dataset::InputEvidence {
        split: "train".to_string(),
        path: train_path,
        n_rows: dataset.n(),
        sha256: observed_sha256,
    };
    Ok(TrainData {
        dataset,
        input,
        declarations_sha256,
    })
}

fn validate_scenario(scenario: &str) -> Result<()> {
    let path = Path::new(scenario);
    if path.is_absolute() {
        bail!("el escenario debe ser una ruta relativa");
    }
    let mut has_component = false;
    for component in path.components() {
        match component {
            Component::Normal(_) => has_component = true,
            Component::ParentDir => {
                bail!("el escenario no puede contener '..'");
            }
            Component::Prefix(_) | Component::RootDir => {
                bail!("el escenario no puede contener prefijos ni raíces");
            }
            Component::CurDir => {
                bail!("el escenario no puede contener '.'");
            }
        }
    }
    if !has_component {
        bail!("el escenario no puede estar vacío");
    }
    Ok(())
}

fn expected_headers(
    treatment: &str,
    outcome: &str,
    covariates: &[String],
) -> Result<BTreeSet<String>> {
    let requested = std::iter::once("row_id")
        .chain(std::iter::once(treatment))
        .chain(std::iter::once(outcome))
        .chain(covariates.iter().map(String::as_str));
    let mut expected = BTreeSet::new();
    for name in requested {
        if name.trim().is_empty() {
            bail!("los nombres de columnas solicitadas no pueden estar vacíos");
        }
        if !expected.insert(name.to_string()) {
            bail!("columna repetida en el esquema solicitado: {name}");
        }
    }
    Ok(expected)
}

fn read_under(dataset_dir: &Path, file_name: &str) -> Result<(PathBuf, Vec<u8>)> {
    let path = dataset_dir
        .join(file_name)
        .canonicalize()
        .with_context(|| format!("canonicalizando {file_name}"))?;
    if !path.starts_with(dataset_dir) {
        bail!("{file_name} escapa del directorio del escenario");
    }
    let bytes = fs::read(&path).with_context(|| format!("leyendo {}", path.display()))?;
    Ok((path, bytes))
}

fn validate_declared_sha256(declared: &str) -> Result<()> {
    let valid = declared.len() == 64
        && declared
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte));
    if !valid {
        bail!("el SHA-256 declarado para train debe ser hexadecimal minúsculo de 64 caracteres");
    }
    Ok(())
}

fn parse_train_csv(
    bytes: &[u8],
    treatment: &str,
    outcome: &str,
    covariates: &[String],
    expected: &BTreeSet<String>,
) -> Result<laboratorio_cate::dataset::Dataset> {
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(true)
        .from_reader(bytes);
    let headers = reader
        .headers()
        .context("leyendo encabezados de observed_train.csv")?
        .clone();

    let forbidden = ["y0", "y1", "tau", "interventions", "score_post"];
    let mut observed = BTreeSet::new();
    for header in headers.iter() {
        if header.trim().is_empty() {
            bail!("observed_train.csv contiene encabezados vacíos");
        }
        if !observed.insert(header.to_string()) {
            bail!("encabezado duplicado en observed_train.csv: {header}");
        }
        if forbidden.contains(&header) || header.starts_with("truth_") {
            bail!("columna prohibida en una entrada observada: {header}");
        }
        if !expected.contains(header) {
            bail!("encabezado adicional o no permitido en train: {header}");
        }
    }
    if let Some(missing) = expected.difference(&observed).next() {
        bail!("falta el encabezado requerido en train: {missing}");
    }

    let mut columns: BTreeMap<String, Vec<f64>> = expected
        .iter()
        .filter(|name| name.as_str() != "row_id")
        .map(|name| (name.clone(), Vec::new()))
        .collect();
    let mut row_ids = Vec::new();
    let mut unique_ids = BTreeSet::new();
    for (row_index, record) in reader.records().enumerate() {
        let record =
            record.with_context(|| format!("leyendo registro {} de train", row_index + 1))?;
        if record.len() != headers.len() {
            bail!("registro con longitud inconsistente en observed_train.csv");
        }
        for (index, header) in headers.iter().enumerate() {
            let value = &record[index];
            if header == "row_id" {
                if value.trim().is_empty() {
                    bail!("row_id vacío en train, registro {}", row_index + 1);
                }
                if !unique_ids.insert(value.to_string()) {
                    bail!("row_id duplicado en train: {value}");
                }
                row_ids.push(value.to_string());
            } else {
                let parsed: f64 = value.parse().with_context(|| {
                    format!(
                        "valor no numérico en train, registro {}, columna {header}: {value}",
                        row_index + 1
                    )
                })?;
                if !parsed.is_finite() {
                    bail!(
                        "valor no finito en train, registro {}, columna {header}",
                        row_index + 1
                    );
                }
                columns
                    .get_mut(header)
                    .expect("encabezado validado e inicializado")
                    .push(parsed);
            }
        }
    }
    if row_ids.is_empty() {
        bail!("train no contiene observaciones");
    }

    // Conserva los argumentos en esta llamada para documentar el esquema exacto validado arriba.
    debug_assert!(expected.contains(treatment));
    debug_assert!(expected.contains(outcome));
    debug_assert!(covariates.iter().all(|name| expected.contains(name)));
    Ok(laboratorio_cate::dataset::Dataset { row_ids, columns })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    const VALID_CSV: &[u8] = b"row_id,d,y,x,w\n\
r1,0,1.5,0,2\n\
r2,1,2.0,1,3\n\
r3,0,0.5,2,4\n\
r4,1,3.0,3,5\n";
    const VALID_N_ROWS: usize = 4;

    fn covariates() -> Vec<String> {
        vec!["x".to_string(), "w".to_string()]
    }

    fn write_case(
        root: &Path,
        scenario: &str,
        train_csv: &[u8],
        declared_file: &str,
        declared_sha256: Option<String>,
        declared_n_rows: usize,
    ) -> PathBuf {
        let dataset_dir = root
            .join("data_benchmark_causal/causal_benchmark_synthetic/datasets")
            .join(scenario);
        fs::create_dir_all(&dataset_dir).unwrap();
        fs::write(dataset_dir.join("observed_train.csv"), train_csv).unwrap();
        let train_sha256 = declared_sha256.unwrap_or_else(|| sha256_bytes(train_csv));
        let declarations = serde_json::json!({
            "splits": {
                "train": {
                    "file": declared_file,
                    "file_sha256": train_sha256,
                    "n_rows": declared_n_rows,
                },
                "validation": {
                    "file": "observed_validation.csv",
                    "file_sha256": "0".repeat(64),
                    "n_rows": 1,
                },
                "test": {
                    "file": "observed_test.csv",
                    "file_sha256": "0".repeat(64),
                    "n_rows": 1,
                },
            }
        });
        fs::write(
            dataset_dir.join("splits.json"),
            serde_json::to_vec_pretty(&declarations).unwrap(),
        )
        .unwrap();
        dataset_dir
    }

    #[test]
    fn loads_train_when_validation_and_test_do_not_exist() {
        let temp = TempDir::new().unwrap();
        let dataset_dir = write_case(
            temp.path(),
            "synthetic",
            VALID_CSV,
            "observed_train.csv",
            None,
            VALID_N_ROWS,
        );

        let loaded = load_train_only(temp.path(), "synthetic", "d", "y", &covariates()).unwrap();

        assert_eq!(loaded.dataset.n(), VALID_N_ROWS);
        assert_eq!(loaded.input.split, "train");
        assert_eq!(loaded.input.n_rows, VALID_N_ROWS);
        assert_eq!(loaded.input.sha256, sha256_bytes(VALID_CSV));
        assert_eq!(
            loaded.input.path,
            dataset_dir
                .join("observed_train.csv")
                .canonicalize()
                .unwrap()
        );
        assert_eq!(
            loaded.declarations_sha256,
            sha256_bytes(&fs::read(dataset_dir.join("splits.json")).unwrap())
        );
        assert!(!dataset_dir.join("observed_validation.csv").exists());
        assert!(!dataset_dir.join("observed_test.csv").exists());
    }

    #[test]
    fn ignores_existing_validation_and_test_with_forbidden_columns() {
        let temp = TempDir::new().unwrap();
        let dataset_dir = write_case(
            temp.path(),
            "synthetic",
            VALID_CSV,
            "observed_train.csv",
            None,
            VALID_N_ROWS,
        );
        let forbidden_csv = b"row_id,d,y,x,w,tau,truth_effect\nr9,0,9,9,9,999,999\n";
        fs::write(dataset_dir.join("observed_validation.csv"), forbidden_csv).unwrap();
        fs::write(dataset_dir.join("observed_test.csv"), forbidden_csv).unwrap();

        let loaded = load_train_only(temp.path(), "synthetic", "d", "y", &covariates()).unwrap();

        assert_eq!(loaded.dataset.n(), VALID_N_ROWS);
        assert!(!loaded.dataset.columns.contains_key("tau"));
        assert!(!loaded.dataset.columns.contains_key("truth_effect"));
    }

    #[test]
    fn rejects_tau_or_truth_columns_in_train() {
        let temp = TempDir::new().unwrap();
        for (scenario, forbidden) in [("with-tau", "tau"), ("with-truth", "truth_effect")] {
            let csv = format!("row_id,d,y,x,w,{forbidden}\nr1,0,1,2,3,9\nr2,1,2,3,4,9\n");
            write_case(
                temp.path(),
                scenario,
                csv.as_bytes(),
                "observed_train.csv",
                None,
                2,
            );

            let error =
                load_train_only(temp.path(), scenario, "d", "y", &covariates()).unwrap_err();
            assert!(error.to_string().contains("columna prohibida"));
        }
    }

    #[test]
    fn rejects_incorrect_train_declarations() {
        let temp = TempDir::new().unwrap();
        let cases = [
            (
                "wrong-name",
                "other.csv",
                None,
                VALID_N_ROWS,
                "observed_train.csv",
            ),
            (
                "wrong-hash",
                "observed_train.csv",
                Some("0".repeat(64)),
                VALID_N_ROWS,
                "SHA-256 no coincide",
            ),
            (
                "wrong-n",
                "observed_train.csv",
                None,
                VALID_N_ROWS + 1,
                "n_rows no coincide",
            ),
        ];
        for (scenario, file, sha256, n_rows, expected_error) in cases {
            write_case(temp.path(), scenario, VALID_CSV, file, sha256, n_rows);
            let error =
                load_train_only(temp.path(), scenario, "d", "y", &covariates()).unwrap_err();
            assert!(
                error.to_string().contains(expected_error),
                "error inesperado para {scenario}: {error:#}"
            );
        }
    }

    #[test]
    fn rejects_scenario_escape_before_touching_the_official_root() {
        let temp = TempDir::new().unwrap();
        let nonexistent_root = temp.path().join("official-root-does-not-exist");

        let error =
            load_train_only(&nonexistent_root, "../escape", "d", "y", &covariates()).unwrap_err();

        assert!(error.to_string().contains("'..'"));
    }

    #[test]
    fn rejects_additional_and_duplicate_headers() {
        let temp = TempDir::new().unwrap();
        let cases = [
            (
                "additional-header",
                "row_id,d,y,x,w,extra\nr1,0,1,2,3,9\nr2,1,2,3,4,9\n",
                "adicional o no permitido",
            ),
            (
                "duplicate-header",
                "row_id,d,y,x,x,w\nr1,0,1,2,3,4\nr2,1,2,3,4,5\n",
                "encabezado duplicado",
            ),
        ];
        for (scenario, csv, expected_error) in cases {
            write_case(
                temp.path(),
                scenario,
                csv.as_bytes(),
                "observed_train.csv",
                None,
                2,
            );
            let error =
                load_train_only(temp.path(), scenario, "d", "y", &covariates()).unwrap_err();
            assert!(
                error.to_string().contains(expected_error),
                "error inesperado para {scenario}: {error:#}"
            );
        }
    }
}
