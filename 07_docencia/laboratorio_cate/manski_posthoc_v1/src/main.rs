use std::{env, error::Error, fs, path::Path};

const CANDIDATE_ID: &str = "013c78e42c819c7a5d1d5db39659546cbe90cd3cfa091a754e60b34fc58ae54a__013c78e42c819c7a5d1d5db39659546cbe90cd3cfa091a754e60b34fc58ae54a__ipw__ridge_0.1";
const DAG_SHA256: &str = "13c0888a3f22b422ef8e38bbeb1f0c2ff443c14f6e9108401d4fd4747d376035";
const INPUT_SHA256: &str = "9af867184cb26c7f528e792661fae1836ea342c42010fa79ea27a8c67b80825d";

#[derive(Debug)]
struct Bounds {
    n: usize,
    n1: usize,
    p: f64,
    mean1: f64,
    mean0: f64,
    lower_y: f64,
    upper_y: f64,
    e_y1: [f64; 2],
    e_y0: [f64; 2],
    ate: [f64; 2],
}

fn calculate(rows: &[(f64, f64)]) -> Result<Bounds, String> {
    if rows.is_empty() || rows.iter().any(|(y, d)| !y.is_finite() || !d.is_finite()) {
        return Err("se requieren resultados finitos y al menos una fila".into());
    }
    if rows.iter().any(|(_, d)| *d != 0.0 && *d != 1.0) {
        return Err("treatment debe ser binario".into());
    }
    let n = rows.len();
    let n1 = rows.iter().filter(|(_, d)| *d == 1.0).count();
    if n1 == 0 || n1 == n {
        return Err("se necesitan unidades tratadas y controles".into());
    }
    let n0 = n - n1;
    let sum1: f64 = rows.iter().filter(|(_, d)| *d == 1.0).map(|(y, _)| y).sum();
    let sum0: f64 = rows.iter().filter(|(_, d)| *d == 0.0).map(|(y, _)| y).sum();
    let lower_y = rows.iter().map(|(y, _)| *y).fold(f64::INFINITY, f64::min);
    let upper_y = rows
        .iter()
        .map(|(y, _)| *y)
        .fold(f64::NEG_INFINITY, f64::max);
    let p = n1 as f64 / n as f64;
    let mean1 = sum1 / n1 as f64;
    let mean0 = sum0 / n0 as f64;
    let e_y1 = [
        p * mean1 + (1.0 - p) * lower_y,
        p * mean1 + (1.0 - p) * upper_y,
    ];
    let e_y0 = [
        (1.0 - p) * mean0 + p * lower_y,
        (1.0 - p) * mean0 + p * upper_y,
    ];
    let ate = [e_y1[0] - e_y0[1], e_y1[1] - e_y0[0]];
    Ok(Bounds {
        n,
        n1,
        p,
        mean1,
        mean0,
        lower_y,
        upper_y,
        e_y1,
        e_y0,
        ate,
    })
}

fn parse_observed_train(csv: &str) -> Result<Vec<(f64, f64)>, String> {
    let mut lines = csv.lines();
    let header = lines.next().ok_or("CSV vacío")?;
    let columns: Vec<&str> = header.split(',').collect();
    let find = |name: &str| {
        columns
            .iter()
            .position(|c| *c == name)
            .ok_or(format!("falta {name}"))
    };
    let d_index = find("treatment")?;
    let y_index = find("outcome")?;
    lines
        .map(|line| {
            let fields: Vec<&str> = line.split(',').collect();
            let y = fields
                .get(y_index)
                .ok_or("fila sin outcome")?
                .parse::<f64>()
                .map_err(|e| e.to_string())?;
            let d = fields
                .get(d_index)
                .ok_or("fila sin treatment")?
                .parse::<f64>()
                .map_err(|e| e.to_string())?;
            Ok((y, d))
        })
        .collect()
}

fn write_new_or_identical(path: &Path, content: &str) -> Result<(), Box<dyn Error>> {
    if path.exists() {
        if fs::read_to_string(path)? != content {
            return Err(format!(
                "{} ya existe con contenido distinto; no se sobrescribe",
                path.display()
            )
            .into());
        }
    } else {
        fs::write(path, content)?;
    }
    Ok(())
}

fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 3 {
        return Err("uso: manski_posthoc_v1 <observed_train.csv> <directorio_salida>".into());
    }
    if ["observed_test", "truth", "counterfactual"]
        .iter()
        .any(|s| args[1].contains(s))
    {
        return Err("entrada prohibida: este cálculo solo admite observed_train".into());
    }
    let rows = parse_observed_train(&fs::read_to_string(&args[1])?)?;
    if rows.len() != 448 {
        return Err(format!("se esperaban 448 filas de train; llegaron {}", rows.len()).into());
    }
    let b = calculate(&rows)?;
    let width = b.ate[1] - b.ate[0];
    let includes_zero = b.ate[0] <= 0.0 && 0.0 <= b.ate[1];
    let json = format!(
        concat!(
            "{{\n",
            "  \"schema_version\": \"1.0\",\n",
            "  \"status\": \"posthoc_diagnostic_not_a_gate_or_rescue\",\n",
            "  \"candidate_id\": \"{}\",\n",
            "  \"source_dag_sha256\": \"{}\",\n",
            "  \"input\": \"observed_train.csv\",\n",
            "  \"input_sha256\": \"{}\",\n",
            "  \"method\": \"Manski ATE bounds without conditional ignorability\",\n",
            "  \"n\": {},\n  \"n_treated\": {},\n  \"p_treated\": {},\n",
            "  \"mean_y_d1\": {},\n  \"mean_y_d0\": {},\n",
            "  \"support_y\": [{}, {}],\n",
            "  \"support_source\": \"observed sample minimum and maximum; population support not guaranteed\",\n",
            "  \"e_y1\": [{}, {}],\n  \"e_y0\": [{}, {}],\n",
            "  \"ate\": [{}, {}],\n  \"width\": {},\n  \"includes_zero\": {},\n",
            "  \"point_identified\": false,\n  \"uses_candidate_model\": false,\n",
            "  \"changes_previous_gates\": false,\n  \"holdout_opened\": false,\n",
            "  \"cate_bound\": false\n",
            "}}\n"
        ),
        CANDIDATE_ID,
        DAG_SHA256,
        INPUT_SHA256,
        b.n,
        b.n1,
        b.p,
        b.mean1,
        b.mean0,
        b.lower_y,
        b.upper_y,
        b.e_y1[0],
        b.e_y1[1],
        b.e_y0[0],
        b.e_y0[1],
        b.ate[0],
        b.ate[1],
        width,
        includes_zero
    );
    let report = format!(
        concat!(
            "# Manski post hoc — candidato IPW ridge 0.1\n\n",
            "Cálculo descriptivo nuevo; no modifica la selección ni las puertas anteriores.\n\n",
            "- Candidato: `{}`\n- DAG de origen: `{}`\n",
            "- Estimando: ATE poblacional, **no CATE**; no depende del DAG ni del learner.\n",
            "- Datos: `observed_train.csv`, n = {} (tratados = {}); holdout cerrado.\n",
            "- Soporte muestral de Y: [{}, {}].\n",
            "- E[Y(1)]: [{}, {}].\n- E[Y(0)]: [{}, {}].\n",
            "- **Cota del ATE: [{}, {}]**; ancho = {}; incluye cero = {}.\n\n",
            "Los extremos muestrales no garantizan soporte poblacional; por tanto, ",
            "esto es una ilustración de sensibilidad, no identificación puntual ni validación del candidato.\n"
        ),
        CANDIDATE_ID,
        DAG_SHA256,
        b.n,
        b.n1,
        b.lower_y,
        b.upper_y,
        b.e_y1[0],
        b.e_y1[1],
        b.e_y0[0],
        b.e_y0[1],
        b.ate[0],
        b.ate[1],
        width,
        includes_zero
    );
    let output = Path::new(&args[2]);
    fs::create_dir_all(output)?;
    write_new_or_identical(&output.join("manski_result.json"), &json)?;
    write_new_or_identical(&output.join("report.md"), &report)?;
    println!("n={} n1={} n0={}", b.n, b.n1, b.n - b.n1);
    println!("media_y_d1={} media_y_d0={}", b.mean1, b.mean0);
    println!("soporte_y=[{}, {}]", b.lower_y, b.upper_y);
    println!(
        "ATE_Manski=[{}, {}] ancho={} incluye_cero={}",
        b.ate[0], b.ate[1], width, includes_zero
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("Error: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_form_reference() {
        let b = calculate(&[(1.0, 1.0), (3.0, 1.0), (0.0, 0.0), (2.0, 0.0)]).unwrap();
        assert_eq!(b.e_y1, [1.0, 2.5]);
        assert_eq!(b.e_y0, [0.5, 2.0]);
        assert_eq!(b.ate, [-1.0, 2.0]);
        assert_eq!(b.ate[1] - b.ate[0], 3.0);
    }

    #[test]
    fn rejects_empty_treatment_arm() {
        assert!(calculate(&[(1.0, 1.0), (2.0, 1.0)]).is_err());
    }
}
