# Búsqueda sistemática CATE v3

Laboratorio aislado en `07_docencia/laboratorio_cate/busqueda_cate_v3`, al lado y separado de `07_docencia/prototipo_ml_causal`. El prototipo oficial no se modifica, no se promocionan modelos y no se abre `observed_test.csv`.

## Alcance

El protocolo ejecuta 32 análisis PC-stable solo con `observed_train.csv`, conserva todos los PDAG y sus ocurrencias, enumera extensiones DAG dentro de límites preregistrados, verifica testigos backdoor `(DAG, Z)` y deduplica especificaciones operativas por `Z`. Las estructuras ya exploradas en v1 quedan excluidas mediante su corrida sellada; no se reetiquetan para repetirlas.

Cada hipótesis nueva con `Z` no vacío se evalúa con IPW-learner y DR-learner, ridge `[0.1, 1, 10]` y tres repeticiones. No hay halving, finalistas, límite de dos DAGs ni rescate por robustez. Validation ya fue usada en v1: los resultados son exploratorios y no constituyen confirmación independiente.

`Z` es una interfaz operativa común para `adjustment_set`, `treatment_parents`, `outcome_parents` y features CATE; no se afirma que contenga los padres gráficos reales. Los padres de cada extensión se conservan por separado en `systematic_catalog.json`.

## Puertas e interpretación

Las cuatro puertas core son:

- soporte mínimo entre repeticiones `>= 0.8`;
- ESS mínimo entre repeticiones `>= 0.2`;
- SMD ponderado absoluto máximo `<= 0.25`;
- ratio de medias DR-loss/mejor baseline `<= 1`.

Cada métrica se reporta como `pasa`, `no_pasa` o `no_evaluable`, con valor y razón. DR-loss, IPW-loss y estabilidad entre semillas son descriptivos, no aprobaciones causales. Las pruebas estructurales se conservan aparte y no entran en `passes_all_core_gates`. Manski, Rosenbaum y placebos se omiten en esta fase y se registra `robustness_skipped.json` con `placebo_model_fits=0`; no son gates ni mecanismos de rescate.

## Permisos y datos

- Lectura del oficial: `observed_train.csv`, `splits.json` y metadatos Git antes de seleccionar ejecutables; `observed_validation.csv` solo si hay ejecutables.
- Prohibido: `observed_test.csv`, truth, `y0`, `y1`, `tau`, PEHE, outcomes contrafactuales, `observed.csv` e `interventions.json`.
- Escritura: solo `busqueda_cate_v3/runs/cate_descubrimiento_ihdp_v3/`, con `create_new`; después de `SHA256SUMS`, solo lectura y `verify`.
- Sin holdout, ledger, producción, registro, promoción ni evaluación humana durante la ejecución. La revisión humana es posterior y no cambia selección ni umbrales.

## Comandos

Desde `prototipo_ml_causal`:

```sh
cargo fmt --manifest-path ../laboratorio_cate/busqueda_cate_v3/Cargo.toml
cargo test --manifest-path ../laboratorio_cate/busqueda_cate_v3/Cargo.toml -- --test-threads=1
cargo clippy --manifest-path ../laboratorio_cate/busqueda_cate_v3/Cargo.toml --all-targets -- -D warnings
cargo build --release --manifest-path ../laboratorio_cate/busqueda_cate_v3/Cargo.toml
```

Validación sin cargar datos experimentales ni escribir artefactos:

```sh
../laboratorio_cate/busqueda_cate_v3/target/release/laboratorio_cate_busqueda_cate_v3 validate --config ../laboratorio_cate/busqueda_cate_v3/protocol.toml
../laboratorio_cate/busqueda_cate_v3/target/release/laboratorio_cate_busqueda_cate_v3 audit-exclusions --config ../laboratorio_cate/busqueda_cate_v3/protocol.toml
```

`preflight` y `run` se detienen antes de leer datos o escribir mientras `execution_authorized=false`. Solo después de validar implementación, pruebas, documentación y ausencia de una corrida previa se cambia deliberadamente a `true` y se ejecuta:

```sh
../laboratorio_cate/busqueda_cate_v3/target/release/laboratorio_cate_busqueda_cate_v3 run --config ../laboratorio_cate/busqueda_cate_v3/protocol.toml
../laboratorio_cate/busqueda_cate_v3/target/release/laboratorio_cate_busqueda_cate_v3 verify --config ../laboratorio_cate/busqueda_cate_v3/protocol.toml
```

La respuesta empírica a «cuáles pasaron» está en `report.md` y `report_summary.json` de la corrida sellada. Si la rama no tiene hipótesis ejecutables, no hay CATE ni candidatos que hayan pasado. Mientras no exista una corrida completada y verificada, no se afirma ningún resultado experimental.
