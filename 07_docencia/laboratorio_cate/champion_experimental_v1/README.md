# Champion experimental v1 — cierre sin promoción

Paquete aislado en `07_docencia/laboratorio_cate/champion_experimental_v1`, al lado y separado de `07_docencia/prototipo_ml_causal`. Registra el candidato IPW con segunda etapa ridge `0.1` seleccionado manualmente por el usuario después de la matriz v3. **No es un champion oficial**: conserva el fallo de SMD, no reabre la selección y no autoriza producción.

## Alcance congelado

- Candidato, hipótesis, DAG, learner, ridge y repetición mediana se fijan en `protocol.toml` antes de calcular Rosenbaum o placebos.
- Entrada experimental: únicamente `observed_train.csv` y `splits.json`; no se lee validation en este paquete. Validation ya fue reutilizada aguas arriba en v3 y no cuenta como holdout independiente.
- Nunca se lee `observed_test.csv`, truth, `observed.csv`, `interventions.json`, `y0`, `y1`, `tau` ni outcomes contrafactuales; no se calcula PEHE ni se crea un ledger.
- Manski se reutiliza byte por byte desde `manski_posthoc_v1/manski_result.json`; no se recalcula ni se sustituye. Es ATE global, no CATE, no depende del candidato y sigue incluyendo cero.
- Rosenbaum usa la referencia cross-fitted de todas las covariables, clipping `[0.02, 0.98]`, emparejamiento greedy sin reemplazo por logit y Wilcoxon con aproximación normal unilateral.
- Los placebos usan 20 permutaciones, ChaCha8Rng, las semillas exactas de `robustness.rs` y p bilateral `(exceedances+1)/(R+1)`.
- Los diagnósticos nuevos no son puertas ni rescates. `negative_control_is_ineligible=false`; el control negativo de resultado es computacional/sintético.
- El resultado conserva `eligible_all_core_gates=false`, `production_authorized=false`, `holdout_opened=false` y `official_promoted=false`.

## Artefactos

`champion.json` es el registro experimental; `robustness.json` contiene Manski, Rosenbaum y ambos placebos; `model_spec.json` conserva el DAG gráfico, la interfaz operativa, el ajuste determinista y un digest de predicciones; `source_manifest.json` fija rutas y hashes de datos, reportes y código fuente; `report.md` resume los valores; `SHA256SUMS` sella protocolo, documentación, código local y resultados.

El modelo no se serializa con coeficientes inventados: se registra la especificación y se reproduce con `fit_candidate` usando la semilla mediana `development_seed(config, 1) + 13`. Las estructuras privadas del learner permanecen intactas.

## Validación previa

Desde `prototipo_ml_causal`:

```sh
cargo fmt --manifest-path ../laboratorio_cate/champion_experimental_v1/Cargo.toml
cargo test --manifest-path ../laboratorio_cate/champion_experimental_v1/Cargo.toml -- --test-threads=1
cargo clippy --manifest-path ../laboratorio_cate/champion_experimental_v1/Cargo.toml --all-targets -- -D warnings
cargo build --release --manifest-path ../laboratorio_cate/champion_experimental_v1/Cargo.toml
../laboratorio_cate/champion_experimental_v1/target/release/champion_experimental_v1 validate --protocol ../laboratorio_cate/champion_experimental_v1/protocol.toml
```

Con el protocolo inicialmente `execution_authorized=false`, `generate` se niega a ejecutar. Solo después de superar las comprobaciones anteriores se cambia esa autorización a `true`, sin alterar candidato, umbrales, semillas ni métodos.

## Generación, sello y verificación

```sh
../laboratorio_cate/champion_experimental_v1/target/release/champion_experimental_v1 generate --protocol ../laboratorio_cate/champion_experimental_v1/protocol.toml --output ../laboratorio_cate/champion_experimental_v1
../laboratorio_cate/champion_experimental_v1/target/release/champion_experimental_v1 verify --protocol ../laboratorio_cate/champion_experimental_v1/protocol.toml --output ../laboratorio_cate/champion_experimental_v1
```

`generate` usa `create_new`: no sobrescribe resultados existentes. La repetición independiente se dirige a `target/reproducibility` y se comparan los artefactos byte por byte; nunca se regenera el paquete sellado. `verify` solo lee y comprueba hashes y estados. No se ejecuta `workflow::finalize`, `run_all`, `ObservedData::load_test` ni el `verify` defectuoso de v3.

## Interpretación obligatoria

El cierre significa fin de esta experimentación y conservación de una referencia experimental reproducible. No significa CATE validado, DAG probado, ausencia de confusión, identificación puntual, superación de las cuatro puertas, promoción oficial ni preparación para producción. Confirmar exigiría otro protocolo y datos realmente independientes.
