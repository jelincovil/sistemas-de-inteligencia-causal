# Comparación pareada IPW y DR/Double ML — sin promoción

Paquete aislado en `07_docencia/laboratorio_cate/comparacion_ipw_dml_v1`, al lado y separado de `07_docencia/prototipo_ml_causal`. Completa la comparación explícitamente solicitada entre **IPW-learner** y **DR-learner/AIPW con cross-fitting (Double/Debiased ML para CATE)** sobre el mismo DAG, train, ridge 0.1 y semilla. No selecciona un nuevo ganador, no modifica el champion IPW sellado y no autoriza producción.

## Alcance congelado

- El brazo IPW se toma de `../champion_experimental_v1/robustness.json` con SHA-256 verificado; no se regenera ni se reescribe.
- El brazo DR se ajusta con `LearnerKind::Dr`: pseudo-resultados AIPW doblemente robustos, propensity logístico y resultados ridge con cross-fitting de 5 folds, y segunda etapa ridge 0.1.
- Hipótesis, DAG, learner, ridge, repetición mediana y semillas se fijan en `protocol.toml` antes de ejecutar Rosenbaum o placebos para DR.
- Entrada experimental: únicamente `observed_train.csv` y `splits.json`; no se lee validation en este paquete. Validation ya fue reutilizada aguas arriba en v3 y no cuenta como holdout independiente.
- Nunca se lee `observed_test.csv`, truth, `observed.csv`, `interventions.json`, `y0`, `y1`, `tau` ni outcomes contrafactuales; no se calcula PEHE ni se crea un ledger.
- Manski se reutiliza desde `manski_posthoc_v1/manski_result.json`: es ATE global ilustrativo, no CATE, no depende del learner y sigue incluyendo cero.
- Rosenbaum es un contraste emparejado compartido, no un estimador CATE por método.
- Los placebos se ejecutan por separado para IPW y DR con 20 permutaciones, ChaCha8Rng y p bilateral `(excedencias+1)/(R+1)`.
- Ningún diagnóstico cambia las puertas: IPW conserva 3/4 y DR 2/4. `negative_control_is_ineligible=false`; `bw` es un control negativo computacional/sintético.
- Permanecen bloqueados `eligible_all_core_gates`, `production_authorized`, `holdout_opened` y `official_promoted`.

## Artefactos

`dr_candidate.json` registra el brazo DR sin declararlo champion; `robustness.json` contiene sus placebos y los diagnósticos compartidos; `model_spec.json` conserva el DAG, la interfaz operativa, el ajuste determinista y el digest de predicciones; `comparison.md` presenta lado a lado IPW y Double ML; `source_manifest.json` fija rutas y hashes; `report.md` resume DR; `SHA256SUMS` sella todo.

No se inventan coeficientes serializados: el modelo se reproduce mediante `fit_candidate(train, operational_dag, dr, 0.1, base_config, candidate_seed)`.

## Validación previa

Desde `prototipo_ml_causal`:

```sh
cargo fmt --manifest-path ../laboratorio_cate/comparacion_ipw_dml_v1/Cargo.toml
cargo test --manifest-path ../laboratorio_cate/comparacion_ipw_dml_v1/Cargo.toml -- --test-threads=1
cargo clippy --manifest-path ../laboratorio_cate/comparacion_ipw_dml_v1/Cargo.toml --all-targets -- -D warnings
cargo build --release --manifest-path ../laboratorio_cate/comparacion_ipw_dml_v1/Cargo.toml
../laboratorio_cate/comparacion_ipw_dml_v1/target/release/comparacion_ipw_dml_v1 validate --protocol ../laboratorio_cate/comparacion_ipw_dml_v1/protocol.toml
```

Con `execution_authorized=false`, `generate` se detiene antes de cargar train. Solo después de las comprobaciones se cambia esa autorización a `true`, sin alterar método, DAG, umbrales ni semillas. Una vez vistos los resultados no se reselecciona ni se modifica la evaluación.

## Generación, sello y verificación

El resolvedor rechaza `--output` con `..`; se usa la ruta absoluta:

```sh
../laboratorio_cate/comparacion_ipw_dml_v1/target/release/comparacion_ipw_dml_v1 generate --protocol ../laboratorio_cate/comparacion_ipw_dml_v1/protocol.toml --output "/Users/enriquec/Edicion_libros/cursos II 2026/sistema-inteligencia-causal-estudiante-main/07_docencia/laboratorio_cate/comparacion_ipw_dml_v1"
../laboratorio_cate/comparacion_ipw_dml_v1/target/release/comparacion_ipw_dml_v1 verify --protocol ../laboratorio_cate/comparacion_ipw_dml_v1/protocol.toml --output "/Users/enriquec/Edicion_libros/cursos II 2026/sistema-inteligencia-causal-estudiante-main/07_docencia/laboratorio_cate/comparacion_ipw_dml_v1"
```

`generate` usa `create_new` y no sobrescribe resultados. La repetición independiente se dirige a `target/reproducibility` y los seis artefactos se comparan byte por byte. Después del sello solo se usa `verify`; no se ejecuta holdout, workflow oficial ni promoción.

## Interpretación obligatoria

Esta comparación demuestra que ambos estimadores fueron ejecutados bajo una configuración pareada y reproducible; no demuestra CATE válido, DAG correcto, ausencia de confusión, identificación puntual, superioridad de un método ni preparación para producción.
