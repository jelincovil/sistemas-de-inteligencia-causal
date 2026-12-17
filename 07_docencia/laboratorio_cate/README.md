# Laboratorio CATE aislado

Laboratorio en Rust para comparar dos DAGs declarados, IPW-learner y DR-learner, diagnósticos de soporte, cotas de Manski, sensibilidad de Rosenbaum y placebos. Está al lado del repositorio oficial y no lo integra, promueve ni modifica.

**Alcance:** investigación computacional sobre el escenario sintético IHDP. Los DAGs no están validados sustantivamente; las pérdidas DR/IPW son proxies observacionales, no PEHE. Ningún resultado certifica causalidad, CATE individual ni autorización para producción.

## Ubicación y permisos

Desde la raíz `prototipo_ml_causal`:

- código y configuración: `../laboratorio_cate/`;
- salidas: `../laboratorio_cate/runs/<protocol_id>/`;
- barrera de holdout: `../laboratorio_cate/holdout_ledger/`.

El workflow solo lee del oficial los datos observados autorizados y metadatos Git, y escribe bajo `laboratorio_cate`. No usa red, no ejecuta `make demo`/`make evidencia`, no importa el servicio y no escribe `artifacts/`, `evidencia/`, registro ni `champion`. Conserva las modificaciones preexistentes del oficial y compara un snapshot Git antes y después; no revierte nada.

La ejecución es autónoma, **sin evaluación humana de inicio a fin**. Una revisión humana posterior puede leer los artefactos, pero no forma parte de la selección ni habilita producción automáticamente.

## Resultado de la corrida `cate_ihdp_multiverso_v1`

La corrida terminó con `status=completed_one_holdout_evaluation` y superó la verificación integrada. **Los 12 candidatos CATE fueron inelegibles** en desarrollo por SMD ponderado máximo superior a `0.25` y por no mejorar el mejor baseline bajo DR-loss. Ambos DAGs conservaron el fallback `ConstantAte`; no se validó un CATE heterogéneo ni se autorizó producción.

El único holdout (`n=150`) produjo, para cada DAG, tau constante `4.41`, DR-loss `941.42` frente a `936.08` del baseline cero, y diferencia frente a cero `5.35` con IC descriptivo `[-37.93, 48.62]`. Estas cifras no son PEHE ni evidencia de efectos individuales. El ledger se conserva y este test no puede reabrirse para seguir probando métodos.

- [Síntesis de resultados, límites y trazabilidad](docs/RESULTADOS_CATE_IHDP_V1.md).
- [Informe automático de la corrida sellada](runs/cate_ihdp_multiverso_v1/report.md).
- [Manifiesto de hashes](runs/cate_ihdp_multiverso_v1/SHA256SUMS) y [estado de finalización](runs/cate_ihdp_multiverso_v1/completion.json).

## Protocolo congelado

`protocol.toml` fija antes de ver resultados:

- escenario `synthetic/ihdp`, 25 covariables y dos DAGs de trabajo;
- cinco pliegues, tres repeticiones y semillas deterministas;
- IPW y DR con segunda etapa ridge en `{0.1, 1, 10}`;
- recorte de propensión `[0.02, 0.98]`, soporte mínimo `0.8`, ESS mínimo `0.2`, SMD ponderado máximo `0.25` y ratio máximo frente al mejor baseline `1.0`;
- alpha `0.05` para independencias condicionales con corrección de multiplicidad;
- 50 permutaciones por placebo y DAG;
- reajuste de los modelos congelados con train+validation solo después de seleccionar en desarrollo;
- `negative_control_is_ineligible=false`: el control negativo computacional queda descriptivo y no bloquea holdout.

Un DAG refutado por la batería preregistrada no tiene candidatos elegibles. Las puertas de soporte, ESS, SMD y pérdida se aplican dentro de cada DAG; si ningún candidato pasa, se conserva un ATE DR constante como *fallback*, no como evidencia de CATE individual. No se elige un DAG ganador con test.

Manski y Rosenbaum no alteran puntuaciones ni predicciones. El placebo de asignación contrasta un *sharp null*: rechazarlo puede ser compatible con un efecto real y nunca bloquea por sí solo. El control negativo permutado también es computacional, no sustantivo. Solo su incompatibilidad activaría abstención pre-holdout si el protocolo fijara `negative_control_is_ineligible=true`; no es el caso de esta corrida.

## Ejecución única

Desde la raíz del oficial:

```sh
cargo run --manifest-path ../laboratorio_cate/Cargo.toml --release -- \
  run --config ../laboratorio_cate/protocol.toml
```

`run` ejecuta `preflight → develop → robustness → finalize → report → seal → verify`. Primero congela configuración, código, documentación, entradas de desarrollo y snapshot oficial. `observed_test.csv` no se abre en preflight, desarrollo ni robustez.

Inmediatamente antes de leer test se crea de forma exclusiva y persistente:

```text
../laboratorio_cate/holdout_ledger/USED_<identidad_test>.json
```

**No borrar, renombrar ni reutilizar el ledger.** Si la evaluación o una escritura posterior falla, el ledger permanece y ese mismo holdout no puede reabrirse; tampoco se reoptimizan DAG, learner, semillas o umbrales. Una evaluación nueva exige un dataset holdout independiente.

## Subcomandos

Todos aceptan `--config ../laboratorio_cate/protocol.toml`:

| Comando | Función |
|---|---|
| `preflight` | Preregistra y verifica train/validation; no abre test. |
| `develop` | Ejecuta tests DAG y la matriz de selección solo con train/validation. |
| `robustness` | Calcula diagnósticos en paralelo sin reordenar candidatos. |
| `finalize` | Abre una única vez test si la puerta lo permite, o registra abstención sin abrirlo. |
| `report` | Regenera `report.md` desde resultados guardados sin consultar datos. |
| `verify` | Verifica manifiesto y snapshot oficial. |

`preflight` puede releerse si nada cambió; desarrollo, robustez y finalización son inmutables. Los artefactos existentes impiden sobrescritura silenciosa.

## Sellado e integridad

Al final se escriben `report.md`, `completion.json` y `SHA256SUMS`. El manifiesto incluye todos los archivos de la corrida salvo sí mismo. Después del sellado, **volver a ejecutar `report` modifica un archivo sellado y hace fallar `verify`**; lo mismo ocurre al agregar, borrar o editar artefactos. En una corrida sellada usa solo `verify` y lectura.

`completion.json` marca explícitamente `human_evaluation_in_execution=false` y `production_authorized=false`. `holdout_predictions.csv` contiene 300 filas esperadas para esta configuración: 150 observaciones por cada uno de los dos DAGs/modelos congelados. No contiene verdad individual ni permite calcular PEHE.

## Validación técnica

```sh
cargo fmt --manifest-path ../laboratorio_cate/Cargo.toml -- --check
cargo test --manifest-path ../laboratorio_cate/Cargo.toml -- --test-threads=1
cargo build --manifest-path ../laboratorio_cate/Cargo.toml --release
cargo run --manifest-path ../laboratorio_cate/Cargo.toml --release -- \
  verify --config ../laboratorio_cate/protocol.toml
```

`verify` solo es aplicable cuando existe una corrida sellada.
