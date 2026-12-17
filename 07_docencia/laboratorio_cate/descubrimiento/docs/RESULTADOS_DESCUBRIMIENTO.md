# Resultados del descubrimiento CATE adaptativo

## Estado y alcance

- **Protocolo:** `cate_descubrimiento_ihdp_v1`.
- **Corrida finalizada:** 2026-11-18 00:21:16 UTC; estado `completed_discovery_no_eligible_candidates`.
- **Datos usados:** IHDP observacional, `observed_train.csv` (448 filas), `observed_validation.csv` (149 filas) y `splits.json`.
- **No usado:** test, respuestas causales verdaderas, contrafactuales ni PEHE.
- **Aislamiento:** el workflow no modificó el prototipo oficial, no abrió holdout, no creó un ledger y no autorizó producción; `human_evaluation_in_execution=false`.

Este documento resume resultados ya sellados. No forma parte de los artefactos inmutables del run ni sustituye a su informe y manifiesto.

## Estrategia eficiente aplicada

La matriz preregistrada contiene dos DAGs por dos learners (IPW y DR) por tres penalizaciones ridge (`0.1`, `1`, `10`): 12 candidatos. En vez de ajustarlos todos con tres repeticiones, el flujo aplica:

1. pruebas estructurales por DAG, con Simes dentro de cada exposición y Benjamini-Hochberg sobre la familia;
2. cribado de soporte y balance por `(DAG, repetición)` antes de cualquier ajuste CATE;
3. caché de nuisances cross-fitted para compartirlos entre IPW/DR y los valores ridge compatibles;
4. successive halving con presupuestos acumulativos de una y tres repeticiones;
5. como máximo dos finalistas y todas las puertas preregistradas;
6. Manski, Rosenbaum y 20 placebos solamente para finalistas elegibles.

Validación se reutiliza adaptativamente para selección, de modo que el DR-MSE de pseudo-outcomes es una métrica exploratoria, no confirmación ni error individual de CATE.

## Resultado por etapa

### Pruebas estructurales

| DAG | Exposiciones omitidas probadas | Menor p ajustada BH | Refutado | Lectura |
|---|---:|---:|---|---|
| `dag_completo` | 0 | No aplicable | No | No ofrece restricciones omitidas que probar; no queda verificado. |
| `dag_reducido` | 19 | 1.0 | No | No refutado en esta batería, con potencia y alcance limitados; no queda verificado. |

### Soporte y balance

El umbral preregistrado exige SMD ponderado absoluto máximo `<= 0.25`, fracción de soporte `>= 0.80` y ESS `>= 0.20`.

| DAG | n validation | Soporte | ESS | SMD ponderado máximo | Decisión |
|---|---:|---:|---:|---:|---|
| `dag_completo` | 149 | 1.000 | 0.7173 | **0.3699 > 0.25** | Descartado antes de CATE. |
| `dag_reducido` | 149 | 1.000 | 0.8458 | **0.2738 > 0.25** | Descartado antes de CATE. |

Ambos DAGs superaron soporte y ESS, pero fallaron balance. El fallo se propagó a sus seis candidatos sin repetir el diagnóstico por learner o ridge.

### Candidatos y selección

| Etapa | Resultado |
|---|---:|
| Candidatos preregistrados | 12 |
| Candidato-repeticiones completadas | 0 |
| Candidatos con DR-loss comparable | 0 |
| Finalistas | 0 |
| Finalistas elegibles | 0 |

Los 12 candidatos quedaron en `discarded_before_cate_fitting`; no se calculó DR-loss, ratio frente a baseline ni PEHE. No se relajaron umbrales para rescatar ningún candidato y no hay base para comparar IPW con DR en esta ejecución.

## Coste de referencia frente a coste medido

La referencia es la matriz completa a tres repeticiones por candidato en la implementación no cacheada; no es una estimación de coste computacional universal.

| Recurso | Matriz completa de referencia | Ejecutado | Evitado |
|---|---:|---:|---:|
| Candidato-repeticiones | 36 | 0 | 36 |
| Cross-fits de entrenamiento | 36 | 0 | 36 |
| Ajustes de soporte | 36 | 2 | 34 |
| Segundas etapas | No ejecutadas en la referencia teórica | 0 | No aplica |
| Placebos al final | Condicionados a elegibilidad | 0 | No se ejecutó robustez |

El tiempo interno registrado de cribado y candidates fue aproximadamente `0.00076 s`; el informe lo redondea a `0.001 s`. Es solo una medición de esta ejecución y no demuestra superioridad científica ni equivalencia con una selección exhaustiva.

## Robustez final y evaluación humana

No hubo finalistas elegibles. Por eso se escribió `robustness_skipped.json`, se omitieron Manski, Rosenbaum y placebos según el preregistro y se ejecutaron **0 ajustes de placebo**. Estas pruebas no deben convertirse en un mecanismo para relajar las puertas ni validar retrospectivamente candidatos descartados.

No se inició una promoción humana a producción porque no había candidato que evaluar para ese fin. El informe sellado sí queda disponible para revisión humana, pero no constituye una aprobación científica.

## Verificación y reproducibilidad

Antes de fijar la corrida pasaron `cargo fmt --check`, la compilación release, **8 tests del descubrimiento** y **26 tests de la implementación v1**. Después de la ejecución:

- `laboratorio_cate_descubrimiento verify --config ../laboratorio_cate/descubrimiento/protocol.toml`: **pasó**, sin apertura de holdout;
- `cargo run --manifest-path ../laboratorio_cate/Cargo.toml -- verify --config ../laboratorio_cate/protocol.toml`: **pasó**, con integridad del manifiesto v1.

La corrida incluye preregistro, configuración congelada, entradas y hashes, auditoría de todos los descartes, informe, estado de finalización y `SHA256SUMS`. La verificación solo lee y no reajusta modelos.

## Artefactos

- Informe sellado: `../runs/cate_descubrimiento_ihdp_v1/report.md` desde este documento; dentro del laboratorio, `descubrimiento/runs/cate_descubrimiento_ihdp_v1/report.md`.
- Auditoría: `descubrimiento/runs/cate_descubrimiento_ihdp_v1/discovery.json`.
- Robustez omitida: `descubrimiento/runs/cate_descubrimiento_ihdp_v1/robustness_skipped.json`.
- Estado: `descubrimiento/runs/cate_descubrimiento_ihdp_v1/completion.json`.
- Integridad: `descubrimiento/runs/cate_descubrimiento_ihdp_v1/SHA256SUMS`.

## Limitaciones y siguiente paso

El ahorro proviene principalmente de no gastar cómputo en DAGs que ya incumplían una puerta observable; no prueba que el descubrimiento produzca mejores estimaciones. El cribado adaptativo puede descartar opciones que habrían mejorado con más presupuesto y no certifica intercambiabilidad, positividad poblacional, DAG verdadero ni CATE individual. Para avanzar hace falta revisar el desequilibrio residual y formular un nuevo protocolo, sin reescribir esta corrida ni usar el holdout consumido en v1 para reoptimizar. Un eventual finalista requeriría datos realmente independientes para confirmación.

**Conclusión en una frase:** priorizar pruebas estructurales y de soporte, compartir nuisances y reservar la robustez para finalistas evitó aquí 36 cross-fits y 34 ajustes de soporte, pero ningún candidato quedó elegible y no se validó CATE ni se autorizó producción.
