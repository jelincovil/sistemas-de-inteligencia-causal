# Protocolo preregistrado de descubrimiento sistemático CATE v3

## Pregunta y estimandos operativos

La pregunta es qué candidatos de una matriz preregistrada cumplen cada diagnóstico en IHDP development. No se estima PEHE ni se afirma haber identificado el CATE verdadero. Los pseudo-outcomes DR e IPW de validation proporcionan métricas observacionales ruidosas y reutilizadas.

El pipeline causal de estimación conserva IPW-learner y DR-learner con cross-fitting, clipping `[0.02,0.98]`, propensity L2 `0.1`, outcome ridge `1` y segunda etapa ridge `[0.1,1,10]`. Double ML/Neyman se representa mediante el pseudo-outcome DR ortogonal y cross-fitting del DR-learner; no se añade una selección posterior por efecto o robustez.

## Identificación y especificación operativa

PC-stable usa 27 variables permitidas, ocho bootstraps por cada combinación de alpha `[0.01,0.05]` y profundidad `[1,2]`. Se conservan todos los resultados, conflictos de orientación y réplicas inválidas. La orientación temporal fija restricciones declaradas; no convierte el PDAG en un CPDAG demostrado.

Cada extensión acíclica se analiza dentro de `max_undirected_edges=20`, `max_orientation_states=50000`, `max_dags_per_pdag=128`, `max_adjustment_states_per_dag=50000` y `max_adjustment_sets_per_dag=128`. Estos límites son de cobertura, no de selección por desempeño. El reporte distingue búsqueda completa de truncada.

Para cada testigo `Z` no vacío verificado:

```text
adjustment_set = Z
treatment_parents = Z
outcome_parents = Z
negative_control_variable = bw
test_exposure_exclusions = true
```

Esta interfaz solo define nuisances y features CATE. No declara que `Z` sea el conjunto de padres gráficos reales ni exige `Pa(D)⊆Z` o `Pa(Y)⊆Z`. Los padres reales permanecen en el catálogo. DAGs distintos con el mismo `Z` comparten ejecución y todos sus orígenes; testigos distintos no se sobrescriben.

## Pruebas estructurales

`test_dags` contrasta, solo en train, exclusiones de exposiciones omitidas con corrección de multiplicidad preregistrada. Son restricciones parciales sobre la interfaz operativa, no una prueba completa del DAG original. No refutar puede deberse a baja potencia. El resultado se guarda en `dag_tests.json`, no forma parte de `passes_all_core_gates` y no sirve para descartar candidatos de la matriz sistemática.

## Evaluación y estados

Tres repeticiones. Las referencias de validation y los baselines cero/ATE DR se calculan una vez por repetición; el ATE DR constante se estima solo en train. Train nuisance por hipótesis usa `development_seed+13`; referencias y baselines usan `development_seed+77`.

Puertas core:

| Métrica | Agregación | Pasa |
|---|---|---|
| Soporte | mínimo entre tres repeticiones | `>=0.8` |
| ESS | mínimo entre tres repeticiones | `>=0.2` |
| SMD ponderado | máximo absoluto entre tres repeticiones | `<=0.25` |
| DR-loss/mejor baseline | media DR-loss / media del mejor baseline por repetición | `<=1` |

Una ratio con denominador no positivo o valor no finito es `no_evaluable`; nunca se reemplaza por epsilon o NaN serializado. Cada gate conserva valor, estado y razón. `passes_all_core_gates` exige las cuatro en `pasa`; pruebas estructurales y métricas descriptivas no se incorporan de forma ambigua.

DR-loss, IPW-loss, baseline y estabilidad de semillas se publican como descriptivos. En esos campos, el estado serializado `pasa` solo puede significar «valor finito calculado», no aprobación causal. IPW/DR se comparan por `(repeat,row_index)` concatenado, con Pearson, Spearman de rangos medios, RMSE y media/mediana/máximo de `|IPW-DR|`.

## Diagnósticos fuera de fase

Manski, Rosenbaum y placebos no se ejecutan en esta búsqueda: no son necesarios para producir predicciones CATE, no son gates de esta matriz y no se usan como rescate. `robustness_skipped.json` fija `placebo_model_fits=0`. Un protocolo futuro puede preregistrarlos por separado sin alterar esta corrida.

## Integridad y revisión

El preregistro congela código, configuración, documentación, exclusiones v1, snapshots del oficial y hashes de discovery/catálogo. Los artefactos se crean una sola vez, `completion.json` referencia los hashes cruzados y `SHA256SUMS` rechaza agregados, borrados o modificaciones. No hay holdout, ledger, test, truth, PEHE ni producción.

Validation ya se usó adaptativamente en v1. Incluso un candidato con todas las puertas core cumplidas sigue siendo exploratorio. Revisión humana posterior: comprobar cobertura, truncaciones, supuestos de identificación, estabilidad, discrepancia IPW/DR y necesidad de datos independientes; no reseleccionar sobre esta misma validation.

**Conclusión en una frase:** esta búsqueda sistemática caracteriza candidatos exploratorios sin convertir diagnósticos ni pseudo-loss reutilizado en validación causal o autorización de producción.
