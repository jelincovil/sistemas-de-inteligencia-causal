# Preregistro: descubrimiento adaptativo CATE en IHDP

**Protocolo:** `cate_descubrimiento_ihdp_v1` · **Estado:** preregistrado, pendiente de ejecución · **Alcance:** solo desarrollo exploratorio.

## Pregunta y límites

Se investiga si una búsqueda por etapas reduce ajustes redundantes al explorar pseudo-CATE con IPW y DR, sin modificar los umbrales científicos de v1. El ahorro computacional no sustituye validez, identificación o evaluación independiente. No se usará ningún resultado del test v1 para escoger candidatos, umbrales, semillas o DAGs.

Solo se admiten `observed_train.csv`, `observed_validation.csv` y sus declaraciones en `splits.json`. La ejecución no contiene rutina de apertura de test ni de ledger. Se prohíben truth, contrafactuales, PEHE, promoción automática y modificación del oficial.

## Candidatos y evaluadores

Se mantienen los DAGs `dag_completo` y `dag_reducido`, `IPW-learner`, `DR-learner` y ridge `{0.1, 1, 10}` declarados en TOML. En cada repetición se comparte la misma descomposición en folds para todos los candidatos de un DAG. El CATE se ajusta sobre las variables en la unión de padres declarados del tratamiento y del outcome. Los nuisances usan 5 folds, regularizaciones y clipping idénticos a v1.

Para cada semilla, el evaluador DR e IPW de validación se construye con todas las covariables permitidas y se comparte entre candidatos. La métrica primaria es la media de `MSE(tau_hat, dr_pseudo_validation)`. Se conserva la comparación contra el mejor baseline cero/constante por repetición y el ratio medio `<= 1`. No son PEHE ni error individual verdadero. El ranking entre DAGs es organización experimental, no evidencia sobre la estructura causal verdadera.

## Algoritmo detallado

1. Calcular `test_dags(train)` y toda su familia BH antes de observar métricas CATE. Los DAGs refutados se marcan y, por preregistro, no se ajustan.
2. Para repetición 0, calcular una vez por DAG el diagnóstico train→validation: soporte >= 0.8, ESS >= 0.2 y máximo |SMD| ponderado <= 0.25. Un fallo impide ajustar ese DAG en esa ronda. Se calcula de nuevo en ampliaciones; si falla después, los candidatos activos retienen las repeticiones anteriores como audit trail pero no avanzan.
3. Para cada `(DAG, semilla)`, calcular `crossfit_nuisance(train)` solo si hay candidatos activos y el soporte pasa. Una sola `NuisancePrediction` alimenta todas las combinaciones `{IPW, DR} × ridge`.
4. Baseline y evaluador común se calculan por repetición solo cuando hace falta; nunca una vez por candidato.
5. Ronda 1 = 1 repetición para cada candidato que pase el cribado. Después, descartar los que ya no cumplen ratio DR/baseline <= 1; del resto conservar los `ceil(n/2)` mejores por DR-loss provisional (máximo completo sujeto al presupuesto final). Empates: DR antes que IPW, ridge mayor antes que menor e ID ascendente.
6. Ronda 2 = acumular 3 repeticiones por superviviente, reaprovechando las ya guardadas. No se repiten cross-fits antiguos.
7. Agrupar los que completan 3 repeticiones y reevaluar condiciones de DAG/soporte/ESS/SMD y ratio. Elegir hasta 2 finalistas por la misma ordenación provisional. Los demás completos permanecen como `completed_not_finalist`, sin alegar fallo científico adicional.
8. Solo los finalistas elegibles generan `DagSelection` y pasan a `run_robustness` de v1. Manski y Rosenbaum son diagnósticos globales; los placebos no certifican causalidad ni entran al ranking. `negative_control_is_ineligible=false`, por lo que sus resultados no habilitan una confirmación.
9. Si no hay elegibles, escribir `robustness_skipped.json` sin ejecutar permutaciones. En todos los casos `holdout_opened=false`, `ledger_created=false`, `production_authorized=false`.
10. Guardar reporte completo con descartes, soporte, repeats, contadores básicos y tiempo observado; sellar salidas con SHA-256 y verificar snapshots del árbol oficial.

## Auditable pero no confirmatorio

Se registrará el número teórico de entrenamientos de la matriz exhaustiva con el máximo de repeticiones y los ajustes realmente necesarios. Las comparaciones de cómputo serán descriptivas, sin afirmar equivalencia de selección. La elección adaptativa sobre validation cambia su interpretación frecuentista; no la convierte en evidencia confirmatoria. Un nuevo protocolo deberá usar datos independientes si quiere confirmar un hallazgo.

## Cierre

Los datos ya usados en v1 no pueden convertirse en un holdout nuevo por partición o renombrado. No se tocará `../runs/cate_ihdp_multiverso_v1` ni `../holdout_ledger`. La verificación posterior de v1 se ejecutará con su binario/configuración originales. La interpretación metodológica y las fuentes consultadas están en `../docs/PROTOCOLO_EVALUACION_CATE_DAGS.md` y `../docs/RESULTADOS_CATE_IHDP_V1.md`.
