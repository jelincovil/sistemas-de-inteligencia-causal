# Descubrimiento adaptativo CATE — informe sellado

> Solo train/validation. No se abrió test, no se creó ledger y no se autoriza producción. El cribado reutiliza validation de forma adaptativa; no es confirmación ni PEHE.

## Pruebas estructurales

| DAG | Refutado | Estado | Motivos |
|---|---|---|---|
| dag_completo | false | discarded_before_cate_fitting | SMD ponderado máximo por encima del umbral |
| dag_reducido | false | discarded_before_cate_fitting | SMD ponderado máximo por encima del umbral |

Familia de pruebas: Simes dentro de las dos aristas de cada exposición y Benjamini-Hochberg sobre todas las exposiciones de todos los DAGs prerregistrados; alpha=0.05.

## Candidatos y auditoría completa de descartes

| DAG | Learner | Ridge | Repeticiones | DR-loss | Ratio baseline | Finalista | Elegible | Estado | Motivos |
|---|---|---:|---:|---:|---:|---|---|---|---|
| dag_completo | Ipw | 0.100 | 0 | NA | NA | false | false | discarded_before_cate_fitting | SMD ponderado máximo por encima del umbral |
| dag_completo | Ipw | 1.000 | 0 | NA | NA | false | false | discarded_before_cate_fitting | SMD ponderado máximo por encima del umbral |
| dag_completo | Ipw | 10.000 | 0 | NA | NA | false | false | discarded_before_cate_fitting | SMD ponderado máximo por encima del umbral |
| dag_completo | Dr | 0.100 | 0 | NA | NA | false | false | discarded_before_cate_fitting | SMD ponderado máximo por encima del umbral |
| dag_completo | Dr | 1.000 | 0 | NA | NA | false | false | discarded_before_cate_fitting | SMD ponderado máximo por encima del umbral |
| dag_completo | Dr | 10.000 | 0 | NA | NA | false | false | discarded_before_cate_fitting | SMD ponderado máximo por encima del umbral |
| dag_reducido | Ipw | 0.100 | 0 | NA | NA | false | false | discarded_before_cate_fitting | SMD ponderado máximo por encima del umbral |
| dag_reducido | Ipw | 1.000 | 0 | NA | NA | false | false | discarded_before_cate_fitting | SMD ponderado máximo por encima del umbral |
| dag_reducido | Ipw | 10.000 | 0 | NA | NA | false | false | discarded_before_cate_fitting | SMD ponderado máximo por encima del umbral |
| dag_reducido | Dr | 0.100 | 0 | NA | NA | false | false | discarded_before_cate_fitting | SMD ponderado máximo por encima del umbral |
| dag_reducido | Dr | 1.000 | 0 | NA | NA | false | false | discarded_before_cate_fitting | SMD ponderado máximo por encima del umbral |
| dag_reducido | Dr | 10.000 | 0 | NA | NA | false | false | discarded_before_cate_fitting | SMD ponderado máximo por encima del umbral |

## Coste medido

- Matriz completa de referencia: 36 candidato-repeticiones; eso implicaría 36 cross-fits de entrenamiento y 36 ajustes de soporte en la implementación no cacheada, a igualdad de máximo presupuesto.
- Ejecutado: 0 candidato-repeticiones, **0 cross-fits de entrenamiento por DAG/semilla**, 2 ajustes de soporte y 0 segundas etapas.
- Evaluadores de referencia: 0 en validation y 0 en train. Reutilizaciones de un nuisance entrenado: 0 segundas etapas sin repetir cross-fit.
- Cross-fits evitados frente a la matriz no cacheada: 36; ajustes de soporte evitados: 34.
- Tiempo interno de cribado y candidates: 0.001 s. Es una medición de esta ejecución, no una prueba de superioridad científica.

## Robustez final

**Omitida según preregistro:** no hubo finalistas elegibles. Se ejecutaron 0 ajustes de placebos. Manski, Rosenbaum y placebos no se usan para relajar puertas ni rescatar candidatos.

## Conclusión y siguiente evaluación

El resultado es una búsqueda más económica sobre evidencia observacional de desarrollo, no una validación de CATE, DAG o producción. El holdout consumido en v1 sigue intacto y no se recupera dividiéndolo. Confirmar un eventual finalista exige datos realmente independientes y un nuevo protocolo.
