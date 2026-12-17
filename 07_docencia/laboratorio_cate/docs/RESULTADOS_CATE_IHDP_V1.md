---
title: Resultados del laboratorio CATE IHDP v1
date: 2026-11-17
protocol_id: cate_ihdp_multiverso_v1
status: ejecutado_verificado_sin_cate_elegible
production_authorized: false
---

# Resultados del laboratorio CATE IHDP v1

## Conclusión y decisión

La ejecución autónoma terminó y verificó sus etapas `preflight → develop →
robustness → finalize → report → seal → verify`. **Ninguno de los 12 candidatos
CATE fue elegible en desarrollo**. Los dos DAGs conservaron el fallback `ConstantAte`;
no se obtuvo ni se evaluó como elegible un CATE heterogéneo validado.

El holdout IHDP se abrió una única vez después de congelar las selecciones y de
registrar el ledger. No se reseleccionó ningún DAG, learner, hiperparámetro,
semilla o umbral con sus resultados. **El resultado es negativo, se conserva y no
autoriza promoción al prototipo oficial ni a producción.**

Este informe interpretativo está fuera de la corrida sellada. Los datos primarios
son el [informe automático sellado](../runs/cate_ihdp_multiverso_v1/report.md) y
los JSON a los que enlaza este documento.

## 1. Identidad, aislamiento y reproducibilidad

| Elemento | Valor |
|---|---|
| Protocolo/corrida | `cate_ihdp_multiverso_v1` |
| Laboratorio | `../laboratorio_cate/`, hermano de `prototipo_ml_causal/` |
| Corrida sellada | `../laboratorio_cate/runs/cate_ihdp_multiverso_v1/` |
| Inicio del preregistro | `2026-11-17T22:52:07.554Z` |
| Apertura de test | `2026-11-17T22:52:19.199Z` |
| Finalización | `2026-11-17T22:52:19.372Z` |
| Configuración SHA-256 | `180a379adb704baa5c5b18ff24673759c1cceb49326aec5a5f6b973e9954d6ef` |
| Código SHA-256 | `602c7150d5434422807ef2e637450dab52190139ffa2559d84bbffc9294193b6` |
| Protocolo previo a resultados SHA-256 | `fc69c6a5815b89a6ee35731479095b98138b5245e899c16db35f8a2b523cf3cf` |
| Declaración de datos SHA-256 | `fb08d60fb571cae0b118aa849618014a62fd46665caaa9474b7f1a3b17e638a3` |

El hash del documento de protocolo identifica la versión congelada antes de ver
resultados. La actualización posterior de su estado y esta síntesis viven fuera
de `runs/`; no cambian el preregistro ni forman parte del manifiesto sellado.

Entradas observadas, sin leer `tau`, `y0`, `y1`, `truth_*.csv` ni
`interventions.json`:

| Split | n | SHA-256 |
|---|---:|---|
| Train | 448 | `9af867184cb26c7f528e792661fae1836ea342c42010fa79ea27a8c67b80825d` |
| Validation | 149 | `520c6f6144d5bfdaea0a9fda60f7193586fda9978682dd8f3b20598bd901413e` |
| Test/holdout | 150 | `9d33a1711fb924384cfbfa014201ddbf83589d1b65aa07a1f002f62d9231f86f` |

La matriz fue `2 DAGs × {IPW, DR} × ridge {0.1, 1, 10}`, con cinco pliegues,
tres repeticiones, evaluador común y puertas preregistradas de soporte, ESS, SMD
y pérdida frente al mejor baseline. El modelo congelado de cada DAG se reajustó
con train+validation (`n=597`) antes del único test.

La ejecución no tuvo evaluación humana intermedia
(`human_evaluation_in_execution=false`). El snapshot del repositorio oficial
antes/después coincidió (`official_unchanged_by_workflow=true`), sin revertir
modificaciones preexistentes. `completion.json` fija
`production_authorized=false`.

## 2. Desarrollo: los 12 candidatos CATE fueron inelegibles

Todos los candidatos incumplieron simultáneamente dos condiciones congeladas:

1. SMD ponderado absoluto máximo superior a `0.25`.
2. Ratio de DR-loss frente al mejor baseline cero/constante superior a `1.0`:
   ninguno mejoró ese baseline bajo el mismo evaluador.

| DAG | Learner | Ridge | DR-loss medio | Ratio/baseline | SMD máx. | Elegible |
|---|---|---:|---:|---:|---:|---|
| completo | IPW | 0.1 | 1094.8543 | 1.14176 | 0.369929 | No |
| completo | IPW | 1 | 1094.3054 | 1.14119 | 0.369929 | No |
| completo | IPW | 10 | 1089.0146 | 1.13567 | 0.369929 | No |
| completo | DR | 0.1 | 973.3491 | 1.01505 | 0.369929 | No |
| completo | DR | 1 | 973.3082 | 1.01501 | 0.369929 | No |
| completo | DR | 10 | 972.9189 | 1.01460 | 0.369929 | No |
| reducido | IPW | 0.1 | 968.9816 | 1.01050 | 0.273834 | No |
| reducido | IPW | 1 | 968.9462 | 1.01046 | 0.273834 | No |
| reducido | IPW | 10 | 968.6100 | 1.01011 | 0.273834 | No |
| reducido | DR | 0.1 | 970.0604 | 1.01162 | 0.273834 | No |
| reducido | DR | 1 | 970.0479 | 1.01161 | 0.273834 | No |
| reducido | DR | 10 | 969.9300 | 1.01149 | 0.273834 | No |

Soporte y ESS no compensan estos fallos. La regla congelada asignó a cada DAG un
ATE DR constante como fallback, `seed=20262203`, **sin interpretarlo como efecto
individual ni como evidencia de heterogeneidad**. DR-loss e IPW-loss son pérdidas
proxy observacionales, no PEHE ni error contra el CATE verdadero.

Resultados completos: [`development.json`](../runs/cate_ihdp_multiverso_v1/development.json)
y [`development.freeze.json`](../runs/cate_ihdp_multiverso_v1/development.freeze.json).

## 3. Pruebas de DAG: no refutar no equivale a verificar

| DAG | Pruebas de exclusiones | BH-p mínimo | Lectura |
|---|---:|---:|---|
| completo | 0 | NA | Sin restricciones omitidas que probar en esta batería; no verificado |
| reducido | 19 | 1.0000 | No refutado en esta batería; no verificado |

No se eligió un DAG por efecto, Manski, Rosenbaum o placebo. Ambos se mantuvieron
en el multiverso y sus resultados no prueban intercambiabilidad ni ausencia de
confusión. Detalles: [`dag_tests.json`](../runs/cate_ihdp_multiverso_v1/dag_tests.json).

## 4. Robustez: diagnósticos, no puntuaciones CATE

| Diagnóstico | DAG completo | DAG reducido | Interpretación permitida |
|---|---|---|---|
| Manski global ilustrativo, train `n=448` | `[-37.65587, 48.47730]`; ancho `86.13317` | Igual | ATE bajo resultado acotado; no es CATE ni intervalo de confianza |
| Rosenbaum emparejado | 191 pares; p(`Gamma=1`) = `2.1541e-9`; `Gamma` crítico = `2.00` | Igual | Sensibilidad del contraste emparejado; no certifica DR/CATE |
| Placebo de asignación, 50 permutaciones | p = `0.0196078` | p = `0.0196078` | Rechaza el sharp null construido; puede reflejar efecto no nulo, no es fallo del learner |
| Control negativo computacional, 50 permutaciones | p = `0.980392` | p = `0.411765` | No rechazo no demuestra identificación; no es control sustantivo validado |
| Puerta automática | No | No | `negative_control_is_ineligible=false`; diagnóstico descriptivo |

Los p-valores de permutación usan la corrección `(+1)/(R+1)`. Manski, Rosenbaum
y los placebos no modificaron puntuaciones, predicciones ni rankings. La decisión
automática fue retener el análisis solo como challenger de laboratorio. Detalles:
[`robustness.json`](../runs/cate_ihdp_multiverso_v1/robustness.json) y
[`robustness.freeze.json`](../runs/cate_ihdp_multiverso_v1/robustness.freeze.json).

## 5. Evaluación única del holdout

El ledger `../laboratorio_cate/holdout_ledger/USED_2ee4dd292f4a05fe.json`, de solo
lectura, se creó antes de leer test con estado `opened_before_test_read`. Vincula
las identidades de test, preregistro, desarrollo, robustez y selecciones. No debe
borrarse, renombrarse ni reutilizarse para reabrir este holdout.

| DAG | Modelo evaluado | n reajuste | n test | Tau medio | DR-loss | Zero DR-loss | Diferencia vs cero [IC normal 95%] |
|---|---|---:|---:|---:|---:|---:|---|
| completo | `ConstantAte`, seed `20262203` | 597 | 150 | 4.410111 | 941.42355 | 936.07753 | 5.34602 `[-37.92573, 48.61777]` |
| reducido | `ConstantAte`, seed `20262203` | 597 | 150 | 4.410111 | 941.42355 | 936.07753 | 5.34602 `[-37.92573, 48.61777]` |

Las filas coinciden porque ambos DAGs recurrieron al mismo fallback constante;
no representan dos validaciones independientes ni heterogeneidad. Una diferencia
de DR-loss menor que cero habría favorecido al candidato solo en esa métrica
proxy: la estimación puntual observada fue positiva y el intervalo descriptivo
incluye cero. No demuestra superioridad ni inferioridad causal definitiva.

Diagnósticos holdout para cada DAG:

- fracción dentro del soporte preregistrado: `1.0`;
- ESS fraccional: `0.866214`;
- SMD ponderado absoluto máximo: `0.483621`, descriptivo y sin reselección;
- DR-ATE del evaluador: `1.598946`, no utilizado para reoptimizar el modelo;
- las tablas por terciles de una predicción constante no validan calibración
  heterogénea.

`holdout_predictions.csv` contiene 301 líneas: una cabecera y 300 predicciones
(150 por DAG). No contiene verdad individual y no permite calcular PEHE. Los IC
son normales, condicionales y descriptivos para diferencias por unidad; no son
intervalos individuales ni incorporan toda la incertidumbre de selección,
nuisance, soporte o especificación.

Fuentes: [`holdout.json`](../runs/cate_ihdp_multiverso_v1/holdout.json),
[`holdout_predictions.csv`](../runs/cate_ihdp_multiverso_v1/holdout_predictions.csv)
y [`holdout_access_copy.json`](../runs/cate_ihdp_multiverso_v1/holdout_access_copy.json).

## 6. Sellado, integridad y límites posteriores

`SHA256SUMS` cubre los 13 artefactos de la corrida, excluyendo el propio
manifiesto. La única operación admitida sobre esta corrida cerrada es `verify`
además de lectura. Este informe, el README y el protocolo actualizado están
fuera del directorio sellado y no se añadieron a `SHA256SUMS`.

Queda prohibido:

- volver a ejecutar `run`, `develop`, `robustness`, `finalize` o `report` sobre
  `cate_ihdp_multiverso_v1`;
- modificar `protocol.toml`, el código preregistrado, los artefactos de `runs/`
  o el ledger para obtener un resultado distinto;
- usar este holdout para probar más DAGs, learners, umbrales o diagnósticos;
- promover el fallback o anunciar CATE validado en el servicio oficial.

Una investigación nueva exige desarrollo separado y **un holdout independiente**
si cambia el método; crear otro `protocol_id` no habilita a reutilizar este test.
La conclusión transferible a producción es de abstención: no hay en esta corrida
un CATE elegible, calibrado individualmente o autorizado para intervenir.
