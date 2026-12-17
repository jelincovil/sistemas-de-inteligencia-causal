# Plan de búsqueda CATE v2, sin repetición de opciones descartadas

**Estado:** planificado, no preregistrado y no ejecutado. Este documento no autoriza ajustar modelos, abrir datos adicionales ni crear una corrida.

## 1. Punto de partida

La corrida `cate_descubrimiento_ihdp_v1` descartó las 12 combinaciones antes del ajuste CATE porque ambos DAGs superaron el SMD ponderado máximo permitido de `0.25`. No se obtuvo evidencia para comparar IPW con DR ni para ordenar las penalizaciones ridge.

Por tanto, la causa observable del descarte está aguas arriba del segundo estimador. La nueva búsqueda debe cambiar la hipótesis estructural, no probar variantes cosméticas ni relajar puertas hasta encontrar un resultado favorable.

## 2. Registro y bloqueo de repeticiones

Antes de cualquier cálculo nuevo se leerán en modo solo lectura:

- `descubrimiento/runs/cate_descubrimiento_ihdp_v1/preregistration.json`;
- `descubrimiento/runs/cate_descubrimiento_ihdp_v1/discovery.json`;
- `descubrimiento/runs/cate_descubrimiento_ihdp_v1/completion.json`;
- `descubrimiento/runs/cate_descubrimiento_ihdp_v1/SHA256SUMS`.

Quedan excluidas las 12 tuplas del producto cartesiano:

- `dag_completo`, `dag_reducido`;
- `IPW`, `DR`;
- ridge `0.1`, `1`, `10`;
- con la configuración original de nuisances, clipping, folds y semillas.

El filtro no dependerá de los nombres. Se calculará una huella canónica de cada especificación, con covariables y padres ordenados y sin incluir etiquetas arbitrarias. Se bloqueará:

1. cualquiera de las 12 tuplas exactas, aunque se renombre el DAG o el candidato;
2. cualquier reutilización de las dos estructuras `dag_completo` o `dag_reducido`, aunque cambien el learner, ridge, semilla o identificador;
3. cualquier colisión de huella entre candidatos nuevos;
4. cualquier modificación del manifiesto de exclusiones después del preregistro de v2.

IPW y DR pueden usarse sobre **estructuras realmente nuevas** porque no fueron evaluados como estimadores CATE en v1; repetir cualquiera de las tuplas anteriores sí estará prohibido. Todos los resultados v1 permanecerán visibles e inmutables: excluir una opción de v2 no equivale a borrarla del multiverso histórico.

## 3. Nuevo espacio de búsqueda

### 3.1 Descubrimiento estructural solo con train

La siguiente búsqueda generará hipótesis estructurales sin consultar validation:

1. Implementar descubrimiento causal por restricciones con **PC-stable y 100 remuestras bootstrap**, semilla fija `20261118`, exclusivamente sobre `observed_train.csv` (448 filas).
2. Mantener restricciones de conocimiento de fondo: todas las covariables son pretratamiento; tratamiento y outcome no pueden convertirse en causas de esas covariables; sus roles temporales quedan fijados antes del ajuste.
3. Representar el resultado como **PDAG temporal exploratorio**, sin afirmar CPDAG garantizado ni DAG verdadero. Derivar conjuntos de ajuste candidatos a partir de padres orientados, sin llamarlos backdoor válidos, y registrar ambigüedades, discrepancias y falta de identificación.
4. Ordenar las estructuras por frecuencia de estabilidad bootstrap y desempates canónicos fijados antes de ejecutar. Seleccionar como máximo **dos** estructuras nuevas que tengan un ajuste candidato admisible según las reglas implementadas y no colisionen con las exclusiones; esto no demuestra su validez causal.

5. Si no hay estructuras nuevas admisibles, detener la búsqueda con estado `no_new_admissible_structures`; no reemplazarlas manualmente ni abrir validation para rescatar el procedimiento.

PC-stable depende de supuestos como Markov, fidelidad y ausencia de confusores latentes para su interpretación causal. La estabilidad bootstrap mide sensibilidad al muestreo, no veracidad causal. La corrección de multiplicidad estructural se aplicará sobre toda la familia efectivamente preregistrada en v2.

### 3.2 Candidatos CATE

Para cada una de las dos estructuras nuevas, como máximo:

| Elemento | Configuración fijada de antemano |
|---|---|
| Learners | IPW-learner y DR-learner |
| Segunda etapa | ridge `0.1`, `1`, `10` |
| Nuisances | cross-fit de 5 folds, sin mezclar DAGs ni semillas |
| Propensión | ridge L2 `0.1`, recorte `[0.02, 0.98]` |
| Outcome | ridge `1.0` |
| Repeticiones | presupuestos acumulativos `1` y `3` |
| Finalistas | máximo `2` |

Esto fija un presupuesto máximo de **12 candidatos y 36 candidato-repeticiones**, pero las primeras puertas podrán detener el trabajo antes. Mantener la configuración numérica facilita la trazabilidad; cada candidato será nuevo porque su estructura causal completa será distinta y su huella no colisionará con v1.

No se añadirán nuevos DAGs, learners, rejillas ni semillas después de observar resultados. El baseline constante quedará definido y se informarán todos los miembros del nuevo multiverso, incluidos los descartados.

## 4. Secuencia de ejecución propuesta

Cuando se solicite implementar y ejecutar v2, el protocolo congelado seguirá este orden, sin pausas humanas dentro de la corrida:

1. **Preflight:** comprobar rutas permitidas, hashes de entradas, aislamiento del oficial, manifiestos v1 y ausencia total de repeticiones.
2. **Descubrimiento estructural train-only:** ejecutar el procedimiento fijado y guardar todas las estructuras, estabilidad, exclusiones y razones.
3. **Pruebas estructurales:** independencias parciales con Simes y Benjamini-Hochberg sobre la familia v2; un DAG refutado es inelegible.
4. **Soporte y balance:** fracción de soporte `>= 0.80`, ESS `>= 0.20` y SMD ponderado absoluto máximo `<= 0.25`. No se relajará ninguno de estos umbrales.
5. **Caché de nuisances:** un cross-fit por `(DAG, repetición)` compartido por los learners y valores ridge compatibles.
6. **Successive halving:** rondas acumulativas de una y tres repeticiones; conserva `ceil(n/2)` y como máximo dos finalistas.
7. **Selección observacional:** DR-MSE de pseudo-outcomes cross-fitted y ratio frente al mejor baseline `<= 1.0`; no PEHE, tau verdadero ni interpretación confirmatoria.
8. **Robustez condicionada:** Manski, Rosenbaum y 20 placebos por diagnóstico solamente para finalistas elegibles. Si no hay elegibles, escribir `robustness_skipped.json` y ejecutar cero placebos.
9. **Cierre:** informe completo, auditoría de ahorro, estado de finalización y `SHA256SUMS`; verificación posterior de solo lectura.
10. **Revisión humana posterior:** puede aceptar o rechazar el informe, pero no cambiar candidatos, umbrales ni selección. Nunca constituye promoción automática a producción.

Una puerta fallida propaga el descarte a todos los candidatos dependientes. No habrá reintentos con otra semilla, cambios de nombre, aumento del recorte, relajación del SMD ni ampliación del espacio para rescatar una corrida negativa.

## 5. Eficiencia y contabilidad

El reporte separará el coste del descubrimiento estructural del coste CATE para no ocultar las 100 remuestras. Registrará:

- candidato-repeticiones y cross-fits ejecutados y evitados;
- ajustes de soporte y reutilizaciones del caché;
- segundas etapas y evaluaciones de baseline;
- finalistas y placebos ejecutados u omitidos;
- tiempo por etapa y coste de referencia no cacheada.

El ahorro será operacional, no evidencia de superioridad científica. La búsqueda se detendrá al agotar el presupuesto o cuando no queden candidatos admisibles.

## 6. Datos, confirmación y producción

- Solo se permitirán `observed_train.csv`, `observed_validation.csv` y `splits.json` del oficial en lectura.
- No se leerán test, truth, contrafactuales, `y0`, `y1`, `tau` ni PEHE.
- Validation ya se utilizó adaptativamente en v1: reutilizarla en v2 incrementa la adaptación y **no la convierte en confirmación independiente**.
- No se abrirá el holdout consumido por v1, no se dividirá para simular uno nuevo y no se creará un ledger de apertura.
- Aunque aparezca un finalista elegible, el resultado será exploratorio y no autorizará producción. La confirmación exigirá datos realmente independientes y un protocolo nuevo.

## 7. Implementación y pruebas exigidas antes de ejecutar

No se iniciará la corrida hasta contar con un `protocol_id` nuevo, documentación congelada, build release y tests que demuestren:

1. detección de las 12 repeticiones incluso cambiando nombres, semillas, learner o ridge;
2. bloqueo de las dos estructuras anteriores y de duplicados internos;
3. aislamiento train durante PC-stable y prohibición de lecturas test/truth/tau;
4. selección determinista, trazabilidad de remuestras y salida completa de discrepancias;
5. parada correcta sin estructuras nuevas o sin finalistas elegibles;
6. equivalencia del caché con ajustes directos y presupuestos acumulativos correctos;
7. conservación de todos los descartes y del baseline constante en la auditoría;
8. sellado, verificación, protección contra reejecución y ausencia de cambios en el oficial.

La revisión humana del informe no sustituye estas pruebas ni modifica retrospectivamente el protocolo.

## 8. Ubicación prevista

Este plan reside en `busqueda_cate_v2/PLAN.md`, separado de `descubrimiento/` y de sus corridas selladas. La futura implementación y protocolo deberán permanecer en esta misma carpeta; los resultados, cuando se autorice ejecutarlos, irán a:

`../laboratorio_cate/busqueda_cate_v2/runs/cate_descubrimiento_ihdp_v2/`

Esa ruta no existe todavía: se creará únicamente con una ejecución autorizada y correctamente preregistrada.

## Conclusión en una frase

La próxima búsqueda explorará como máximo dos estructuras nuevas descubiertas solo con train, bloqueará por huella todas las opciones anteriores y mantendrá puertas y presupuesto fijos, sin convertir una eventual mejora exploratoria en evidencia confirmatoria o autorización de producción.
