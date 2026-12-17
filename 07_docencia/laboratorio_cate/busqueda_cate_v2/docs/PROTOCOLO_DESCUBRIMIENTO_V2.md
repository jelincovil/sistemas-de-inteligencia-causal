# Protocolo de descubrimiento estructural CATE v2

## 0. Estado y decisión de autorización

Este documento queda preparado para congelación mediante hash, pero **no constituye un preregistro ejecutado**. La configuración real fija `execution_authorized=false`; por tanto `run` y `preflight` deben fallar antes de abrir datos o crear `runs/`. El análisis real requerirá una autorización humana explícita posterior a las pruebas técnicas y antes de cualquier escritura, sin revisar resultados para decidir esa autorización.

- `protocol_id`: `cate_descubrimiento_ihdp_v2`.
- Ubicación exclusiva: `busqueda_cate_v2/`; salidas futuras: `runs/cate_descubrimiento_ihdp_v2/`.
- Oficial, crate base y v1: solo lectura; no hay promoción automática, commits ni ramas.
- Prohibidos: `observed_test.csv`, `observed.csv`, `truth*`, `interventions.json`, `y0`, `y1`, `tau`, PEHE y contrafactuales.
- Revisión humana: no interactiva durante la corrida; únicamente después del informe sellado, sin cambiar selección ni umbrales.

## 1. Pregunta y buena práctica causal

La pregunta es explorar estructuras nuevas y comparar IPW/DR sin repetir lo descartado en v1, no encontrar a toda costa un CATE favorable.

**Buenas prácticas en una frase:** las cotas de Manski, Rosenbaum y los placebos no tienen que “salir bien” para poder estimar CATE; deben preregistrarse y reportarse como diagnósticos con supuestos y límites, nunca como sustitutos de la identificación ni como certificados de predicción causal individual.

Manski aquí es global e ilustrativo; Rosenbaum es un contraste emparejado dependiente de su modelo; el placebo de asignación evalúa un nulo sharp informativo y el control negativo es computacional. Ninguno entra en el estimador, su ranking o sus pesos.

## 2. Exclusiones y novedad verificable

Antes de discovery, `exclusions.rs` comprueba el manifiesto completo y los ocho artefactos de la corrida v1. Debe obtener exactamente:

- dos huellas estructurales;
- doce tuplas IPW/DR × ridge `0.1`, `1`, `10`;
- cero CATE ajustados;
- holdout, ledger y producción en `false`.

La huella estructural ordena covariables y omite nombre, descripción, learner, ridge y semilla. Se bloquean las dos estructuras enteras, las 12 tuplas, cualquier colisión interna y cualquier cambio posterior del registro. No se borra el historial v1 ni se relajan sus puertas. Reutilizar IPW o DR está permitido únicamente sobre una estructura completa nueva.

## 3. Fase A: estructuras sólo con train

1. Leer exclusivamente `splits.json` y `observed_train.csv` del escenario `synthetic/ihdp`; verificar nombre canónico, `n_rows`, SHA-256, columnas exactas, IDs únicos y valores finitos.
2. Proyectar a las 25 covariables, tratamiento y outcome. No resolver rutas de validation o test.
3. Aplicar PC-stable con **100 remuestras bootstrap**, semilla `20261118`, alpha `0.05` y condicionantes de tamaño máximo `2`.
4. Incorporar restricciones temporales: las covariables pretratamiento no pueden ser efectos de tratamiento u outcome, y tratamiento no puede ser efecto del outcome.
5. Conservar cada réplica, error, grafo agrupado, estabilidad, aristas, motivos de inadmisibilidad y tests omitidos por grados de libertad. Una réplica inválida no equivale a independencia; una posterior inadmisible invalida el grupo.
6. Representar el resultado como **PDAG temporal exploratorio**: no se afirma CPDAG garantizado ni equivalencia causal completa. Los padres orientados forman un conjunto de ajuste candidato, no una prueba backdoor.
7. Auditar todas las hipótesis antes del presupuesto y seleccionar como máximo dos por `stability_count DESC`, `graph_sha256 ASC`, con huellas y desempates canónicos.
8. Si no queda ninguna estructura nueva admisible, terminar con `completed_no_new_admissible_structures`: no abrir validation, ajustar CATE, sustituir estructuras ni calcular placebos.

PC depende para interpretación causal de supuestos no comprobados, incluidos Markov, fidelidad y ausencia de confusores latentes; la estabilidad bootstrap mide sensibilidad muestral, no veracidad causal.

## 4. Fase B: development condicionado

Sólo si se seleccionó al menos una estructura nueva, `ObservedData::load_development` lee train y validation. El wrapper exige:

- la misma declaración `splits.json` ya usada;
- train idéntico en hash, tamaño, row IDs, columnas y valores a la carga inicial;
- exactamente dos evidencias, `observed_train.csv` y `observed_validation.csv`;
- ningún test, truth o contrafactual.

Validation se congela separada de train. Como ya fue empleada adaptativamente en v1, **no constituye validación independiente**; cualquier nueva selección aumenta esa adaptación.

Para cada estructura seleccionada se declaran seis candidatos:

| Componente | Valores congelados |
|---|---|
| Learners | IPW-learner, DR-learner |
| Segunda etapa ridge | `0.1`, `1`, `10` |
| Cross-fitting | 5 folds |
| Semilla base CATE | `20261117` |
| Repeticiones | rondas acumulativas `1`, `3` |
| Propensión | ridge L2 `0.1`, clipping `[0.02,0.98]` |
| Outcome nuisance | ridge `1.0` |
| Finalistas | máximo `2` |

El máximo total es dos estructuras, 12 candidatos y 36 candidato-repeticiones; todas las hipótesis y descartes permanecen en la auditoría, incluido el baseline constante.

### Ortogonalidad de Neyman y Double ML

El DR-learner cross-fitted reutiliza pseudo-outcomes con nuisances ortogonales inspirados en Neyman/Double ML y después aprende CATE en segunda etapa: **es una única estrategia integrada con dos tareas —estimar nuisances y aprender CATE—, no dos métodos que se votan ni una prueba de identificación**. IPW-learner se mantiene como comparador preregistrado, no como certificado adicional.

## 5. Puertas, selección y robustez

Se conservan sin relajación las reglas implementadas en la base y v1:

- pruebas de independencia en train, familia v2 preregistrada, con Simes y Benjamini-Hochberg; DAG refutado inelegible;
- soporte mínimo `0.80`, ESS mínimo `0.20` y SMD ponderado absoluto máximo `0.25`;
- un nuisance cross-fitted por DAG/repetición, compartido por learners y ridge compatibles;
- successive halving con presupuestos acumulativos `1` y `3`;
- DR-MSE de pseudo-outcomes como proxy observacional, razón al mejor baseline `<=1.0`, desempates DR antes de IPW, ridge mayor e ID;
- máximo dos finalistas; DR/IPW loss no son PEHE ni error CATE verdadero.

Después de las pruebas DAG se vuelve a consultar el registro v1 antes de cada ajuste. Una puerta fallida se conserva y propaga; no se cambia semilla, clipping, estructura, rejilla o umbral para rescatar.

Sólo los finalistas elegibles pasan a `run_robustness`: cotas de Manski, Rosenbaum y 20 repeticiones por diagnóstico. Con cero elegibles se escribe `robustness_skipped.json`, `placebo_model_fits=0` y no se calcula robustez. Ningún resultado diagnóstico altera el CATE o la selección retrospectiva.

## 6. Salidas, inmutabilidad y verificación

El preregistro congela por hash:

- configuración y código v2, `Cargo.toml`, `Cargo.lock`, plan, README y protocolo;
- código y documentos v1, código base y registro de exclusiones;
- estructura discovery y selection;
- train y, sólo si corresponde, validation, con declaraciones separadas;
- ledger padre y snapshot Git oficial.

El snapshot registra HEAD, status y diffs Git. Para no salirse del alcance de datos, no abre contenido untracked/ignored: las rutas untracked quedan en status y el hash de contenido es una marca constante explícita. Por tanto no detecta cambios sólo internos en archivos untracked/ignored; esta limitación no se presenta como certificado integral del árbol.

Todos los archivos se escriben con `create_new`; no se repara una corrida parcial ni se reutiliza un directorio con resultados o sello. La rama sin estructuras no exige ni permite discovery CATE, DAG tests, validation o robustez. La rama con estructuras exige vínculo `discovery.dag_tests_sha256`, exactamente seis candidatos por estructura y XOR `robustness.json`/`robustness_skipped.json` según elegibilidad.

`completion.json` debe mantener `holdout_opened=false`, `ledger_created=false`, `production_authorized=false`, `human_evaluation_in_execution=false` y conteos coherentes. `verify` vuelve a comprobar fuentes, exclusiones, entradas y ledger, y exige manifiesto canónico exacto: cualquier añadido, borrado o modificación invalida la corrida. Tras el sello sólo se permite lectura y `verify`.

## 7. Revisión humana y límite confirmatorio

La revisión humana posterior puede aceptar o rechazar el informe, pero no reabrir la corrida, escoger otro DAG, ocultar negativos, probar otro umbral sobre la misma evidencia ni promover el resultado. Una iteración futura exige nuevo plan basado en opciones no descartadas, nuevo protocolo/directorio y conservación de este multiverso.

**Conclusión en una frase:** este protocolo permite una búsqueda más eficiente y auditable de estructuras y métodos nuevos sin destruir el repositorio, pero un eventual mejor desempeño exploratorio no es evidencia causal confirmatoria ni autorización de producción.
