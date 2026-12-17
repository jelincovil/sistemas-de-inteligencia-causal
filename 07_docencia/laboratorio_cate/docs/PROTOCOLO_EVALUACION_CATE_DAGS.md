---
title: Protocolo aislado para comparar DAGs, learners CATE y robustez causal
date: 2026-11-17
status: ejecutado_verificado
prototipo_oficial: ../prototipo_ml_causal
laboratorio: ../laboratorio_cate
---

# Protocolo aislado para comparar DAGs, learners CATE y robustez causal

## Alcance

Este documento responde cómo evaluar un CATE (*conditional average treatment
effect*) y cómo organizar muchas comparaciones sin alterar el repositorio actual.
**El protocolo quedó congelado antes de ver resultados y ya se ejecutó y verificó la corrida `cate_ihdp_multiverso_v1`. Esta versión actualiza únicamente el estado y la trazabilidad final; no altera las reglas preregistradas.** La corrida abrió una única vez el holdout y terminó sin candidatos CATE elegibles ni autorización de producción. La síntesis está en [`RESULTADOS_CATE_IHDP_V1.md`](RESULTADOS_CATE_IHDP_V1.md); los datos primarios permanecen en `../runs/cate_ihdp_multiverso_v1/`.

**Ubicación:** el laboratorio está en `../laboratorio_cate/`, como carpeta
hermana y separada del prototipo oficial `../prototipo_ml_causal/` (rutas
relativas desde este último). Las menciones a módulos, documentación, datos y
evidencia del repositorio son referencias al prototipo oficial; no se copian ni
se modifican con este traslado.

El repositorio es un prototipo didáctico local, no un sistema causal validado en
producción. En particular, `POST /heterogeneidad` entrega actualmente una
proyección lineal y no un CATE individual identificado; Rosenbaum, Manski y los
placebos existentes son diagnósticos globales y no validan perfiles individuales
(`docs/LEEME_AGENTE.md`, §§4–5).

## 1. Respuestas directas

### 1.1 ¿Son necesarios unas buenas cotas de Manski, sensibilidad de Rosenbaum y placebos para predecir CATE?

**No son requisitos matemáticos para producir una predicción de CATE ni, al
salir favorables, certifican que sea causal o precisa.** En un estudio
observacional sí son buenas prácticas complementarias para evaluar fragilidad,
identificación parcial y algunos mecanismos de sesgo; deben interpretarse según
el diseño y el estimando, no como tres semáforos universales:

- **Manski:** acota bajo supuestos explícitos lo que los datos no identifican
  puntualmente. Un intervalo más estrecho no significa automáticamente «mejor»:
  puede provenir de supuestos más fuertes, otro rango del resultado u otra
  población. Cualquier extensión condicional debe derivarse y validarse como
  tal; una cota global del ATE no se reparte entre individuos.
- **Rosenbaum:** cuantifica sensibilidad a confusión no observada en el contraste
  para el que fue construido, típicamente emparejado. Un \(\Gamma\) mayor no
  repara falta de soporte, un DAG equivocado ni mala predicción del CATE, y el
  \(\Gamma\) del contraste global actual no es una propiedad del estimador AIPW
  ni de cada perfil.
- **Placebos/controles negativos:** un placebo válido puede revelar sesgos
  concretos, pero no detectarlos todos; **no rechazar** una hipótesis nula puede
  deberse a baja potencia y no demuestra ausencia de sesgo. Un placebo fallido
  es una señal de alerta que exige investigar el diseño, no seguir ajustando
  hasta obtener un resultado agradable.

Por tanto, no se debe exigir mecánicamente «pasar los tres» para publicar un
número ni ignorarlos cuando se pretende intervenir: hay que preregistrar cuáles
son aplicables, qué diagnóstico aportan y qué acción causará cada resultado.

### 1.2 Buena práctica recomendada, en una frase

> **Predefine el DAG y los supuestos, exige soporte, estima con cross-fitting, evalúa el CATE fuera de muestra y reporta Manski, Rosenbaum y placebos como análisis de robustez —con cautela o abstención cuando correspondan—, nunca como certificado de identificación.**

### 1.3 ¿Ortogonalidad de Neyman y Double ML: un método o dos?, en una frase

> **Usaría Double/Debiased ML con un score Neyman-ortogonal, ML para las funciones nuisance y cross-fitting: es un único marco que integra esos ingredientes, no dos estimadores rivales entre los que haya que elegir.**

La ortogonalidad reduce la sensibilidad del score a errores de aproximación de
las funciones nuisance; cross-fitting evita reutilizar la misma observación para
ajustarlas y evaluar su score. **Ninguno de los dos elimina confusión no
observada, inconsistencia, interferencia ni falta de positividad** [1].

## 2. Estimadores CATE que entrarían en la comparación

Se interpreta «IPEW» como **IPW-learner** (*inverse probability weighting*).
Sea \(D\in\{0,1\}\) el tratamiento, \(X\) covariables estrictamente
pre-tratamiento, \(Y\) el resultado observado y

\[
\tau(x)=E\{Y(1)-Y(0)\mid X=x\}.
\]

La identificación requiere, entre otros supuestos de diseño, consistencia,
ausencia de interferencia pertinente, intercambiabilidad condicional
\(Y(d)\perp D\mid X\) y positividad \(0<P(D=1\mid X=x)<1\) en la población
objetivo. Un DAG expresa parte de estos supuestos; no los demuestra con los
observados.

Para cada observación \(i\), \(k(i)\) denota su pliegue y
\(\hat e^{(-k(i))}(X_i)\), \(\hat\mu_d^{(-k(i))}(X_i)\) son, respectivamente,
la propensión y el resultado esperado bajo tratamiento \(d\), ajustados **sin
usar el pliegue de \(i\)** (OOF, *out-of-fold*).

### 2.1 IPW-learner

Se construye la pseudo-salida

\[
\phi_i^{IPW}=
\left\{\frac{D_i}{\hat e^{(-k(i))}(X_i)}
-\frac{1-D_i}{1-\hat e^{(-k(i))}(X_i)}\right\}Y_i
\]

y se aprende una regresión final

\[
\hat\tau_{IPW}=\arg\min_{\tau\in\mathcal T}
\sum_i\left\{\phi_i^{IPW}-\tau(X_i)\right\}^2,
\]

donde \(\mathcal T\) puede ser lineal, árboles u otra clase preregistrada con
regularización. Con propensión poblacional conocida, identificación y soporte,
\(E\{\phi^{IPW}\mid X=x\}=\tau(x)\). Con propensión estimada, pesos extremos,
varianza alta y extrapolación son riesgos centrales. Recortar o acotar pesos
puede sesgar y **cambiar la población objetivo**, de modo que se registra como
parte del candidato, no como un ajuste invisible después de ver resultados.

### 2.2 DR-learner cross-fitted

Con \(\hat\mu_d=\hat\mu_d^{(-k(i))}(X_i)\) y
\(\hat e=\hat e^{(-k(i))}(X_i)\), se construye

\[
\begin{aligned}
\phi_i^{DR}={}&\hat\mu_1-\hat\mu_0
+\frac{D_i}{\hat e}\left(Y_i-\hat\mu_1\right)\\
&-\frac{1-D_i}{1-\hat e}\left(Y_i-\hat\mu_0\right),
\end{aligned}
\]

y se regresiona \(\phi_i^{DR}\) sobre \(X_i\) en una segunda etapa honesta:

\[
\hat\tau_{DR}=\arg\min_{\tau\in\mathcal T}
\sum_i\left\{\phi_i^{DR}-\tau(X_i)\right\}^2.
\]

El enfoque de regresión de pseudo-salidas doblemente robustas sigue a Kennedy
[2]. «Doble robustez» se refiere a ciertas combinaciones de especificación de
la propensión y del modelo de resultado bajo identificación causal; **no** da
robustez frente a confusión oculta ni garantiza buena precisión individual o
calibración de la segunda etapa en muestras finitas.

### 2.3 Comparación justa

- IPW y DR usarán los mismos datos, pliegues, semillas, variables permitidas por
  cada DAG, población y política de soporte.
- Cada learner tendrá un presupuesto de ajuste comparable y candidatos simples
  de referencia: CATE cero, CATE constante estimado honestamente y una proyección
  lineal regularizada.
- La elección entre IPW y DR se hará con evaluación honesta en desarrollo, no
  porque uno produzca efectos mayores, intervalos más estrechos o resultados más
  convenientes.
- DML/AIPW para ATE, IPW-learner y DR-learner para CATE no sustituyen el mismo
  objeto por defecto: el estimando debe permanecer explícito en cada corrida.

## 3. Qué significa «incluir» Manski, Rosenbaum y placebos

La incorporación metodológicamente defendible es **junto a la estimación y a la
regla de despliegue**, no dentro de una suma arbitraria:

\[
\text{salida}=
\{\hat\tau(x),\ \text{incertidumbre},\ \text{soporte}(x),\
\text{robustez del análisis},\ \text{decisión permitida}\}.
\]

No se añadirán \(\Gamma\), anchos de Manski, estimaciones placebo o p-valores
como *features*, penalizaciones ni bonificaciones de \(\hat\tau(x)\). Tampoco se
construirá una puntuación compuesta con pesos elegidos después de ver resultados.

La capa de robustez puede, según reglas preregistradas:

1. bloquear la promoción si falla identificación, soporte o una comprobación de
   placebo válida y con capacidad diagnóstica;
2. marcar el resultado como frágil a confusión y exigir revisión;
3. conservar o ampliar la abstención en zonas sin soporte;
4. presentar identificación parcial junto a la estimación puntual, sin sumar
   cotas globales del ATE a efectos individuales;
5. hacer visible la discrepancia entre DAGs plausibles como **incertidumbre
   estructural**, sin promediarla como si fuera incertidumbre estadística ni
   escoger la versión más favorable.

Una región de decisión o una cota condicional basada en Manski/Rosenbaum sería
otro desarrollo metodológico, con fórmulas, supuestos y validación propios; no se
obtiene reutilizando sin cambios las funciones globales actuales.

## 4. Aislamiento: dónde se guardará todo

### Este informe

Este diseño queda guardado fuera del prototipo oficial en:

- `../laboratorio_cate/docs/PROTOCOLO_EVALUACION_CATE_DAGS.md`

### Implementación concreta del experimento

La implementación existe y queda fuera del prototipo oficial:

- **Código Rust y pruebas:** `../laboratorio_cate/src/`, con dependencias fijadas en `Cargo.toml` y `Cargo.lock`.
- **Configuración preregistrada:** `../laboratorio_cate/protocol.toml`.
- **Guía operativa y reglas de agente:** `../laboratorio_cate/README.md` y `AGENTS.md`.
- **Salidas:** `../laboratorio_cate/runs/<protocol_id>/`, con configuración congelada, preregistro, hashes, resultados, informe y `SHA256SUMS`.
- **Barrera irreversible del holdout:** `../laboratorio_cate/holdout_ledger/USED_<identidad_test>.json`, creada antes de la única lectura de test y conservada incluso si falla algo posterior.

La matriz se ejecutó mediante `preflight → develop → robustness → finalize → report → seal → verify`, sin personas dentro de la ejecución y sin promoción automática. Se abrió el holdout una única vez tras crear el ledger. Los 12 candidatos CATE fueron inelegibles y ambos DAGs conservaron el ATE DR constante de fallback; no se seleccionó ni promovió un CATE heterogéneo. El hash `fc69c6a5815b89a6ee35731479095b98138b5245e899c16db35f8a2b523cf3cf`, registrado en `preregistration.json`, identifica este documento tal como quedó congelado antes de los resultados; su actualización documental posterior está fuera de la corrida sellada.

Reglas de no destrucción:
Reglas de no destrucción:

- No ejecutar `make demo` ni `make evidencia`: regeneran y pueden promover.
- No invocar registro/promoción, no escribir el alias `champion` ni reemplazar
  `v0009`; un eventual candidato será un **challenger** independiente.
- No tocar `artifacts/`, `evidencia/`, datos observados, splits, servicio ni las
  modificaciones de trabajo ya existentes.
- `rutas.py` fija `ARTEFACTOS` al directorio real; el experimento no usará esa
  constante para escribir. `datos.leer()` solo leerá los `observed_*.csv`
  autorizados. Antes de reutilizar otros módulos se revisarán sus efectos al
  importar y se inyectará explícitamente la ruta externa de salida.
- Registrar `HEAD`, hash del árbol/parche efectivo, escenario, versiones de
  dependencias, configuración y hashes de entradas. Con un árbol modificado, el
  commit por sí solo no reproduce la corrida.
- Cada candidato se ejecutará en un proceso aislado, con estado local y salida
  única; fallos quedan como `failed`, sin borrarlos ni reintentar sobre ellos.
- Si se usa una rama/worktree, será desde un estado revisado y separado. No se
  creará automáticamente desde `HEAD` suponiendo que contiene los cambios sin
  confirmar del usuario.

## 5. Protocolo de muchas pruebas sin minería de resultados

### Fase 0 — Preregistro antes de mirar resultados

Crear una configuración inmutable que declare:

1. **Estimando común:** CATE para tratamiento binario, población objetivo,
   unidad, horizonte, resultado, momento de medición y covariables disponibles
   antes de la asignación. No comparar ATE con CATE como si fueran equivalentes.
2. **Supuestos:** consistencia, interferencia/SUTVA, intercambiabilidad,
   positividad, mediciones temporales y las restricciones adicionales de cada
   análisis de sensibilidad.
3. **DAGs candidatos:** pocos, científicamente defendibles y documentados antes
   del ajuste; no generar miles de grafos y conservar el que dé el efecto deseado.
4. **Experimentos:** learners, modelos nuisance, rejilla de hiperparámetros,
   trimming, semillas, número de repeticiones y pliegues, límites de cómputo y
   regla para errores.
5. **Decisiones:** umbrales de soporte/balance, métrica primaria y secundarias,
   comparación mínima relevante, manejo de multiplicidad, criterio de empate,
   abstención y reglas de bloqueo. Estos valores no se cambian tras abrir el
   holdout para obtener una conclusión favorable.

### Fase 1 — Cribado causal y refutación de DAGs

Para cada DAG:

1. Derivar los *adjustment sets* admisibles y descartar ajuste por descendientes
   del tratamiento o variables post-tratamiento que cambien el estimando.
2. Declarar si backdoor identifica el contraste deseado. Un DAG sin estrategia
   válida no entra al ranking predictivo como si solo tuviera «peor ajuste».
3. Extraer independencias condicionales implicadas y probar las que tengan
   sentido en desarrollo, controlando multiplicidad y reportando potencia y
   limitaciones de las pruebas. Estas pruebas pueden **refutar** un DAG, no
   probarlo [4].
4. Enumerar DAGs observacionalmente equivalentes o igualmente plausibles. Si no
   se pueden distinguir con los datos, mantener la ambigüedad estructural.
5. Utilizar controles negativos y placebos ligados a mecanismos concretos de
   sesgo; una permutación genérica no sustituye un control negativo sustantivo.

No se seleccionará el DAG por mayor ATE/CATE, \(\Gamma\), p-valor placebo o
intervalo más angosto. La selección entre DAGs no refutados requiere evidencia
externa/de diseño; si persiste incertidumbre, se reportarán todos.

### Fase 2 — Particiones y ajuste honesto

1. Mantener `observed_train`, `observed_validation` y `observed_test` y sus
   hashes; no reasignar observaciones hasta encontrar una división favorable.
2. Separar **entrenamiento**, **selección/desarrollo** y **holdout final**. Si
   hay tiempo o entidades repetidas, separar por tiempo/entidad para impedir que
   la misma unidad aparezca a ambos lados.
3. Congelar particiones y pliegues comunes a todos los candidatos. Ajustar
   propensión, resultados y segunda etapa solo donde corresponda; todos los
   *nuisance scores* usados en evaluación deben ser OOF.
4. El ajuste de umbral, corte de heterogeneidad y selección de subgrupos también
   ocurre solo en desarrollo. El holdout se consulta una sola vez para el
   candidato y protocolo preseleccionados.
5. Repetir cross-fitting con semillas preregistradas y resumir distribución,
   mediana y variabilidad; no elegir la semilla más favorable.
6. La verdad sintética (`truth_*.csv`, `y0`, `y1`, `tau`, `interventions.json`)
   queda fuera de datos, entrenamiento, selección y calibración del sistema
   aplicado. Solo una evaluación sintética independiente y aislada podría leer
   verdades de su propio DGP después de congelar los métodos.

### Fase 3 — Matriz de experimentos emparejados

La unidad de corrida será:

```text
DAG × adjustment set × learner × configuración nuisance
    × segunda etapa × regla de soporte × semilla × repetición
```

Se considerarán al menos IPW-learner y DR-learner, más los baselines declarados.
La matriz completa se registra antes de lanzarla; las corridas fallidas también
permanecen en el índice para evitar un sesgo de publicación interno.

Manifiesto mínimo por `run_id`:

| Campo | Contenido |
|---|---|
| Identidad | DAG/adjustment set, estimando, población, código y hash de configuración |
| Datos | Escenario, hashes observados, splits, pliegues y exclusión de verdad |
| Método | Learner, nuisances, segunda etapa, hiperparámetros y semilla |
| Ejecución | Estado (`completed`/`failed`), versiones, duración y error si existe |
| Soporte | Propensiones OOF, ESS, pesos extremos, SMD y exclusión por brazo/subgrupo |
| Resultados | Predicciones permitidas, métricas con incertidumbre y tasa de abstención |
| Robustez | Supuestos, versión y resultado de cada cota, sensibilidad y placebo |
| Promoción | Siempre separada y manual; nunca un efecto secundario de la corrida |

### Fase 4 — Diagnósticos obligatorios antes del scoring

Una corrida no se vuelve elegible por una pérdida baja si falla lo anterior:

- **Identificación:** estimando y adjustment set coherentes con el DAG.
- **Soporte:** distribución de \(\hat e\) OOF por brazo y por subgrupos
  preregistrados, proporción fuera de la regla y tasa de abstención.
- **Pesos:** máximo, cuantiles y ESS; no solo promedio de propensiones.
- **Balance:** SMD ponderado y, cuando corresponda, balance por subgrupo/pliegue.
- **Pérdida de población:** número y características de unidades recortadas;
  cada trimming implica reportar la nueva población.
- **Estabilidad:** variación entre pliegues, semillas, tiempos y DAGs plausibles.
- **Incertidumbre:** intervalos que respeten agrupamiento/dependencia temporal;
  los IC de un ajuste lineal no se reinterpretan como IC del CATE individual.

### Fase 5 — Evaluación del CATE, separada por tipo de evidencia

| Evidencia | Qué se calcula | Qué no se puede afirmar |
|---|---|---|
| Desarrollo observacional | Una pérdida honesta preregistrada: DR-loss o R-loss OOF; IPW-loss/counterfactual CV como sensibilidad, siempre con evaluadores comunes y comparación contra CATE cero/constante | No es el RMSE contra el efecto individual verdadero ni prueba identificación |
| Calibración grupal | Predicción agregada frente a contraste DR/AIPW honesto en grupos definidos antes; tabla por soporte | No demuestra calibración individual ni ausencia de confusión |
| Simulación independiente | PEHE \(\sqrt{n^{-1}\sum_i(\hat\tau_i-\tau_i)^2}\), sesgo, cobertura y error de decisión contra verdad conocida del DGP | No garantiza desempeño en IHDP/jobs ni en producción |
| Holdout real | Una evaluación final del candidato congelado, con incertidumbre y estabilidad temporal/externa | No permite volver a seleccionar sin convertirlo en desarrollo |
| Decisión, si está identificada | Valor de política OOF/holdout, coste, cobertura y abstención | Una buena utilidad no equivale a PEHE bajo ni valida todo perfil |

Las pérdidas DR/IPW son sustitutos ruidosos y dependen de sus propios nuisances
y soporte. Se usará un evaluador común, honesto y separado del candidato cuando
sea posible, reportando también una métrica alternativa para detectar que el
ranking depende del evaluador. *Counterfactual Cross-Validation* es una opción
complementaria, no un ranking universal [7]. No existe un contrafactual
individual observado que permita calcular PEHE real en datos observacionales;
incluso un benchmark conocido no responde todas las preguntas de evaluación [3].

### Fase 6 — Robustez en paralelo, no optimización cosmética

Para cada DAG y estimando elegible, y solo donde la técnica sea aplicable:

- **Manski:** declarar soporte del resultado, supuestos, población y si la cota
  es ATE, ATT u otro contraste. En simulación se puede evaluar cobertura de la
  verdad; no minimizar el ancho en datos reales. El uso del mínimo/máximo
  muestral actual debe etiquetarse como ilustrativo, no como garantía de soporte
  poblacional.
- **Rosenbaum:** usar el contraste emparejado apropiado y reportar curva o niveles
  de \(\Gamma\), no solo un número. No maximizar \(\Gamma\) como objetivo de
  selección del CATE ni transferir el resultado al AIPW/DR-learner. La evidencia
  de tests de sesgo debe informar, no reemplazar, el análisis de sensibilidad [5].
- **Placebos:** preregistrar placebo, mecanismo que puede detectar, resultado
  esperado e hipótesis. No escoger el p-valor más alto o el efecto más cercano a
  cero. Reportar también potencia y validez; controles negativos y placebos
  conocidos no constituyen una prueba universal de ausencia de sesgo [5].
- **Análisis multiverse:** mostrar estimaciones y conclusiones para todos los DAGs
  plausibles, sin ocultar discrepancias. Las funciones actuales `cotas_manski`,
  `cota_gamma_rosenbaum` y `placebo_permutacion` no se reinterpretarán como
  versiones condicionales sin una rederivación específica.

#### Regla ejecutable de robustez y abstención

La implementación preregistrada para esta primera corrida distingue explícitamente:

- Manski y Rosenbaum se reportan, pero no cambian el ranking ni bloquean automáticamente el holdout.
- El placebo de asignación contrasta un **sharp null** mediante permutaciones: un efecto no nulo puede producir rechazo sin indicar fallo del learner, por lo que nunca bloquea por ese motivo.
- El control negativo usa `negative_control_variable` del DAG y permutación de ese resultado; es computacional, no un control sustantivo validado. En `protocol.toml`, `negative_control_is_ineligible=false`, así que se reporta sin puerta automática.
- Solo si una evaluación fija de antemano `negative_control_is_ineligible=true` y el control negativo es incompatible con su nulo construido, se escriben `abstention.json` y `completion.json`, no se abre test y no se crea ledger. Está prohibido reajustar o escoger otro DAG después de ese resultado.
- Independientemente de ello, las reglas de desarrollo sí vuelven inelegibles los candidatos cuando el DAG es refutado (si está activada esa puerta), falla soporte/ESS/SMD o no supera el ratio preregistrado frente al mejor baseline. Sin candidato elegible, el modelo congelado para ese DAG es el ATE DR constante de fallback.

### Fase 7 — Selección preregistrada

Aplicar en este orden:

1. **Elegibilidad:** identificación y consistencia temporal, luego soporte,
   balance y calidad mínima de datos.
2. **Desempeño honesto:** métrica primaria de desarrollo y diferencias frente a
   baselines con intervalos/incertidumbre, no rankings por una décima aislada.
3. **Estabilidad:** susceptibilidad a semilla, pliegues, tiempo, especificación
   y DAG; no seleccionar el mejor resultado de la matriz.
4. **Robustez:** adjuntar fragilidad y placebos; aplicar las acciones de bloqueo o
   cautela declaradas, sin cambiar numéricamente \(\hat\tau\) para «mejorarlo».
5. **No dominancia y simplicidad:** entre candidatos comparables, preferir el más
   simple, con mejor soporte y conclusiones estables. Si no hay ventaja real,
   conservar el baseline o abstenerse.

No habrá un único ganador forzado si los DAGs plausibles producen decisiones
incompatibles. Ese es un resultado sustantivo: exige nueva evidencia o una
política conservadora, no otra búsqueda automática.

### Fase 8 — Holdout, réplica y eventual promoción

1. Congelar configuración, código, umbral y candidato antes del holdout.
2. Evaluar una vez y conservar el resultado aunque sea negativo. Cualquier cambio
   posterior reinicia desarrollo y exige nueva evaluación independiente.
3. Revisar que la corrida no escribió `artifacts/`, `evidencia/` ni `champion`;
   comparar hashes de entradas y del baseline antes/después al implementar.
4. Ejecutar las pruebas del baseline y las del experimento en el entorno aislado;
   no confundir compatibilidad técnica con validación causal.
5. Solo con revisión explícita, crear un challenger versionado e inmutable en un
   cambio separado. **Nunca promoverlo automáticamente ni reemplazar `v0009`.**
6. Una integración futura del servicio debe conservar la distinción entre CATE,
   proyección descriptiva, incertidumbre, soporte y sensibilidad; este documento
   no autoriza cambiar `/heterogeneidad` para anunciar CATE validado.

## 6. Criterio final de lectura

Un candidato «mejor» no es el de mayor efecto o diagnósticos más bonitos: debe
tener el mismo estimando, identificación defendible, soporte suficiente, buena
evaluación honesta frente a baselines, estabilidad y robustez transparente.
**Manski, Rosenbaum y placebos ayudan a decidir cuánta confianza y qué acción son
admisibles; IPW/DR y DML producen estimaciones bajo supuestos; ninguno convierte
asociaciones en efectos causales por sí solo.**

## 7. Fuentes y trazabilidad de búsqueda

Consulta realizada el 2026-11-17 con **Parallel** (`web_search`) y **Firecrawl**
para localizar y leer fuentes primarias/documentación. **OpenAlex** se consultó
directamente por API mediante DOI para verificar metadatos de [1] y [2]; sus
registros no sustituyen el contenido metodológico de los artículos.

1. Chernozhukov, Chetverikov, Demirer, Duflo, Hansen, Newey y Robins,
   *Double/debiased machine learning for treatment and structural parameters*.
   The Econometrics Journal, 21(1), 2018.
   [Artículo editorial](https://academic.oup.com/ectj/article/21/1/C1/5056401) ·
   [DOI](https://doi.org/10.1111/ectj.12097) ·
   [OpenAlex W3123436326](https://openalex.org/W3123436326).
   OpenAlex devolvió `publication_year=2017`; se conserva 2018 por ser el año del
   volumen citado y se deja constancia de la diferencia de metadatos.
2. Kennedy, Edward H., *Towards optimal doubly robust estimation of
   heterogeneous causal effects*. Electronic Journal of Statistics, 17(2), 2023.
   [Texto del editor](https://projecteuclid.org/journals/electronic-journal-of-statistics/volume-17/issue-2/Towards-optimal-doubly-robust-estimation-of-heterogeneous-causal-effects/10.1214/23-EJS2157.full) ·
   [arXiv:2004.14497](https://arxiv.org/abs/2004.14497) ·
   [DOI](https://doi.org/10.1214/23-EJS2157) ·
   [OpenAlex W4388656403](https://openalex.org/W4388656403).
3. Curth, Svensson, Weatherall y van der Schaar, *Really Doing Great at
   Estimating CATE? A Critical Look at ML Benchmarking in Treatment Effect
   Estimation*. NeurIPS Datasets and Benchmarks, 2021.
   [Artículo](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/file/2a79ea27c279e471f4d180b08d62b00a-Paper-round2.pdf).
4. Textor, van der Zander, Gilthorpe, Liśkiewicz y Ellison, *Robust causal
   inference using directed acyclic graphs: the R package “dagitty”*.
   International Journal of Epidemiology, 45(6), 2016.
   [Artículo](https://academic.oup.com/ije/article/45/6/1887/2907796).
5. Rosenbaum, *Sensitivity analyses informed by tests for bias in observational
   studies*. Biometrics, 2023. [PubMed, DOI 10.1111/biom.13558](https://pubmed.ncbi.nlm.nih.gov/34505285/).
6. Richardson y Robins, *Nonparametric Bounds and Sensitivity Analysis of
   Treatment Effects*. Statistical Science, 2014.
   [Texto completo, DOI 10.1214/14-STS499](https://pmc.ncbi.nlm.nih.gov/articles/PMC4317325/).
   Referencia general para identificación parcial y sensibilidad; las funciones
   del repositorio deben juzgarse por sus fórmulas y supuestos concretos.
7. Saito y Yasui, *Counterfactual Cross-Validation: Stable Model Selection
   Procedure for Causal Inference Models*. ICML/PMLR 119, 2020.
   [Artículo](http://proceedings.mlr.press/v119/saito20a/saito20a.pdf).
8. Documentación EconML, como referencia de implementación —no como evidencia de
   identificación ni de superioridad universal—:
   [DML](https://www.pywhy.org/EconML/spec/estimation/dml.html) y
   [Doubly Robust Learner](https://www.pywhy.org/EconML/spec/estimation/dr.html).
