# Laboratorio CATE — búsqueda estructural v2

**Estado: implementado para validación técnica, no preregistrado y no ejecutado.** `protocol.toml` conserva `execution_authorized=false`; no existen resultados CATE ni una corrida v2, y nada aquí está aprobado para producción.

Esta crate vive al lado del prototipo oficial y separada de él:

```text
07_docencia/
├── prototipo_ml_causal/                  # oficial: sólo lectura permitida
└── laboratorio_cate/
    ├── src/                              # base sellada reutilizada: no modificar
    ├── descubrimiento/                   # v1 y su corrida sellada: no modificar
    └── busqueda_cate_v2/                 # este laboratorio aislado
```

No es una rama, fork, ruta de promoción ni reemplazo del oficial.

## Qué implementa

1. **Sólo train:** lee `splits.json` y `observed_train.csv`, comprueba SHA-256, esquema e IDs, y ejecuta PC-stable con 100 bootstraps y semilla estructural `20261118`.
2. **Hipótesis, no verdad causal:** produce representaciones **PDAG temporales exploratorias**, no un CPDAG garantizado. La unión de padres orientados genera un ajuste candidato, no prueba backdoor ni identifica CATE.
3. **Exclusiones v1:** verifica todo el sello de `cate_descubrimiento_ihdp_v1` y bloquea por huella sus dos estructuras y 12 combinaciones IPW/DR × ridge `0.1/1/10`, aunque cambien nombres, descripciones, semillas o learners.
4. **Presupuesto fijo:** selecciona deterministamente como máximo dos estructuras nuevas por estabilidad y hash canónico. Con ellas declara como máximo 12 candidatos: IPW-learner y DR-learner × tres ridge por estructura.
5. **Validation condicionada:** sólo si existe al menos una estructura nueva admisible se cargan `observed_train.csv` y `observed_validation.csv` mediante el segundo cargador; éste debe devolver exactamente el mismo train ya congelado.
6. **Puertas heredadas:** pruebas estructurales, soporte, ESS, SMD, baseline constante, caché de nuisances, successive halving y DR-loss observacional. No se calcula PEHE ni se usa `tau`.
7. **Robustez separada:** Manski, sensibilidad de Rosenbaum y placebos sólo se calculan para finalistas elegibles. No se integran en el estimador CATE ni se usan para seleccionar o rescatar modelos; sin elegibles hay cero placebos.
8. **Cierre auditable:** conserva hipótesis, réplicas, descartes y coste; escribe informe y `SHA256SUMS` con `create_new`, y `verify` detecta añadidos, borrados y cambios.

El DR-learner cross-fitted explora pseudo-outcomes con nuisances ortogonales inspirados en Neyman/Double ML: **es una estrategia de estimación con etapas cross-fitting/ortogonalización y segunda etapa CATE, no dos certificados independientes ni una garantía de identificación**. Los diagnósticos no son requisitos de “buen desempeño” para poder ajustar un CATE; la buena práctica es preregistrar identificación y evaluación, reportar diagnósticos con sus límites y no convertirlos en pruebas de causalidad.

## Permisos y secuencia

| Etapa | Lecturas | Escrituras |
|---|---|---|
| `validate` | configuración, código y documentación v1/v2 | ninguna |
| `audit-exclusions` | ocho artefactos v1 y su manifiesto | ninguna |
| `preflight` autorizado | v1, Git, train; validation sólo tras seleccionar | archivos nuevos bajo la corrida v2 |
| `run` autorizado | entradas preregistradas, nunca test/truth | resultados, informe y sello nuevos |
| `verify` | corrida sellada y entradas permitidas | ninguna |

Jamás se abren `observed_test.csv`, `observed.csv`, `truth*`, `interventions.json`, `y0`, `y1`, `tau` ni contrafactuales. No se crea un ledger v2 ni se consulta el holdout. El snapshot conserva HEAD, status y hashes de diffs Git, pero **no lee contenido de archivos untracked o ignored**; por ello no certifica cambios dentro de esos contenidos y las rutas untracked sólo quedan cubiertas por status.

No hay evaluación humana interactiva entre el inicio y el sello: una corrida autorizada sigue el protocolo sin pausas. La revisión humana se realiza **después** y no cambia DAGs, candidatos, umbrales, semillas ni resultados; tampoco promueve nada al oficial.

## Comandos desde el prototipo oficial

No ejecutar `run` ni `preflight` mientras la autorización sea `false`.

```sh
cargo fmt --check --manifest-path ../laboratorio_cate/busqueda_cate_v2/Cargo.toml
cargo test --manifest-path ../laboratorio_cate/busqueda_cate_v2/Cargo.toml -- --test-threads=1
cargo build --release --manifest-path ../laboratorio_cate/busqueda_cate_v2/Cargo.toml

../laboratorio_cate/busqueda_cate_v2/target/release/laboratorio_cate_busqueda_cate_v2 \
  validate --config ../laboratorio_cate/busqueda_cate_v2/protocol.toml
../laboratorio_cate/busqueda_cate_v2/target/release/laboratorio_cate_busqueda_cate_v2 \
  audit-exclusions --config ../laboratorio_cate/busqueda_cate_v2/protocol.toml
```

`verify` usa el mismo `--config` y falla si no existe una corrida sellada. `run` y `preflight` comprueban `execution_authorized` antes de cargar datos o crear directorios. Si una corrida parcial ya contiene cualquier resultado o sello, no se reanuda, repara ni sobrescribe: hace falta una decisión humana fuera del workflow y un protocolo nuevo.

El protocolo detallado está en `docs/PROTOCOLO_DESCUBRIMIENTO_V2.md` y el plan de búsqueda en `PLAN.md`.

## Límite de interpretación

Un candidato elegible sería sólo un resultado exploratorio obtenido con evidencia observacional reutilizada. No significa CATE validado, DAG confirmado, ausencia de confusión, calibración individual ni autorización de producción; la confirmación requeriría datos realmente independientes y un protocolo nuevo.

**Conclusión en una frase:** v2 busca estructuras nuevas sin repetir v1 ni alterar sus repositorios, manteniendo CATE exploratorio, diagnósticos separados y cero acceso al holdout.
