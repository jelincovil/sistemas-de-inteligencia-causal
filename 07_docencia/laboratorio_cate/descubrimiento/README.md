# Descubrimiento CATE adaptativo y aislado

Subproyecto Rust de `laboratorio_cate`, separado además del prototipo oficial. Reutiliza la implementación científica v1 como dependencia inmutable y añade una orquestación más económica para **IPW-learner y DR-learner**, con segundo estimador ridge y validación cruzada para los nuisances.

## Estrategia preregistrada

1. **Cribado estructural por DAG:** batería de independencias con la corrección de multiplicidad de v1; si la puerta configurada lo exige, los DAGs refutados no consumen ajustes CATE.
2. **Soporte antes de ajustar candidatos:** fracción de soporte, ESS y SMD ponderado se calculan una vez por `(DAG, repetición)`. Un fallo se propaga a los candidatos de ese DAG, sin repetir el diagnóstico por learner o ridge.
3. **Caché de nuisances:** para cada `(DAG, repetición)`, se hace un solo cross-fit en train. Los mismos resultados generan las pseudo-respuestas IPW y DR para todas las penalizaciones. Las pseudo-respuestas y el evaluador DR de validación no se mezclan entre DAGs o semillas.
4. **Successive halving:** rondas acumulativas de 1 y 3 repeticiones; después de la primera, sobrevive la mitad superior por DR-loss provisional, redondeada hacia arriba. Se aplican primero las puertas provisionales; los empres se resuelven por DR, ridge mayor e ID.
5. **Finalistas:** como máximo dos. Deben alcanzar el presupuesto completo y seguir superando todas las puertas sobre las repeticiones realmente disponibles.
6. **Robustez al final:** solo para finalistas elegibles, con Manski, Rosenbaum y placebos de la crate v1 (20 permutaciones por diagnóstico). Si no hay elegibles, se omite y se escribe la razón.

## Antes de ejecutar

El protocolo y sus reglas quedan fijados en `protocol.toml` y `docs/PROTOCOLO_DESCUBRIMIENTO.md`. Ejecutar desde la raíz del prototipo:

```sh
cargo fmt --check --manifest-path ../laboratorio_cate/descubrimiento/Cargo.toml
cargo test --manifest-path ../laboratorio_cate/descubrimiento/Cargo.toml -- --test-threads=1
cargo build --release --manifest-path ../laboratorio_cate/descubrimiento/Cargo.toml
../laboratorio_cate/descubrimiento/target/release/laboratorio_cate_descubrimiento run --config ../laboratorio_cate/descubrimiento/protocol.toml
```

Los resultados irán a `runs/cate_descubrimiento_ihdp_v1/`. El comando `verify` comprueba configuración, código, documentos, entradas, estado del árbol oficial y manifiesto, sin reabrir datos de test ni volver a ajustar.

## Lo que no significa

El ahorro se mide en número de cross-fits, ajustes de soporte, segundas etapas y placebos, pero no demuestra una mejor estimación ni equivalencia con la matriz exhaustiva. El cribado adaptativo puede eliminar temprano un candidato que habría mejorado con más repeticiones. Reutilizar validation introduce selección adaptativa: ningún finalista se considera confirmado, ningún resultado se promueve a producción y no se crea un ledger nuevo. Para confirmación futura se necesita evidencia realmente independiente; no puede recuperarse el test ya consumido en v1 dividiéndolo otra vez.

La documentación científica y las fuentes originales de Manski, Rosenbaum, AIPW/Double ML y evaluación CATE permanecen en `../docs/PROTOCOLO_EVALUACION_CATE_DAGS.md`.

## Resultado de la corrida preregistrada

La corrida `cate_descubrimiento_ihdp_v1` terminó sin candidatos elegibles: ambos DAGs superaron soporte y ESS, pero fallaron la puerta de SMD ponderado máximo antes del ajuste CATE. Se evitaron 36 cross-fits y 34 ajustes de soporte respecto de la matriz de referencia; no se abrió holdout ni se autorizó producción.

El resumen completo, fuera de los artefactos inmutables del run, está en [`docs/RESULTADOS_DESCUBRIMIENTO.md`](docs/RESULTADOS_DESCUBRIMIENTO.md).
