# Reglas del laboratorio CATE

Este laboratorio es hermano de `prototipo_ml_causal`; nunca es una ruta de promoción ni sustituye el oficial.

## Aislamiento obligatorio

- Ejecutar los comandos desde la raíz `prototipo_ml_causal` usando rutas `../laboratorio_cate/...`.
- Leer del oficial solo `observed_train.csv`, `observed_validation.csv`, `splits.json` y metadatos Git; `observed_test.csv` únicamente mediante el gate implementado.
- No leer ni usar `truth*.csv`, `observed.csv`, `interventions.json`, `y0`, `y1`, `tau`, PEHE ni outcomes contrafactuales.
- No escribir en el oficial, incluidos `artifacts/`, `evidencia/`, `champion`, registro, documentación ni datos. No revertir cambios preexistentes.
- No ejecutar `make demo`, `make evidencia`, registro o promoción. No crear ramas ni commits sin petición explícita.
- Escribir únicamente en `laboratorio_cate`; las corridas van a `runs/<protocol_id>/` y son inmutables una vez selladas.

## Tooling y ejecución

- Todo tooling auxiliar nuevo debe ser Rust o C++; nunca Python. El proyecto del laboratorio es Rust.
- No pedir evaluación humana durante una corrida autorizada. La revisión posterior no cambia selección ni umbrales.
- Usar `cargo fmt`, `cargo test -- --test-threads=1` y `cargo build --release` antes de la ejecución real.
- No ejecutar el workflow real si faltan protocolo, documentación o tests, o si hay dudas sobre alineación y sellado.

## Preregistro y holdout

- No modificar `protocol.toml`, código congelado, DAGs, umbrales, semillas, learners ni clipping después del preregistro o de ver resultados para conseguir otra conclusión.
- No borrar, eludir, renombrar ni regenerar `holdout_ledger/USED_*.json`. Un ledger consumido bloquea ese holdout incluso si falló una escritura posterior.
- Después de holdout no reseleccionar modelos, elegir un DAG ganador, calcular métricas no preregistradas contra el mismo test ni ocultar resultados negativos.
- Tras sellar, usar solo lectura y `verify`; `report` u otra escritura invalida `SHA256SUMS`.

## Interpretación

- No afirmar CATE validado, DAG probado, ausencia de confusión, causalidad garantizada ni autorización de producción.
- DR/IPW loss son proxies observacionales ruidosos. Manski es global e ilustrativo; Rosenbaum es otro contraste emparejado; los placebos no son certificados.
- El placebo de asignación es sharp-null informativo. El control negativo es computacional y solo bloquea si `negative_control_is_ineligible=true` y falla su nulo construido.
- Mantener todos los DAGs del multiverso, el fallback constante cuando corresponda y las discrepancias estructurales.
