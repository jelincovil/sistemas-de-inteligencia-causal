# Reglas del descubrimiento adaptativo CATE

Este subproyecto vive en `laboratorio_cate/descubrimiento/` y no sustituye ni alimenta automáticamente `prototipo_ml_causal`.

## Aislamiento

- Comandos desde `prototipo_ml_causal`, con rutas `../laboratorio_cate/descubrimiento/...`.
- Solo se leen `observed_train.csv`, `observed_validation.csv` y `splits.json` del escenario declarado.
- Jamás se lee `observed_test.csv`, ningún archivo `truth*`, `observed.csv`, contrafactuales, PEHE ni `interventions.json`.
- No crear ledgers de holdout. El ledger y la corrida `cate_ihdp_multiverso_v1` del laboratorio padre son intocables.
- La crate padre es una dependencia de solo lectura: no editar `../src`, `../Cargo.toml`, `../Cargo.lock`, `../protocol.toml`, `../runs` ni `../docs`.
- Salidas únicamente bajo `descubrimiento/runs/<protocol_id>/`; no escribir en el prototipo oficial ni promover artefactos.
- Todo tooling nuevo es Rust; nada de Python para scripts auxiliares.

## Preregistro y alcance

- No modificar configuración, código, semillas, puertas ni presupuesto tras observar resultados para obtener otra conclusión. Un cambio exige un nuevo `protocol_id` y directorio limpio.
- La primera repetición se usa para cribado exploratorio; las ampliaciones y el descarte se rigen por `discovery` en `protocol.toml`.
- `validation` se reutiliza adaptativamente: es evidencia de desarrollo, no validación confirmatoria. El ranking no elige el DAG verdadero.
- Si cambia o falla el soporte en una ampliación, se conservan las observaciones parciales y se registra el descarte.
- No relajar umbrales, escoger semillas por su resultado, usar PEHE, ni convertir Manski/Rosenbaum/placebos en componentes del CATE o del ranking.
- Sin una nueva fuente de datos realmente independiente no cabe declarar confirmación. Los cortes aleatorios del test ya visto no rehabilitan ese holdout.

## Ejecución e integridad

- Prerequisitos: `cargo fmt --check`, `cargo test -- --test-threads=1` y `cargo build --release` antes del análisis real.
- La corrida es `preflight → screening/cache/halving → robustez final condicionada → reporte → sello → verify`, sin interacción humana intermedia.
- No repetir una corrida sellada, ni regenerar su informe, ni modificar su manifiesto; solo `verify`.
- `completion.json` debe contener `holdout_opened=false`, `ledger_created=false` y `production_authorized=false`.
- No reivindicar CATE validado, calibración individual, ausencia de confusión o mejora científica por ahorrar cómputo.
