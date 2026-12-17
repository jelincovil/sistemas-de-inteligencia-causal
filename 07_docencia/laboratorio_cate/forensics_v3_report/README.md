# Verificación forense del reporte CATE v3

Esta carpeta está **fuera de la corrida sellada** y separada de `prototipo_ml_causal`.
No reentrena modelos, no abre CSV ni holdout y no altera los resultados originales.

## Qué ocurrió

El `verify` nativo original terminó con:

```text
report.md no coincide con el reporte determinista esperado
```

La serialización original era coherente: al deserializarla sin la feature
`serde_json/float_roundtrip`, algunos `f64` cambiaban en ULP y el reporte regenerado
dejaba de coincidir. Con esa feature habilitada sólo en este verificador, ambos
archivos se reproducen byte por byte; no cambian estados, razones ni candidatos.

## Qué comprueba

1. Todos los hashes de `SHA256SUMS` y las referencias cruzadas del preregistro y completion.
2. Que las fuentes v3 coinciden todavía con sus hashes preregistrados.
3. La matriz completa de 69 hipótesis × IPW/DR × 3 ridges, IDs únicos y 3 repeticiones.
4. Igualdad por bits `f64` entre métricas, gates y resumen; estados según los umbrales
   preregistrados; razones con el valor, umbral y resultado originales.
5. Listas `pasa`, `no_pasa`, `no_evaluable`, intersección de las cuatro puertas y conteos.

No repite el cálculo de modelos desde datos: es verificación de integridad y coherencia
de una corrida cuyo `verify` nativo **no pasó**, no confirmación causal independiente.

## Archivos

- `verification.json`: diagnóstico, checks, hashes y todas las listas de IDs.
- `core_gate_candidates.md`: respuesta legible con todos los candidatos por puerta.
- `FORENSIC_SHA256SUMS`: sello de los dos resultados anteriores.
- `expected/`: regeneración legacy sin `float_roundtrip`, conservada como evidencia.
- `expected_float_roundtrip/`: regeneración que coincide byte a byte con la corrida.

## Reproducir desde `prototipo_ml_causal`

```sh
cargo test --manifest-path ../laboratorio_cate/forensics_v3_report/Cargo.toml
cargo clippy --manifest-path ../laboratorio_cate/forensics_v3_report/Cargo.toml --all-targets -- -D warnings
cargo run --release --manifest-path ../laboratorio_cate/forensics_v3_report/Cargo.toml
```

La reejecución es idempotente: crea los resultados o acepta exactamente los mismos bytes;
se niega a sobrescribir una versión distinta. La corrección de la librería v3 debe hacerse
en una versión futura con nuevo preregistro y nueva corrida, nunca dentro de la sellada.
