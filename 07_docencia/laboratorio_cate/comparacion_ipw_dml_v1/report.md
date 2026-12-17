# Comparación pareada — brazo DR-learner / Double ML

Candidato `013c78e42c819c7a5d1d5db39659546cbe90cd3cfa091a754e60b34fc58ae54a__013c78e42c819c7a5d1d5db39659546cbe90cd3cfa091a754e60b34fc58ae54a__dr__ridge_0.1`. Estado `paired_experimental_comparison`; promoción `none_same_dag_no_reselection`. **No autorizado para producción, holdout ni promoción oficial.**

## Puertas heredadas de v3

- Soporte: `1.0000000000000000` — pasa.
- ESS: `0.8767088499842774` — pasa.
- SMD ponderado máximo: `0.3258066039400947` — **no pasa** (umbral 0.25).
- DR/mejor baseline: `1.0066088560347115` — **no pasa** (debe ser <= 1).

Total: **2/4 puertas**. El brazo DR se fijó únicamente para completar la comparación pareada solicitada; no hubo reselección. Validation ya fue adaptativa en v3 y esto no es confirmación independiente.

## Manski reutilizado

ATE global en `[-37.6558714639618657, 48.4773026306680919]`, ancho `86.1331740946299647`; incluye cero. Soporte observado `[10.4074535157052246, 96.5406276103351786]`, n=448, tratados=191. No es cota CATE, no usa el modelo y no cambia las puertas.

## Rosenbaum

Pares: 191 (diferencias cero: 0). p unilateral en Gamma=1: `0.0000000021541371`. Último Gamma con p<=0.05: 2.00. Se alcanzó el máximo de la retícula manteniendo p<=0.05: false. Semilla de referencia: 20338894. La curva completa está en `robustness.json`.

## Placebos con 20 repeticiones

| Diagnóstico | Efecto observado | Media nula | SD nula | IC empírico q0.025/q0.975 | p bilateral | Compatible con nulo construido |
|---|---:|---:|---:|---:|---:|---|
| Asignación de tratamiento | 5.3461010018589921 | -0.0586215115138644 | 0.8157675939221353 | [-2.0477891127561176, 1.0953066507022455] | 0.0476190476190476 | false |
| Resultado de control negativo (`bw`) | -0.0001707433338613 | -0.0019633729774627 | 0.0995978163163776 | [-0.1655150568619306, 0.1578906997087637] | 1.0000000000000000 | true |

El p usa `(excedencias+1)/(20+1)`. Rechazar el sharp null de asignación no es un fallo del learner ni prueba confusión. `bw` es un control computacional/sintético, no sustantivo validado.

## Conclusión

Se cierra esta configuración como **referencia experimental reproducible**, conservando los fallos SMD y DR/baseline; Manski, Rosenbaum y los placebos son diagnósticos, no certifican identificación ni CATE y no habilitan producción.
