# Cierre experimental — champion no oficial

Candidato `013c78e42c819c7a5d1d5db39659546cbe90cd3cfa091a754e60b34fc58ae54a__013c78e42c819c7a5d1d5db39659546cbe90cd3cfa091a754e60b34fc58ae54a__ipw__ridge_0.1`. Estado `champion_experimental`; promoción `manual_posthoc_user_selected`. **No autorizado para producción holdout ni promoción oficial.**

## Puertas heredadas de v3

- Soporte: `1.0000000000000000` — pasa.
- ESS: `0.8767088499842774` — pasa.
- SMD ponderado máximo: `0.3258066039400947` — **no pasa** (umbral 0.25).
- DR/mejor baseline: `0.9998604885311640` — pasa.

Total: **3/4 puertas**. La selección fue manual y post hoc; validation ya fue adaptativa en v3 y esto no es confirmación independiente.

## Manski reutilizado

ATE global en `[-37.6558714639618657, 48.4773026306680919]`, ancho `86.1331740946299647`; incluye cero. Soporte observado `[10.4074535157052246, 96.5406276103351786]`, n=448, tratados=191. No es cota CATE, no usa el modelo y no cambia las puertas.

## Rosenbaum

Pares: 191 (diferencias cero: 0). p unilateral en Gamma=1: `0.0000000021541371`. Último Gamma con p<=0.05: 2.00. Se alcanzó el máximo de la retícula manteniendo p<=0.05: false. Semilla de referencia: 20338894. La curva completa está en `robustness.json`.

## Placebos con 20 repeticiones

| Diagnóstico | Efecto observado | Media nula | SD nula | IC empírico q0.025/q0.975 | p bilateral | Compatible con nulo construido |
|---|---:|---:|---:|---:|---:|---|
| Asignación de tratamiento | 5.5294247546739532 | 0.0957177206431637 | 0.8729451673307370 | [-1.8378192958950883, 1.3110353143196873] | 0.0476190476190476 | false |
| Resultado de control negativo (`bw`) | -0.0081782830676937 | -0.0000536665091693 | 0.1018500200542055 | [-0.1712836648190168, 0.1648586383178547] | 1.0000000000000000 | true |

El p usa `(excedencias+1)/(20+1)`. Rechazar el sharp null de asignación no es un fallo del learner ni prueba confusión. `bw` es un control computacional/sintético, no sustantivo validado.

## Conclusión

Se cierra esta configuración como **referencia experimental reproducible**, conservando el fallo SMD; Manski, Rosenbaum y los placebos son diagnósticos, no certifican identificación ni CATE y no habilitan producción.
