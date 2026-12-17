# Comparación pareada IPW-learner y DR-learner / Double ML

Mismo DAG operativo, `observed_train.csv`, lambda de segunda etapa 0.1 y semilla 20262139. No hay reselección, holdout ni producción.

## Métodos CATE ejecutados

- **IPW-learner:** pseudo-resultado por ponderación de probabilidad inversa y segunda etapa ridge.
- **DR-learner/AIPW (Double ML):** pseudo-resultado doblemente robusto con propensity logístico, resultados ridge y nuisances con cross-fitting de 5 folds, seguido de segunda etapa ridge.

| Métrica | IPW-learner | DR/AIPW (Double ML) |
|---|---:|---:|
| Media CATE en train | 5.5294247546739532 | 5.3461010018589921 |
| Puertas núcleo heredadas | 3/4 | 2/4 |
| SMD | no pasa | no pasa |
| DR/mejor baseline | pasa | no pasa |
| Placebo asignación: efecto observado | 5.5294247546739532 | 5.3461010018589921 |
| Placebo asignación: media nula | 0.0957177206431637 | -0.0586215115138644 |
| Placebo asignación: SD nula | 0.8729451673307370 | 0.8157675939221353 |
| Placebo asignación: p bilateral | 0.0476190476190476 | 0.0476190476190476 |
| Control negativo `bw`: efecto observado | -0.0081782830676937 | -0.0001707433338613 |
| Control negativo `bw`: media nula | -0.0000536665091693 | -0.0019633729774627 |
| Control negativo `bw`: SD nula | 0.1018500200542055 | 0.0995978163163776 |
| Control negativo `bw`: p bilateral | 1.0000000000000000 | 1.0000000000000000 |

## Diagnósticos compartidos, no estimadores CATE

- Manski ATE global: `[-37.6558714639618657, 48.4773026306680919]`; ancho `86.1331740946299647`; incluye cero: `true`.
- Rosenbaum: 191 pares; p(Gamma=1) = `0.0000000021541371`; Gamma crítico = 2.00.

IPW conserva 3/4 puertas con fallo SMD; DR conserva 2/4 con fallos SMD y DR/baseline. Los placebos no certifican identificación. **No se declara ganador ni se autoriza producción.**
