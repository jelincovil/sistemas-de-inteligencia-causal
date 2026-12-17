# Manski post hoc — candidato IPW ridge 0.1

Cálculo descriptivo nuevo; no modifica la selección ni las puertas anteriores.

- Candidato: `013c78e42c819c7a5d1d5db39659546cbe90cd3cfa091a754e60b34fc58ae54a__013c78e42c819c7a5d1d5db39659546cbe90cd3cfa091a754e60b34fc58ae54a__ipw__ridge_0.1`
- DAG de origen: `13c0888a3f22b422ef8e38bbeb1f0c2ff443c14f6e9108401d4fd4747d376035`
- Estimando: ATE poblacional, **no CATE**; no depende del DAG ni del learner.
- Datos: `observed_train.csv`, n = 448 (tratados = 191); holdout cerrado.
- Soporte muestral de Y: [10.407453515705225, 96.54062761033518].
- E[Y(1)]: [30.253927541682692, 79.6651457165039].
- E[Y(0)]: [31.187843085835805, 67.90979900564456].
- **Cota del ATE: [-37.655871463961866, 48.47730263066809]**; ancho = 86.13317409462996; incluye cero = true.

Los extremos muestrales no garantizan soporte poblacional; por tanto, esto es una ilustración de sensibilidad, no identificación puntual ni validación del candidato.
