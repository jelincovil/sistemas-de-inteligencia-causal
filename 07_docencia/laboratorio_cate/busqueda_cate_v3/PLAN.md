# Plan de búsqueda sistemática v3

## Corrección de la estrategia anterior

v1 exploró dos especificaciones con doce tuplas y una vía provisional de screening/halving; eso no responde de forma sistemática qué DAGs identificables y qué métricas pasan. v3 no repite esas estructuras ni reutiliza sus resultados como selección. Congela un registro de exclusiones derivado de los ocho artefactos sellados de v1 y audita las seis tuplas IPW/DR × ridge para cada especificación operativa nueva.

## Matriz completa

1. Cargar únicamente train y las declaraciones de splits.
2. Ejecutar `8 bootstraps × 2 alphas × 2 profundidades = 32` análisis PC-stable. Registrar también réplicas numéricas inválidas.
3. Conservar todos los PDAG por contenido y todas sus ocurrencias; estabilidad no es una puerta ni una probabilidad del DAG.
4. Para cada PDAG, aplicar restricciones temporales, enumerar orientaciones acíclicas y conservar ciclos, conflictos, estados indeterminados y truncaciones.
5. Deduplicar DAG por contenido sin perder `pdag_source_index`, `extension_index` ni demás orígenes.
6. Verificar explícitamente ajustes backdoor observados. Conservar cada `(DAG,Z)`, incluidos `Pa(D)` y mínimos encontrados. `NoIdentificado` solo describe la búsqueda observada efectivamente realizada.
7. Marcar `Z=[]` como identificado pero no ejecutable. Para cada `Z` no vacío, crear una sola interfaz operativa canónica compartida por todos los DAGs con el mismo `Z`, conservando todos los testigos de origen.
8. Excluir especificaciones ya vistas en v1. Ejecutar todas las restantes: dos learners × tres ridges × tres repeticiones.
9. Evaluar todas las métricas y estados sin halving, finalistas, filtros favorables ni cambios de umbral. Comparar IPW/DR emparejados por hipótesis, ridge, repetición y fila.
10. Generar reporte, completion, sello y verificación estricta. La revisión humana ocurre después y no reabre la búsqueda.

## Cómputo compartido sin perder candidatos

Train nuisance y soporte se calculan una vez por hipótesis/repetición y se comparten entre las seis segundas etapas. Las referencias y baselines se calculan una vez por repetición. La matriz contable sigue siendo completa: compartir nuisance no elimina candidatos ni repeticiones.

## Ramificaciones preregistradas

- Sin ejecutables: no abrir validation, no ajustar CATE, cero placebos y reporte explícito.
- Con ejecutables: abrir solo train/validation, probar exclusiones parciales en train, ejecutar toda la matriz y reportar todos los estados.
- En ambas: omitir Manski, Rosenbaum y placebos como diagnósticos fuera de esta fase; jamás usarlos para rehabilitar candidatos.

## Límites

PC-stable exploratorio no garantiza un CPDAG. La orientación o el ajuste pueden truncarse y entonces no se afirma exhaustividad. Los tests de exposiciones omitidas son parciales y no prueban todas las implicaciones de los DAG originales. La confusión latente no modelada permanece. DR/IPW pseudo-loss no es PEHE y validation no es independiente. Conclusión: esta búsqueda caracteriza candidatos exploratorios sin convertir diagnósticos ni pseudo-loss reutilizado en validación causal o autorización de producción.
