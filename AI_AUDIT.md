# AI Audit — Proyecto 2

Registro del uso de asistentes de IA en el proyecto, para trazabilidad (E1-20).

## Herramientas

- **Claude Code** (Anthropic) — asistencia en código, depuración y documentación.
- **W&B** para logging de experimentos (no generativo).

## Uso en la Etapa 1

- **Diagnóstico del estimador de viento:** análisis asistido por IA de por qué el
  estimador rendía 1.3 % → identificación de las dos causas (residual encendido +
  BPTT completo con gradiente desvanecido).
- **Implementación de truncated BPTT** en `pahm_model/pahm_estimator.py`
  (`tbptt_window`, detach de estado/hidden) — diseñado y revisado con IA.
- **Evaluador** `evaluate_stage1.py`: lógica para omitir `residual_baseline` cuando el
  residual no se entrenó (`_residual_is_trained`).
- **Documentación:** actualización del `README.md` y este reporte de cierre.

## Supervisión humana

Todo el código generado o sugerido por IA fue **revisado, ejecutado y validado** por
el equipo antes de integrarse. Los resultados numéricos (72.4 % de mejora) provienen de
ejecuciones reales reproducibles, no de texto generado. Las decisiones de diseño
(residual apagado en Etapa 1, ventana de TBPTT) fueron tomadas y verificadas por el equipo.

## Etapa 0

Los agentes DQN de la Etapa 0 (entregables individuales en ramas `stage0/*`) usaron
Stable-Baselines3; el uso de IA en esa etapa se documenta en cada entregable.
