# AI Audit — Proyecto 2

Registro del uso de asistentes de IA en el proyecto, para trazabilidad (E1-20).

## Herramientas

Registro detallado del ecosistema completo en `READMEFINAL.md § AI AUDIT`.
Resumen:

- **Claude / Claude Code** (Anthropic) — arquitectura, depuración, documentación.
- **ChatGPT / Codex** (OpenAI) — generación de código iterativo, consolidación
  de ramas Stage 1, revisión de evidencia, alineación de tests.
- **Gemini / Gemini CLI** (Google) — consultas rápidas en terminal, diagnósticos.
- **GitHub Copilot** — autocompletado en tiempo real, boilerplate.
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
- **Consolidación final:** integración de la validación de recuperación de viento
  (#21), generador sintético, tests asociados y corrección de evaluadores para
  respetar `physics_checkpoint` al validar física calibrada.

## Supervisión humana

Todo el código generado o sugerido por IA fue **revisado, ejecutado y validado** por
el equipo antes de integrarse. Los resultados numéricos (72.4 % de mejora) provienen de
ejecuciones reales reproducibles, no de texto generado. Las decisiones de diseño
(residual apagado en Etapa 1, ventana de TBPTT y reporte honesto de recuperación
sintética fallida) fueron tomadas y verificadas por el equipo.

## Etapa 0

Los agentes DQN de la Etapa 0 (entregables individuales en ramas `stage0/*`) usaron
Stable-Baselines3; el uso de IA en esa etapa se documenta en cada entregable.
