# AI Audit — Proyecto 2

Registro del uso de asistentes de IA en el proyecto, para trazabilidad de
ingenieria y defensa academica.

## Herramientas

Registro detallado del ecosistema completo en `READMEFINAL.md § AI AUDIT`.
Resumen:

- **Claude / Claude Code** (Anthropic) — arquitectura, depuración, documentación.
- **ChatGPT / Codex** (OpenAI) — generación de código iterativo, consolidación
  de ramas Stage 1/2/3, revisión de evidencia, alineación de tests,
  corrección de contratos y preparación de cierre de etapa.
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

## Uso en la Etapa 2

- **Revision de contratos publicos:** apoyo para verificar que las interfaces de
  `pahm_model/stage2/` fueran testeables y reutilizables: features, GMM, VAE,
  validacion ARI/NMI y muestreador de perturbaciones.
- **Tests unitarios:** asistencia para agregar pruebas rapidas y reproducibles de
  Etapa 2, sin reentrenar modelos ni depender de datasets grandes.
- **Correccion puntual de reproducibilidad:** los tests detectaron que
  `GMMWindModel.sample(random_state=...)` aplicaba el seed despues de muestrear.
  Se corrigio aplicando temporalmente el `random_state` antes de `sample(...)` y
  restaurandolo despues.
- **Decision GMM/VAE:** la validacion sintetica reporta mejor ARI para VAE, pero
  el consumidor de Etapa 2 usa GMM como baseline funcional porque ofrece sampling
  directo y estable. Esta decision queda documentada como reemplazable por un
  decodificador VAE si el equipo lo requiere.
- **Validacion de gates:** se verifico `ruff` sobre `pahm_model` y la suite
  `pytest` antes de integrar los cambios a la rama `etapa2`.

## Supervisión humana

Todo el código generado o sugerido por IA fue **revisado, ejecutado y validado** por
el equipo antes de integrarse. Los resultados numericos provienen de ejecuciones
reales reproducibles, no de texto generado.

Para Etapa 1, el resultado honesto adoptado para reporte es la mejora de
**55.9 %** del estimador de viento sobre la ODE pura con fisica calibrada
congelada. La mejora anterior de 72.4 % se descarto para la narrativa final
porque comparaba contra una ODE descalibrada e inflaba el efecto del estimador.
La recuperacion sintetica se reporta en modo filtro, con **7/7 patrones**
recuperados y correlaciones aproximadas de 0.92-0.98.

Las decisiones de diseño (residual apagado en Etapa 1, ventana de TBPTT,
uso de modo filtro para recuperar viento sintetico, y GMM como consumidor
baseline en Etapa 2 aunque VAE gane en ARI) fueron tomadas y verificadas por el
equipo.

## Etapa 0

Los agentes DQN de la Etapa 0 (entregables individuales en ramas `stage0/*`) usaron
Stable-Baselines3; el uso de IA en esa etapa se documenta en cada entregable.
