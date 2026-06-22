# AI Audit — Proyecto 2

Registro del uso de asistentes de IA en el proyecto, para trazabilidad de
ingeniería y defensa académica. Requerido por CON-4 del enunciado.

## Herramientas utilizadas

| Herramienta | Rol principal |
|---|---|---|
| Claude (Anthropic) | Arquitectura, depuración, documentación, revisión de contratos |
| ChatGPT (OpenAI) | Generación de código iterativo, consolidación de ramas, corrección de contratos |
| Gemini / Gemini CLI | Consultas rápidas en terminal, diagnósticos en entorno local |
| GitHub Copilot | Autocompletado en tiempo real, boilerplate |
| OpenCode (CLI) | Asistente agéntico en terminal para revisiones estructuradas, aplicación de correcciones post-evaluación LLM del profesor y verificación de estática (ruff) |
| Antigravity (CLI) | Asistente agéntico en terminal para diagnóstico de incumplimientos, aplicación de correcciones de contrato y cierre de brechas identificadas en la evaluación LLM |

W&B se utilizó para logging de experimentos (no es herramienta generativa).

---

## Uso por etapa

### Etapa 0 — Inducción DQN (individual)

Los agentes DQN de la Etapa 0 (entregables individuales en ramas `stage0/*`) usaron
Stable-Baselines3. El uso de IA en esa etapa se documenta en cada entregable
(`Etapa0_*/README.md`).

### Etapa 1 — Estimador de viento

- **Diagnóstico del estimador:** análisis asistido por Claude de por qué el estimador
  rendía 1.3% → identificación de las dos causas (residual encendido + BPTT completo
  con gradiente desvanecido).
- **Implementación de truncated BPTT** en `pahm_model/pahm_estimator.py`
  (`tbptt_window`, detach de estado/hidden) — diseñado con asistencia de Claude y
  revisado manualmente.
- **Evaluador** `evaluate_stage1.py`: lógica para reportar las tres configuraciones
  (ODE pura, ODE+residual, ODE+estimador) sobre el conjunto de prueba retenido.
- **Documentación:** `results/stage1/stage1_closure_report.md` y `requirements_check.md`.
- **Validación sintética:** `eval_synthetic_filter.py` para verificar recuperación de
  τ_w conocido en modo filtro (7/7 patrones, correlación 0.92–0.98).

### Etapa 2 — Representación no supervisada

- **Revisión de contratos públicos:** apoyo para verificar que las interfaces de
  `pahm_model/stage2/` fueran testeables y reutilizables: `features.py`, `gmm_model.py`,
  `vae_model.py`, `validate_clustering.py`, `wind_sampler.py`.
- **Tests unitarios:** asistencia para agregar pruebas rápidas y reproducibles de
  Etapa 2 sin reentrenar modelos ni depender de datasets grandes.
- **Corrección de reproducibilidad:** los tests detectaron que `GMMWindModel.sample(random_state=...)`
  aplicaba el seed después de muestrear. Se corrigió aplicando temporalmente el
  `random_state` antes de `sample(...)` y restaurándolo después.
- **Consumidor FR-11:** diseño del `WindPerturbationSampler` (`pahm_model/stage2/wind_sampler.py`)
  como consumidor explícito de la representación GMM, integrado en `PAHMRLEnv`
  via `wind_source="gmm_sampler"`.

### Etapa 3 — Control robusto con RL

- **Integración GMM→RL:** asistencia para conectar `WindPerturbationSampler` con
  `PAHMRLEnv` y `train_rl.py` mediante el parámetro `--wind_source gmm_sampler`,
  de modo que el entrenamiento robusto pueda usar perturbaciones muestreadas del
  GMM de la Etapa 2 (FR-11).
- **Evaluador cuantitativo:** `gym_wrapper/evaluate_rl.py` para comparar controladores
  naive vs robusto con métricas de seguimiento, tiempo de estabilización y sobreimpulso.
- **Documentación de la demo:** `gym_wrapper/demo_rl.py` con acoplamiento de la
  política en el modo RL de la interfaz gráfica.

### Post-evaluación LLM del profesor — Correcciones L2–L5

Tras la evaluación preliminar del profesor mediante LLM (rúbrica L2–L5,
puntaje 59/90), se utilizaron **OpenCode** y **Antigravity** como asistentes
agénticos en terminal para diagnosticar y cerrar las brechas identificadas:

- **L2.5 — Comparación honesta de modelos:** creación de `evaluate_stage1.py`
  y `plot_stage1_comparison.py` para evaluar las tres configuraciones (ODE pura,
  ODE+residual, ODE+estimador) sobre el mismo conjunto de prueba retenido,
  con la misma escala vertical, eliminando el cherry-picking señalado por la
  rúbrica.
- **L3.1 + L3.3 — Scripts de Etapa 2 y conexión FR-11:** creación de los
  scripts `extract_wind_signals.py`, `build_wind_features.py`, `train_gmm.py`,
  `train_vae.py` (que existían como artefactos pero no en el repositorio), e
  integración del `WindPerturbationSampler` en `PAHMRLEnv` y `train_rl.py`
  como consumidor del modelo GMM (--wind_source gmm_sampler).
- **L4.3 — Comparación cuantitativa de controladores:** creación de
  `gym_wrapper/evaluate_rl.py` con métricas RMSE, MAE, tiempo de
  estabilización (ts) y sobreimpulso (Mp), más tabla comparativa.
- **L5.1 — Externalización de hiperparámetros:** creación de
  `configs/stage3_config.json` y `gym_wrapper/rl_config.py` con dataclass
  tipada, eliminando el hardcodeo de 40+ líneas en `train_rl.py`.
- **L5.3 — Prueba faltante (NFR-6a):** creación de
  `pahm_model/tests/test_ode_parameters.py` que verifica que los parámetros
  físicos α, β, γ cargados de los `.pth` coinciden con los valores calibrados
  esperados.
- **L5.4 — Configuración de linter:** adición de la sección `[tool.ruff]` en
  `pyproject.toml` con reglas seleccionadas e ignoradas explícitamente.
- **L5.5 — Archivo de auditoría:** consolidación de la información de
  auditoría en `AI_AUDIT.md` como archivo independiente (CON-4).

---

## Estrategias de prompting

Se empleó una estrategia de **"Prompting Estructural"** basada en tres pilares:

1. **Contextualización total:** se alimentó a las IAs con contexto acumulativo
   (scripts base, logs de terminal, capturas de requisitos) para evitar ambigüedad.
2. **Criterios de aceptación objetivos:** restricciones explícitas como
   *"respetar principios SOLID"*, *"ruff sin errores"*, *"integrar logs en W&B"*,
   transformando la asistencia en validación técnica.
3. **Separación de esferas:** distinción clara entre consultas conceptuales
   (viabilidad algorítmica, estimación de tiempos) y tareas técnicas de implementación.

---

## Validación humana

Todo el código generado o sugerido por IA fue **revisado, ejecutado y validado**
por el equipo antes de integrarse al repositorio. Los resultados numéricos provienen
de ejecuciones reales reproducibles, no de texto generado.

Decisiones clave tomadas y verificadas por el equipo (no delegadas a IA):

- Residual apagado en Etapa 1 (`use_residual=False`) para que τ̂_w sea la única corrección.
- Ventana de TBPTT (`tbptt_window=200`) para resolver el gradiente desvanecido.
- Modo filtro para verificar recuperación sintética de viento (vs lazo abierto).
- GMM como consumidor baseline en Etapa 2 aunque VAE gane en ARI sintético,
  porque GMM ofrece sampling directo y estable para Etapa 3.
- Física calibrada (`pahm_fast_v2_best.pth`) como punto de partida para congelar
  α, β, γ (CON-1 = congelar la *física conocida*, no el init por defecto).

Cada integrante es responsable de comprender y defender el código de su área.
