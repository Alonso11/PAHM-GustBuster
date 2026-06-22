# Etapa 1 - Notas de cierre de issues

> **SUPERSeded:** este documento fue escrito antes de resolver NFR-6f con
> supervisión sintética. El cierre oficial y actualizado está en
> [`stage1_closure_report.md`](stage1_closure_report.md) (NFR-6f RESUELTO 7/7).
> Se conserva este archivo únicamente como bitácora histórica de los
> issues #16/#18/#20.

Estado preparado desde `integration/stage1-final`.

## Verificacion local

```text
uv run ruff check pahm_model
All checks passed!

uv run python -m pytest pahm_model/tests -q
112 passed, 1 warning
```

Evaluacion comparativa en salida temporal:

```text
AVERAGE ode_pure       RMSE 24.3158 deg
AVERAGE wind_estimator RMSE 12.7746 deg
Mejora vs ODE: 72.3993 %
```

Validacion sintetica/plausibilidad en salida temporal:

```text
mean synthetic corr 0.3438
mean synthetic NRMSE 86.47
```

Conclusion tecnica: FR-7 se cumple por MSE en test. La recuperacion fisica de
`tau_w` sigue siendo debil; se reporta como limitacion honesta y no como exito
fisico completo.

## #16 - Entrenamiento del estimador de viento

Borrador de comentario:

```markdown
Implementado en `integration/stage1-final`.

Evidencia:
- `pahm_model/train_wind_estimator.py`: loop headless train/val, W&B, checkpoints y resume.
- `pahm_model/wind_estimator.py`, `pahm_model/pahm_estimator.py`, `pahm_model/wind_loss.py`: GRU/LSTM, inyección de `tau_w`, pérdida regularizada.
- Splits por trayectoria desde `results/stage1/splits.json`.
- Config base: `configs/stage1_config.json`; variante TBPTT: `configs/stage1_tbptt.json`.
- Verificación local: `uv run python -m pytest pahm_model/tests -q` -> 112 passed.

Nota: el baseline final se documenta como reproducible, no como modelo físico perfecto. Cumple mejora MSE, pero la recuperación sintética de `tau_w` queda reportada como limitación en `results/stage1/stage1_closure_report.md`.
```

## #18 - Sweep/configuracion de hiperparametros

Borrador de comentario:

```markdown
Configuración de exploración y evidencia integradas en `integration/stage1-final`.

Evidencia:
- `configs/sweep_stage1.yaml`: sweep W&B.
- `configs/stage1_config.json`: configuración base adoptada (`lambda_1=0.01`, `lambda_2=0.01`, residual OFF).
- `configs/stage1_tbptt.json`: configuración del baseline final con TBPTT.
- `configs/stage1_calibrated.json`: ruta prevista para reentrenamiento con física calibrada.
- `results/stage1/stage1_closure_report.md`: documenta trade-off MSE vs recuperación física y la tensión de parsimonia.

Nota: el sweep largo no se trata como bloqueante; se deja la configuración y el diagnóstico para futuras mejoras controladas.
```

## #20 - Evidencia de cierre de Etapa 1

Borrador de comentario:

```markdown
Evidencia consolidada en `integration/stage1-final`.

Rama/commits locales relevantes:
- `b182ed4`: integra validación de recuperación de viento #21.
- `a856ea6`: agrega generador sintético y tests.
- `e97882c`: valida física calibrada en evaluadores.

Artefactos:
- `results/stage1/stage1_closure_report.md`: reporte autocontenido de cierre.
- `results/stage1/run_tbptt/comparison_table.csv`: comparación test.
- `results/stage1/run_tbptt/synthetic_eval.json`: recuperación sintética fallida, documentada.
- `results/stage1/wind_validation/`: evidencia histórica #21.
- `AI_AUDIT.md`: uso de IA y validación humana.
- `README.md`: comandos y caveat de recuperación física.

Resultados:
- ODE pura promedio: RMSE 24.3158 deg.
- ODE + estimador de viento: RMSE 12.7746 deg.
- Mejora vs ODE: 72.3993 %.
- Recuperación sintética: no se considera físicamente satisfactoria; se reporta como limitación.

Verificación local:
- `uv run ruff check pahm_model` -> OK.
- `uv run python -m pytest pahm_model/tests -q` -> 112 passed.
```

## #21 y #22

Ya aparecen cerrados en GitHub. No reabrirlos salvo que el equipo quiera regenerar
artefactos oficiales con `configs/stage1_calibrated.json` después de un reentrenamiento.
