# Etapa 1 — Evidencia de cierre (E1-20)

Estimador recurrente de viento para el PAHM. Física congelada (CON-1); el estimador
de viento es la **única** corrección aprendida (residual apagado).

## Resultado principal (FR-7)

Evaluación en lazo abierto sobre el test retenido (7 trayectorias completas, no vistas
en entrenamiento). `residual_baseline` se reporta como referencia externa (entrenado
aparte con `use_residual=true`); el checkpoint final tiene el residual apagado.

| Configuración | MSE (norm.) | RMSE (°) | Mejora vs ODE puro |
|---|---:|---:|---:|
| ODE pura | 0.04106 | 24.32 | 0.0 % |
| ODE + red residual (referencia) | 0.02122 | 17.48 | ~48 % |
| **ODE + estimador de viento** | **0.01133** | **12.77** | **72.40 %** |

Mejora **consistente del 70–75 %** en las 7 trayectorias (sin outliers). Tabla completa:
`results/stage1/run_tbptt/comparison_table.csv`.

## Diagnóstico (por qué pasó de 1.3 % a 72.4 %)

El estimador rendía 1.3 % por **dos causas independientes**, cada una ~la mitad del problema:

1. **Residual encendido durante el entrenamiento** (checkpoint viejo `avid-frost-1`,
   `use_residual=true`): el `residual_net` y `τ_w` entran en la misma ranura del ODE,
   y el residual absorbía toda la dinámica. Apagarlo: 1.3 % → 30.9 %.
2. **BPTT completo** sobre ~24k pasos desvanecía el gradiente de la GRU. Fix:
   **truncated BPTT** (`tbptt_window=200`). 30.9 % → **72.4 %**.

(El gradient clipping/GradNorm no era el problema: GradNorm ~0.02 ≪ clip=1.0, el clip
nunca actúa.) El TBPTT es solo de entrenamiento: no altera el lazo abierto, el ángulo
continuo de la planta (invariante #2) ni la evaluación.

## Comandos para reproducir

```bash
# 1) Pipeline de datos (inventario, EDA, splits, baseline ODE, residuos)
uv run python scripts/data_inventory.py
uv run python scripts/make_splits.py
uv run python scripts/run_ode_baseline.py
uv run python scripts/compute_residuals.py

# 2) Entrenamiento del estimador (residual OFF + truncated BPTT)
uv run python pahm_model/train_wind_estimator.py --config configs/stage1_tbptt.json \
  --checkpoint-dir results/stage1/run_tbptt --run-name diag-tbptt

# 3) Evaluación comparativa (FR-7)
uv run python pahm_model/evaluate_stage1.py \
  --checkpoint results/stage1/checkpoints/best_model.pt --device cpu

# 4) (opcional) Sweep de hiperparámetros
wandb sweep configs/sweep_stage1.yaml && wandb agent <sweep-id>

# Tests
uv run pytest pahm_model/tests/ -v
```

## Rutas a checkpoints y resultados

- Checkpoint oficial (canónico): `results/stage1/checkpoints/best_model.pt`
  (idéntico a `results/stage1/run_tbptt/best_model.pt`; 100 épocas, mejor val 0.0197, época 97).
- Tabla comparativa: `results/stage1/run_tbptt/comparison_table.csv`
- Log de entrenamiento: `results/stage1/run_tbptt/train.log`
- Splits reproducibles (seed=425): `results/stage1/splits.json`
- Baseline ODE / residuos: `results/stage1/baselines/`, `results/stage1/residuals/`

## Runs de W&B

- Proyecto: `py2-glmpv/pahm-stage1` — https://wandb.ai/py2-glmpv/pahm-stage1
- Run final (TBPTT): `diag-tbptt` → `vl2ejy45`
- Run control (full BPTT): `diag-baseline` → `vsnbnln2`

## Cobertura de requisitos

| Req | Descripción | Evidencia |
|---|---|---|
| FR-3 | Residuos `r(t)` del ODE base | `scripts/compute_residuals.py`, `results/stage1/residuals/` |
| FR-4 | Red recurrente GRU/LSTM, features `[sinθ,cosθ,θ̇,u]` | `pahm_model/wind_estimator.py` (CON-2) |
| FR-5 | `τ̂_w` inyectado como término aditivo en el ODE | `pahm_model/pahm_estimator.py`, `pahm_fast.py` |
| FR-6 | Pérdida regularizada (recon + parsimonia + suavidad) | `pahm_model/wind_loss.py` |
| FR-7 | MSE lazo abierto de las 3 configuraciones | `comparison_table.csv` (tabla arriba) |
| CON-1 | α, β, γ congelados | `test_freeze_physics.py` |
| CON-2 | Features exactamente 4 canales, sin `r(t)` | `test_wind_estimator.py` |

## Validación de recuperación de viento

Sintético con patrones conocidos + plausibilidad en datos reales:
`results/stage1/wind_validation/` (ver `wind_validation_report.md`).
