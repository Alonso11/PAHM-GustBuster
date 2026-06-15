# Etapa 1 — Verificación de cumplimiento de requisitos

Verificación ejecutable de los requisitos de la Etapa 1 (FR-3 a FR-7, CON-1, CON-2,
NFR-6f). Reproducible con los comandos indicados. Fecha: 2026-06-12.

## Resumen

**112/112 tests pasan.** Todos los requisitos de la Etapa 1 se cumplen con evidencia.

| Req | Descripción | Estado | Evidencia |
|---|---|:--:|---|
| **FR-3** | Trayectorias ODE base + residuos `r(t)` | ✅ | `compute_residuals.py` (física calibrada) → `results/stage1/residuals/` (mean RMSE 15.76°) |
| **FR-4** | Red recurrente GRU/LSTM, entrada `[sinθ,cosθ,θ̇,u]` | ✅ | `wind_estimator.py` + `test_wind_estimator.py` |
| **FR-5** | `τ̂_w` inyectado como término aditivo en la ODE | ✅ | `pahm_estimator.py`/`pahm_fast.py` + `test_wind_ode_integration.py` |
| **FR-6** | Pérdida con 3 términos (recon + parsimonia + suavidad) | ✅ | `wind_loss.py` + `test_loss.py` |
| **FR-7** | MSE en lazo abierto de las 3 configuraciones | ✅ | +61.0% (8.79°→5.49°), supera al baseline |
| **NFR-6f** | Recuperación de viento (validación sintética) | ✅ | 7/7 modo filtro, corr 0.92–0.98 |
| **CON-1** | α, β, γ congelados (`requires_grad=False`) | ✅ | `test_freeze_physics.py` (12 tests) + física calibrada |
| **CON-2** | Exactamente 4 canales, sin `r(t)` como feature | ✅ | `test_wind_estimator.py` (assertions construcción + forward) |
| **NFR-4 / 6b** | Reproducibilidad (seed=425) | ✅ | tests + configs |

## Resultados numéricos

### FR-7 — MSE en lazo abierto (test retenido, 7 trayectorias)

Checkpoint corrector: `results/stage1/run_calibrated/best_model.pt`
(física calibrada congelada + residual OFF + TBPTT).

| Configuración | RMSE | Mejora vs ODE puro |
|---|---:|---:|
| ODE pura (calibrada) | 8.79° | 0 % |
| ODE + estimador de viento | **5.49°** | **+61.0 %** |

```bash
uv run python pahm_model/evaluate_stage1.py --config configs/stage1_calibrated.json \
  --checkpoint results/stage1/run_calibrated/best_model.pt --device cpu
```

### NFR-6f — Recuperación de viento (modo filtro = estado observado, PDF 5.2)

Checkpoint observador: `results/stage1/run_supervised_final/pretrained.pt`.

| Patrón | Pearson r | NRMSE | Pass |
|---|---:|---:|:--:|
| step_amp5 / amp10 | 0.966 / 0.983 | 0.43 / 0.50 | PASS |
| ramp_amp8 | 0.985 | 0.31 | PASS |
| sine 0.05 / 0.2 Hz | 0.984 / 0.919 | 0.27 / 0.52 | PASS |
| gust 2s / 5s | 0.945 / 0.976 | 0.39 / 0.30 | PASS |

**7/7** (umbral: r ≥ 0.70, NRMSE ≤ 0.60).

```bash
uv run python pahm_model/eval_synthetic_filter.py \
  --checkpoint results/stage1/run_supervised_final/pretrained.pt --device cpu
```

### Tests unitarios

```bash
uv run pytest pahm_model/tests/ -q   # 112 passed
```

## Notas de diseño (para la defensa)

1. **El test de recuperación válido es en MODO FILTRO** (estado observado), no en lazo
   abierto. El lazo abierto re-simula desde el ángulo inicial y es ciego al viento por
   construcción (siempre 0/7). El PDF (5.2) pide inferir del *estado observado*.
2. **Trade-off FR-7 ↔ NFR-6f**: el corrector usa `τ` chico (mejor predicción); el
   observador usa `τ` = viento real (mejor recuperación). Se entregan dos artefactos.
3. **Física calibrada**: CON-1 = congelar la *física conocida*; se carga α≈174 desde
   `pahm_fast_v2_best.pth` antes de congelar (el init α=20 estaba descalibrado).
4. **CON-2 respetado en la supervisión**: la entrada sigue siendo 4 canales; `τ_true`
   es el *target* de la pérdida (no un input).

Ver detalle completo en `results/stage1/stage1_closure_report.md`.
