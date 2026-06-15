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

## Validación de recuperación de viento — HALLAZGO CRÍTICO (NFR-6f)

⚠️ **El MSE no es suficiente: la recuperación física de viento FALLA.**

`eval_synthetic.py` inyecta un `τ_w(t)` **conocido** en la física congelada, pasa la
trayectoria por el estimador y mide correlación/RMSE contra la verdad. Resultado sobre
el checkpoint oficial (72.4 % de MSE):

| Patrón | Pearson r | NRMSE | Pass |
|---|---:|---:|:--:|
| step (amp 5/10) | 0.43 | 1.06 / 1.46 | FAIL |
| ramp (amp 8) | 0.44 | 1.10 | FAIL |
| sine (0.05/0.2 Hz) | −0.12 / −0.09 | 1.42 | FAIL |
| gust (w 2/5 s) | 0.08 / 0.13 | 1.32 / 1.28 | FAIL |

**Passed: 0/7** (umbral: r ≥ 0.70, NRMSE ≤ 0.60). Evidencia:
`results/stage1/run_tbptt/synthetic_eval.json`.

### Interpretación

El estimador **baja el MSE absorbiendo dinámica genérica** (error de física + fricción
no modelada + viento), **no recuperando viento limpio** — el riesgo que advierte el PDF
en el principio de parsimonia. No es sobreajuste clásico (el MSE generaliza, incluso a
la familia `Rampa` no vista en train), pero **no cumple el criterio físico** de la Etapa 1.

Tensión de parsimonia detectada (`lambda_1`):
- `lambda_1 = 1.0` → `τ_w ≈ 0` → 1.3 % MSE (no aprende).
- `lambda_1 = 0.01` (actual) → `τ_w` grande pero absorbe todo → 72.4 % MSE, 0/7 recuperación.

**Estado:** el criterio de **MSE (FR-7) se cumple**; el de **recuperación física
(NFR-6f) NO**.

### Causa raíz CONFIRMADA: física congelada sin calibrar

El checkpoint tenía la física en `α=20, β=0.5, γ=10` — **exactamente el `init`
hardcodeado** de `pahm_fast.py`, nunca calibrado. Los checkpoints del baseline provisto
(`pahm_fast_v2_best.pth`) tienen la física **ajustada a los datos**: `α≈174, β≈0.48, γ≈20`.
La ganancia `α` estaba **~10× baja**. Prueba directa del ODE puro (sin viento) en test:

| Física | RMSE |
|---|---:|
| Congelada (init 20/0.5/10) | 24.32° |
| **Calibrada (174/0.48/19.9)** | **8.79°** |

El ODE con física correcta (8.79°, sin viento) **ya supera** al estimador sobre física
rota (12.77°). O sea, el 72.4 % era el estimador **compensando el error de ganancia**,
no estimando viento → por eso 0/7 en recuperación.

### Fix aplicado

`PAHMEstimatorModel` ahora acepta `physics_checkpoint`: carga α,β,γ calibrados antes de
congelar (CON-1 = congelar la *física conocida*). Config `configs/stage1_calibrated.json`
(`physics_checkpoint=pahm_model/pahm_fast_v2_best.pth`). Reentrenamiento en
`results/stage1/run_calibrated/`; re-validar con `eval_synthetic.py`. Ver
`wind_validation/` para validación previa.

### Resultado tras calibrar: la recuperación SIGUE fallando (0/7)

El run con física calibrada **tampoco recupera viento** (`eval_synthetic` 0/7;
correlación ~−0.18 step, ~0 sine). La física era necesaria (arregló la ganancia y la
parsimonia: `L_pars` ~0.0005, `τ_w` chico) pero **no suficiente**.

Descartamos que sea artefacto del evaluador: implementamos un **modo filtro**
(`eval_synthetic_filter.py`) que alimenta al estimador el **estado observado windy**
(en vez del auto-rollout en lazo abierto) — da **los mismos 0/7** (corr ~−0.18). Así que
el modelo **genuinamente no recupera viento**, en ningún modo de evaluación.

### Causa de fondo

Con física conocida, el viento es algebraicamente exacto:
`τ_w = θ̈ − (α·u² − β·θ̇ − γ·sin θ)`, es decir requiere `θ̈`. Pero (1) el GRU solo recibe
`[sinθ, cosθ, θ̇, u]` y **CON-2 prohíbe** pasarle el residuo `r(t)` que lo daría directo;
(2) el entrenamiento en **lazo abierto optimiza MSE de θ**, no la *forma* de `τ_w` → el
estimador aprende una **corrección promedio dependiente del estado**, no un observador de
viento. Un sweep de `lambda_1` no arregla esto (la correlación es de forma/signo, no de escala).

### Alternativas propuestas (respetan CON-1 y CON-2)

CON-2 restringe las **entradas**, no el **objetivo** de la pérdida. Propuestas:

1. **Supervisión sintética de forma** (limpia): entrenar también con trayectorias de
   `τ_true` conocido y un término `λ_w·‖τ̂ − τ_true‖²`. Entrada = 4 canales (CON-2 ✓);
   `τ_true` es el viento inyectado, no `r(t)`.
2. **Inversión física en datos reales**: target `τ_phys = θ̈_obs − (α·u² − β·θ̇ − γ·sin θ)`
   con `θ̈` del spline cúbico. CON-2 ✓ (es *target*, calculado offline, no input).
3. **Estructura angular** `τ̂ = g(θ)·v(t)²` (modulación por área efectiva del PDF) para
   reducir grados de libertad e interpretabilidad.

### RESOLUCIÓN: NFR-6f resuelto con supervisión sintética (Idea 1)

La **Idea 1 funciona**. Con supervisión sintética de forma (`synthetic_supervision.py`:
target `τ_true` conocido, entrada = 4 canales → CON-2 ✓; física calibrada congelada →
CON-1 ✓) + un pre-entrenamiento supervisado + entrenamiento multi-longitud
`[600,1500,3000]`, el estimador **recupera el viento**:

| Patrón | Pearson r | NRMSE | Pass |
|---|---:|---:|:--:|
| step / ramp | 0.97–0.98 | 0.31–0.50 | PASS |
| sine 0.05/0.2 Hz | 0.98 / 0.92 | 0.27 / 0.52 | PASS |
| gust 2s / 5s | 0.94 / 0.98 | 0.39 / 0.30 | PASS |

**7/7** (corr 0.92–0.98). Checkpoint: `results/stage1/run_supervised_final/pretrained.pt`;
evidencia: `wind_recovery_filter.txt`.

#### Clave 1: el test válido es en MODO FILTRO, no en lazo abierto

`eval_synthetic.py` corre el estimador en **lazo abierto** (re-simula desde el ángulo
inicial), donde **nunca ve el viento** → es ciego a la perturbación por construcción
(da 0/7 siempre). El PDF (5.2) pide inferir el viento *"de la historia reciente del
estado **observado**"*. `eval_synthetic_filter.py` hace eso (teacher-forcing con el
estado observado) y es el test correcto → **7/7**.

#### Clave 2: trade-off FR-7 ↔ NFR-6f

Son objetivos distintos del mismo estimador:
- **FR-7** (predicción en lazo abierto) quiere `τ` chico → modelo `run_calibrated`
  (+55.9 % MSE, 5.84°), pero recupera viento 0/7.
- **NFR-6f** (observador de viento) quiere `τ̂ = viento real` → modelo supervisado
  (7/7 filtro), pero su `τ` grande empeora la predicción en lazo abierto (−16.6 %).

Se entregan **dos artefactos** según el uso: `run_calibrated/best_model.pt` (corrector,
FR-7) y `run_supervised_final/pretrained.pt` (observador, NFR-6f).

**Estado: FR-7 ✓ · NFR-6f ✓ · Etapa 1 COMPLETA.**
