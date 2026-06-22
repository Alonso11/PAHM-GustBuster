[![Open in Visual Studio Code](https://classroom.github.com/assets/open-in-vscode-2e0aaae1b6195c2367325f4f02e2d04e9abb55f0b24a779b69b11b9e10269abc.svg)](https://classroom.github.com/online_ide?assignment_repo_id=24072491&assignment_repo_type=AssignmentRepo)
# PAHM (Péndulo Amortiguado con Hélice a Motor) — Código Base
## EL5857 Aprendizaje Automático
### Escuela de Ingeniería Electrónica, Tecnológico de Costa Rica (TEC)
### I Semestre, 2026

Este repositorio contiene la línea base de software e infraestructura de simulación para el **Proyecto 2**. El objetivo del proyecto es modelar las perturbaciones de viento latentes no observadas mediante celdas recurrentes (aprendizaje de secuencias) y diseñar una política de control robusta utilizando **Aprendizaje por Refuerzo (RL)** sobre un entorno Gymnasium acoplado a un modelo físico híbrido (Caja Gris).

---

## Etapas del proyecto

El proyecto se organiza en cuatro etapas (entrega: **19-jun-2026**). La Etapa 0 es
individual; las Etapas 1–3 son grupales.

| Etapa | Tema | Pilar | Estado / ubicación |
|---|---|---|---|
| **0** | Inducción a RL: agente DQN/Double DQN en un juego ATARI | RL | Entregables individuales en ramas `stage0/*` (p. ej. `stage0/fabian-boxing`, `stage0/alejandro-qbert`) |
| **1** | Estimador recurrente de viento `τ̂_w(t)` (físico congelado + GRU/LSTM) | Secuencias | Este árbol (`pahm_model/`, `scripts/`, `results/stage1/`) — ver abajo |
| **2** | Representación **no supervisada** de las perturbaciones (consume `τ̂_w`) | No supervisado | Issues #23–#31 + épica #32 (milestone "Etapa 2") |
| **3** | Control robusto con RL (PPO/A2C/SAC) sobre el entorno Gymnasium + viento | RL | Implementado en `gym_wrapper/`; evidencia cuantitativa en `results/stage3/evaluation/` |

Flujo de datos: **E0** (conceptos RL) → **E1** (`τ̂_w`) → **E2** (modelo del disturbio) → **E3** (controlador robusto).

---

## Etapa 1 — Pipeline de Datos, Línea Base Física y Estimador de Viento

### Estructura de archivos agregados para Etapa 1

```text
scripts/
├── data_inventory.py           # Inventario de 38 CSVs
├── eda_trajectories.py          # 38 plots + reporte exploratorio
├── make_splits.py               # Partición train/val/test (26/5/7) — seed 425
├── run_ode_baseline.py          # ODE pura (sin residual, sin viento)
├── plot_stage1_comparison.py    # Fig. 10 honesta: 3 paneles, misma trayectoria TEST, misma escala (L2.5)
├── compute_residuals.py         # Residuos r(t) = θ_obs − θ̂_ODE
└── verify_pipeline.py           # Verificación end-to-end del pipeline

pahm_model/
├── pahm_fast.py                 # PAHMFastModel + freeze_physics (CON-1)
├── pahm_ode.py                  # PAHMHybridODE + freeze_physics (CON-1)
├── wind_estimator.py            # WindEstimator GRU/LSTM (CON-2)
├── pahm_estimator.py            # PAHMEstimatorModel (WindEstimator → ODE) + truncated BPTT
├── wind_loss.py                 # Pérdida regularizada (recon + parsimonia + suavidad) (FR-6)
├── config.py                    # Cargador tipado de stage1_config.json
├── env_utils.py                 # Detección automática de dispositivo (CPU/CUDA/MPS)
├── train_wind_estimator.py      # Entry point de entrenamiento (W&B, checkpoints, sweep)
├── evaluate_stage1.py           # Comparación ODE vs residual vs viento, MSE lazo abierto (FR-7)
├── evaluate_wind_recovery.py    # Recuperación de viento sintético + plausibilidad real
├── eval_synthetic.py            # Evaluación sintética (NFR-6f)
├── generate_synthetic_wind.py   # Generador de trayectorias sintéticas con tau_w conocido
├── dataloader.py                # PAHMDataset original
├── utils.py                     # Solvers e interpolación
├── tests/
│   ├── test_freeze_physics.py   # 12 tests CON-1
│   ├── test_wind_estimator.py   # 26 tests (Leo) formas, CON-2
│   ├── test_estimator_model.py  # 7 tests tau_w + gradientes
│   ├── test_evaluate_stage1.py
│   ├── test_evaluate_wind_recovery.py
│   └── test_generate_synthetic_wind.py

configs/
├── stage1_config.json           # Config base de Etapa 1 (residual OFF, física congelada)
├── stage1_tbptt.json            # Variante con truncated BPTT (tbptt_window=200)
├── stage1_calibrated.json       # Variante para reentrenar con física calibrada
└── sweep_stage1.yaml            # Barrido de hiperparámetros W&B (--sweep)

results/stage1/
├── data_inventory.md            # 38 CSVs, 6 categorías
├── splits.json                  # Particiones reproducibles (seed=425)
├── baselines/                   # MSE por trayectoria (mean=618.73)
├── residuals/                   # RMSE por trayectoria (mean=23.52°)
├── run_tbptt/                   # Entrenamiento/evaluación TBPTT adoptado como baseline
├── wind_validation/             # Evidencia histórica #21: recuperación/plausibilidad
├── stage1_closure_report.md     # Evidencia de cierre #20
└── comparison_table.csv         # Tabla comparativa de evaluación (FR-7)
```

### ⚠️ IMPORTANTE: El modelo trabaja en RADIANES

El modelo **PAHMFastModel** y **PAHMHybridODE** operan internamente en **radianes** (theta, theta_dot). Sin embargo, para la comparación con ground truth en reportes se convierten a grados. Esto es visible en:

- `scripts/run_ode_baseline.py:73`: `theta_pred_deg = np.rad2deg(prediction[0, :, 0].numpy())`
- `PAHMDataset` normaliza los ángulos con `norm()` que mapea [-120°, 120°] → [-1, 1]
- La verificación end-to-end (`verify_pipeline.py`) compara la salida del modelo en radianes contra grados reales aplicando `rad2deg`

**Al construir features para el WindEstimator**, los features son `[sin θ, cos θ, θ̇, u]` con θ en **radianes** (salida directa del modelo FÍSICO, no del dataloader normalizado).

### Cómo correr las pruebas

```bash
# Todas las pruebas unitarias
uv run pytest pahm_model/tests/ -v

# Lint/estilo estático
uv run ruff check pahm_model

# Verificación end-to-end del pipeline completo (datos → modelo)
uv run python scripts/verify_pipeline.py

# Pipeline completo de Etapa 1
uv run python scripts/data_inventory.py
uv run python scripts/make_splits.py
uv run python scripts/run_ode_baseline.py
uv run python scripts/compute_residuals.py
```

### Constraints verificados (CON)

| ID | Descripción | Verificado en |
|---|---|---|
| **CON-1** | α, β, γ congelados (requires_grad=False) en Stage 1 | `test_freeze_physics.py` |
| **CON-2** | Features del WindEstimator son exactamente [sinθ, cosθ, θ̇, u] (4 canales) | `test_wind_estimator.py` (Leo) |
| **NFR-6b** | Reproducibilidad con seed fija (seed=425) | `test_wind_estimator.py` (Leo) |
| **NFR-6c** | Shape del output consistente (batch, seq_len, 1) | `test_wind_estimator.py` (Leo)

### Rendimiento del entrenamiento: batching + bucketing por longitud

El `forward` del estimador (`PAHMEstimatorModel`) es un **rollout autoregresivo
paso a paso** (un bucle de Python sobre la longitud de la secuencia, ~7 000
pasos en promedio). El costo lo domina ese bucle, no el tamaño de cada operación,
así que el entrenamiento está **limitado por la latencia de lanzamiento de
kernels** (la GPU queda al ~14 % de uso con `batch_size=1`).

Para acelerar sin cambiar la física se introdujeron tres piezas en
`train_wind_estimator.py` / `wind_loss.py` (config: `batch_size > 1`):

- **Máscara de padding en `WindLoss`** — con `batch_size > 1`, `collate_fn`
  rellena con ceros las secuencias cortas hasta igualar la más larga del batch.
  `build_mask()` arma una máscara `(batch, seq_len-1, 1)` desde `lengths` y los
  tres términos de la pérdida (reconstrucción, parsimonia, suavizado) promedian
  **solo sobre pasos reales**, de modo que el relleno no contamina el gradiente.
- **`BucketBatchSampler`** — agrupa en cada batch secuencias de longitud
  parecida. Como el costo del batch lo fija la secuencia más larga, juntar
  longitudes dispares (p. ej. 24 k con 4 k) desperdiciaría miles de pasos de
  padding. El bucketing minimiza ese desperdicio y baraja solo el *orden* de los
  batches por época para conservar algo de aleatoriedad.

**Efecto medido** (26 trayectorias de entrenamiento, `batch_size=4`):

| Configuración | Pasos de bucle / época | Tiempo / época |
|---|---|---|
| `batch_size=1` (base) | 171 776 | ~600 s |
| `batch_size=4`, aleatorio | 67 512 (2.5×) | — |
| **`batch_size=4` + bucketing** | **52 198 (3.3×)** | **~256 s (≈2.4× más rápido)** |

Nota: la utilización de GPU sigue en ~14 % (el cuello es estructural del rollout
secuencial); la ganancia es de *wall-clock* por época, no de uso de GPU. La
validación corre a `batch_size=1` y es el siguiente cuello (~40 % del tiempo de
época).

### Truncated BPTT (clave para que el estimador aprenda)

El rollout autoregresivo se desenrolla sobre la secuencia completa (~24 000 pasos en
`Altos_*.csv`). Con BPTT completo el gradiente hacia la GRU **se desvanece** y el
estimador queda pegado en `τ̂_w ≈ cte`. La solución es **truncated BPTT**
(`tbptt_window` en `pahm_estimator.py`): cada *N* pasos se hace `detach()` del estado
físico y del hidden, cortando el grafo de autograd **sin** reiniciar la simulación.

- `tbptt_window = 0` → BPTT completo (comportamiento anterior).
- `tbptt_window = 200` (en `configs/stage1_tbptt.json`) → 200 pasos = 4 s a `dt=0.02`.

El TBPTT es solo de entrenamiento: **no** altera la predicción del rollout, el lazo
abierto, el ángulo continuo de la planta (invariante #2) ni la evaluación.

```bash
uv run python pahm_model/train_wind_estimator.py --config configs/stage1_tbptt.json \
  --checkpoint-dir results/stage1/run_tbptt --run-name diag-tbptt
```

### Evaluación comparativa (FR-7) — Comparación honesta L2.5

`pahm_model/evaluate_stage1.py` es el **punto de entrada único** del pipeline de
comparación de las tres configuraciones sobre el **split TEST** (los 7 CSVs retenidos
listados en `results/stage1/splits_report.md`: `Altos_3.csv`, `Altos_6.csv`,
`BRandom4.csv`, `Data_6.csv`, `Data_7.csv`, `Rampa_2.csv`, `Rampa_3.csv`). La fila
`residual_baseline` **solo se incluye** si el `residual_net` del checkpoint se entrenó
(detección automática en `_residual_is_trained` — con `use_residual=false` se OMITE
para no reportar un ~0 % engañoso de una red en su inicialización).

```bash
# Reproduce la tabla comparativa de las 3 configuraciones sobre el split TEST:
uv run python pahm_model/evaluate_stage1.py --config configs/stage1_config.json \
  --checkpoint results/stage1/checkpoints/best_model.pt \
  --output results/stage1/comparison_table.csv --device cpu
uv run python pahm_model/evaluate_stage1.py --config configs/stage1_calibrated.json \
  --checkpoint results/stage1/run_calibrated/best_model.pt \
  --output results/stage1/run_calibrated/comparison_table.csv --device cpu
uv run python pahm_model/evaluate_stage1.py --config configs/stage1_tbptt.json \
  --checkpoint results/stage1/run_tbptt/best_model.pt \
  --output results/stage1/run_tbptt/comparison_table.csv --device cpu
```

#### Tabla numérica comparativa — MSE / RMSE sobre el **split TEST** (promedio de 7 trayectorias)

Las tres configuraciones se evalúan **sobre el mismo conjunto de prueba**, en lazo
abierto y con la misma métrica (MSE normalizado + RMSE en grados). Resultado
reproducible al correr los tres comandos anteriores:

| Configuración | Modelo | MSE (norm) | RMSE (°) | Mejora vs ODE pura |
|---|---|---:|---:|---:|
| **run (física init)** | `ode_pure` | 0.0411 | 24.32 | 0.00 % |
| | `residual_baseline` | 0.0212 | 17.48 | **+48.32 %** |
| | `wind_estimator` | 0.0405 | 24.15 | +1.34 % |
| **run_calibrated (física calibrada)** | `ode_pure` | 0.0054 | 8.79 | 0.00 % |
| | `residual_baseline` | _(omitido)_ | — | — |
| | `wind_estimator` | 0.0024 | **5.84** | **+55.94 %** |
| **run_tbptt (física init + TBPTT)** | `ode_pure` | 0.0411 | 24.32 | 0.00 % |
| | `residual_baseline` | _(omitido)_ | — | — |
| | `wind_estimator` | 0.0113 | **12.77** | **+72.40 %** |

> `residual_baseline` se OMITE en `run_calibrated` y `run_tbptt` porque sus
> checkpoints se entrenaron con `use_residual=false`: el `residual_net` quedó en
> su inicialización (`uniform(-1e-4, 1e-4)`) y reportarlo sería comparar contra
> ruido. La detección automática está en `evaluate_stage1._residual_is_trained`
> (commits `bc2d819` y `AI_AUDIT.md` línea 20).

#### Figura 10 — Comparación visual honesta (3 paneles, misma trayectoria TEST, misma escala)

`scripts/plot_stage1_comparison.py` regenera la figura con **la misma trayectoria
de test** en los tres paneles y **la misma escala vertical** (grados), sobre
`Altos_3.csv` del split TEST — eliminando la señal de cherry-picking detectada
por la rúbrica L2.5 (la Fig. 10 original usaba `Altos_1.csv` [TRAIN] en (a)(b) y
una trayectoria sintética normalizada en (c), escalas distintas).

```bash
uv run python scripts/plot_stage1_comparison.py \
  --trajectory Altos_3.csv \
  --physics-checkpoint pahm_model/pahm_fast_v2_best.pth \
  --stage1-checkpoint results/stage1/run_calibrated/best_model.pt \
  --output results/stage1/fig10_comparison.png
```

Salida (una sola trayectoria de TEST, misma escala grados):

| Panel | Configuración | MSE (norm) | RMSE (°) |
|---|---|---:|---:|
| (a) | ODE pura (física calibrada, residual OFF) | 0.0082 | 10.88 |
| (b) | ODE + residual (baseline `pahm_fast_v2_best`) | 0.1800 | 50.92 |
| (c) | ODE + estimador de viento (Stage 1, TBPTT) | 0.0034 | **6.98** |

> Lectura honesta: el residual genérico aprendido durante el ajuste del baseline
> (`pahm_fast_v2_best.pth`) **sobreajustó** a las trayectorias de entrenamiento y
> diverge en rollout abierto sobre el split TEST (50.92° vs 10.88° de la ODE pura).
> Esto **motiva** el estimador de viento recurrente (Stage 1), que **sí generaliza**
> (6.98°). La diferencia visible entre (a) y (c) sobre la *misma* trayectoria
> `Altos_3.csv` [TEST] es la mejora real aportada por `τ̂_w`, no un artefacto de
> escala ni de selección de trayectoria.

> Resultado FR-7 (`run_calibrated`, física calibrada congelada). El estimador de
> viento mejora **55.9 %** sobre la ODE pura **con física correcta** (8.79° → 5.84°).
> Este es el número honesto: la física se carga calibrada desde
> `pahm_fast_v2_best.pth` antes de congelar (CON-1). El "72.4 %" anterior comparaba
> contra una ODE **descalibrada** (α=20, 24.3°) y por eso estaba inflado — el
> estimador compensaba el error de ganancia, no estimaba viento.

> ✅ **NFR-6f (recuperación de viento) — RESUELTO.** El MSE en lazo abierto no enseña
> la *forma* del viento; se agrega **supervisión sintética**
> (`synthetic_supervision.py`: target `τ_true` conocido, entrada = 4 canales →
> CON-2 ✓; física calibrada congelada → CON-1 ✓) + pre-entrenamiento + entrenamiento
> multi-longitud. Evaluado en **modo filtro** (estado observado, como pide el PDF
> 5.2 — `eval_synthetic_filter.py`): **7/7** (correlación 0.92–0.98). Checkpoint:
> `results/stage1/run_supervised_final/pretrained.pt`.
>
> Nota: hay un **trade-off** — el modelo *corrector* (`run_calibrated`, FR-7:
> +55.9 %) usa `τ` chico; el *observador* (supervisado, NFR-6f: 7/7) usa `τ` =
> viento real. Se entregan ambos artefactos. El test de recuperación válido es
> **modo filtro**, no lazo abierto (ciego al viento). Detalle en
> `results/stage1/stage1_closure_report.md`.

### Sweep de hiperparámetros (W&B)

```bash
wandb sweep configs/sweep_stage1.yaml
wandb agent <sweep-id>   # el entrenamiento lee wandb.config con --sweep
```

---

## 1. Estructura del Repositorio

El código está organizado siguiendo **principios de diseño limpio**, **SRP**
(Single Responsibility Principle), el **patrón Composite** para la interfaz
gráfica y los principios **SOLID** + **PEPA** (Principios y Estándares para
el Aprendizaje: parsimonia, nombrado consistente, constantes centralizadas
en `configs/*.json` y `config.py`, una sola fuente de verdad para
parámetros físicos). El paquete `pahm_model/` se documenta a sí mismo en
[`pahm_model/README.md`](pahm_model/README.md); aquí se resume el árbol.

```text
├── gym_wrapper/               # Entorno de Simulación e Interfaz Gráfica
│   ├── config.json            # Parámetros visuales, geometría y colores (SSOT Layout)
│   ├── pid_config.json        # Ganancias calculadas Kp, Ki, Kd de la planta linealizada
│   ├── learned_pahm_ode.py    # Entorno Gymnasium de la planta (Neural ODE / Fast RNN)
│   ├── pahm_rl_env.py         # Entorno Gymnasium RL para Etapa 3 (setpoint + viento exógeno)
│   ├── train_rl.py            # CLI: entrena PPO/A2C/SAC sobre PAHMRLEnv (W&B)
│   ├── demo_rl.py             # CLI: demo en vivo del controlador robusto vs. naive
│   ├── pahm_ui.py             # Módulo de UI en Pygame (VBox, HBox, Controles Polares)
│   ├── wind_process.py        # Generador exógeno estocástico de patrones de viento
│   ├── pid.py                 # Implementación del controlador PID con compensación cuadrática
│   └── test_pahm_ode_env.py   # Lazo principal interactivo y demostración visual
│
├── scripts/                   # Pipeline de datos + línea base + Fig. 10 (ver §Etapa 1)
│   ├── data_inventory.py      # Inventario + reporte de los 38 CSVs del PAHM
│   ├── eda_trajectories.py   # 38 plots + reporte exploratorio
│   ├── make_splits.py        # Partición train/val/test (26/5/7) reproducible, seed 425
│   ├── run_ode_baseline.py   # ODE pura (sin residual, sin viento) sobre las 38 trayectorias
│   ├── compute_residuals.py  # Residuos r(t) = θ_obs − θ̂_ODE (diagnóstico Stage 1/2)
│   ├── plot_stage1_comparison.py  # Fig. 10 honesta: 3 paneles, misma trayectoria TEST, escala igual
│   ├── verify_pipeline.py    # Verificación end-to-end del pipeline de Etapa 1
│   ├── quick_eval_test.py    # Sanity check de evaluación sobre test retenido
│   ├── plot_training_log.py  # Plotea curvas de entrenamiento desde train.log (sin W&B)
│   ├── setup_data.sh         # Descarga y verifica el dataset de TEC Digital
│   └── setup_env.sh          # Crea el entorno con uv (alias de `uv sync`)
│
├── pahm_model/                # Modelo híbrido PAHM (caja gris): física + estimador de viento
│   # Base del profesor (Etapa 0 / línea base física)
│   ├── dataloader.py          # PAHMDataset: carga + normalización + padding (rango [-120°, 120°])
│   ├── pahm_fast.py           # PAHMFastModel: célula RK4 vectorizada + freeze_physics (CON-1)
│   ├── pahm_ode.py            # PAHMHybridODE: Neural ODE vía torchdiffeq + freeze_physics (CON-1)
│   ├── utils.py               # Solvers numéricos nativos e interpolación por Splines Cúbicos
│   ├── train_ode.py           # CLI base: entrena PAHMFastModel puro (física + residual)
│   ├── train_pid.py           # CLI base: sintoniza PID sobre el PAHM (asignación de polos)
│   ├── test_ode.py            # Smoke script (no pytest): sanity check del ODE
│   # Stage 1 (estimador recurrente de viento)
│   ├── wind_estimator.py      # WindEstimator GRU/LSTM (CON-2): τ̂_w de [sin θ, cos θ, θ̇, u]
│   ├── pahm_estimator.py      # PAHMEstimatorModel: WindEstimator → ODE + TBPTT + física calibrada
│   ├── wind_loss.py           # WindLoss regularizada (MSE + parsimonia λ₁ + suavidad λ₂) (FR-6)
│   ├── config.py              # Cargador tipado (dataclasses) de configs/stage1_*.json
│   ├── env_utils.py           # Detección automática de dispositivo (CUDA/CPU/MPS)
│   ├── train_wind_estimator.py     # CLI: entrena Stage-1 con W&B, checkpoints, sweep, TBPTT
│   ├── evaluate_stage1.py          # CLI: comparación ODE vs residual vs viento sobre TEST (FR-7)
│   ├── evaluate_wind_recovery.py   # CLI: recuperación de τ_w sintético + plausibilidad real
│   ├── eval_synthetic.py           # CLI: recuperación sintética (4 patrones: calma, ráfaga, ...)
│   ├── eval_synthetic_filter.py    # CLI: evaluación en modo filtro (estado observado, PDF 5.2)
│   ├── generate_synthetic_wind.py  # CLI: genera trayectorias sintéticas con τ_w conocido
│   ├── synthetic_supervision.py    # Genera supervisión sintética (weak labels) para pre-entrenar
│   # Stage 2 (representación no supervisada de τ_w)
│   ├── extract_wind_signals.py     # CLI E2-01: extrae τ_w(t) para 38 trayectorias reales (FR-8)
│   ├── build_wind_features.py      # CLI E2-02: pipeline de 17 features (12 stat + 5 FFT) (FR-9)
│   ├── build_synthetic_labeled.py # CLI E2-03: dataset sintético etiquetado (calma/ráfaga/...)
│   ├── train_gmm.py                # CLI E2-04: GMM con selección de K por BIC + prior físico
│   ├── train_vae.py                # CLI E2-05: VAE con barrido de dim latente (codo MSE)
│   ├── run_validation.py           # CLI E2-06: validación ARI/NMI del clustering (FR-10)
│   ├── stage2/                     # Sub-módulos puros (sin CLI) de la Etapa 2
│   │   ├── features.py              # 20 funciones puras de features (statísticos + FFT)
│   │   ├── gmm_model.py             # GMMWindModel + BICSweep (selección de K)
│   │   ├── vae_model.py             # Encoder/Decoder/WindVAE (barrido de dim latente)
│   │   └── validate_clustering.py   # Funciones puras de ARI/NMI (ajustado/simple)
│   └── tests/                      # Tests pytest (112 tests L2.5, ver §Cómo correr)
│       ├── test_freeze_physics.py   # 12 tests CON-1 (freeze/unfreeze + gradientes)
│       ├── test_wind_estimator.py   # 33 cases CON-2 (shapes, features, near-zero init)
│       ├── test_estimator_model.py  # 7 tests tau_w + gradientes + TBPTT
│       ├── test_loss.py             # 17 tests MSE/parsimonia/suavidad + config loader
│       ├── test_evaluate_stage1.py  # 2 tests comparador FR-7 (CSV schema + tabla)
│       ├── test_evaluate_wind_recovery.py  # 4 tests helpers recuperación
│       ├── test_generate_synthetic_wind.py # 30 cases generador sintético (NFR-6f)
│       ├── test_wind_ode_integration.py    # 8 tests integración tau_w=0 + pérdida
│       └── test_rl_env.py                 # 11 tests entorno Gymnasium RL (Etapa 3)
│
├── configs/                   # Configs JSON para todas las etapas
│   ├── stage1_config.json           # Config base Stage 1 (residual OFF, física congelada)
│   ├── stage1_calibrated.json       # Variante con física calibrada (α=174, β=0.48, γ=20)
│   ├── stage1_tbptt.json           # Variante con truncated BPTT (tbptt_window=200)
│   ├── stage1_supervised.json      # Variante para supervisión sintética (NFR-6f)
│   ├── stage2_config.json          # Config de Etapa 2 (features, GMM, VAE)
│   ├── sweep_stage1.yaml           # Barrido de hiperparámetros W&B (--sweep)
│   └── sweepConfig.yaml            # Barrido alternativo (legacy)
│
├── results/stage1/            # Evidencia y artefactos de Etapa 1
│   ├── splits.json + splits_report.md  # Partición 26/5/7 reproducible (seed 425)
│   ├── comparison_table.csv      # Tabla comparativa FR-7 (3 configs × 3 modelos, split TEST)
│   ├── run_calibrated/           # Entrenamiento con física calibrada (55.9 % mejora)
│   ├── run_tbptt/                # Entrenamiento con TBPTT (72.4 % mejora, física descalibrada)
│   ├── run_supervised_final/     # Checkpoint NFR-6f (recuperación 7/7 en modo filtro)
│   ├── baselines/                # MSE por trayectoria del baseline ODE puro
│   ├── residuals/                # RMSE por trayectoria de los residuos
│   ├── wind_validation/          # Evidencia histórica de recuperación/plausibilidad
│   ├── stage1_closure_report.md  # Evidencia de cierre oficial de Etapa 1
│   └── fig10_comparison.png      # Fig. 10 honesta (L2.5): 3 paneles misma trayectoria TEST
│
├── results/stage2/            # Evidencia y artefactos de Etapa 2
│   ├── wind_signals/            # τ_w extraído por trayectoria (E2-01)
│   ├── features/                # Features extraídos (E2-02)
│   ├── synthetic_labeled/       # Dataset sintético etiquetado (E2-03)
│   ├── gmm/                     # Modelos GMM (E2-04) + BIC justificación
│   ├── vae/                     # Modelos VAE (E2-05) + ELBO justificación
│   └── validation/              # Resultados ARI/NMI (E2-06)
│
├── results/stage3/            # Modelos RL de Etapa 3 (naive vs robust)
│   ├── pahm_naive_ppo_1781912608/
│   │   └── final_model_naive.zip
│   ├── pahm_robust_process_ppo_1781915165/
│   │   ├── final_model_robust.zip
│   │   └── best_model.zip
│   └── evaluation/             # Evidencia cuantitativa naive vs robust
│
├── AI_AUDIT.md                # Trazabilidad del uso de IA (E1-20) — ver también READMEFINAL.md §AI AUDIT
├── READMEFINAL.md             # Guía de entrega final (comandos por etapa, integrantes, AI audit)
├── proy2.pdf                  # PDF del informe académico
├── pyproject.toml             # Declaración de dependencias (uv + pip)
├── uv.lock                    # Lock del entorno reproducible
└── requirements.txt           #_REQUIREMENTS.txt legacy (export de pip)
```

---

## 2. Requisitos e Instalación

El entorno requiere Python 3.12+ y las dependencias estándar de aprendizaje profundo y simulación física. Las dependencias están declaradas en `pyproject.toml`/`requirements.txt`; con `uv` basta:

```bash
uv sync          # instala todo desde uv.lock (incluye RL: stable-baselines3, gymnasium, pygame)
```

O con pip:

```bash
pip install torch numpy pandas wandb scikit-learn matplotlib torchdiffeq \
            stable-baselines3 gymnasium tensorboard tqdm rich pygame
```

> Nota (Etapa 3): el entorno base importa `pygame` aun en modo *headless*; para
> entrenar/evaluar sin pantalla, exportar `SDL_VIDEODRIVER=dummy`.

*Nota: Si utilizas arquitecturas Neural ODE puras (`pahm_ode.py`), asegúrate de contar con la biblioteca `torchdiffeq`.*

### Detección automática de dispositivo (CPU / CUDA)

El entorno incluye `pahm_model/env_utils.py` que detecta el hardware disponible:

```bash
uv run python pahm_model/env_utils.py
# PyTorch 2.12.0+cu130
# Device: cuda
# CUDA:   True (v13.0)
# GPU:    NVIDIA GeForce GTX 1660 Ti x1
# CC:     (7, 5)
```

Todos los modelos aceptan `device="cpu"` por defecto. Para usar GPU:

```python
from env_utils import get_device
device = get_device()  # "cuda", "mps", o "cpu"
model = PAHMFastModel(device=device, dt=0.02)
```

---


## 3. Guía de Uso

### A. Ejecución del Entorno Interactivo (GUI)

Para levantar el simulador visual, inspeccionar la dinámica del péndulo, graficar en tiempo real mediante el osciloscopio e inyectar ráfagas de viento interactivas:

```bash
cd gym_wrapper
python test_pahm_ode_env.py  --reset_angle 720 --max_steps 10000000 --model ../pahm_model/pahm_fast_v2_best.pth --pid pid_config.json
```

**Controles de la Interfaz:**

* **Panel de Modos:** Permite alternar entre entradas manuales, señales senoidales, control analítico PID, o el agente RL.
* **Perturbación de Viento:** Al activar el interruptor de viento, es posible seleccionar patrones preconfigurados (`Calm`, `Gust`, `Sust`, `Turb`) o modular vectorialmente la magnitud y dirección arrastrando el mouse sobre el control polar circular.

### B. Entrenamiento de la Dinámica Híbrida (Neural ODE / Fast RNN)

Para entrenar el modelo de caja gris a partir de capturas de laboratorio usando el enfoque de sliding windows sobre memoria RAM:

```bash
cd pahm_model
python train_ode.py --model_type fast --epochs 100 --warmup_epochs 20 --data_dir ../data/

```

*Este script opera en dos fases autónomas: congela la red neuronal residual durante los `warmup_epochs` para forzar la convergencia de los parámetros físicos reales ($\alpha, \beta, \gamma$), y posteriormente libera los pesos neuronales para ajustar la dinámica fina no modelada.*

### C. Sintonización Analítica del PID

Si requieres recalcular las ganancias del lazo de control clásico a partir de la física aprendida por un punto de control `.pth`:

```bash
python train_pid.py --model_path ../pahm_model/pahm_ode_best.pth --output gym_wrapper/pid_config.json --ts 2.0 --pole_ratio 10.0

```

---

## 4. Invariantes de Diseño y Contratos Técnicos

Al desarrollar extensiones sobre este código base, se deben respetar las siguientes decisiones arquitectónicas acordadas:

1. **Separación de observación base y observación RL:** El entorno físico base conserva el estado continuo $[ \theta, \dot{\theta} ]$. La envoltura `PAHMRLEnv` expone la observación extendida `[sin(theta), cos(theta), theta_dot, sin(error), cos(error)]` para evitar discontinuidades y permitir seguimiento de `theta_ref`.
2. **Sin Envoltura de Ángulo (*No Wrapping*):** El ángulo en el estado interno se mantiene de forma acumulativa y continua. Envolver el ángulo en el intervalo $[-\pi, \pi]$ dentro del estado de la planta oculta los sobregiros y desincroniza los integradores; cualquier transformación visual o matemática debe realizarse externamente de forma aislada.
3. **Robustez mediante Domain Randomization:** Para mitigar el sobreajuste (*overfitting*) a la trayectoria inicial desde el reposo, el método `reset` acepta el argumento `options={"randomize": True}`. Esto inicializa el episodio en un punto cinemático aleatorio pero seguro.
4. **Cinemática del Viento y Estelas:** La actualización visual de las partículas de viento calcula su origen y destino basándose en el vector de desplazamiento real por cuadro ($dx, dy$), aplicando un factor de amplificación visual estático para que el flujo sea perfectamente visible incluso ante brisas de baja magnitud.

---

## 5. Integración y evaluación del agente RL (Etapa 3)

La Etapa 3 cuenta con un entorno Gymnasium extendido (`gym_wrapper/pahm_rl_env.py`),
entrenamiento headless (`gym_wrapper/train_rl.py`), políticas PPO guardadas y una
evaluación cuantitativa reproducible (`gym_wrapper/evaluate_rl.py`).

### Controladores entrenados

| Política | Entrenamiento | Modelo |
|---|---|---|
| `naive` | Sin viento durante entrenamiento | `results/stage3/pahm_naive_ppo_1781912608/final_model_naive.zip` |
| `robust` | Con perturbaciones de viento durante entrenamiento | `results/stage3/pahm_robust_process_ppo_1781915165/final_model_robust.zip` |

El entorno robusto acepta dos fuentes de perturbación:

- `process`: patrones analíticos `calm`, `gust`, `sustained`, `turbulent`.
- `gmm_sampler`: consumidor de Etapa 2 basado en `WindPerturbationSampler`
  y artefactos `results/stage2/gmm/`.

### Evaluación cuantitativa

Comando reproducible principal:

```bash
SDL_VIDEODRIVER=dummy uv run python gym_wrapper/evaluate_rl.py \
  --wind-source process \
  --theta-refs-deg=-30,0,30 \
  --episodes-per-case 3 \
  --max-steps 500 \
  --out-dir results/stage3/evaluation
```

Resultado agregado sobre 36 episodios por política:

| Política | RMSE (deg) | MAE (deg) | Error final (deg) | Sobreimpulso (deg) | Return |
|---|---:|---:|---:|---:|---:|
| `naive` | 31.37 | 27.79 | 33.76 | 6.42 | 400.87 |
| `robust` | **22.35** | **19.86** | **14.85** | 9.55 | **581.15** |

Lectura honesta: la política robusta reduce RMSE global en 28.8 %, MAE en
28.5 % y error final en 56.0 % respecto a la naive. El sobreimpulso aumenta
(9.55 deg vs 6.42 deg), por lo que debe discutirse como trade-off y no
ocultarse.

Artefactos:

- `results/stage3/evaluation/stage3_episode_metrics.csv`
- `results/stage3/evaluation/stage3_summary_by_pattern.csv`
- `results/stage3/evaluation/stage3_evaluation_results.json`
- `results/stage3/evaluation/stage3_comparison_report.md`

Smoke test opcional para demostrar el consumidor de Etapa 2 sin reentrenar:

```bash
SDL_VIDEODRIVER=dummy uv run python gym_wrapper/evaluate_rl.py \
  --wind-source gmm_sampler \
  --theta-refs-deg=0 \
  --episodes-per-case 1 \
  --max-steps 50 \
  --out-dir /tmp/stage3_gmm_smoke
```
