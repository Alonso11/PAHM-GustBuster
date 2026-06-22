# `pahm_model/` — Modelo híbrido PAHM (física + estimador de viento)

Paquete con el modelo físico-híbrido (caja gris) del **Péndulo Amortiguado
con Hélice a Motor (PAHM)**, el estimador recurrente de viento latente
`τ̂_w(t)` (Etapa 1) y la representación no supervisada del disturbio (Etapa 2).

## Setup

```bash
# Desde la raíz del repositorio (usa uv como los demás README):
uv sync                       # crea .venv con todas las dependencias
#WINDOWS: descargue el dataset de TEC Digital y extráigalo en data/data/
bash scripts/setup_data.sh    # Linux/macOS: descarga y verifica el dataset
```

Dependencias clave: `torch`, `numpy`, `pandas`, `scipy`, `scikit-learn`,
`matplotlib`, `wandb`. Stage 2 añade `gymnasium` y `stable-baselines3` vía
`uv sync` (ver `pyproject.toml`).

## Estructura

```text
pahm_model/
├── pahm_fast.py                 # PAHMFastModel: célula RK4 vectorizada + freeze_physics (CON-1)
├── pahm_ode.py                  # PAHMHybridODE: wrapper Neural ODE con torchdiffeq + freeze_physics (CON-1)
├── dataloader.py                # PAHMDataset: carga + normalización + padding; collate_fn para batching
├── utils.py                     # Solvers e interpolación cúbica (CubicSplineInterpolation)
├── wind_estimator.py            # WindEstimator GRU/LSTM (CON-2): aprende τ_w de 4 features [sin θ, cos θ, θ̇, u]
├── pahm_estimator.py            # PAHMEstimatorModel: WindEstimator → ODE; TBPTT; carga física calibrada
├── wind_loss.py                 # WindLoss regularizada (MSE + parsimonia λ₁·‖τ̂‖² + suavidad λ₂·‖Δτ̂‖²)
├── config.py                    # Cargador tipado (dataclasses) de configs/stage1_*.json
├── env_utils.py                 # Detección automática de dispositivo (CUDA/CPU/MPS) + NaN asserts
│
├── train_wind_estimator.py      # CLI: entrena Stage-1 con W&B, checkpoints, sweep, TBPTT, reanudación
├── evaluate_stage1.py           # CLI: comparación ODE vs residual vs wind_estimator sobre split TEST (FR-7)
├── evaluate_wind_recovery.py    # CLI: recuperación de τ_w sintético + plausibilidad sobre datos reales
├── eval_synthetic.py            # CLI: recuperación sintética con 4 patrones (calma, ráfaga, sostenido, turbulento)
├── eval_synthetic_filter.py     # CLI: evaluación en modo filtro (estado observado, como pide el PDF 5.2)
├── generate_synthetic_wind.py   # CLI: genera trayectorias sintéticas con τ_w conocido (ground-truth)
├── synthetic_supervision.py     # Genera supervisión sintética (weak labelling) para pre-entrenar el estimador
│
├── extract_wind_signals.py      # CLI E2-01: extrae τ_w(t) para las 38 trayectorias reales (FR-8)
├── build_wind_features.py      # CLI E2-02: pipeline de 17 features (12 estadísticos + 5 FFT) sobre τ_w (FR-9)
├── build_synthetic_labeled.py  # CLI E2-03: dataset sintético etiquetado con observador (calma/ráfaga/…/turbulento)
├── run_validation.py            # CLI E2-06: validación ARI/NMI del clustering sobre sintéticos etiquetados (FR-10)
├── train_gmm.py                 # CLI E2-04: entrena GMM con selección de K por BIC + prior físico
├── train_vae.py                 # CLI E2-05: entrena VAE con barrido de dimensión latente y selección por codo MSE
│
├── train_ode.py                 # CLI base: entrena PAHMFastModel puro (física + residual) — baseline del profesor
├── train_pid.py                 # CLI base: sintoniza PID sobre el PAHM (línea base de control)
├── test_ode.py                  # Smoke script: sanity check del ODE (no es pytest)
│
├── tests/                       # Tests pytest (112 tests, ver README raíz §Cómo correr las pruebas)
│   ├── test_freeze_physics.py
│   ├── test_wind_estimator.py
│   ├── test_estimator_model.py
│   ├── test_loss.py
│   ├── test_evaluate_stage1.py
│   ├── test_evaluate_wind_recovery.py
│   ├── test_generate_synthetic_wind.py
│   └── test_wind_ode_integration.py
│
└── stage2/                       # Sub-módulos puros (sin CLI) de la Etapa 2
    ├── features.py               # 20 funciones puras de extracción de features (statísticos + FFT)
    ├── gmm_model.py              # GMMWindModel + BICSweep (selección de K)
    ├── vae_model.py              # Encoder/Decoder/WindVAE (barrido de dim latente)
    └── validate_clustering.py    # Funciones puras de métricas ARI/NMI (ajustado/simple)
```

## Cómo correr

**Entrenamiento del estimador de viento (Etapa 1)**

```bash
uv run python pahm_model/train_wind_estimator.py --config configs/stage1_calibrated.json --device cpu
uv run python pahm_model/train_wind_estimator.py --config configs/stage1_tbptt.json     --device cpu
```

**Evaluación comparativa sobre el split TEST (FR-7, L2.5)**

```bash
uv run python pahm_model/evaluate_stage1.py --config configs/stage1_calibrated.json \
  --checkpoint results/stage1/run_calibrated/best_model.pt \
  --output   results/stage1/run_calibrated/comparison_table.csv --device cpu
```

**Recuperación de viento sintético (NFR-6f)**

```bash
uv run python pahm_model/eval_synthetic_filter.py \
  --checkpoint results/stage1/run_supervised_final/pretrained.pt --device cpu
```

**Stage 2 (no supervisado)**

```bash
uv run python pahm_model/train_gmm.py
uv run python pahm_model/train_vae.py
uv run python pahm_model/run_validation.py
```

**Tests**

```bash
uv run pytest pahm_model/tests/ -v
```

## Diseño (SRP / SOLID)

* **SRP**: cada módulo tiene una responsabilidad (物理学 en `pahm_fast`, GRU en
  `wind_estimator`, composición en `pahm_estimator`, pérdida en `wind_loss`).
* **OCP** / **DIP**: `pahm_estimator` depende de abstracciones (`WindEstimator`,
  `PAHMFastModel`💉), no de concretos; el `WindEstimator` es intercambiable
  GRU/LSTM sin tocar el estimador superior (Vía `cell_type`). Los scripts de
  evaluación no importan el trainer.
* **LSP**: `PAHMFastModel` y `PAHMHybridODE` exponen la misma interfaz
  `freeze_physics / unfreeze_physics / physics_frozen / get_physical_parameters`
  → son sustituibles en `pahm_estimator`.
* **ISP**: `config.py` separa dataclasses (`DataConfig`, `ModelConfig`,
  `TrainingConfig`, `LossConfig`); el consumidor SoloLee lo que necesita.
* **PEPA**: constantes magic-free (mantenidas en `configs/*.json` y en
  `config.py`), nombres descriptivos, una sola fuente de verdad para los
  parámetros físicos (`pahm_fast_v2_best.pth`), parsimonia explícita en
  `wind_loss.py` (`lambda_1`).