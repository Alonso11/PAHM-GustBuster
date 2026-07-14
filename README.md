# PAHM-GustBuster

![Stage](https://img.shields.io/badge/stage-0-lightgrey)
![Stage](https://img.shields.io/badge/stage-1-blue)
![Stage](https://img.shields.io/badge/stage-2-blue)
![Stage](https://img.shields.io/badge/stage-3-blue)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![PyTorch](https://img.shields.io/badge/pytorch-2.12-ee4c2c)
![License](https://img.shields.io/badge/license-EPL--2.0-green)

**Robust Reinforcement Learning control for a Damped Pendulum with Motorized Propeller (PAHM) under wind disturbances.**

Instituto Tecnologico de Costa Rica -- Proyecto 2: Aprendizaje Automatico (Machine Learning)

---

## Table of Contents

- [Quick Start](#quick-start)
- [Project Overview](#project-overview)
- [Stages](#stages)
  - [Stage 0 -- Individual DQN Agents for Atari](#stage-0----individual-dqn-agents-for-atari)
  - [Stage 1 -- Hybrid Physics + Neural ODE Model](#stage-1----hybrid-physics--neural-ode-model)
  - [Stage 2 -- Unsupervised Wind Representation](#stage-2----unsupervised-wind-representation)
  - [Stage 3 -- Robust RL Control](#stage-3----robust-rl-control)
- [Key Architecture](#key-architecture)
- [Repository Structure](#repository-structure)
- [Tech Stack](#tech-stack)
- [Results](#results)
- [Configuration](#configuration)
- [Testing](#testing)
- [AI Usage](#ai-usage)
- [Team](#team)
- [License](#license)

---

## Quick Start

**Prerequisites:** Python 3.12+, [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Alonso11/PAHM-GustBuster.git
cd PAHM-GustBuster

# Install all dependencies from uv.lock
uv sync

# Download the dataset (Linux/macOS — see note for Windows)
bash scripts/setup_data.sh

# Run Stage 1 — wind estimator training (truncated BPTT)
uv run python pahm_model/train_wind_estimator.py \
  --config configs/stage1_tbptt.json \
  --checkpoint-dir results/stage1/run_tbptt \
  --run-name stage1-tbptt

# Run Stage 2 — GMM wind clustering
uv run python pahm_model/train_gmm.py \
  --config configs/stage2_config.json -v

# Run Stage 3 — robust RL training with GMM sampler
cd gym_wrapper && python3 train_rl.py \
    --model ../pahm_model/pahm_ode_v4_best.pth \
    --variant robust \
    --wind_source gmm_sampler \
    --gmm_path ../results/stage2/gmm/gmm_k4.pkl \
    --scaler_path ../results/stage2/gmm/scaler.npz \
    --algo ppo \
    --total_timesteps 500000

# Evaluate naive vs robust
cd gym_wrapper && SDL_VIDEODRIVER=dummy python3 evaluate_rl.py \
    --ode-model ../pahm_model/pahm_ode_v4_best.pth \
    --naive-model ../results/stage3/pahm_naive_ppo_1781912608/final_model_naive.zip \
    --robust-model ../results/stage3/pahm_robust_process_ppo_1781915165/final_model_robust.zip \
    --wind-source process \
    --episodes-per-case 5 \
    --out-dir ../results/stage3/evaluation

# Interactive demo (robust controller)
cd gym_wrapper && python3 demo_rl.py \
    --ode_model ../pahm_model/pahm_ode_v4_best.pth \
    --rl_model ../results/stage3/pahm_robust_process_gmm/final_model_robust.zip
```

---

## Project Overview

PAHM-GustBuster is a multi-stage research project that tackles the problem of robust control for a **PAHM** (Pendulo Amortiguado con Hélice a Motor -- Damped Pendulum with Motorized Propeller) operating under unpredictable wind disturbances. The project spans four stages, progressing from foundational reinforcement learning to a fully integrated system combining physics-informed modeling, unsupervised wind characterization, and robust RL control.

### Core Problem

A damped pendulum equipped with a motorized propeller must track reference angular positions despite persistent, non-stationary wind disturbances. A standard (naive) RL controller trained in calm conditions fails to generalize to windy environments. This project builds a **robust** controller by:

1. Learning a hybrid physics + neural ODE model of the plant (Stage 1)
2. Extracting and classifying wind patterns from real trajectories via unsupervised learning (Stage 2)
3. Training PPO policies with wind-aware perturbation during training (Stage 3)

### Architecture at a Glance

```
                    +-----------------+
  Reference  ----> |  PPO / RL Env   | ----> Motor Command u
  Angle            | (Gymnasium)     |
                    +-----------------+
                           |
                           v
              +------------------------+
              |  PAHM Dynamics         |
              |  (Hybrid ODE or        |
              |   WindProcess)         |
              +------------------------+
                           |
                           v
              +------------------------+
              |  Wind Perturbation     |
              |  (GMM Sampler or       |
              |   WindProcess)         |
              +------------------------+
```

---

## Stages

### Stage 0 -- Individual DQN Agents for Atari

Each team member trained a DQN agent on a classic Atari game using [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) and the [Arcade Learning Environment (ALE)](https://github.com/mamedl/ALE):

| Member        | Game      | Directory                        |
|---------------|-----------|----------------------------------|
| Fabian        | Boxing    | `Etapa0_Fabian/fabian_boxing/`   |
| David         | Assault   | `Etapa0_David/rl-atari-assault/` |
| Alejandro     | Qbert     | `Etapa0_Alejandro/alejandro_qbert/` |
| Leonardo      | (see dir) | `Etapa0_Leonardo/`               |
| Mariano       | (see dir) | `Etapa0_Mariano/`                |

### Stage 1 -- Hybrid Physics + Neural ODE Model

A hybrid model combines calibrated first-principles physics with a neural ODE component:

- **PAHMFastModel** (`pahm_model/pahm_fast.py`): Vectorized RK4 cell with `freeze_physics` (CON-1) to lock the physics parameters during neural training.
- **PAHMHybridODE** (`pahm_model/pahm_ode.py`): Wraps `torchdiffeq` to solve the hybrid dynamics.
- **WindEstimator** (`pahm_model/wind_estimator.py`): A GRU/LSTM network (CON-2) that estimates latent wind torque from four features: `[sin theta, cos theta, theta_dot, u]`. Trained with truncated backpropagation through time (TBPTT).
- **PAHMEstimatorModel** (`pahm_model/pahm_estimator.py`): End-to-end pipeline connecting the WindEstimator to the ODE solver.
- **WindLoss** (`pahm_model/wind_loss.py`): `MSE + lambda_1 * ||tau_hat||^2 + lambda_2 * ||Delta tau_hat||^2` -- penalizes magnitude and promotes smoothness in the estimated wind signal.

### Stage 2 -- Unsupervised Wind Representation

Wind signals are extracted from 38 real trajectories and characterized using unsupervised methods:

- **Feature extraction** (`pahm_model/stage2/features.py`): 17 features per trajectory (12 statistical + 5 FFT-based).
- **GMM** (`pahm_model/stage2/gmm_model.py`): Gaussian Mixture Model with 4 components -- calm, gust, sustained, turbulent -- selected by BIC.
- **VAE** (`pahm_model/stage2/vae_model.py`): Variational Autoencoder for learned wind latent space.
- **Validation** (`pahm_model/stage2/validate_clustering.py`): Evaluated on synthetic labeled data -- ARI = 0.40 (GMM) / 0.49 (VAE), NMI = 0.59 / 0.60.
- **WindPerturbationSampler** (`pahm_model/stage2/wind_sampler.py`, FR-11): Consumes the trained GMM to generate wind perturbations during RL training.

### Stage 3 -- Robust RL Control

The RL agent is trained in a custom Gymnasium environment (`gym_wrapper/pahm_rl_env.py`) with two variants:

- **Naive**: No wind disturbances during training.
- **Robust**: Wind disturbances injected via either a `WindProcess` simulator or the `WindPerturbationSampler` from Stage 2.

Training uses PPO (primary) with support for SAC and A2C. Evaluation compares tracking performance across setpoints and wind patterns.

---

## Key Architecture

| Module | File | Description |
|--------|------|-------------|
| PAHMFastModel | `pahm_model/pahm_fast.py` | Vectorized RK4 cell with `freeze_physics` (CON-1) |
| PAHMHybridODE | `pahm_model/pahm_ode.py` | Neural ODE wrapper using `torchdiffeq` |
| PAHMDataset | `pahm_model/dataloader.py` | Loading, normalization, and padding |
| WindEstimator | `pahm_model/wind_estimator.py` | GRU/LSTM wind torque estimator (CON-2) |
| PAHMEstimatorModel | `pahm_model/pahm_estimator.py` | End-to-end estimator with TBPTT |
| WindLoss | `pahm_model/wind_loss.py` | MSE + parsimony + smoothness regularizer |
| PAHMRLEnv | `gym_wrapper/pahm_rl_env.py` | Gymnasium environment (accepts `wind_source="gmm_sampler"`) |
| Training | `gym_wrapper/train_rl.py` | PPO/SAC/A2C with `--variant naive/robust` |
| Evaluation | `gym_wrapper/evaluate_rl.py` | RMSE, MAE, overshoot, settling time |
| Demo | `gym_wrapper/demo_rl.py` | Interactive Pygame visualization |

---

## Repository Structure

```
.
├── Etapa0_Alejandro/alejandro_qbert/
├── Etapa0_David/rl-atari-assault/
├── Etapa0_Fabian/fabian_boxing/
├── Etapa0_Leonardo/
├── Etapa0_Mariano/
├── configs/
│   ├── stage1_*.json
│   ├── stage2_config.json
│   └── stage3_config.json
├── data/data/                    (downloaded via scripts/setup_data.sh)
├── gym_wrapper/
│   ├── pahm_rl_env.py
│   ├── train_rl.py
│   ├── evaluate_rl.py
│   └── demo_rl.py
├── pahm_model/
│   ├── pahm_fast.py
│   ├── pahm_ode.py
│   ├── dataloader.py
│   ├── wind_estimator.py
│   ├── pahm_estimator.py
│   ├── wind_loss.py
│   ├── config.py
│   ├── stage2/
│   │   ├── features.py
│   │   ├── gmm_model.py
│   │   ├── vae_model.py
│   │   ├── validate_clustering.py
│   │   └── wind_sampler.py
│   └── tests/                    (112 tests)
├── results/
│   ├── stage1/
│   ├── stage2/
│   └── stage3/
├── scripts/
│   ├── setup_data.sh
│   ├── data_inventory
│   └── make_splits
├── AI_AUDIT.md
├── pyproject.toml
├── requirements.txt
└── uv.lock
```

---

## Tech Stack

- **Language:** Python 3.12+
- **Deep Learning:** PyTorch 2.12, torchdiffeq (ODE integration)
- **RL Framework:** Stable-Baselines3 2.9, Gymnasium 1.3
- **Clustering:** scikit-learn (GMM, ARI, NMI)
- **Visualization:** matplotlib, Pygame
- **Tracking:** Weights & Biases (wandb)
- **Data:** pandas, numpy
- **Dependency Management:** uv (`pyproject.toml` + `uv.lock`)
- **Linting:** ruff
- **Testing:** pytest

---

## Results

### Stage 3 Evaluation Protocol

- **Algorithm:** PPO
- **Episodes per case:** 5
- **Max steps:** 500
- **Setpoints:** 30 degrees, 60 degrees, 90 degrees
- **Wind patterns:** 4 distinct patterns

### Summary

| Metric | Naive | Robust (Process) | Robust (GMM Sampler) |
|--------|------:|------------------:|---------------------:|
| RMSE (degrees) | 10.44 | 14.62 | -- |
| MAE (degrees) | 8.54 | 13.72 | -- |
| Overshoot (degrees) | 10.68 | 5.66 | -- |
| Settled (%) | 0 | 0 | -- |

### Interpretation

The robust policy achieves a **47% reduction in overshoot** (5.66 degrees vs 10.68 degrees) compared to the naive policy, demonstrating that wind-aware training helps the controller avoid large excursions. However, the robust policy exhibits **higher tracking error** (RMSE 14.62 vs 10.44), which is honestly reported as a limitation.

This trade-off is consistent with robust control theory: by training under uncertainty, the policy sacrifices some nominal performance in exchange for more conservative, less aggressive actions that are less likely to overshoot. Further tuning of the wind perturbation schedule and reward shaping may narrow this gap.

---

## Configuration

All hyperparameters are managed through typed dataclass configs (`pahm_model/config.py`) and JSON files under `configs/`.

### Stage 1 — Wind Estimator

```bash
# Train with truncated BPTT
uv run python pahm_model/train_wind_estimator.py \
  --config configs/stage1_tbptt.json \
  --checkpoint-dir results/stage1/run_tbptt \
  --run-name stage1-tbptt

# Evaluate (ODE pure vs ODE+residual vs ODE+estimator)
uv run python pahm_model/evaluate_stage1.py \
  --config configs/stage1_tbptt.json \
  --checkpoint results/stage1/run_tbptt/best_model.pt \
  --output results/stage1/run_tbptt/comparison_table.csv
```

### Stage 2 — Wind Representation

```bash
# Extract wind signals from all 38 trajectories
uv run python pahm_model/extract_wind_signals.py --config configs/stage2_config.json -v

# Build feature matrix (17 statistical + FFT features per window)
uv run python pahm_model/build_wind_features.py --config configs/stage2_config.json -v

# Train GMM (auto BIC sweep, produces gmm_k4.pkl)
uv run python pahm_model/train_gmm.py --config configs/stage2_config.json -v

# Train VAE (optional, produces vae_d8.pt)
uv run python pahm_model/train_vae.py --config configs/stage2_config.json -v
```

### Stage 3 — RL Control

```bash
# Naive (no wind)
cd gym_wrapper && python3 train_rl.py \
    --model ../pahm_model/pahm_ode_v4_best.pth \
    --variant naive \
    --algo ppo \
    --total_timesteps 500000

# Robust with analytic wind patterns
cd gym_wrapper && python3 train_rl.py \
    --model ../pahm_model/pahm_ode_v4_best.pth \
    --variant robust \
    --wind_source process \
    --algo ppo \
    --total_timesteps 500000

# Robust with GMM sampler (FR-11)
cd gym_wrapper && python3 train_rl.py \
    --model ../pahm_model/pahm_ode_v4_best.pth \
    --variant robust \
    --wind_source gmm_sampler \
    --gmm_path ../results/stage2/gmm/gmm_k4.pkl \
    --scaler_path ../results/stage2/gmm/scaler.npz \
    --algo ppo \
    --total_timesteps 500000
```

### Training Flags

| Flag | Options | Description |
|------|---------|-------------|
| `--variant` | `naive`, `robust` | Training with or without wind perturbations |
| `--wind_source` | `process`, `gmm_sampler` | Wind disturbance source for robust variant |
| `--algo` | `ppo`, `sac`, `a2c` | RL algorithm (default: ppo) |
| `--total-timesteps` | integer | Total training timesteps |

---

## Testing

The project includes 112 tests covering the modeling pipeline and RL environment.

```bash
# Run all tests
uv run pytest pahm_model/tests/ -v

# Run with coverage
uv run pytest pahm_model/tests/ --cov=pahm_model --cov-report=term-missing

# Lint with ruff
uv run ruff check .
uv run ruff format --check .
```

---

## AI Usage

This project documents all AI-assisted development in [`AI_AUDIT.md`](AI_AUDIT.md). Please refer to that file for a transparent account of which parts of the codebase, documentation, and analysis were generated or assisted by AI tools, and in what capacity.

---

## Team

| Name | Student ID |
|------|------------|
| Fabian Alonso Gomez Quesada | 2021022735 |
| David Andres Leiton Flores | 2021103803 |
| Mariano Andres Mora Leon | 2023066684 |
| Leonardo Perez Sandoval | 2021123224 |
| Alejandro Vazquez Jimenez | 2020007275 |

**Institution:** Instituto Tecnologico de Costa Rica (TEC)

**Course:** Proyecto 2 -- Aprendizaje Automatico (Machine Learning)

---

## License

This project is licensed under the **Eclipse Public License 2.0** (EPL-2.0). See the [LICENSE](LICENSE) file for details.
