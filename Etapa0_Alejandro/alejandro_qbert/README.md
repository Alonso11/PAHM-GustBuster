# Stage 0 - Alejandro Qbert DQN

This folder contains Alejandro's individual Stage 0 Atari agent for Project 2.

Game: Qbert.

Algorithm: DQN.

Library: Stable-Baselines3.

Selected model: `qbert_dqn_alejandro_400k.zip`.

## Setup

Install the Atari dependencies in the project environment:

```bash
pip install "stable-baselines3[extra]" ale-py shimmy "autorom[accept-rom-license]" wandb pygame-ce
AutoROM --accept-license
```

## Download Model

The selected model is stored as a W&B Artifact:

```bash
wandb artifact get vasquezale0817-itcr/pahm-proyecto2-stage0/qbert_dqn_alejandro_400k:v0 --root Etapa0_Alejandro/alejandro_qbert/models
```

## Demo

```bash
python Etapa0_Alejandro/alejandro_qbert/scripts/demo_qbert_dqn.py --model Etapa0_Alejandro/alejandro_qbert/models/qbert_dqn_alejandro_400k.zip
```

Controls:

- Enter/Space: start or pause.
- R: reset.
- Esc/Q: quit.

## Evaluate

```bash
python Etapa0_Alejandro/alejandro_qbert/scripts/evaluate_qbert.py --agent dqn --model Etapa0_Alejandro/alejandro_qbert/models/qbert_dqn_alejandro_400k.zip --episodes 50 --max-steps 1000000 --episode-source monitor --run-label qbert_eval_dqn_400k_50ep
```

Random baseline:

```bash
python Etapa0_Alejandro/alejandro_qbert/scripts/evaluate_qbert.py --agent random --episodes 10 --episode-source monitor --run-label qbert_eval_random_10ep
```

## Train

The original selected model came from a 500k-timestep run with checkpoints every 100k timesteps. To reproduce the same training setup:

```bash
python Etapa0_Alejandro/alejandro_qbert/scripts/train_qbert_dqn.py --timesteps 500000 --checkpoint-freq 100000 --run-label qbert_dqn_500k --wandb online --device auto
```

For W&B online mode, set `WANDB_ENTITY` or configure `wandb.entity` in `configs/qbert_dqn.json`.

## Results

See:

- `results/qbert_evaluation_summary.md`
- `results/qbert_evaluation_summary.json`

Summary:

| Model | Episodes | Mean Reward | Std | Min | Max |
|---|---:|---:|---:|---:|---:|
| Random baseline | 10 | 162.5 | 110.08 | 25.0 | 350.0 |
| DQN ckpt400k | 50 | 1297.5 | 1441.19 | 425.0 | 3975.0 |
| DQN final 500k | 50 | 766.5 | 91.28 | 600.0 | 825.0 |

The 400k checkpoint was selected because it achieved the best mean reward. The final 500k model was more stable but achieved a lower mean reward.
