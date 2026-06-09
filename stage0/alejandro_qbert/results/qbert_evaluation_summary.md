# Qbert DQN Evaluation Summary

Stage 0 individual agent: Alejandro.

Game: Qbert.

Algorithm: DQN with Stable-Baselines3.

Evaluation protocol: headless evaluation over full monitor episodes using `episode_source=monitor`.

## Results

| Model | Episodes | Mean Reward | Std | Min | Max | Interpretation |
|---|---:|---:|---:|---:|---:|---|
| Random baseline | 10 | 162.5 | 110.08 | 25.0 | 350.0 | No learned policy. |
| DQN 100k | 10 | 310.0 | 61.46 | 225.0 | 375.0 | First learned policy, better than random. |
| DQN ckpt100k | 20 | 291.25 | 84.79 | 175.0 | 450.0 | Similar to the first 100k run. |
| DQN ckpt200k | 20 | 513.75 | 316.59 | 325.0 | 1125.0 | Clear improvement, but variable. |
| DQN ckpt300k | 20 | 536.25 | 78.42 | 425.0 | 650.0 | More consistent, lower peak. |
| DQN ckpt400k | 50 | 1297.5 | 1441.19 | 425.0 | 3975.0 | Best mean reward, high variance. |
| DQN final 500k | 50 | 766.5 | 91.28 | 600.0 | 825.0 | More stable, lower mean reward. |

## Selected Model

The selected model is the 400k checkpoint because it achieved the highest mean reward over 50 full episodes. The final 500k model is kept as a more stable alternative.

This choice is intentional: reinforcement learning performance can be non-monotonic, so the final checkpoint is not always the best policy.

## Training Evidence

- W&B project: `pahm-proyecto2-stage0`.
- Main training run: `qbert_dqn_500k_wandb`.
- Final W&B training summary: `global_step=499916`, `rollout/ep_rew_mean=1098`, `rollout/ep_len_mean=2244.71`, `time/fps=55`.
- Hardware for the 500k run: Apple Silicon Mac, effective device CPU.
- Total training time: `9028.69` seconds.
