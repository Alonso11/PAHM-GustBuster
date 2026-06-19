"""Train a DQN agent for Qbert in headless mode."""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import os
import time
from pathlib import Path

from stage0_common import ensure_local_dirs, load_config, make_train_env


DEFAULT_CONFIG = "Etapa0_Alejandro/alejandro_qbert/configs/qbert_dqn.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--checkpoint-freq", type=int, default=None)
    parser.add_argument("--learning-starts", type=int, default=None)
    parser.add_argument("--run-label", default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None)
    parser.add_argument("--wandb", choices=("disabled", "offline", "online"), default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def apply_overrides(config: dict, args: argparse.Namespace) -> dict:
    run_config = copy.deepcopy(config)
    if args.timesteps is not None:
        run_config["total_timesteps"] = int(args.timesteps)
    if args.checkpoint_freq is not None:
        run_config["checkpoint_freq"] = int(args.checkpoint_freq)
    if args.learning_starts is not None:
        run_config["dqn"]["learning_starts"] = int(args.learning_starts)
    if args.device is not None:
        run_config["device"] = args.device
    else:
        run_config.setdefault("device", "auto")
    if args.wandb is not None:
        run_config["wandb"]["enabled"] = args.wandb != "disabled"
        run_config["wandb"]["mode"] = args.wandb
    else:
        run_config["wandb"].setdefault("mode", "offline" if run_config["wandb"].get("enabled") else "disabled")
    return run_config


def report_paths(config: dict, run_label: str) -> tuple[Path, Path]:
    reports_dir = Path(config["paths"]["logs"]) / "train_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    return reports_dir / f"{run_label}.md", reports_dir / f"{run_label}.json"


def torch_device_report() -> dict:
    import torch

    cuda_available = bool(torch.cuda.is_available())
    report = {
        "torch_version": getattr(torch, "__version__", "unknown"),
        "cuda_available": cuda_available,
        "torch_cuda_version": getattr(torch.version, "cuda", None),
        "cuda_device_count": int(torch.cuda.device_count()) if cuda_available else 0,
        "cuda_device_name": torch.cuda.get_device_name(0) if cuda_available else None,
    }
    if hasattr(torch.backends, "mps"):
        report["mps_available"] = bool(torch.backends.mps.is_available())
        report["mps_built"] = bool(torch.backends.mps.is_built())
    return report


def write_training_report(report: dict, md_path: Path, json_path: Path) -> None:
    lines = [
        "# Qbert DQN Training Report",
        "",
        f"- Generated: {report['generated_at']}",
        f"- Status: `{report['status']}`",
        f"- Run label: `{report['run_label']}`",
        f"- Env: `{report['env_id']}`",
        f"- Timesteps requested: {report['total_timesteps']}",
        f"- Elapsed seconds: {report['elapsed_seconds']:.2f}",
        f"- Final model: `{report['final_model']}`",
        f"- Checkpoint dir: `{report['checkpoint_dir']}`",
        f"- W&B mode: `{report['wandb_mode']}`",
        f"- Requested device: `{report['requested_device']}`",
        f"- Effective device: `{report['effective_device']}`",
        "",
        "## Device",
        "",
        "| Key | Value |",
        "|---|---|",
    ]
    for key, value in report["device_report"].items():
        lines.append(f"| `{key}` | `{value}` |")

    lines.extend(["", "## DQN hyperparameters", "", "| Key | Value |", "|---|---|"])
    for key, value in report["dqn"].items():
        lines.append(f"| `{key}` | `{value}` |")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")


def build_wandb_callback(config: dict, run_label: str, total_timesteps: int):
    wandb_config = config.get("wandb", {})
    mode = wandb_config.get("mode", "disabled")
    if not wandb_config.get("enabled") or mode == "disabled":
        return None, "disabled", None

    entity = wandb_config.get("entity") or os.environ.get("WANDB_ENTITY")
    if mode == "online" and not entity:
        raise RuntimeError("W&B online requires `wandb.entity` in config or WANDB_ENTITY in the environment.")

    if mode == "offline":
        os.environ.setdefault("WANDB_MODE", "offline")

    import wandb
    from wandb.integration.sb3 import WandbCallback

    run = wandb.init(
        entity=entity,
        project=wandb_config["project"],
        name=f"{wandb_config['run_name']}-{run_label}",
        config={
            "env_id": config["train_env_id"],
            "algorithm": config["algorithm"],
            "library": config["library"],
            "total_timesteps": total_timesteps,
            "device": config.get("device", "auto"),
            "dqn": config["dqn"],
        },
        sync_tensorboard=True,
        monitor_gym=False,
        save_code=False,
        mode=None if mode == "online" else mode,
    )
    return WandbCallback(verbose=1), mode, run


def main() -> None:
    args = parse_args()
    config = apply_overrides(load_config(args.config), args)
    ensure_local_dirs(config)

    env = make_train_env(config)
    if args.dry_run:
        obs = env.reset()
        env.step([env.action_space.sample()])
        print(f"dry-run ok: env={config['train_env_id']} obs_shape={getattr(obs, 'shape', None)}")
        env.close()
        return

    from stable_baselines3 import DQN
    from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback

    run_label = args.run_label or dt.datetime.now().strftime("qbert_dqn_%Y%m%d_%H%M%S")
    total_timesteps = int(config["total_timesteps"])
    final_model_path = Path(config["paths"]["checkpoints"]) / f"{run_label}_final.zip"
    checkpoint_dir = Path(config["paths"]["checkpoints"]) / run_label
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    md_report_path, json_report_path = report_paths(config, run_label)

    callbacks = [
        CheckpointCallback(
            save_freq=int(config["checkpoint_freq"]),
            save_path=str(checkpoint_dir),
            name_prefix="qbert_dqn",
            save_replay_buffer=False,
            save_vecnormalize=False,
        )
    ]
    wandb_callback, wandb_mode, wandb_run = build_wandb_callback(config, run_label, total_timesteps)
    if wandb_callback is not None:
        callbacks.append(wandb_callback)

    model = DQN(
        config["dqn"]["policy"],
        env,
        verbose=1,
        seed=int(config["seed"]),
        tensorboard_log=config["paths"]["logs"],
        device=config.get("device", "auto"),
        **{key: value for key, value in config["dqn"].items() if key != "policy"},
    )
    device_report = torch_device_report()
    effective_device = str(model.device)
    start = time.perf_counter()
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=CallbackList(callbacks),
            log_interval=4,
            tb_log_name=run_label,
            progress_bar=False,
        )
        model.save(final_model_path)
    finally:
        elapsed = time.perf_counter() - start
        env.close()
        if wandb_run is not None:
            wandb_run.finish()

    report = {
        "generated_at": dt.datetime.now(dt.UTC).isoformat(),
        "status": "pass",
        "run_label": run_label,
        "env_id": config["train_env_id"],
        "total_timesteps": total_timesteps,
        "elapsed_seconds": elapsed,
        "final_model": str(final_model_path),
        "checkpoint_dir": str(checkpoint_dir),
        "wandb_mode": wandb_mode,
        "requested_device": config.get("device", "auto"),
        "effective_device": effective_device,
        "device_report": device_report,
        "dqn": config["dqn"],
    }
    write_training_report(report, md_report_path, json_report_path)

    print("training status: pass")
    print(f"run_label: {run_label}")
    print(f"timesteps: {total_timesteps}")
    print(f"elapsed_seconds: {elapsed:.2f}")
    print(f"final_model: {final_model_path}")
    print(f"effective_device: {effective_device}")
    print(f"report: {md_report_path}")


if __name__ == "__main__":
    main()
