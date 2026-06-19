"""Headless evaluation for Qbert DQN and random baselines."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

from stage0_common import ensure_local_dirs, load_config, make_train_env


DEFAULT_CONFIG = "Etapa0_Alejandro/alejandro_qbert/configs/qbert_dqn.json"
DEFAULT_MODEL = "Etapa0_Alejandro/alejandro_qbert/models/qbert_dqn_alejandro_400k.zip"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--agent", choices=("dqn", "random"), required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=400000)
    parser.add_argument("--run-label", default=None)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--episode-source",
        choices=("monitor", "done"),
        default="monitor",
        help="Use monitor for full-game episode metrics; done counts AtariWrapper terminals.",
    )
    parser.add_argument("--report-dir", default=None)
    return parser.parse_args()


def summarize(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "stdev": None, "min": None, "max": None}
    return {
        "count": len(values),
        "mean": float(statistics.fmean(values)),
        "stdev": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        "min": float(min(values)),
        "max": float(max(values)),
    }


def safe_float(value: Any) -> float:
    if isinstance(value, float):
        return value
    if hasattr(value, "item"):
        return float(value.item())
    return float(value)


def evaluate_agent(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    ensure_local_dirs(config)
    env = make_train_env(config)

    model = None
    model_path: Path | None = None
    if args.agent == "dqn":
        from stable_baselines3 import DQN

        model_path = Path(args.model or DEFAULT_MODEL)
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        model = DQN.load(model_path, env=env)

    obs = env.reset()
    start = time.perf_counter()
    episode_rewards: list[float] = []
    episode_lengths: list[int] = []
    current_reward = 0.0
    current_length = 0
    total_steps = 0
    done_segments = 0
    monitor_events = 0

    try:
        while len(episode_rewards) < int(args.episodes) and total_steps < int(args.max_steps):
            if args.agent == "random":
                action = [env.action_space.sample()]
            else:
                action, _ = model.predict(obs, deterministic=bool(args.deterministic))

            obs, rewards, dones, infos = env.step(action)
            reward = safe_float(rewards[0])
            done = bool(dones[0])
            info = dict(infos[0] or {})
            current_reward += reward
            current_length += 1
            total_steps += 1

            episode_info = info.get("episode")
            if episode_info:
                monitor_events += 1
                if args.episode_source == "monitor":
                    episode_rewards.append(safe_float(episode_info["r"]))
                    episode_lengths.append(int(episode_info["l"]))
                    current_reward = 0.0
                    current_length = 0

            if done:
                done_segments += 1
                if args.episode_source == "done":
                    episode_rewards.append(current_reward)
                    episode_lengths.append(current_length)
                    current_reward = 0.0
                    current_length = 0
    finally:
        env.close()

    elapsed = time.perf_counter() - start
    completed = len(episode_rewards)
    return {
        "generated_at": dt.datetime.now(dt.UTC).isoformat(),
        "status": "pass" if completed >= int(args.episodes) else "partial",
        "agent": args.agent,
        "model_path": str(model_path) if model_path else None,
        "env_id": config["train_env_id"],
        "episodes_requested": int(args.episodes),
        "episodes_completed": completed,
        "max_steps": int(args.max_steps),
        "total_steps": total_steps,
        "elapsed_seconds": elapsed,
        "fps": total_steps / elapsed if elapsed > 0 else math.nan,
        "deterministic": bool(args.deterministic) if args.agent == "dqn" else None,
        "episode_source": args.episode_source,
        "done_segments": done_segments,
        "monitor_events": monitor_events,
        "seed": int(config["seed"]),
        "frame_stack": int(config.get("frame_stack", 4)),
        "episode_rewards": episode_rewards,
        "episode_lengths": episode_lengths,
        "reward_summary": summarize(episode_rewards),
        "length_summary": summarize([float(value) for value in episode_lengths]),
    }


def write_report(report: dict[str, Any], report_dir: Path, run_label: str) -> tuple[Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    md_path = report_dir / f"{run_label}.md"
    json_path = report_dir / f"{run_label}.json"
    reward = report["reward_summary"]
    length = report["length_summary"]
    lines = [
        "# Qbert Headless Evaluation Report",
        "",
        f"- Generated: {report['generated_at']}",
        f"- Status: `{report['status']}`",
        f"- Agent: `{report['agent']}`",
        f"- Model: `{report['model_path']}`",
        f"- Env: `{report['env_id']}`",
        f"- Episode source: `{report['episode_source']}`",
        f"- Episodes completed: {report['episodes_completed']} / {report['episodes_requested']}",
        f"- Total steps: {report['total_steps']}",
        f"- Done segments observed: {report['done_segments']}",
        f"- Monitor episode events: {report['monitor_events']}",
        f"- Elapsed seconds: {report['elapsed_seconds']:.2f}",
        f"- FPS: {report['fps']:.2f}",
        f"- Deterministic: `{report['deterministic']}`",
        "",
        "## Reward Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Count | {reward['count']} |",
        f"| Mean | {reward['mean']} |",
        f"| Std | {reward['stdev']} |",
        f"| Min | {reward['min']} |",
        f"| Max | {reward['max']} |",
        "",
        "## Episode Length Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Count | {length['count']} |",
        f"| Mean | {length['mean']} |",
        f"| Std | {length['stdev']} |",
        f"| Min | {length['min']} |",
        f"| Max | {length['max']} |",
        "",
        "## Episode Rewards",
        "",
        "| Episode | Reward | Length |",
        "|---:|---:|---:|",
    ]
    for index, (episode_reward, episode_length) in enumerate(
        zip(report["episode_rewards"], report["episode_lengths"], strict=True),
        start=1,
    ):
        lines.append(f"| {index} | {episode_reward} | {episode_length} |")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return md_path, json_path


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    run_label = args.run_label or f"qbert_eval_{args.agent}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    report_dir = Path(args.report_dir) if args.report_dir else Path(config["paths"]["logs"]) / "eval_reports"
    report = evaluate_agent(config, args)
    md_path, json_path = write_report(report, report_dir, run_label)
    reward = report["reward_summary"]
    print("evaluation status:", report["status"])
    print("agent:", report["agent"])
    print("episodes_completed:", report["episodes_completed"])
    print("reward_mean:", reward["mean"])
    print("reward_min:", reward["min"])
    print("reward_max:", reward["max"])
    print("report:", md_path)
    print("json:", json_path)


if __name__ == "__main__":
    main()
