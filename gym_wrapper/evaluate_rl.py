#!/usr/bin/env python3
"""Evaluate Stage 3 RL controllers under matched wind scenarios.

Produces quantitative evidence for FR-18:
tracking error, settling time, overshoot, termination rate, and reward for the
naive and robust policies.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from stable_baselines3 import A2C, PPO, SAC

sys.path.insert(0, os.path.dirname(__file__))
from pahm_rl_env import PAHMRLEnv  # noqa: E402


ALGO_MAP = {"ppo": PPO, "sac": SAC, "a2c": A2C}
WIND_PATTERNS = ("calm", "gust", "sustained", "turbulent")
VALID_WIND_SOURCES = ("process", "gmm_sampler")
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NAIVE_MODEL_CANDIDATES = (
    "results/stage3/final_naive.zip",
    "results/stage3/pahm_naive_ppo_1781912608/final_model_naive.zip",
)
DEFAULT_ROBUST_MODEL_CANDIDATES = (
    "results/stage3/final_robust.zip",
    "results/stage3/pahm_robust_process_ppo_1781915165/final_model_robust.zip",
)
DEFAULT_GMM_PATH = "results/stage2/gmm/gmm_k4.pkl"
DEFAULT_SCALER_PATH = "results/stage2/gmm/scaler.npz"


@dataclass(frozen=True)
class EpisodeMetrics:
    policy: str
    pattern: str
    theta_ref_deg: float
    seed: int
    steps: int
    duration_s: float
    terminated: bool
    truncated: bool
    rmse_deg: float
    mae_deg: float
    final_abs_error_deg: float
    max_abs_error_deg: float
    overshoot_deg: float
    settling_time_s: float | None
    mean_reward: float
    return_sum: float
    mean_action: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Stage 3 RL policies.")
    parser.add_argument(
        "--ode-model",
        default="pahm_model/pahm_ode_v4_best.pth",
        help="Path to the learned ODE checkpoint.",
    )
    parser.add_argument(
        "--config",
        default="gym_wrapper/config.json",
        help="Path to gym_wrapper config.json.",
    )
    parser.add_argument(
        "--naive-model",
        default=_first_existing_repo_path(DEFAULT_NAIVE_MODEL_CANDIDATES),
        help="Path to the naive SB3 policy.",
    )
    parser.add_argument(
        "--robust-model",
        default=_first_existing_repo_path(DEFAULT_ROBUST_MODEL_CANDIDATES),
        help="Path to the robust SB3 policy.",
    )
    parser.add_argument("--algo", choices=ALGO_MAP, default="ppo")
    parser.add_argument(
        "--wind-source",
        choices=VALID_WIND_SOURCES,
        default="process",
        help=(
            "Wind perturbation source used during evaluation. "
            "'process' evaluates the analytic WindProcess patterns; "
            "'gmm_sampler' evaluates the Stage-2 GMM sampler consumer."
        ),
    )
    parser.add_argument(
        "--gmm-path",
        default=DEFAULT_GMM_PATH,
        help="Stage-2 GMM artifact used when --wind-source=gmm_sampler.",
    )
    parser.add_argument(
        "--scaler-path",
        default=DEFAULT_SCALER_PATH,
        help="Stage-2 scaler artifact used when --wind-source=gmm_sampler.",
    )
    parser.add_argument(
        "--max-episode-len",
        type=_positive_int,
        default=4000,
        help="Pre-sampled GMM wind sequence length per episode.",
    )
    parser.add_argument("--episodes-per-case", type=_positive_int, default=3)
    parser.add_argument("--max-steps", type=_positive_int, default=500)
    parser.add_argument("--settling-tolerance-deg", type=float, default=5.0)
    parser.add_argument("--settling-hold-steps", type=_positive_int, default=50)
    parser.add_argument(
        "--theta-refs-deg",
        default="-30,0,30",
        help="Comma-separated setpoints to evaluate in degrees.",
    )
    parser.add_argument(
        "--out-dir",
        default="results/stage3/evaluation",
        help="Output directory for CSV/JSON/Markdown evidence.",
    )
    args = parser.parse_args()
    try:
        parse_theta_refs(args.theta_refs_deg)
    except ValueError as exc:
        parser.error(f"--theta-refs-deg: {exc}")
    return args


def parse_theta_refs(raw: str) -> list[float]:
    values = [float(item.strip()) for item in raw.split(",") if item.strip()]
    if not values:
        raise ValueError("provide at least one comma-separated setpoint")
    return values


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _normalize_model_path(path: str | Path) -> str:
    model_path = _resolve_repo_path(path)
    if model_path.suffix == ".zip":
        return str(model_path.with_suffix(""))
    return str(model_path)


def _first_existing_repo_path(relative_candidates: tuple[str, ...]) -> str:
    for candidate in relative_candidates:
        if (REPO_ROOT / candidate).exists():
            return candidate
    return relative_candidates[0]


def _resolve_repo_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def _relative_to_repo(path: str | Path) -> str:
    path = Path(path)
    if not path.is_absolute():
        return path.as_posix()
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _evaluation_patterns(wind_source: str) -> tuple[str, ...]:
    if wind_source == "process":
        return WIND_PATTERNS
    if wind_source == "gmm_sampler":
        return ("gmm_sampler",)
    raise ValueError(f"Unsupported wind_source: {wind_source!r}")


def _render_repro_command(args: argparse.Namespace) -> str:
    command = [
        "SDL_VIDEODRIVER=dummy uv run python gym_wrapper/evaluate_rl.py",
        f"  --wind-source {args.wind_source}",
        f"  --ode-model {_relative_to_repo(args.ode_model)}",
        f"  --config {_relative_to_repo(args.config)}",
        f"  --naive-model {_relative_to_repo(args.naive_model)}",
        f"  --robust-model {_relative_to_repo(args.robust_model)}",
        f"  --theta-refs-deg={args.theta_refs_deg}",
        f"  --episodes-per-case {args.episodes_per_case}",
        f"  --max-steps {args.max_steps}",
        f"  --out-dir {_relative_to_repo(args.out_dir)}",
    ]
    if args.wind_source == "gmm_sampler":
        command.extend(
            [
                f"  --gmm-path {_relative_to_repo(args.gmm_path)}",
                f"  --scaler-path {_relative_to_repo(args.scaler_path)}",
                f"  --max-episode-len {args.max_episode_len}",
            ]
        )
    return " \\\n".join(command)


def _angle_from_obs(obs: np.ndarray) -> float:
    return float(np.arctan2(float(obs[0]), float(obs[1])))


def _settling_time(
    abs_error_deg: np.ndarray,
    dt: float,
    tolerance_deg: float,
    hold_steps: int,
) -> float | None:
    if len(abs_error_deg) < hold_steps:
        return None
    within = abs_error_deg <= tolerance_deg
    for idx in range(0, len(within) - hold_steps + 1):
        if np.all(within[idx: idx + hold_steps]):
            return float(idx * dt)
    return None


def _overshoot_deg(theta_deg: np.ndarray, theta_ref_deg: float) -> float:
    if abs(theta_ref_deg) < 1e-6:
        return 0.0
    direction = np.sign(theta_ref_deg)
    projected = direction * theta_deg
    target = abs(theta_ref_deg)
    return float(max(0.0, np.max(projected) - target))


def evaluate_episode(
    policy_name: str,
    policy,
    model_path: str,
    config_path: str,
    pattern: str,
    wind_source: str,
    gmm_path: str,
    scaler_path: str,
    max_episode_len: int,
    theta_ref_deg: float,
    seed: int,
    max_steps: int,
    settling_tolerance_deg: float,
    settling_hold_steps: int,
) -> EpisodeMetrics:
    env = PAHMRLEnv(
        model_path=str(_resolve_repo_path(model_path)),
        render_mode=None,
        config_path=str(_resolve_repo_path(config_path)),
        use_wind=True,
        wind_seed=seed,
        wind_source=wind_source,
        gmm_path=str(_resolve_repo_path(gmm_path)),
        scaler_path=str(_resolve_repo_path(scaler_path)),
        max_episode_len=max_episode_len,
    )
    theta_ref = float(np.deg2rad(theta_ref_deg))
    reset_options = {
        "theta_ref": theta_ref,
        "initial_state": [0.0, 0.0],
    }
    if wind_source == "process":
        reset_options["wind_pattern"] = pattern
    obs, _ = env.reset(
        seed=seed,
        options=reset_options,
    )

    theta_deg = []
    error_deg = []
    rewards = []
    actions = []
    terminated = False
    truncated = False

    for _ in range(max_steps):
        action, _ = policy.predict(obs, deterministic=True)
        action = np.asarray(action, dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)

        theta_deg.append(np.rad2deg(_angle_from_obs(obs)))
        error_deg.append(float(info["error_deg"]))
        rewards.append(float(reward))
        actions.append(float(np.clip(action[0], 0.0, 1.0)))

        if terminated or truncated:
            break

    dt = float(env.dt)
    env.close()

    theta_arr = np.asarray(theta_deg, dtype=np.float64)
    err = np.asarray(error_deg, dtype=np.float64)
    abs_err = np.abs(err)
    reward_arr = np.asarray(rewards, dtype=np.float64)
    action_arr = np.asarray(actions, dtype=np.float64)

    return EpisodeMetrics(
        policy=policy_name,
        pattern=pattern,
        theta_ref_deg=float(theta_ref_deg),
        seed=int(seed),
        steps=int(len(err)),
        duration_s=float(len(err) * dt),
        terminated=bool(terminated),
        truncated=bool(truncated),
        rmse_deg=float(np.sqrt(np.mean(err ** 2))),
        mae_deg=float(np.mean(abs_err)),
        final_abs_error_deg=float(abs_err[-1]),
        max_abs_error_deg=float(np.max(abs_err)),
        overshoot_deg=_overshoot_deg(theta_arr, theta_ref_deg),
        settling_time_s=_settling_time(
            abs_err,
            dt,
            settling_tolerance_deg,
            settling_hold_steps,
        ),
        mean_reward=float(np.mean(reward_arr)),
        return_sum=float(np.sum(reward_arr)),
        mean_action=float(np.mean(action_arr)),
    )


def summarize(rows: list[EpisodeMetrics]) -> list[dict]:
    groups: dict[tuple[str, str], list[EpisodeMetrics]] = {}
    for row in rows:
        groups.setdefault((row.policy, row.pattern), []).append(row)

    summaries = []
    for (policy, pattern), group in sorted(groups.items()):
        settled = [row for row in group if row.settling_time_s is not None]
        summaries.append(
            {
                "policy": policy,
                "pattern": pattern,
                "episodes": len(group),
                "rmse_deg_mean": _mean(row.rmse_deg for row in group),
                "mae_deg_mean": _mean(row.mae_deg for row in group),
                "final_abs_error_deg_mean": _mean(
                    row.final_abs_error_deg for row in group
                ),
                "max_abs_error_deg_mean": _mean(row.max_abs_error_deg for row in group),
                "overshoot_deg_mean": _mean(row.overshoot_deg for row in group),
                "settled_fraction": len(settled) / len(group),
                "settling_time_s_mean": (
                    _mean(row.settling_time_s for row in settled) if settled else None
                ),
                "terminated_fraction": _mean(float(row.terminated) for row in group),
                "mean_reward": _mean(row.mean_reward for row in group),
                "return_sum_mean": _mean(row.return_sum for row in group),
                "mean_action": _mean(row.mean_action for row in group),
            }
        )
    return summaries


def summarize_overall(rows: list[EpisodeMetrics]) -> list[dict]:
    groups: dict[str, list[EpisodeMetrics]] = {}
    for row in rows:
        groups.setdefault(row.policy, []).append(row)

    summaries = []
    for policy, group in sorted(groups.items()):
        settled = [row for row in group if row.settling_time_s is not None]
        summaries.append(
            {
                "policy": policy,
                "episodes": len(group),
                "rmse_deg_mean": _mean(row.rmse_deg for row in group),
                "mae_deg_mean": _mean(row.mae_deg for row in group),
                "final_abs_error_deg_mean": _mean(
                    row.final_abs_error_deg for row in group
                ),
                "overshoot_deg_mean": _mean(row.overshoot_deg for row in group),
                "settled_fraction": len(settled) / len(group),
                "terminated_fraction": _mean(float(row.terminated) for row in group),
                "return_sum_mean": _mean(row.return_sum for row in group),
                "mean_action": _mean(row.mean_action for row in group),
            }
        )
    return summaries


def _relative_improvement(baseline: float, candidate: float) -> float:
    if abs(baseline) < 1e-12:
        return 0.0
    return float((baseline - candidate) / baseline * 100.0)


def _mean(values) -> float:
    return float(np.mean(list(values)))


def write_outputs(
    out_dir: Path,
    rows: list[EpisodeMetrics],
    summaries: list[dict],
    args: argparse.Namespace,
    elapsed_s: float,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    episode_csv = out_dir / "stage3_episode_metrics.csv"
    summary_csv = out_dir / "stage3_summary_by_pattern.csv"
    json_path = out_dir / "stage3_evaluation_results.json"
    report_path = out_dir / "stage3_comparison_report.md"

    with episode_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)

    with summary_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    payload = {
        "config": {
            "algo": args.algo,
            "wind_source": args.wind_source,
            "episodes_per_case": args.episodes_per_case,
            "max_steps": args.max_steps,
            "theta_refs_deg": parse_theta_refs(args.theta_refs_deg),
            "patterns": list(_evaluation_patterns(args.wind_source)),
            "settling_tolerance_deg": args.settling_tolerance_deg,
            "settling_hold_steps": args.settling_hold_steps,
            "ode_model": _relative_to_repo(args.ode_model),
            "env_config": _relative_to_repo(args.config),
            "naive_model": _relative_to_repo(args.naive_model),
            "robust_model": _relative_to_repo(args.robust_model),
            "gmm_path": _relative_to_repo(args.gmm_path),
            "scaler_path": _relative_to_repo(args.scaler_path),
            "max_episode_len": args.max_episode_len,
            "elapsed_s": elapsed_s,
            "repro_command": _render_repro_command(args),
        },
        "overall_summary": summarize_overall(rows),
        "summary_by_pattern": summaries,
        "episodes": [asdict(row) for row in rows],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    report_path.write_text(
        _render_report(rows, summaries, args, elapsed_s),
        encoding="utf-8",
    )


def _render_report(
    rows: list[EpisodeMetrics],
    summaries: list[dict],
    args: argparse.Namespace,
    elapsed_s: float,
) -> str:
    overall = summarize_overall(rows)
    by_policy = {row["policy"]: row for row in overall}
    naive = by_policy.get("naive")
    robust = by_policy.get("robust")

    lines = [
        "# Comparacion Stage 3 - naive vs robust",
        "",
        "## Protocolo",
        "",
        f"- Algoritmo: `{args.algo.upper()}`.",
        f"- Fuente de viento: `{args.wind_source}`.",
        f"- Episodios por caso: {args.episodes_per_case}.",
        f"- Pasos maximos por episodio: {args.max_steps}.",
        f"- Setpoints evaluados [deg]: {parse_theta_refs(args.theta_refs_deg)}.",
        f"- Escenarios de viento: {', '.join(_evaluation_patterns(args.wind_source))}.",
        f"- Criterio de asentamiento: error absoluto <= {args.settling_tolerance_deg} deg "
        f"durante {args.settling_hold_steps} pasos consecutivos.",
        f"- Tiempo total de evaluacion: {elapsed_s:.1f} s.",
        "",
        "Comando reproducible:",
        "",
        "```bash",
        _render_repro_command(args),
        "```",
        "",
        "## Resultado global",
        "",
        "| Politica | Episodios | RMSE deg | MAE deg | Error final deg | "
        "Sobreimpulso deg | Frac. asentada | Frac. terminada | Return |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in overall:
        lines.append(
            f"| {row['policy']} | {row['episodes']} | "
            f"{row['rmse_deg_mean']:.2f} | {row['mae_deg_mean']:.2f} | "
            f"{row['final_abs_error_deg_mean']:.2f} | "
            f"{row['overshoot_deg_mean']:.2f} | {row['settled_fraction']:.2f} | "
            f"{row['terminated_fraction']:.2f} | {row['return_sum_mean']:.2f} |"
        )

    if naive is not None and robust is not None:
        rmse_gain = _relative_improvement(
            naive["rmse_deg_mean"],
            robust["rmse_deg_mean"],
        )
        mae_gain = _relative_improvement(
            naive["mae_deg_mean"],
            robust["mae_deg_mean"],
        )
        final_gain = _relative_improvement(
            naive["final_abs_error_deg_mean"],
            robust["final_abs_error_deg_mean"],
        )
        return_gain = (
            (robust["return_sum_mean"] - naive["return_sum_mean"])
            / abs(naive["return_sum_mean"])
            * 100.0
        )
        lines.extend(
            [
                "",
                "### Lectura principal",
                "",
                f"- La politica robusta reduce RMSE global en {rmse_gain:.1f}% "
                "respecto a la naive.",
                f"- La politica robusta reduce MAE global en {mae_gain:.1f}% "
                "respecto a la naive.",
                f"- La politica robusta reduce el error final en {final_gain:.1f}% "
                "respecto a la naive.",
                f"- El retorno medio de la robusta cambia en {return_gain:+.1f}% "
                "respecto a la naive.",
                "- La politica robusta debe reportarse como mejor en seguimiento "
                "si estas mejoras se sostienen, aunque el sobreimpulso tambien "
                "debe discutirse.",
            ]
        )

    lines.extend(
        [
            "",
        "## Resumen por patron",
        "",
        "| Politica | Patron | Episodios | RMSE deg | MAE deg | Error final deg | "
        "Sobreimpulso deg | Frac. asentada | t_asent. s | Frac. terminada | Return |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    )
    for row in summaries:
        settling = row["settling_time_s_mean"]
        lines.append(
            f"| {row['policy']} | {row['pattern']} | {row['episodes']} | "
            f"{row['rmse_deg_mean']:.2f} | {row['mae_deg_mean']:.2f} | "
            f"{row['final_abs_error_deg_mean']:.2f} | {row['overshoot_deg_mean']:.2f} | "
            f"{row['settled_fraction']:.2f} | "
            f"{settling:.2f}" if settling is not None else
            f"| {row['policy']} | {row['pattern']} | {row['episodes']} | "
            f"{row['rmse_deg_mean']:.2f} | {row['mae_deg_mean']:.2f} | "
            f"{row['final_abs_error_deg_mean']:.2f} | {row['overshoot_deg_mean']:.2f} | "
            f"{row['settled_fraction']:.2f} | n/a"
        )
        lines[-1] += (
            f" | {row['terminated_fraction']:.2f} | {row['return_sum_mean']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Interpretacion",
            "",
            "- RMSE/MAE miden error de seguimiento durante el episodio completo.",
            "- Error final mide que tan cerca termina la politica del setpoint.",
            "- Sobreimpulso se calcula como exceso maximo en la direccion del setpoint.",
            "- Frac. terminada indica episodios que alcanzaron condicion de terminacion "
            "antes de `max_steps`; valores altos son negativos.",
            "- Si la politica robusta no supera a la naive, debe reportarse como "
            "limitacion y no ocultarse.",
            "",
            "## Artefactos",
            "",
            "- `stage3_episode_metrics.csv`: metricas por episodio.",
            "- `stage3_summary_by_pattern.csv`: agregados por politica y patron.",
            "- `stage3_evaluation_results.json`: resultados completos y configuracion.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    t0 = time.time()

    algo_cls = ALGO_MAP[args.algo]
    policies = {
        "naive": algo_cls.load(_normalize_model_path(args.naive_model)),
        "robust": algo_cls.load(_normalize_model_path(args.robust_model)),
    }

    rows: list[EpisodeMetrics] = []
    patterns = _evaluation_patterns(args.wind_source)
    for policy_name, policy in policies.items():
        for pattern in patterns:
            for theta_ref_deg in parse_theta_refs(args.theta_refs_deg):
                for seed in range(args.episodes_per_case):
                    rows.append(
                        evaluate_episode(
                            policy_name=policy_name,
                            policy=policy,
                            model_path=args.ode_model,
                            config_path=args.config,
                            pattern=pattern,
                            wind_source=args.wind_source,
                            gmm_path=args.gmm_path,
                            scaler_path=args.scaler_path,
                            max_episode_len=args.max_episode_len,
                            theta_ref_deg=theta_ref_deg,
                            seed=seed,
                            max_steps=args.max_steps,
                            settling_tolerance_deg=args.settling_tolerance_deg,
                            settling_hold_steps=args.settling_hold_steps,
                        )
                    )

    elapsed_s = time.time() - t0
    summaries = summarize(rows)
    write_outputs(_resolve_repo_path(args.out_dir), rows, summaries, args, elapsed_s)

    print(f"Evaluated {len(rows)} episodes in {elapsed_s:.1f}s")
    print(f"Wrote evidence to {args.out_dir}")


if __name__ == "__main__":
    main()
