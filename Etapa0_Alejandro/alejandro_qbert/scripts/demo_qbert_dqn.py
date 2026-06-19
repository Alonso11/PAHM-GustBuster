"""Visual Qbert DQN demo.

The demo loads a trained model and performs inference only. It does not train.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path
from typing import Any

from stage0_common import configure_ale_roms, configure_runtime_dirs, load_config, register_ale_envs


DEFAULT_CONFIG = "Etapa0_Alejandro/alejandro_qbert/configs/qbert_dqn.json"
DEFAULT_MODEL = "Etapa0_Alejandro/alejandro_qbert/models/qbert_dqn_alejandro_400k.zip"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--scale", type=int, default=3)
    parser.add_argument("--auto-start", action="store_true")
    parser.add_argument("--idle-timeout", type=float, default=None)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--report", default=None)
    return parser.parse_args()


def make_visual_model_env(config: dict[str, Any]):
    configure_runtime_dirs()
    configure_ale_roms()
    register_ale_envs()

    from stable_baselines3.common.env_util import make_atari_env
    from stable_baselines3.common.vec_env import VecFrameStack

    env = make_atari_env(
        config["train_env_id"],
        n_envs=1,
        seed=int(config["seed"]),
        env_kwargs={"render_mode": "rgb_array"},
    )
    return VecFrameStack(env, n_stack=int(config.get("frame_stack", 4)))


def draw_scaled_frame(pygame: Any, screen: Any, frame: Any, scale: int) -> None:
    import numpy as np

    surface = pygame.surfarray.make_surface(np.swapaxes(frame, 0, 1))
    if scale != 1:
        surface = pygame.transform.scale(surface, (int(frame.shape[1] * scale), int(frame.shape[0] * scale)))
    screen.blit(surface, (0, 0))


def draw_text(pygame: Any, screen: Any, font: Any, text: str, xy: tuple[int, int], color=(235, 238, 245)) -> None:
    screen.blit(font.render(text, True, color), xy)


def draw_overlay(
    pygame: Any,
    screen: Any,
    font: Any,
    small_font: Any,
    frame_height: int,
    status: str,
    model_name: str,
    steps: int,
    reward: float,
    episodes: int,
) -> None:
    panel_rect = pygame.Rect(0, frame_height, screen.get_width(), screen.get_height() - frame_height)
    pygame.draw.rect(screen, (18, 21, 28), panel_rect)
    pygame.draw.line(screen, (80, 90, 110), (0, frame_height), (screen.get_width(), frame_height), 2)
    draw_text(pygame, screen, font, status, (14, frame_height + 10), (255, 224, 130))
    draw_text(pygame, screen, small_font, f"model: {model_name}", (14, frame_height + 42), (210, 215, 225))
    draw_text(
        pygame,
        screen,
        small_font,
        f"steps: {steps}   reward: {reward:.1f}   episodes: {episodes}",
        (14, frame_height + 66),
        (210, 215, 225),
    )
    draw_text(
        pygame,
        screen,
        small_font,
        "Enter/Space: start/pause   R: reset   Esc/Q: quit",
        (14, frame_height + 90),
        (165, 174, 190),
    )


def write_report(report: dict[str, Any], report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    env = make_visual_model_env(config)
    from stable_baselines3 import DQN

    model = DQN.load(model_path, env=env)
    obs = env.reset()
    frame = env.render(mode="rgb_array")

    import pygame

    pygame.init()
    pygame.display.init()
    scale = max(1, int(args.scale))
    frame_width = int(frame.shape[1] * scale)
    frame_height = int(frame.shape[0] * scale)
    display_size = (frame_width, frame_height + 124)
    screen = pygame.display.set_mode(display_size)
    pygame.display.set_caption("Qbert DQN Demo")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Menlo", 20) or pygame.font.Font(None, 24)
    small_font = pygame.font.SysFont("Menlo", 14) or pygame.font.Font(None, 18)

    running = bool(args.auto_start)
    closed = False
    idle_started_at = time.perf_counter()
    steps = 0
    episodes = 0
    total_reward = 0.0
    status = "Ready - press Enter or Space to start"

    try:
        while not closed and steps < int(args.steps):
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    closed = True
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        closed = True
                    elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                        running = not running
                        status = "Running" if running else "Paused"
                        idle_started_at = time.perf_counter()
                    elif event.key == pygame.K_r:
                        obs = env.reset()
                        total_reward = 0.0
                        episodes = 0
                        steps = 0
                        status = "Reset - press Enter or Space to start"
                        running = bool(args.auto_start)
                        idle_started_at = time.perf_counter()

            if running:
                action, _ = model.predict(obs, deterministic=bool(args.deterministic))
                obs, rewards, dones, _infos = env.step(action)
                total_reward += float(rewards[0])
                steps += 1
                status = "Running"
                if bool(dones[0]):
                    episodes += 1
                    obs = env.reset()
                    status = "Episode ended - continuing"
            elif args.idle_timeout is not None and (time.perf_counter() - idle_started_at) >= args.idle_timeout:
                closed = True

            frame = env.render(mode="rgb_array")
            screen.fill((8, 10, 14))
            draw_scaled_frame(pygame, screen, frame, scale)
            draw_overlay(pygame, screen, font, small_font, frame_height, status, model_path.name, steps, total_reward, episodes)
            pygame.display.flip()
            clock.tick(float(args.fps)) if args.fps > 0 else time.sleep(0.001)
    finally:
        env.close()
        pygame.quit()

    report_path = Path(args.report) if args.report else Path(config["paths"]["logs"]) / "model_demo_report.json"
    write_report(
        {
            "generated_at": dt.datetime.now(dt.UTC).isoformat(),
            "status": "pass",
            "model_path": str(model_path),
            "env_id": config["train_env_id"],
            "steps_executed": steps,
            "episodes_finished": episodes,
            "total_reward": total_reward,
            "deterministic": bool(args.deterministic),
            "display_size": display_size,
            "closed_by_user": closed,
        },
        report_path,
    )
    print("model visual demo status: pass")
    print(f"model: {model_path}")
    print(f"steps_executed: {steps}")
    print(f"episodes_finished: {episodes}")
    print(f"total_reward: {total_reward:.1f}")
    print(f"report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
