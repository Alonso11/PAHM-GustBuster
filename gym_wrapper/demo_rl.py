#!/usr/bin/env python3
# Copyright (C) 2024-2026 Pablo Alvarado / Equipo py2-glmpv
# EL5857 Aprendizaje Automático
# Escuela de Ingeniería Electrónica, ITCR
# I Semestre 2026 — Etapa 3: Control Robusto con RL
# Versión 1.0.0
"""Sistema de demostración del controlador RL — FR-16, FR-17, FR-19.

Carga una política entrenada con train_rl.py y la integra en la interfaz
interactiva existente (test_pahm_ode_env.py). Completa el stub
    # POR HACER: Inserte aquí el acoplamiento de su modelo RL.

La observación que consume el agente es la extendida (5-dim) definida en
PAHMRLEnv:  [sin(θ), cos(θ), θ̇, sin(e), cos(e)]  donde e = θ − θ_ref.

La interfaz mantiene todas las capacidades existentes:
  * Inyección manual e interactiva de viento (polar) — FR-17.
  * Patrones automáticos de WindProcess (Calm/Gust/Sust/Turb).
  * Sistema de partículas ya implementado en el entorno.
  * Osciloscopio en tiempo real.
  * Modo PID como comparador (--pid).
  * Modo RL (este script).

Uso:
    python demo_rl.py --ode_model  ../pahm_model/pahm_ode_v4_best.pth \\
                      --rl_model   ../results/stage3/<run>/best_model/best_model \\
                      --pid        pid_config.json \\
                      --algo       ppo

Argumentos:
    --ode_model   Ruta al .pth del modelo ODE (requerido).
    --rl_model    Ruta al .zip de la política SB3, sin extensión (requerido).
    --algo        Algoritmo con el que fue entrenada la política: ppo|sac|a2c
                  (default: ppo).
    --pid         Ruta al JSON de ganancias PID (opcional).
    --reset_angle Límite de terminación en grados (default: 180).
    --max_steps   Pasos máximos por episodio (default: 2000).
"""

import argparse
import os
import sys
import signal

import numpy as np
import pygame
from gymnasium.wrappers import TimeLimit

# ── Ruta al gym_wrapper ───────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from learned_pahm_ode import LearnedPAHMODE
from pahm_ui import PAHMController, Oscilloscope, CONFIG
from pid import PIDController
from wind_process import WindProcess

# ── SB3 ──────────────────────────────────────────────────────────────────────
from stable_baselines3 import PPO, SAC, A2C

# ── Etapa 2: WindPerturbationSampler (FR-11, opcional) ───────────────────────
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _REPO_ROOT)
try:
    from pahm_model.stage2.wind_sampler import WindPerturbationSampler, to_wind_magnitude
    _STAGE2_AVAILABLE = True
except ImportError:
    _STAGE2_AVAILABLE = False

_DEFAULT_GMM_PATH    = os.path.join(_REPO_ROOT, "results", "stage2", "gmm", "gmm_k4.pkl")
_DEFAULT_SCALER_PATH = os.path.join(_REPO_ROOT, "results", "stage2", "gmm", "scaler.npz")

ALGO_MAP = {"ppo": PPO, "sac": SAC, "a2c": A2C}
PATTERN_MAP = {"Calm": "calm", "Gust": "gust", "Sust": "sustained", "Turb": "turbulent"}


# ─────────────────────────────────────────────────────────────────────────────

def build_rl_obs(
    theta: float,
    theta_dot: float,
    theta_ref: float,
    cluster_label: int = 0,
    n_clusters: int = 0,
) -> np.ndarray:
    """Construye la observación que espera el agente RL.

    Si n_clusters > 0, añade el one-hot del cluster GMM (5+K dims),
    idéntico a PAHMRLEnv._build_obs() con include_cluster_obs=True.
    Si n_clusters == 0, devuelve la observación estándar de 5 dims.
    """
    error = theta - theta_ref
    base = np.array(
        [np.sin(theta), np.cos(theta), theta_dot, np.sin(error), np.cos(error)],
        dtype=np.float32,
    )
    if n_clusters > 0:
        onehot = np.zeros(n_clusters, dtype=np.float32)
        onehot[int(cluster_label) % n_clusters] = 1.0
        return np.concatenate([base, onehot])
    return base


def parse_args():
    p = argparse.ArgumentParser(description="Demo RL para el PAHM — Etapa 3")
    p.add_argument("--ode_model", required=True, help="Ruta al .pth del modelo ODE")
    p.add_argument("--rl_model",  required=True,
                   help="Ruta al modelo SB3 entrenado (sin .zip)")
    p.add_argument("--algo",  choices=["ppo", "sac", "a2c"], default="ppo",
                   help="Algoritmo de la política cargada (default: ppo)")
    p.add_argument("--pid",   default="", help="Ruta al JSON de ganancias PID")
    p.add_argument("--reset_angle", type=float, default=180.0)
    p.add_argument("--max_steps",   type=int,   default=2000)
    return p.parse_args()


def main():
    args = parse_args()

    pygame.init()
    screen_width  = CONFIG["window"]["width"]
    screen_height = CONFIG["window"]["height"]
    screen = pygame.display.set_mode((screen_width, screen_height))
    pygame.display.set_caption(f"PAHM RL Demo — {os.path.basename(args.rl_model)}")
    clock = pygame.time.Clock()

    # ── Entorno base (para renderizado) ───────────────────────────────────────
    try:
        base_env = LearnedPAHMODE(
            render_mode="rgb_array",
            model_path=args.ode_model,
            reset_angle_deg=args.reset_angle,
            max_wind_torque=CONFIG["wind_patterns"]["max_wind_torque"],
        )
        env = TimeLimit(base_env, max_episode_steps=args.max_steps)
    except Exception as e:
        print(f"❌ Error cargando entorno ODE: {e}")
        return

    # ── Política RL ───────────────────────────────────────────────────────────
    AlgoClass = ALGO_MAP[args.algo]
    try:
        rl_policy = AlgoClass.load(args.rl_model)
        print(f"✅ Política RL cargada: {args.rl_model} ({args.algo.upper()})")
    except Exception as e:
        print(f"❌ Error cargando política RL: {e}")
        return

    # Detectar automáticamente si el modelo usa cluster_obs (5+K dims).
    _policy_obs_dim = rl_policy.observation_space.shape[0]
    _n_clusters_demo = max(0, _policy_obs_dim - 5)
    _cluster_label_demo = 0
    _wind_sampler_demo = None
    _wind_mag_seq_demo = None
    _wind_step_idx_demo = 0

    if _n_clusters_demo > 0:
        print(f"🧭  Modelo con cluster-obs detectado: {_policy_obs_dim} dims (K={_n_clusters_demo})")
        if _STAGE2_AVAILABLE and os.path.exists(_DEFAULT_GMM_PATH):
            _wind_sampler_demo = WindPerturbationSampler.from_artifacts(
                gmm_path=_DEFAULT_GMM_PATH,
                scaler_path=_DEFAULT_SCALER_PATH,
                fs=1.0 / base_env.dt,
                seed=0,
            )
            print("✅ WindPerturbationSampler cargado para demo (régimen real por episodio)")
        else:
            print("⚠️  Stage2 no disponible — usando cluster 0 fijo")
    else:
        print(f"📐  Modelo estándar: {_policy_obs_dim} dims")

    def _draw_gmm_episode_demo(max_steps):
        """Muestrea un episodio del GMM y devuelve (mag_seq, cluster_label)."""
        tau, labels = _wind_sampler_demo.sample(n=1, length=max_steps, return_labels=True)
        mag = to_wind_magnitude(tau[0], CONFIG["wind_patterns"]["max_wind_torque"])
        return mag.astype(np.float32), int(labels[0])

    # Muestrear episodio inicial si hay sampler real
    if _wind_sampler_demo is not None:
        _wind_mag_seq_demo, _cluster_label_demo = _draw_gmm_episode_demo(args.max_steps)
        _wind_step_idx_demo = 0

    # ── PID (opcional, como comparador) ──────────────────────────────────────
    pid_controller = None
    if args.pid:
        try:
            pid_controller = PIDController(args.pid)
            print(f"✅ PID cargado: {args.pid}")
        except Exception as e:
            print(f"⚠️  Error cargando PID: {e}. Modo PID desactivado.")

    # ── UI ────────────────────────────────────────────────────────────────────
    controller = PAHMController(screen_width, screen_height)
    if not pid_controller and "PID" in controller.radio_group.options:
        controller.radio_group.options.remove("PID")
        controller.ui_tree.pack()

    scope = Oscilloscope()
    pad     = CONFIG["layout"]["padding"]
    panel_w = CONFIG["layout"]["panel_width"]
    scope.rect.width  = screen_width - panel_w - (3 * pad)
    scope.rect.height = 120
    scope.set_pos(pad, screen_height - scope.rect.height - pad)

    # ── WindProcess ───────────────────────────────────────────────────────────
    wind_process = WindProcess(CONFIG["wind_patterns"])
    last_wind_pattern = None

    # ── Estado inicial ────────────────────────────────────────────────────────
    obs, _ = env.reset()
    running = True

    def signal_handler(sig, frame):
        nonlocal running
        print("\n🛑 Interrupción recibida.")
        running = False

    signal.signal(signal.SIGINT, signal_handler)
    print("🎮 Demo RL lista. Selecciona modo RL en la interfaz para activar el agente.")

    try:
        while running:
            mouse_pos = pygame.mouse.get_pos()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                controller.handle_event(event)

            controller.update(mouse_pos)

            # ── Viento ────────────────────────────────────────────────────────
            active, man_mag, man_angle = controller.wind_state
            mode = controller.wind_pattern_mode

            if active and mode != "Manu":
                if mode != last_wind_pattern:
                    wind_process.set_pattern(PATTERN_MAP[mode])
                    last_wind_pattern = mode
                w_mag, w_angle = wind_process.step(base_env.dt)
            elif _wind_sampler_demo is not None and _wind_mag_seq_demo is not None:
                # Usar secuencia real del GMM como viento en la demo
                if _wind_step_idx_demo >= len(_wind_mag_seq_demo):
                    _wind_mag_seq_demo, _cluster_label_demo = _draw_gmm_episode_demo(args.max_steps)
                    _wind_step_idx_demo = 0
                w_mag = float(_wind_mag_seq_demo[_wind_step_idx_demo])
                _wind_step_idx_demo += 1
                w_angle = 0.0
                last_wind_pattern = None
            else:
                w_mag, w_angle = man_mag, man_angle
                last_wind_pattern = None

            env.unwrapped.set_wind(active, w_mag, w_angle)

            # ── Acción del controlador activo ─────────────────────────────────
            pid_action = 0.0
            rl_action  = 0.0

            theta     = float(obs[0])
            theta_dot = float(obs[1]) if len(obs) > 1 else 0.0
            setpoint  = float(controller.setpoint_rad)

            if pid_controller and controller.current_mode == "PID":
                pid_action = pid_controller.compute(setpoint, theta, base_env.dt)

            elif controller.current_mode == "RL":
                # ── Acoplamiento de la política RL (FR-16) ────────────────────
                # Construir observación (5-dim o 5+K-dim según el modelo).
                rl_obs = build_rl_obs(
                    theta, theta_dot, setpoint,
                    cluster_label=_cluster_label_demo,
                    n_clusters=_n_clusters_demo,
                )
                action_arr, _ = rl_policy.predict(rl_obs, deterministic=True)
                rl_action = float(np.clip(action_arr[0], 0.0, 1.0))

            if pid_controller and controller.current_mode != "PID":
                pid_controller.reset()

            action_value = controller.get_action(
                rl_agent_action=rl_action, pid_action=pid_action
            )
            action = np.array([action_value])
            obs, _reward, terminated, truncated, _ = env.step(action)

            # ── Osciloscopio ──────────────────────────────────────────────────
            angle_disp = float(obs[0]) if len(obs) > 0 else 0.0
            scope.add_sample(action[0], angle_disp)

            # ── Render ────────────────────────────────────────────────────────
            screen.fill((255, 255, 255))
            env_frame = env.render()
            if env_frame is not None:
                surf = pygame.surfarray.make_surface(env_frame.swapaxes(0, 1))
                render_size = min(scope.rect.width, scope.rect.y - (2 * pad))
                surf = pygame.transform.scale(surf, (render_size, render_size))
                screen.blit(surf, (pad, pad))

            controller.draw(screen)
            scope.draw(screen, controller.font_dict)
            pygame.display.flip()
            clock.tick(50)

            if terminated or truncated:
                obs, _ = env.reset()
                if pid_controller:
                    pid_controller.reset()
                # Muestrear nuevo régimen GMM para el siguiente episodio
                if _wind_sampler_demo is not None:
                    _wind_mag_seq_demo, _cluster_label_demo = _draw_gmm_episode_demo(args.max_steps)
                    _wind_step_idx_demo = 0
                elif _n_clusters_demo > 0:
                    _cluster_label_demo = np.random.randint(0, _n_clusters_demo)

    except Exception as e:
        print(f"💥 Error en runtime: {e}")
        import traceback
        traceback.print_exc()
    finally:
        env.close()
        pygame.quit()
        print("✅ Fin del programa.")


if __name__ == "__main__":
    main()
