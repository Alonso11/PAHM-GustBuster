#!/usr/bin/env python3
# Copyright (C) 2024-2026 Pablo Alvarado / Equipo py2-glmpv
# EL5857 Aprendizaje Automático
# Escuela de Ingeniería Electrónica, ITCR
# I Semestre 2026 — Etapa 3: Control Robusto con RL
# Versión 1.0.0
"""Script de entrenamiento RL para el PAHM — FR-14, FR-15.

Entrena dos variantes del controlador:
  * naive  — sin perturbaciones (ODE limpia).
  * robust — con inyección de viento aleatorio por episodio. La fuente del
    viento es seleccionable (FR-11/FR-12): patrones analíticos provistos
    (WindProcess) o regímenes muestreados del GMM de la Etapa 2
    (WindPerturbationSampler).

Uso:
    python train_rl.py --model ../pahm_model/pahm_ode_v4_best.pth \\
                       --variant robust \\
                       --total_timesteps 500000

    # Variante robusta usando el muestreador de la Etapa 2 (FR-11):
    python train_rl.py --model ../pahm_model/pahm_ode_v4_best.pth \\
                       --variant robust --wind_source gmm_sampler \\
                       --total_timesteps 500000

Argumentos opcionales:
    --variant       naive | robust  (default: robust)
    --algo          ppo | sac | a2c (default: ppo)
    --total_timesteps  enteros      (default: 500000)
    --n_envs        enteros         (default: 4)
    --seed          entero          (default: 42)
    --run_name      string          (default: auto)
    --checkpoint_freq  pasos entre checkpoints (default: 25000)
    --eval_freq     pasos entre evaluaciones   (default: 10000)
    --no_wandb      desactiva W&B
    --wind_source   process | gmm_sampler (default: process; solo aplica
                    con --variant robust)
    --gmm_path      ruta al .pkl del GMM (default: results/stage2/gmm/gmm_k4.pkl)
    --scaler_path   ruta al scaler.npz   (default: results/stage2/gmm/scaler.npz)

Decisiones de diseño:
  - Renderizado DESACTIVADO (headless) para maximizar rendimiento — FR-15.
  - SubprocVecEnv con n_envs workers para paralelismo de entorno.
  - EvalCallback + CheckpointCallback cubren FR-19, NFR-3.
  - Semilla global fijada para reproducibilidad — NFR-4.
  - Configuración leída de config.json — NFR-1.
  - W&B integrado para telemetría completa — NFR-2.
  - wind_source es un Strategy intercambiable (ver pahm_rl_env.PAHMRLEnv):
    permite comparar el controlador robusto entrenado con patrones
    analíticos vs. con la representación aprendida en la Etapa 2 (FR-11)
    sin duplicar el script de entrenamiento.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import gymnasium as gym

# ── SB3 ──────────────────────────────────────────────────────────────────────
from stable_baselines3 import PPO, SAC, A2C
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
    CallbackList,
)
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.monitor import Monitor

# ── Entorno propio ────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from pahm_rl_env import PAHMRLEnv

# ─────────────────────────────────────────────────────────────────────────────
ALGO_MAP = {"ppo": PPO, "sac": SAC, "a2c": A2C}

# Patrones de viento analíticos que se rotan cuando wind_source="process"
WIND_PATTERNS = ["calm", "gust", "sustained", "turbulent"]


# ─────────────────────────────────────────────────────────────────────────────
# Fábrica de entornos
# ─────────────────────────────────────────────────────────────────────────────

def make_env(
    model_path: str,
    config_path: str,
    use_wind: bool,
    seed: int,
    rank: int,
    wind_source: str = "process",
    gmm_path: str | None = None,
    scaler_path: str | None = None,
    max_episode_len: int = 4000,
    include_cluster_obs: bool = False,
):
    """Crea una instancia del entorno envuelta en Monitor.

    wind_source:
        "process"     -> WindProcess, patrones analíticos (default).
        "gmm_sampler" -> WindPerturbationSampler de la Etapa 2 (FR-11):
                         regímenes muestreados del GMM sobre τ̂_w.
    include_cluster_obs:
        Si True (y wind_source="gmm_sampler"), añade el one-hot del cluster
        GMM a la observación del agente (5+K-dim). Default False para
        preservar compatibilidad por defecto con checkpoints .zip 5-dim.
    """

    def _init():
        env = PAHMRLEnv(
            model_path=model_path,
            render_mode=None,          # headless
            config_path=config_path,
            use_wind=use_wind,
            wind_seed=seed + rank,
            wind_source=wind_source,
            gmm_path=gmm_path,
            scaler_path=scaler_path,
            max_episode_len=max_episode_len,
            include_cluster_obs=include_cluster_obs,
        )
        env = Monitor(env)
        return env

    return _init


# ─────────────────────────────────────────────────────────────────────────────
# Wrapper para aleatorizar patrón de viento y setpoint en cada episodio
# ─────────────────────────────────────────────────────────────────────────────

class WindRandomizationWrapper(gym.Wrapper):
    """Wrapper que aleatoriza viento y setpoint en cada reset().

    Para el modo naive (use_wind=False) sólo aplica Domain Randomization
    del estado inicial. Para robust con wind_source="process" además rota
    el patrón de viento analítico (options["wind_pattern"]).

    Con wind_source="gmm_sampler" el re-muestreo del régimen de viento ya
    ocurre dentro de PAHMRLEnv.reset() (ver _draw_gmm_episode), por lo que
    este wrapper no necesita — ni debe — fijar "wind_pattern": esa clave es
    ignorada quietamente quando self._wind_process es None.
    """

    def __init__(self, env, use_wind: bool, rng: np.random.Generator,
                 wind_source: str = "process"):
        super().__init__(env)
        self.use_wind = use_wind
        self.wind_source = wind_source
        self._rng = rng

    def reset(self, **kwargs):
        options = kwargs.pop("options", {})
        options["randomize"] = True
        if self.use_wind and self.wind_source == "process":
            options["wind_pattern"] = self._rng.choice(WIND_PATTERNS)
        return self.env.reset(options=options, **kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Entrenamiento RL para el PAHM — Etapa 3")
    p.add_argument("--model", required=True, help="Ruta al .pth del modelo ODE")
    p.add_argument("--variant", choices=["naive", "robust"], default="robust",
                   help="naive=sin viento, robust=con viento (default: robust)")
    p.add_argument("--algo", choices=["ppo", "sac", "a2c"], default="ppo")
    p.add_argument("--total_timesteps", type=int, default=500_000)
    p.add_argument("--n_envs", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run_name", type=str, default="")
    p.add_argument("--checkpoint_freq", type=int, default=25_000)
    p.add_argument("--eval_freq", type=int, default=10_000)
    p.add_argument("--no_wandb", action="store_true")
    p.add_argument(
        "--wind_source", choices=["process", "gmm_sampler"], default="gmm_sampler",
        help=(
            "Fuente de la perturbación de viento para la variante robust "
            "(FR-12). 'process'=patrones analíticos de WindProcess. "
            "'gmm_sampler'=regímenes muestreados del GMM de la Etapa 2 (default para --variant robust) "
            "(FR-11, results/stage2/gmm/gmm_k4.pkl)."
        ),
    )
    p.add_argument(
        "--gmm_path", type=str, default=None,
        help="Ruta al .pkl del GMMWindModel (default: results/stage2/gmm/gmm_k4.pkl). "
             "Solo aplica con --wind_source gmm_sampler.",
    )
    p.add_argument(
        "--scaler_path", type=str, default=None,
        help="Ruta al scaler.npz del GMM (default: results/stage2/gmm/scaler.npz). "
             "Solo aplica con --wind_source gmm_sampler.",
    )
    p.add_argument(
        "--no_cluster_obs", action="store_true",
        help=(
            "No añadir el one-hot del cluster GMM a la observación del "
            "agente (deja la obs 5-dim; solo aplica con "
            "--wind_source gmm_sampler). Por defecto, cuando "
            "--wind_source=gmm_sampler, el cluster del régimen muestreado "
            "se expone al agente (obs 5+K) para cerrar FR-11/L3.3: la "
            "representación no supervisada de Etapa 2 es consumida tanto "
            "por la dinámica como por la política. Use este flag sólo si "
            "quiere reutilizar un checkpoint .zip 5-dim existente."
        ),
    )
    p.add_argument(
        "--config",
        default=os.path.join(os.path.dirname(__file__), "config.json"),
        help="Ruta al config.json"
    )
    return p.parse_args()


def main():
    args = parse_args()

    # ── Reproducibilidad ─────────────────────────────────────────────────────
    np.random.seed(args.seed)

    # ── Configuración y rutas ─────────────────────────────────────────────────
    use_wind = args.variant == "robust"
    wind_source = args.wind_source if use_wind else "process"
    # Por defecto el agente ve el cluster del régimen GMM (cierre FR-11/L3.3);
    # --no_cluster_obs desactiva para reutilizar checkpoints 5-dim.
    include_cluster_obs = (
        use_wind and wind_source == "gmm_sampler" and not args.no_cluster_obs
    )
    timestamp = int(time.time())
    src_tag = f"_{wind_source}" if use_wind else ""
    run_name = args.run_name or f"pahm_{args.variant}{src_tag}_{args.algo}_{timestamp}"

    out_dir = os.path.join(
        os.path.dirname(__file__), "..", "results", "stage3", run_name
    )
    os.makedirs(out_dir, exist_ok=True)
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    best_dir = os.path.join(out_dir, "best_model")
    os.makedirs(best_dir, exist_ok=True)

    model_path = os.path.abspath(args.model)
    config_path = os.path.abspath(args.config)
    gmm_path = os.path.abspath(args.gmm_path) if args.gmm_path else None
    scaler_path = os.path.abspath(args.scaler_path) if args.scaler_path else None

    print(f"🚀  Entrenamiento RL — variante: {args.variant}, algo: {args.algo.upper()}")
    if use_wind:
        print(f"💨  Fuente de viento: {wind_source}"
              + (" (Etapa 2 — FR-11)" if wind_source == "gmm_sampler" else ""))
    print(f"📁  Salida: {out_dir}")
    print(f"🔢  Pasos totales: {args.total_timesteps:,}  |  Entornos: {args.n_envs}")
    if use_wind and wind_source == "gmm_sampler":
        print(
            f"🧭  cluster-obs: {include_cluster_obs} "
            f"({'5+K' if include_cluster_obs else '5-dim retrocompat'})"
        )

    # ── W&B ──────────────────────────────────────────────────────────────────
    wandb_run = None
    if not args.no_wandb:
        try:
            import wandb
            wandb_run = wandb.init(
                project="pahm-rl-stage3",
                name=run_name,
                config={
                    "variant": args.variant,
                    "algo": args.algo,
                    "total_timesteps": args.total_timesteps,
                    "n_envs": args.n_envs,
                    "seed": args.seed,
                    "use_wind": use_wind,
                    "wind_source": wind_source,
                    "include_cluster_obs": include_cluster_obs,
                },
            )
            print("📊  W&B inicializado:", wandb_run.url)
        except ImportError:
            print("⚠️  wandb no instalado. Continuando sin telemetría.")
        except Exception as e:
            print(f"⚠️  W&B falló: {e}. Continuando sin telemetría.")

    # ── Entornos de entrenamiento (SubprocVecEnv + WindRandomizationWrapper) ──
    # NOTA: env_fns se construye explícitamente y se envuelve con el wrapper
    # de randomización para que cada reset() aleatorice viento y setpoint.
    # Esto es lo que distingue al entrenamiento "robust" del "naive".
    base_env_fns = [
        make_env(model_path, config_path, use_wind, args.seed, i,
                  wind_source=wind_source, gmm_path=gmm_path, scaler_path=scaler_path,
                  include_cluster_obs=include_cluster_obs)
        for i in range(args.n_envs)
    ]

    def make_wrapped_env(fn, rank):
        def _init():
            env = fn()
            rng = np.random.default_rng(args.seed + rank)
            return WindRandomizationWrapper(env, use_wind=use_wind, rng=rng,
                                             wind_source=wind_source)
        return _init

    wrapped_fns = [make_wrapped_env(fn, i) for i, fn in enumerate(base_env_fns)]
    vec_env = SubprocVecEnv(wrapped_fns)

    # ── Entorno de evaluación (único, determinista, sin randomización) ────────
    def make_eval_env():
        env = PAHMRLEnv(
            model_path=model_path,
            render_mode=None,
            config_path=config_path,
            use_wind=use_wind,
            wind_seed=args.seed + 9999,
            wind_source=wind_source,
            gmm_path=gmm_path,
            scaler_path=scaler_path,
            include_cluster_obs=include_cluster_obs,
        )
        return Monitor(env)

    eval_env = SubprocVecEnv([make_eval_env])

    # ── Callbacks ─────────────────────────────────────────────────────────────
    checkpoint_cb = CheckpointCallback(
        save_freq=max(args.checkpoint_freq // args.n_envs, 1),
        save_path=ckpt_dir,
        name_prefix=f"pahm_{args.variant}",
        verbose=1,
    )
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=best_dir,
        log_path=out_dir,
        eval_freq=max(args.eval_freq // args.n_envs, 1),
        n_eval_episodes=10,
        deterministic=True,
        verbose=1,
    )
    callbacks = CallbackList([checkpoint_cb, eval_cb])

    # ── Hiperparámetros por algoritmo ─────────────────────────────────────────
    AlgoClass = ALGO_MAP[args.algo]

    if args.algo == "ppo":
        hparams = dict(
            policy="MlpPolicy",
            n_steps=2048,
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.005,
            learning_rate=3e-4,
            verbose=1,
            seed=args.seed,
            tensorboard_log=out_dir,
        )
    elif args.algo == "sac":
        hparams = dict(
            policy="MlpPolicy",
            gamma=0.99,
            learning_rate=3e-4,
            buffer_size=200_000,
            batch_size=256,
            tau=0.005,
            ent_coef="auto",
            verbose=1,
            seed=args.seed,
            tensorboard_log=out_dir,
        )
    else:  # a2c
        hparams = dict(
            policy="MlpPolicy",
            n_steps=5,
            gamma=0.99,
            gae_lambda=1.0,
            learning_rate=7e-4,
            ent_coef=0.01,
            verbose=1,
            seed=args.seed,
            tensorboard_log=out_dir,
        )

    model = AlgoClass(env=vec_env, **hparams)

    # ── Entrenamiento ──────────────────────────────────────────────────────────
    print("🏋️  Iniciando entrenamiento...")
    t0 = time.time()
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=callbacks,
        progress_bar=True,
    )
    elapsed = time.time() - t0
    print(f"✅  Entrenamiento completado en {elapsed:.1f}s ({elapsed/60:.1f} min)")

    # ── Guardar modelo final ──────────────────────────────────────────────────
    final_path = os.path.join(out_dir, f"final_model_{args.variant}")
    model.save(final_path)
    print(f"💾  Modelo final guardado: {final_path}.zip")

    # Guardar metadatos
    meta = {
        "variant": args.variant,
        "algo": args.algo,
        "total_timesteps": args.total_timesteps,
        "n_envs": args.n_envs,
        "seed": args.seed,
        "use_wind": use_wind,
        "wind_source": wind_source,
        "include_cluster_obs": include_cluster_obs,
        "elapsed_s": elapsed,
        "model_path": model_path,
        "final_model": final_path + ".zip",
        "best_model": os.path.join(best_dir, "best_model.zip"),
        "hardware": _get_hardware_info(),
    }
    with open(os.path.join(out_dir, "training_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"📋  Metadatos guardados: {os.path.join(out_dir, 'training_meta.json')}")

    if wandb_run:
        wandb_run.log({"elapsed_s": elapsed, "variant": args.variant})
        wandb_run.finish()

    vec_env.close()
    eval_env.close()


def _get_hardware_info() -> dict:
    info = {"cpu": os.cpu_count()}
    try:
        import torch
        info["torch_version"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


if __name__ == "__main__":
    main()
