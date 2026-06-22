# Copyright (C) 2024-2026 Pablo Alvarado / Equipo py2-glmpv
# EL5857 Aprendizaje Automático
# Escuela de Ingeniería Electrónica, ITCR
# I Semestre 2026 — Etapa 3: Control Robusto con RL
# Versión 1.0.0
"""Entorno Gymnasium extendido para el controlador RL del PAHM.

Extiende LearnedPAHMODE con:
  * Ángulo objetivo (theta_ref) configurable — FR-13.
  * Observación extendida [sin(theta), cos(theta), theta_dot, sin(e), cos(e)]
    donde e = theta - theta_ref.  Usar sin/cos evita discontinuidades en ±π.
  * Función de recompensa orientada a seguimiento de setpoint — FR-13.
  * Inyección de perturbaciones durante el entrenamiento — FR-12. Dos fuentes
    intercambiables (Strategy):
      - "process"     -> WindProcess (patrones analíticos provistos).
      - "gmm_sampler" -> WindPerturbationSampler de la Etapa 2 (FR-11):
        muestrea regímenes del GMM ajustado sobre τ̂_w y sintetiza una
        secuencia temporalmente suave (proceso OU) por episodio.
  * Opcionalmente, el identificador del régimen GMM (one-hot del cluster)
    se añade a la observación del agente cuando ``include_cluster_obs=True``
    y ``wind_source="gmm_sampler"``: así la representación no supervisada
    de la Etapa 2 es consumida por la política, no sólo por la dinámica.
  * Domain Randomization en reset() — FR-12.

Decisiones de diseño:
  - El entorno NO renderiza por defecto (headless para entrenamiento rápido).
  - theta_ref se fija por episodio y puede aleatorizarse con options["randomize"].
  - La escala de viento (max_wind_torque) se lee de config.json para mantener
    la configuración centralizada (NFR-1).
  - Los pesos de la recompensa son configurables externamente (NFR-1).
  - La fuente de viento es una decisión de CONSTRUCCIÓN (wind_source), no de
    episodio: mantiene PAHMRLEnv con una sola responsabilidad por instancia y
    evita mezclar contratos distintos (mag/phi paso a paso vs. secuencia
    pre-muestreada) dentro de un mismo reset().
"""

import os
import sys
import json
import numpy as np
import gymnasium as gym
from gymnasium import spaces

# Importar el entorno base
sys.path.insert(0, os.path.dirname(__file__))
from learned_pahm_ode import LearnedPAHMODE
from wind_process import WindProcess

# Consumidor de la Etapa 2 (FR-11). Import perezoso/opcional: el entorno debe
# seguir funcionando con wind_source="process" aunque pahm_model/stage2 o sus
# artefactos no estén disponibles (p. ej. checkouts parciales, CI ligero).
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
try:
    from pahm_model.stage2.wind_sampler import (
        WindPerturbationSampler,
        to_wind_magnitude,
    )
    _STAGE2_AVAILABLE = True
except ImportError:
    _STAGE2_AVAILABLE = False

_VALID_WIND_SOURCES = ("process", "gmm_sampler")

# Artefactos por defecto del muestreador GMM (Etapa 2 — FR-11).
_DEFAULT_GMM_PATH = os.path.join(_REPO_ROOT, "results", "stage2", "gmm", "gmm_k4.pkl")
_DEFAULT_SCALER_PATH = os.path.join(_REPO_ROOT, "results", "stage2", "gmm", "scaler.npz")

# ─────────────────────────────────────────────────────────────────────────────
# Valores por defecto de la función de recompensa (sobreescribibles en config)
# ─────────────────────────────────────────────────────────────────────────────
_DEFAULT_REWARD_CFG = {
    "w_angle":    2.0,   # peso del error angular (gaussiana)
    "w_vel":      0.05,  # peso de la velocidad angular (penalización L1)
    "w_action":   0.01,  # peso del esfuerzo de control (penalización L2)
    "angle_sigma": 0.3,  # σ de la gaussiana de recompensa de ángulo [rad]
}

# ─────────────────────────────────────────────────────────────────────────────
# Rangos de aleatoriedad del setpoint (en grados, convertidos a rad en reset)
# ─────────────────────────────────────────────────────────────────────────────
_SETPOINT_RANGE_DEG = (-60.0, 60.0)


class PAHMRLEnv(gym.Env):
    """Entorno RL para seguimiento de ángulo en el PAHM con viento.

    Observación (5-dim, por defecto):
        [sin(theta), cos(theta), theta_dot, sin(error), cos(error)]

    Observación extendida (5+K-dim, sólo si ``include_cluster_obs=True`` y
    ``wind_source="gmm_sampler"``):
        [sin(theta), cos(theta), theta_dot, sin(error), cos(error),
         one_hot(cluster_GMM)]

    Acción (1-dim):
        [PWM] en [0, 1]

    Recompensa:
        r = w_angle * exp(-(error/sigma)²) - w_vel * |theta_dot| - w_action * u²
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        model_path: str,
        render_mode: str | None = None,
        config_path: str | None = None,
        dt: float = 0.02,
        reset_angle_deg: float = 120.0,
        use_wind: bool = True,
        wind_seed: int | None = None,
        wind_source: str = "process",
        gmm_path: str | None = None,
        scaler_path: str | None = None,
        max_episode_len: int = 4000,
        include_cluster_obs: bool = False,
    ):
        """
        Args:
            model_path:      Ruta al checkpoint .pth del modelo ODE.
            render_mode:     None (headless) | "human" | "rgb_array".
            config_path:     Ruta al config.json. Si es None, busca en el
                             directorio del script.
            dt:              Paso de integración [s].
            reset_angle_deg: Límite de terminación [°].
            use_wind:        Si True, inyecta viento durante los episodios.
            wind_seed:       Semilla del generador de viento (None = no
                             determinista). Aplica tanto a WindProcess como
                             al WindPerturbationSampler.
            wind_source:     "process" (WindProcess, default) o
                             "gmm_sampler" (Etapa 2 — FR-11: regímenes
                             muestreados del GMM ajustado sobre τ̂_w).
            gmm_path:        Ruta al .pkl del GMMWindModel (Etapa 2). Si es
                             None, usa results/stage2/gmm/gmm_k4.pkl.
                             Solo se usa si wind_source="gmm_sampler".
            scaler_path:     Ruta al scaler.npz asociado al GMM. Si es None,
                             usa results/stage2/gmm/scaler.npz.
            max_episode_len: Longitud máxima (en pasos) de la secuencia
                             τ_w(t) pre-muestreada por episodio cuando
                             wind_source="gmm_sampler". Debe cubrir el
                             max_episode_steps usado en entrenamiento/eval.
            include_cluster_obs: Si True y wind_source="gmm_sampler", añade
                             el identificador one-hot del cluster GMM a la
                             observación del agente (5+K-dim). Cierra el
                             eslabón Etapa 2 -> Etapa 3 en el sentido de la
                             rúbrica FR-11/L3.3: la representación no
                             supervisada es consumida no sólo por la
                             dinámica, sino también por la política.
                             Default False: preserva la obs 5-dim y la
                             compatibilidad con los checkpoints .zip ya
                             entrenados.
        """
        super().__init__()

        if wind_source not in _VALID_WIND_SOURCES:
            raise ValueError(
                f"wind_source debe ser uno de {_VALID_WIND_SOURCES}, "
                f"recibido: {wind_source!r}"
            )
        if wind_source == "gmm_sampler" and not _STAGE2_AVAILABLE:
            raise ImportError(
                "wind_source='gmm_sampler' requiere pahm_model.stage2 "
                "(wind_sampler.py, gmm_model.py). Verifique que el paquete "
                "esté en el repositorio e instalado (scikit-learn)."
            )

        # ── Cargar configuración ──────────────────────────────────────────────
        if config_path is None:
            config_path = os.path.join(os.path.dirname(__file__), "config.json")

        self._cfg = {}
        try:
            with open(config_path) as f:
                self._cfg = json.load(f)
        except Exception as e:
            print(f"⚠️  No se pudo leer {config_path}: {e}. Usando defaults.")

        max_wind_torque = self._cfg.get("wind_patterns", {}).get(
            "max_wind_torque", 20.0
        )
        reward_cfg = {**_DEFAULT_REWARD_CFG, **self._cfg.get("rl_reward", {})}

        self._w_angle = float(reward_cfg["w_angle"])
        self._w_vel = float(reward_cfg["w_vel"])
        self._w_action = float(reward_cfg["w_action"])
        self._sigma = float(reward_cfg["angle_sigma"])

        # ── Entorno base ──────────────────────────────────────────────────────
        self._base = LearnedPAHMODE(
            render_mode=render_mode,
            model_path=model_path,
            reset_angle_deg=reset_angle_deg,
            dt=dt,
            max_wind_torque=max_wind_torque,
        )
        self.dt = dt
        self.reset_angle_deg = reset_angle_deg
        self.max_wind_torque = max_wind_torque

        # ── Viento ────────────────────────────────────────────────────────────
        # Strategy: "process" (WindProcess) o "gmm_sampler" (Etapa 2, FR-11).
        # Ambas fuentes exponen un contrato común hacia step(): producir, paso
        # a paso, (mag, phi) con mag normalizado en [0, 1].
        self.use_wind = use_wind
        self.wind_source = wind_source
        self._wind_process: WindProcess | None = None
        self._wind_sampler: WindPerturbationSampler | None = None
        self._wind_seed = wind_seed
        self._max_episode_len = int(max_episode_len)
        # Cluster GMM del episodio actual (one-hot en la obs si activo).
        self._include_cluster_obs = bool(include_cluster_obs)
        self._n_clusters: int = 0
        self._cluster_label: int = 0

        if use_wind and wind_source == "process" and "wind_patterns" in self._cfg:
            self._wind_process = WindProcess(self._cfg["wind_patterns"], seed=wind_seed)
        elif use_wind and wind_source == "gmm_sampler":
            gmm_path = gmm_path or _DEFAULT_GMM_PATH
            scaler_path = scaler_path or _DEFAULT_SCALER_PATH
            self._wind_sampler = WindPerturbationSampler.from_artifacts(
                gmm_path=gmm_path,
                scaler_path=scaler_path,
                fs=1.0 / dt,
                seed=wind_seed if wind_seed is not None else 0,
            )
            # K del GMM cargado, para dimensionar el one-hot de la obs.
            # getattr cubre el duck-typing del sampler (GMMWindModel o
            # cualquier objeto con ``n_components``).
            self._n_clusters = int(
                getattr(self._wind_sampler._gmm, "n_components", 0)
            )

        # Buffer de la secuencia τ_w(t) pre-muestreada del episodio actual
        # (solo se usa con wind_source="gmm_sampler"; ver _draw_gmm_episode).
        self._wind_mag_seq: np.ndarray | None = None
        self._wind_phi_episode: float = 0.0
        self._wind_step_idx: int = 0

        # ── Setpoint ──────────────────────────────────────────────────────────
        self.theta_ref: float = 0.0  # [rad] — se fija en reset()

        # ── Espacios Gym ──────────────────────────────────────────────────────
        # Observación base: [sin(θ), cos(θ), θ̇, sin(e), cos(e)]
        # θ̇ puede superar ±10 rad/s bajo perturbaciones fuertes de viento;
        # se usa ±20 para cubrir el rango físico real de la planta.
        base_low = np.array([-1.0, -1.0, -20.0, -1.0, -1.0], dtype=np.float32)
        base_high = np.array([ 1.0,  1.0,  20.0,  1.0,  1.0], dtype=np.float32)

        # Si se pidió cluster-obs y hay sampler GMM con K>0, la observación
        # crece a 5 + K con el one-hot del cluster ∈ {0,1}^K. Esto extiende
        # el contrato sin romper el camino 5-dim (include_cluster_obs=False).
        if self._include_cluster_obs and self._n_clusters > 0:
            extra_low = np.zeros(self._n_clusters, dtype=np.float32)
            extra_high = np.ones(self._n_clusters, dtype=np.float32)
            low = np.concatenate([base_low, extra_low])
            high = np.concatenate([base_high, extra_high])
        else:
            low, high = base_low, base_high

        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        self.action_space = self._base.action_space

        # ── Estado auxiliar ───────────────────────────────────────────────────
        self._last_action: float = 0.0
        self._wind_active: bool = False

    # ─────────────────────────────────────────────────────────────────────────
    # Interfaz pública
    # ─────────────────────────────────────────────────────────────────────────

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ):
        """Reinicia el entorno.

        options admite:
            "randomize" (bool)     — Domain Randomization en estado y setpoint.
            "theta_ref" (float)    — Setpoint explícito [rad].
            "initial_state" (list) — Estado inicial explícito [theta, theta_dot].
            "wind_pattern" (str)   — Patrón de viento (solo wind_source="process"):
                                     calm | gust | sustained | turbulent.
        """
        options = options or {}

        # Propagar seed al entorno base
        obs_base, info = self._base.reset(seed=seed, options=options)

        # Setpoint
        if "theta_ref" in options:
            self.theta_ref = float(options["theta_ref"])
        elif options.get("randomize", False):
            lo = np.deg2rad(_SETPOINT_RANGE_DEG[0])
            hi = np.deg2rad(_SETPOINT_RANGE_DEG[1])
            self.theta_ref = float(self._base.np_random.uniform(lo, hi))
        else:
            self.theta_ref = 0.0

        # Viento
        if self._wind_process is not None:
            pattern = options.get("wind_pattern", "calm")
            self._wind_process.set_pattern(pattern)
            self._wind_active = pattern != "calm"
        elif self._wind_sampler is not None:
            self._draw_gmm_episode()
            self._wind_active = True
        else:
            self._wind_active = False

        self._last_action = 0.0
        return self._build_obs(obs_base), info

    def step(self, action):
        u = float(np.clip(action[0], 0.0, 1.0))
        self._last_action = u

        # Actualizar viento antes del paso
        if self._wind_process is not None and self._wind_active:
            mag, phi = self._wind_process.step(self.dt)
            self._base.set_wind(active=True, mag=mag, angle=phi)
        elif self._wind_sampler is not None and self._wind_active:
            mag, phi = self._next_gmm_wind_sample()
            self._base.set_wind(active=True, mag=mag, angle=phi)
        else:
            self._base.set_wind(active=False, mag=0.0, angle=0.0)

        obs_base, _, terminated, truncated, info = self._base.step(action)

        theta = obs_base[0]
        theta_dot = obs_base[1]
        error = theta - self.theta_ref

        reward = self._compute_reward(error, theta_dot, u)

        obs = self._build_obs(obs_base)
        info["theta_ref"] = self.theta_ref
        info["error_deg"] = float(np.rad2deg(error))
        if self._wind_sampler is not None:
            info["wind_cluster"] = self._cluster_label

        return obs, reward, terminated, truncated, info

    def render(self):
        return self._base.render()

    def close(self):
        self._base.close()

    # ─────────────────────────────────────────────────────────────────────────
    # Helpers privados — fuente de viento Etapa 2 (gmm_sampler, FR-11)
    # ─────────────────────────────────────────────────────────────────────────

    def _draw_gmm_episode(self) -> None:
        """Pre-muestrea una secuencia τ_w(t) del WindPerturbationSampler.

        Se muestrea UNA secuencia completa (un régimen GMM, suave vía proceso
        OU) por episodio en lugar de un componente por paso, para que la
        perturbación sea temporalmente coherente — igual que un patrón real
        de WindProcess es coherente dentro de un episodio.
        """
        tau, labels = self._wind_sampler.sample(
            n=1, length=self._max_episode_len, return_labels=True
        )
        mag = to_wind_magnitude(tau[0], self.max_wind_torque)
        self._wind_mag_seq = mag.astype(np.float32)
        # Dirección fija por episodio (consistente con phi_deg=0 en los
        # patrones analíticos de config.json; el signo de tau ya está
        # absorbido por to_wind_magnitude/abs()).
        self._wind_phi_episode = 0.0
        self._wind_step_idx = 0
        # Cluster GMM del régimen muestreado para este episodio (base del
        # one-hot expuesto al agente si include_cluster_obs=True). Con K
        # fijo,labels[i] ∈ [0, K-1].
        self._cluster_label = int(labels[0])

    def _next_gmm_wind_sample(self) -> tuple:
        """Devuelve (mag, phi) del siguiente paso de la secuencia GMM.

        Si el episodio supera la longitud pre-muestreada (max_episode_len),
        se re-muestrea una nueva secuencia para no quedarse sin datos —
        debería ser infrecuente si max_episode_len cubre max_episode_steps.
        """
        if self._wind_step_idx >= len(self._wind_mag_seq):
            self._draw_gmm_episode()
        mag = float(self._wind_mag_seq[self._wind_step_idx])
        self._wind_step_idx += 1
        return mag, self._wind_phi_episode

    # ─────────────────────────────────────────────────────────────────────────
    # Helpers privados
    # ─────────────────────────────────────────────────────────────────────────

    def _build_obs(self, base_obs) -> np.ndarray:
        """Construye el vector de observación extendido.

        Base 5-dim siempre. Si ``include_cluster_obs=True`` y hay sampler
        GMM con K>0, se concatena el one-hot del cluster del episodio
        actual — el agente entonces recibe el régimen de viento como
        contexto observable (cierre completo de FR-11/L3.3).
        """
        theta = float(base_obs[0])
        theta_dot = float(base_obs[1])
        error = theta - self.theta_ref
        obs = np.array(
            [np.sin(theta), np.cos(theta), theta_dot, np.sin(error), np.cos(error)],
            dtype=np.float32,
        )
        if self._include_cluster_obs and self._n_clusters > 0:
            onehot = np.zeros(self._n_clusters, dtype=np.float32)
            onehot[self._cluster_label] = 1.0
            obs = np.concatenate([obs, onehot])
        return obs

    def _compute_reward(self, error: float, theta_dot: float, u: float) -> float:
        """Recompensa orientada a seguimiento de setpoint.

        Tres términos:
          1. Gaussiana del error → recompensa máxima en error=0.
          2. Penalización L1 de velocidad → fomenta suavidad.
          3. Penalización L2 del esfuerzo de control → eficiencia energética.
        """
        r_angle = self._w_angle * np.exp(-0.5 * (error / self._sigma) ** 2)
        r_vel = -self._w_vel * abs(theta_dot)
        r_action = -self._w_action * u ** 2
        return float(r_angle + r_vel + r_action)
