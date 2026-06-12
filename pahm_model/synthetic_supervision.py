"""Synthetic wind supervision for Stage 1 (Idea 1 — recover tau_w shape).

CON-2 restringe las ENTRADAS del estimador a [sinθ, cosθ, θ̇, u]; NO el objetivo
de la pérdida.  Aquí generamos trayectorias sintéticas con un viento τ_true
*conocido* (que NOSOTROS inyectamos, no el residuo r(t)), integrando la física
calibrada y congelada.  El estimador se supervisa en modo filtro:

    features_obs = [sinθ, cosθ, θ̇, u]  (del estado OBSERVADO windy)
    τ̂ = wind_estimator.forward(features_obs)
    L_sup = MSE(τ̂, τ_true)

Esto le enseña la *forma* del viento sin violar CON-2 (la entrada siguen siendo
los 4 canales) ni CON-1 (la física usada para generar es la calibrada/congelada).

Importante (anti-fuga): los vientos de ENTRENAMIENTO son aleatorios y continuos;
los 7 patrones fijos de `eval_synthetic.py` quedan como test held-out.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from eval_synthetic import TrajectoryConfig, TrajectoryGenerator


def make_random_wind(seq_len: int, dt: float, rng: np.random.Generator) -> np.ndarray:
    """Genera un perfil de viento τ_w(t) aleatorio (continuo, suave a trozos).

    Tipos: step, ramp, sine, gust, suma-de-senos y caminata suave.  Amplitudes y
    parámetros muestreados continuamente => no colisionan con los 7 patrones fijos
    del evaluador (que quedan como test).
    """
    t = np.arange(seq_len) * dt
    kind = rng.integers(0, 6)
    amp = rng.uniform(2.0, 12.0) * rng.choice([-1.0, 1.0])

    if kind == 0:  # step
        onset = int(seq_len * rng.uniform(0.1, 0.6))
        w = np.zeros(seq_len)
        w[onset:] = amp
    elif kind == 1:  # ramp
        w = np.linspace(0.0, amp, seq_len)
    elif kind == 2:  # sine
        f = rng.uniform(0.02, 0.4)
        w = amp * np.sin(2 * math.pi * f * t + rng.uniform(0, 2 * math.pi))
    elif kind == 3:  # gust (gaussiana)
        center = rng.uniform(0.2, 0.8) * seq_len * dt
        width = rng.uniform(1.0, 6.0)
        w = amp * np.exp(-0.5 * ((t - center) / width) ** 2)
    elif kind == 4:  # suma de 2-3 senos
        w = np.zeros(seq_len)
        for _ in range(rng.integers(2, 4)):
            f = rng.uniform(0.02, 0.4)
            w += rng.uniform(1.0, 5.0) * np.sin(2 * math.pi * f * t + rng.uniform(0, 6.28))
    else:  # caminata aleatoria suavizada
        steps = rng.normal(0, 0.3, seq_len)
        w = np.cumsum(steps)
        k = max(3, int(0.02 * seq_len))
        w = np.convolve(w, np.ones(k) / k, mode="same")
        w *= amp / (np.max(np.abs(w)) + 1e-6)
    return w.astype(np.float32)


@dataclass
class SyntheticSupervisionSet:
    """Conjunto fijo de pares (features_obs, τ_true) para la supervisión.

    Se precomputa una vez con la física calibrada del modelo.  ``features`` tiene
    forma (N, seq_len, 4) y ``tau`` (N, seq_len, 1).
    """

    features: torch.Tensor
    tau: torch.Tensor

    @classmethod
    def build(
        cls,
        alpha: float,
        beta: float,
        gamma: float,
        n_samples: int,
        seq_len: int,
        dt: float,
        device: str,
        seed: int = 1234,
    ) -> "SyntheticSupervisionSet":
        rng = np.random.default_rng(seed)
        feats, taus = [], []
        for _ in range(n_samples):
            u_const = float(rng.uniform(0.2, 0.7))
            cfg = TrajectoryConfig(seq_len=seq_len, dt=dt, u_constant=u_const)
            gen = TrajectoryGenerator(alpha=alpha, beta=beta, gamma=gamma, cfg=cfg)
            tau_true = make_random_wind(seq_len, dt, rng)
            theta, u_seq = gen.generate(tau_true)
            theta_dot = np.gradient(theta, dt)
            f = np.stack(
                [np.sin(theta), np.cos(theta), theta_dot, u_seq[:, 0]], axis=-1
            )
            feats.append(f)
            taus.append(tau_true[:, None])
        features = torch.tensor(np.stack(feats), dtype=torch.float32, device=device)
        tau = torch.tensor(np.stack(taus), dtype=torch.float32, device=device)
        return cls(features=features, tau=tau)

    def sample(self, batch_size: int, generator: torch.Generator | None = None):
        """Devuelve un mini-batch aleatorio (features, tau)."""
        n = self.features.shape[0]
        idx = torch.randint(0, n, (min(batch_size, n),), generator=generator,
                            device=self.features.device)
        return self.features[idx], self.tau[idx]


def supervised_loss(
    wind_estimator: torch.nn.Module,
    features: torch.Tensor,
    tau_true: torch.Tensor,
) -> torch.Tensor:
    """MSE entre τ̂ (modo filtro sobre el estado observado) y τ_true."""
    tau_hat = wind_estimator(features)           # (B, seq, 1)
    return torch.mean((tau_hat - tau_true) ** 2)
