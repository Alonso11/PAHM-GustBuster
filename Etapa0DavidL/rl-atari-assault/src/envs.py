"""
src/envs.py
===========
Funciones para crear y configurar el entorno Atari Assault con los
wrappers necesarios para entrenamiento con DQN (política CNN).

CORRECCIÓN COLAB: se reemplazaron sys.exit() por excepciones para
no matar el kernel de Jupyter/Colab al encontrar un error.
"""

from __future__ import annotations

import sys
from typing import Optional


def make_atari_env(
    env_id: str = "ALE/Assault-v5",
    seed: int = 42,
    render_mode: Optional[str] = None,
    n_envs: int = 1,
) -> object:
    """
    Crea un entorno Atari configurado para entrenamiento con DQN/CNN.

    Parámetros
    ----------
    env_id : str
        Identificador del entorno Gymnasium.
    seed : int
        Semilla para reproducibilidad del entorno.
    render_mode : str | None
        "human" para visualización, None para entrenamiento headless.
    n_envs : int
        Número de entornos paralelos (VecEnv).

    Retorna
    -------
    VecEnv compatible con Stable Baselines3.

    Notas
    -----
    - AtariWrapper aplica: frame-skip, escala de grises, 84x84, normalización.
    - VecFrameStack apila 4 fotogramas para percibir movimiento.
    - VecTransposeImage convierte (H, W, C) → (C, H, W) para CnnPolicy.
    """
    _verificar_dependencias()

    try:
        from stable_baselines3.common.env_util import make_atari_env as sb3_make_atari
        from stable_baselines3.common.vec_env import VecFrameStack, VecTransposeImage
    except ImportError as e:
        raise ImportError(
            f"No se pudo importar Stable Baselines3: {e}\n"
            "Instala: pip install stable-baselines3[extra]"
        ) from e

    try:
        venv = sb3_make_atari(
            env_id=env_id,
            n_envs=n_envs,
            seed=seed,
            env_kwargs={"render_mode": render_mode},
        )
        # Apilar 4 fotogramas para que el agente perciba movimiento
        venv = VecFrameStack(venv, n_stack=4)
        # Reordenar canales: (H, W, C) → (C, H, W) para CnnPolicy
        venv = VecTransposeImage(venv)
        return venv

    except Exception as e:
        mensaje = str(e)
        if "ROM" in mensaje or "rom" in mensaje or "NoROMError" in mensaje:
            raise RuntimeError(
                f"ROMs de Atari no encontradas para '{env_id}'.\n"
                "Solución: pip install gymnasium[accept-rom-license] ale-py"
            ) from e
        elif "render_mode" in mensaje:
            raise RuntimeError(
                f"Problema con render_mode: {e}\n"
                "Para entrenamiento usar render_mode=None."
            ) from e
        else:
            raise RuntimeError(
                f"No se pudo crear el entorno '{env_id}': {e}"
            ) from e


def make_demo_env(
    env_id: str = "ALE/Assault-v5",
    seed: int = 42,
) -> object:
    """
    Crea el entorno en modo demostración con renderizado visual activado.
    NO usar para entrenamiento: solo para cargar modelo y observar en tiempo real.
    """
    return make_atari_env(
        env_id=env_id,
        seed=seed,
        render_mode="human",
        n_envs=1,
    )


def _verificar_dependencias() -> None:
    """Verifica que las dependencias críticas estén instaladas."""
    dependencias = {
        "gymnasium": "gymnasium[atari,accept-rom-license]",
        "ale_py": "ale-py",
        "stable_baselines3": "stable-baselines3[extra]",
        "cv2": "opencv-python",
    }
    faltantes = []
    for modulo, paquete in dependencias.items():
        try:
            __import__(modulo)
        except ImportError:
            faltantes.append(paquete)

    if faltantes:
        raise ImportError(
            "Faltan dependencias:\n" +
            "\n".join(f"  pip install {p}" for p in faltantes)
        )
