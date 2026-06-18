"""
src/logging_utils.py
====================
Utilidades para registro de experimentos en Weights & Biases (W&B).

W&B permite monitorizar en tiempo real:
  - La curva de recompensa por episodio (¿el agente mejora?)
  - La pérdida de entrenamiento (¿la red aprende?)
  - La tasa epsilon (¿cómo evoluciona exploración vs explotación?)
  - Los hiperparámetros (¿qué configuración se usó?)
"""

from __future__ import annotations

from typing import Any, Dict, Optional


def inicializar_wandb(
    proyecto: str,
    nombre_corrida: str,
    config: Dict[str, Any],
    sync_tensorboard: bool = True,
) -> Optional[object]:
    """
    Inicializa una corrida de Weights & Biases.

    Parámetros
    ----------
    proyecto : str
        Nombre del proyecto en W&B (aparece en el dashboard).
    nombre_corrida : str
        Nombre de esta corrida específica.
    config : dict
        Hiperparámetros a registrar (aparecen en la pestaña "Config").
    sync_tensorboard : bool
        Si es True, sincroniza automáticamente los logs de TensorBoard.

    Retorna
    -------
    wandb.Run o None si W&B no está disponible.
    """
    try:
        import wandb
    except ImportError:
        print(
            "[ADVERTENCIA] wandb no está instalado. "
            "Instálalo con: pip install wandb\n"
            "El entrenamiento continuará sin registro en W&B."
        )
        return None

    try:
        corrida = wandb.init(
            project=proyecto,
            name=nombre_corrida,
            config=config,
            sync_tensorboard=sync_tensorboard,  # Sincroniza TensorBoard → W&B
            monitor_gym=True,                   # Monitorea métricas de Gymnasium
            save_code=True,                     # Guarda el código fuente en W&B
        )
        print(f"[W&B] Corrida iniciada: {corrida.url}")
        return corrida

    except Exception as e:
        print(f"[ADVERTENCIA] No se pudo inicializar W&B: {e}")
        print("El entrenamiento continuará sin registro en W&B.")
        return None


def finalizar_wandb() -> None:
    """Finaliza la corrida de W&B correctamente."""
    try:
        import wandb
        if wandb.run is not None:
            wandb.finish()
            print("[W&B] Corrida finalizada correctamente.")
    except ImportError:
        pass
    except Exception as e:
        print(f"[ADVERTENCIA] Error al finalizar W&B: {e}")


def crear_wandb_callback(run: object) -> Optional[object]:
    """
    Crea el WandbCallback de Stable Baselines3 si está disponible.

    El WandbCallback conecta automáticamente SB3 con W&B,
    registrando las métricas internas del algoritmo (pérdida, etc.).

    Parámetros
    ----------
    run : wandb.Run
        Corrida activa de W&B.

    Retorna
    -------
    WandbCallback o None si no está disponible.
    """
    if run is None:
        return None

    try:
        from wandb.integration.sb3 import WandbCallback
        return WandbCallback(
            gradient_save_freq=1000,  # Guarda gradientes cada 1000 pasos
            model_save_path=f"models/{run.name}",
            verbose=2,
        )
    except ImportError:
        print(
            "[ADVERTENCIA] WandbCallback no disponible. "
            "Instala: pip install wandb\n"
            "El entrenamiento continuará sin callback de W&B."
        )
        return None
    except Exception as e:
        print(f"[ADVERTENCIA] No se pudo crear WandbCallback: {e}")
        return None


def instrucciones_wandb() -> None:
    """Imprime instrucciones para configurar W&B."""
    print("\n" + "=" * 60)
    print("  CONFIGURACIÓN DE WEIGHTS & BIASES (W&B)")
    print("=" * 60)
    print("  1. Crear cuenta gratuita: https://wandb.ai")
    print("  2. Obtener API key en: https://wandb.ai/authorize")
    print("  3. Iniciar sesión en terminal:")
    print("       wandb login")
    print("  4. Ver métricas en tiempo real en el dashboard de W&B.")
    print("")
    print("  Métricas registradas:")
    print("    - train/episode_reward  → Recompensa por episodio")
    print("    - train/mean_reward_100ep → Recompensa media (últimos 100 ep)")
    print("    - train/epsilon         → Tasa de exploración actual")
    print("    - train/loss            → Pérdida de la red Q")
    print("    - train/episode_length  → Pasos por episodio")
    print("=" * 60 + "\n")
