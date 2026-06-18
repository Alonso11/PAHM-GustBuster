"""
train.py
========
Script principal de entrenamiento del agente DQN en Atari Assault.

Uso básico:
    python train.py

Uso avanzado:
    python train.py \\
        --env-id ALE/Assault-v5 \\
        --total-timesteps 1000000 \\
        --learning-rate 1e-4 \\
        --seed 42 \\
        --wandb-project rl-atari-assault

Reanudar desde checkpoint:
    python train.py --resume-from checkpoints/assault_checkpoint_500000_steps.zip

Modo debug con renderizado:
    python train.py --debug-render --total-timesteps 10000

Conceptos RL que se aplican aquí:
  - El agente DQN aprende una función Q: Q(s, a) → valor esperado
  - El replay buffer almacena transiciones (s, a, r, s', done)
  - La red objetivo (target network) se actualiza cada target_update_interval pasos
  - Epsilon decae gradualmente: el agente pasa de explorar a explotar
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Deshabilitar renderizado OpenGL problemático en servidores sin pantalla
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # Se sobreescribe si debug_render

# Agregar el directorio raíz al path para importar src/
sys.path.insert(0, str(Path(__file__).parent))

from src.envs import make_atari_env
from src.callbacks import WandbMetricsCallback, ProgressCallback
from src.utils import (
    cargar_config,
    crear_directorios,
    fijar_semillas,
    imprimir_resumen_config,
    imprimir_conceptos_rl,
)
from src.logging_utils import (
    inicializar_wandb,
    finalizar_wandb,
    crear_wandb_callback,
    instrucciones_wandb,
)


def construir_parser() -> argparse.ArgumentParser:
    """Construye el parser de argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Entrenamiento de agente DQN en Atari Assault",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- Entorno ---
    parser.add_argument("--env-id", type=str, default=None,
                        help="Identificador del entorno Gymnasium")
    parser.add_argument("--seed", type=int, default=None,
                        help="Semilla para reproducibilidad")

    # --- Entrenamiento ---
    parser.add_argument("--total-timesteps", type=int, default=None,
                        help="Total de pasos de entrenamiento")
    parser.add_argument("--resume-from", type=str, default=None,
                        help="Ruta a un checkpoint para reanudar entrenamiento")

    # --- Hiperparámetros DQN ---
    parser.add_argument("--learning-rate", type=float, default=None,
                        help="Tasa de aprendizaje del optimizador")
    parser.add_argument("--buffer-size", type=int, default=None,
                        help="Tamaño del replay buffer")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Tamaño del mini-batch por actualización")
    parser.add_argument("--gamma", type=float, default=None,
                        help="Factor de descuento (0=miope, 1=muy lejano)")
    parser.add_argument("--train-freq", type=int, default=None,
                        help="Frecuencia de actualización de la red")
    parser.add_argument("--target-update-interval", type=int, default=None,
                        help="Pasos entre actualizaciones de la red objetivo")
    parser.add_argument("--exploration-fraction", type=float, default=None,
                        help="Fracción del entrenamiento para decaer epsilon")
    parser.add_argument("--exploration-final-eps", type=float, default=None,
                        help="Epsilon mínimo al final de la exploración")
    parser.add_argument("--learning-starts", type=int, default=None,
                        help="Pasos antes de iniciar el aprendizaje")

    # --- Checkpoints ---
    parser.add_argument("--checkpoint-freq", type=int, default=None,
                        help="Frecuencia de guardado de checkpoints (pasos)")

    # --- Evaluación ---
    parser.add_argument("--eval-freq", type=int, default=None,
                        help="Frecuencia de evaluación del agente (pasos)")
    parser.add_argument("--eval-episodes", type=int, default=None,
                        help="Episodios de evaluación para calcular recompensa media")

    # --- W&B ---
    parser.add_argument("--wandb-project", type=str, default=None,
                        help="Nombre del proyecto en Weights & Biases")
    parser.add_argument("--run-name", type=str, default=None,
                        help="Nombre de la corrida en W&B")
    parser.add_argument("--no-wandb", action="store_true",
                        help="Desactivar el registro en W&B")

    # --- Depuración ---
    parser.add_argument("--debug-render", action="store_true",
                        help="Activar renderizado visual (muy lento, solo para debug)")
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="Ruta al archivo de configuración YAML")

    return parser


def construir_modelo_dqn(config: dict, env: object) -> object:
    """
    Construye el modelo DQN con los hiperparámetros de la configuración.

    Cada hiperparámetro controla un aspecto diferente del aprendizaje:

    learning_rate:
        Cuánto cambian los pesos de la red en cada actualización.
        Muy alto → inestable. Muy bajo → aprende muy despacio.

    buffer_size:
        Cuántas transiciones (s, a, r, s') se almacenan en el replay buffer.
        Un buffer grande reduce la correlación entre muestras.

    learning_starts:
        El agente no aprende hasta acumular este número de experiencias.
        Permite explorar primero y llenar el buffer con diversidad.

    batch_size:
        Número de transiciones que se usan en cada actualización del gradiente.
        Mayor batch → más estable pero más lento.

    gamma:
        Factor de descuento para recompensas futuras.
        gamma=0.99 valora mucho el futuro; gamma=0 es completamente miope.

    train_freq:
        Cada cuántos pasos del entorno se hace una actualización de la red.

    target_update_interval:
        Cada cuántos pasos se actualiza la red objetivo (target network).
        La target network estabiliza el entrenamiento al fijar los objetivos.

    exploration_fraction:
        Fracción del entrenamiento total durante la cual epsilon decae.

    exploration_initial_eps:
        Epsilon al inicio: 1.0 = 100% acciones aleatorias (exploración pura).

    exploration_final_eps:
        Epsilon mínimo: 0.01 = 1% acciones aleatorias (casi pura explotación).
    """
    from stable_baselines3 import DQN

    modelo = DQN(
        policy="CnnPolicy",               # Red convolucional para imágenes
        env=env,
        learning_rate=config["learning_rate"],
        buffer_size=config["buffer_size"],
        learning_starts=config["learning_starts"],
        batch_size=config["batch_size"],
        tau=config["tau"],                 # Factor de mezcla para actualización suave
        gamma=config["gamma"],
        train_freq=config["train_freq"],
        gradient_steps=config["gradient_steps"],
        target_update_interval=config["target_update_interval"],
        exploration_fraction=config["exploration_fraction"],
        exploration_initial_eps=config["exploration_initial_eps"],
        exploration_final_eps=config["exploration_final_eps"],
        optimize_memory_usage=False,       # Usar True si hay problemas de RAM
        verbose=1,
        tensorboard_log="logs/tensorboard/",
        seed=config["seed"],
    )
    return modelo


def main() -> None:
    """Función principal del script de entrenamiento."""
    # ----------------------------------------------------------------
    # 1. Parsear argumentos y cargar configuración
    # ----------------------------------------------------------------
    parser = construir_parser()
    args = parser.parse_args()

    # Cargar configuración base desde YAML
    config = cargar_config(args.config)

    # Los argumentos CLI tienen prioridad sobre el YAML
    # Solo sobrescribir si el argumento fue explícitamente provisto
    mapeo_args = {
        "env_id": args.env_id,
        "seed": args.seed,
        "total_timesteps": args.total_timesteps,
        "learning_rate": args.learning_rate,
        "buffer_size": args.buffer_size,
        "batch_size": args.batch_size,
        "gamma": args.gamma,
        "train_freq": args.train_freq,
        "target_update_interval": args.target_update_interval,
        "exploration_fraction": args.exploration_fraction,
        "exploration_final_eps": args.exploration_final_eps,
        "learning_starts": args.learning_starts,
        "checkpoint_freq": args.checkpoint_freq,
        "eval_freq": args.eval_freq,
        "eval_episodes": args.eval_episodes,
        "wandb_project": args.wandb_project,
        "run_name": args.run_name,
        "debug_render": args.debug_render if args.debug_render else None,
    }

    for clave, valor in mapeo_args.items():
        if valor is not None:
            config[clave] = valor

    # ----------------------------------------------------------------
    # 2. Crear directorios necesarios
    # ----------------------------------------------------------------
    crear_directorios(["models", "checkpoints", "logs/tensorboard", "videos"])

    # ----------------------------------------------------------------
    # 3. Configurar semillas para reproducibilidad
    # ----------------------------------------------------------------
    fijar_semillas(config["seed"])

    # ----------------------------------------------------------------
    # 4. Mostrar información del experimento
    # ----------------------------------------------------------------
    imprimir_conceptos_rl()
    imprimir_resumen_config(config)

    if not args.no_wandb:
        instrucciones_wandb()

    # ----------------------------------------------------------------
    # 5. Configurar renderizado
    # ----------------------------------------------------------------
    render_mode = None
    if config.get("debug_render", False):
        # Activar renderizado: requiere pantalla disponible
        os.environ.pop("SDL_VIDEODRIVER", None)
        render_mode = "human"
        print("[DEBUG] Renderizado activado. El entrenamiento será más lento.")
    else:
        # Asegurar modo headless para máximo rendimiento
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        os.environ["SDL_AUDIODRIVER"] = "dummy"
        print("[INFO] Renderizado desactivado. Usa --debug-render para activarlo.")

    # ----------------------------------------------------------------
    # 6. Crear entorno de entrenamiento
    # ----------------------------------------------------------------
    print(f"\n[INFO] Creando entorno: {config['env_id']}")
    env = make_atari_env(
        env_id=config["env_id"],
        seed=config["seed"],
        render_mode=render_mode,
        n_envs=config.get("n_envs", 1),
    )

    # Entorno de evaluación (siempre sin renderizado)
    print("[INFO] Creando entorno de evaluación...")
    env_eval = make_atari_env(
        env_id=config["env_id"],
        seed=config["seed"] + 100,  # Semilla diferente para evaluación
        render_mode=None,
        n_envs=1,
    )

    # ----------------------------------------------------------------
    # 7. Inicializar W&B
    # ----------------------------------------------------------------
    corrida_wandb = None
    if not args.no_wandb:
        corrida_wandb = inicializar_wandb(
            proyecto=config["wandb_project"],
            nombre_corrida=config["run_name"],
            config=config,
        )

    # ----------------------------------------------------------------
    # 8. Construir o cargar el modelo
    # ----------------------------------------------------------------
    from stable_baselines3 import DQN
    from stable_baselines3.common.callbacks import (
        CheckpointCallback,
        EvalCallback,
        CallbackList,
    )

    if args.resume_from:
        # Reanudar desde checkpoint existente
        ruta_checkpoint = args.resume_from
        if not Path(ruta_checkpoint).exists():
            print(f"[ERROR] No se encontró el checkpoint: {ruta_checkpoint}")
            sys.exit(1)

        print(f"\n[INFO] Reanudando entrenamiento desde: {ruta_checkpoint}")
        modelo = DQN.load(ruta_checkpoint, env=env, verbose=1)
        # Ajustar timesteps restantes
        timesteps_restantes = max(
            0,
            config["total_timesteps"] - modelo.num_timesteps,
        )
        print(f"[INFO] Timesteps ya completados: {modelo.num_timesteps:,}")
        print(f"[INFO] Timesteps restantes: {timesteps_restantes:,}")
    else:
        # Crear modelo nuevo desde cero
        print("\n[INFO] Creando modelo DQN desde cero...")
        modelo = construir_modelo_dqn(config, env)
        timesteps_restantes = config["total_timesteps"]

    print(f"[INFO] Política: {type(modelo.policy).__name__}")
    print(f"[INFO] Dispositivo: {modelo.device}")

    # ----------------------------------------------------------------
    # 9. Configurar callbacks
    # ----------------------------------------------------------------
    lista_callbacks = []

    # Checkpoint periódico: guarda el modelo en checkpoints/
    checkpoint_cb = CheckpointCallback(
        save_freq=config["checkpoint_freq"],
        save_path="checkpoints/",
        name_prefix="assault_checkpoint",
        save_replay_buffer=False,   # True consume mucho espacio
        verbose=1,
    )
    lista_callbacks.append(checkpoint_cb)

    # Evaluación periódica: evalúa y guarda el mejor modelo
    eval_cb = EvalCallback(
        eval_env=env_eval,
        best_model_save_path="models/",
        log_path="logs/",
        eval_freq=config["eval_freq"],
        n_eval_episodes=config["eval_episodes"],
        deterministic=True,
        render=False,
        verbose=1,
    )
    lista_callbacks.append(eval_cb)

    # Métricas adicionales para W&B
    metricas_cb = WandbMetricsCallback(verbose=0)
    lista_callbacks.append(metricas_cb)

    # Progreso en consola
    progreso_cb = ProgressCallback(
        total_timesteps=config["total_timesteps"],
        log_interval=10000,
    )
    lista_callbacks.append(progreso_cb)

    # Callback de W&B (si está disponible)
    if corrida_wandb is not None:
        wandb_cb = crear_wandb_callback(corrida_wandb)
        if wandb_cb is not None:
            lista_callbacks.append(wandb_cb)

    # Combinar todos los callbacks
    todos_callbacks = CallbackList(lista_callbacks)

    # ----------------------------------------------------------------
    # 10. Entrenar el agente
    # ----------------------------------------------------------------
    print(f"\n[INFO] Iniciando entrenamiento por {timesteps_restantes:,} pasos...")
    print("[INFO] Presiona Ctrl+C para detener el entrenamiento.\n")

    try:
        modelo.learn(
            total_timesteps=timesteps_restantes,
            callback=todos_callbacks,
            reset_num_timesteps=not bool(args.resume_from),
            tb_log_name="DQN_Assault",
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\n[INFO] Entrenamiento interrumpido por el usuario.")
    except Exception as e:
        print(f"\n[ERROR] Error durante el entrenamiento: {e}")
        raise
    finally:
        # ----------------------------------------------------------------
        # 11. Guardar modelo final y limpiar
        # ----------------------------------------------------------------
        ruta_final = "models/final_model.zip"
        modelo.save(ruta_final)
        print(f"\n[OK] Modelo final guardado en: {ruta_final}")

        # Cerrar entornos
        env.close()
        env_eval.close()

        # Finalizar W&B
        finalizar_wandb()

    print("\n[OK] Entrenamiento completado.")
    print("Para ver la demostración: python demo.py --model-path models/best_model.zip")


if __name__ == "__main__":
    main()
