"""
evaluate.py
===========
Script de evaluación cuantitativa del agente entrenado.

Ejecuta múltiples episodios sin aprendizaje y calcula estadísticas:
  - Recompensa media y desviación estándar
  - Recompensa mínima y máxima
  - Longitud media de episodios

Los resultados se guardan en logs/evaluation_results.json.

Uso:
    python evaluate.py --model-path models/best_model.zip --episodes 20
    python evaluate.py --model-path models/best_model.zip --episodes 50 --seed 100

IMPORTANTE: Este script NO realiza aprendizaje adicional.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

# Modo headless: sin pantalla para máximo rendimiento
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

sys.path.insert(0, str(Path(__file__).parent))

from src.utils import crear_directorios, fijar_semillas, guardar_json


def construir_parser() -> argparse.ArgumentParser:
    """Construye el parser de argumentos."""
    parser = argparse.ArgumentParser(
        description="Evaluación cuantitativa del agente DQN en Atari Assault",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model-path", type=str, required=True,
        help="Ruta al modelo entrenado (.zip)",
    )
    parser.add_argument(
        "--env-id", type=str, default="ALE/Assault-v5",
        help="Identificador del entorno",
    )
    parser.add_argument(
        "--episodes", type=int, default=20,
        help="Número de episodios de evaluación",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Semilla para reproducibilidad",
    )
    parser.add_argument(
        "--output", type=str, default="logs/evaluation_results.json",
        help="Ruta para guardar resultados en JSON",
    )
    parser.add_argument(
        "--render", action="store_true",
        help="Activar renderizado visual (lento)",
    )
    return parser


def main() -> None:
    """Función principal de evaluación."""
    parser = construir_parser()
    args = parser.parse_args()

    # ----------------------------------------------------------------
    # 1. Preparar entorno
    # ----------------------------------------------------------------
    crear_directorios(["logs"])
    fijar_semillas(args.seed)

    ruta_modelo = Path(args.model_path)
    if not ruta_modelo.exists():
        print(f"[ERROR] No se encontró el modelo: {ruta_modelo}")
        sys.exit(1)

    print(f"\n{'=' * 55}")
    print("  EVALUACIÓN - Agente DQN en Atari Assault")
    print(f"{'=' * 55}")
    print(f"  Modelo    : {ruta_modelo}")
    print(f"  Entorno   : {args.env_id}")
    print(f"  Episodios : {args.episodes}")
    print(f"  Semilla   : {args.seed}")
    print(f"{'=' * 55}\n")

    # ----------------------------------------------------------------
    # 2. Cargar modelo
    # ----------------------------------------------------------------
    print("[INFO] Cargando modelo...")
    try:
        from stable_baselines3 import DQN
        modelo = DQN.load(str(ruta_modelo), verbose=0)
        print(f"[OK] Modelo cargado. Dispositivo: {modelo.device}")
    except Exception as e:
        print(f"[ERROR] No se pudo cargar el modelo: {e}")
        sys.exit(1)

    # ----------------------------------------------------------------
    # 3. Crear entorno de evaluación
    # ----------------------------------------------------------------
    render_mode = "human" if args.render else None
    if args.render:
        os.environ.pop("SDL_VIDEODRIVER", None)

    from src.envs import make_atari_env
    env = make_atari_env(
        env_id=args.env_id,
        seed=args.seed,
        render_mode=render_mode,
        n_envs=1,
    )

    # ----------------------------------------------------------------
    # 4. Ejecutar episodios de evaluación
    # ----------------------------------------------------------------
    recompensas = []
    longitudes = []
    inicio_total = time.time()

    print(f"[INFO] Evaluando {args.episodes} episodios...\n")

    for ep in range(1, args.episodes + 1):
        obs = env.reset()
        recompensa_ep = 0.0
        n_pasos = 0
        terminado = False

        while not terminado:
            # Sin aprendizaje: solo inferencia determinista
            accion, _ = modelo.predict(obs, deterministic=True)
            obs, recompensa, done_vec, _ = env.step(accion)
            recompensa_ep += float(recompensa[0])
            n_pasos += 1
            terminado = bool(done_vec[0])

        recompensas.append(recompensa_ep)
        longitudes.append(n_pasos)

        # Progreso cada 5 episodios
        if ep % 5 == 0 or ep == args.episodes:
            media_actual = np.mean(recompensas)
            print(
                f"  Episodio {ep:>3}/{args.episodes} | "
                f"Recompensa: {recompensa_ep:>7.1f} | "
                f"Media hasta ahora: {media_actual:>7.1f} | "
                f"Pasos: {n_pasos}"
            )

    env.close()
    duracion_total = time.time() - inicio_total

    # ----------------------------------------------------------------
    # 5. Calcular estadísticas
    # ----------------------------------------------------------------
    recompensas_arr = np.array(recompensas)
    longitudes_arr = np.array(longitudes)

    resultados = {
        "modelo": str(ruta_modelo),
        "entorno": args.env_id,
        "n_episodios": args.episodes,
        "semilla": args.seed,
        "recompensa_media": float(np.mean(recompensas_arr)),
        "recompensa_std": float(np.std(recompensas_arr)),
        "recompensa_minima": float(np.min(recompensas_arr)),
        "recompensa_maxima": float(np.max(recompensas_arr)),
        "longitud_media_episodio": float(np.mean(longitudes_arr)),
        "longitud_std_episodio": float(np.std(longitudes_arr)),
        "duracion_total_segundos": duracion_total,
        "recompensas_por_episodio": recompensas,
    }

    # ----------------------------------------------------------------
    # 6. Mostrar y guardar resultados
    # ----------------------------------------------------------------
    print(f"\n{'=' * 55}")
    print("  RESULTADOS DE EVALUACIÓN")
    print(f"{'=' * 55}")
    print(f"  Episodios evaluados : {args.episodes}")
    print(f"  Recompensa media    : {resultados['recompensa_media']:.2f} ± {resultados['recompensa_std']:.2f}")
    print(f"  Recompensa máxima   : {resultados['recompensa_maxima']:.2f}")
    print(f"  Recompensa mínima   : {resultados['recompensa_minima']:.2f}")
    print(f"  Longitud media ep.  : {resultados['longitud_media_episodio']:.0f} pasos")
    print(f"  Duración total      : {duracion_total:.1f} segundos")
    print(f"{'=' * 55}\n")

    guardar_json(resultados, args.output)

    print("[OK] Evaluación completada.")


if __name__ == "__main__":
    main()
