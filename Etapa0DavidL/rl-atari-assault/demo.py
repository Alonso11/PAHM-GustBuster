"""
demo.py
=======
Sistema de demostración: carga un modelo ya entrenado y muestra
al agente jugando Assault en tiempo real.

IMPORTANTE:
  - Este script NO realiza aprendizaje adicional.
  - Solo carga la política entrenada y la ejecuta de forma determinista.
  - Usa model.predict(..., deterministic=True) para máximo rendimiento.

Uso:
    python demo.py --model-path models/best_model.zip
    python demo.py --model-path models/best_model.zip --episodes 5
    python demo.py --model-path checkpoints/assault_checkpoint_500000_steps.zip

Conceptos RL aplicados aquí:
  - La política aprendida decide la acción a partir de la observación.
  - deterministic=True → siempre elige la acción de mayor Q-valor.
  - deterministic=False → mantiene algo de estocasticidad.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path

# Activar renderizado real (requiere pantalla disponible)
os.environ.pop("SDL_VIDEODRIVER", None)
os.environ.pop("SDL_AUDIODRIVER", None)

sys.path.insert(0, str(Path(__file__).parent))

from src.utils import crear_directorios


# Mapa de acciones para mostrar nombres legibles
NOMBRES_ACCIONES = {
    0: "NOOP",
    1: "FIRE",
    2: "UP",
    3: "RIGHT",
    4: "LEFT",
    5: "RIGHTFIRE",
    6: "LEFTFIRE",
}


def construir_parser() -> argparse.ArgumentParser:
    """Construye el parser de argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Demostración del agente DQN entrenado en Atari Assault",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model-path", type=str, required=True,
        help="Ruta al modelo entrenado (.zip)",
    )
    parser.add_argument(
        "--env-id", type=str, default="ALE/Assault-v5",
        help="Identificador del entorno Gymnasium",
    )
    parser.add_argument(
        "--episodes", type=int, default=5,
        help="Número de episodios a demostrar",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Semilla para reproducibilidad",
    )
    parser.add_argument(
        "--deterministic", action="store_true", default=True,
        help="Usar política determinista (recomendado para demo)",
    )
    parser.add_argument(
        "--no-deterministic", dest="deterministic", action="store_false",
        help="Usar política estocástica",
    )
    return parser


def ejecutar_episodio(
    modelo: object,
    env: object,
    episodio: int,
    deterministic: bool = True,
) -> dict:
    """
    Ejecuta un episodio completo con el modelo cargado.

    No hay aprendizaje: solo se usa model.predict() para obtener
    la acción que la política considera óptima dado el estado actual.

    Parámetros
    ----------
    modelo : DQN
        Modelo ya entrenado.
    env : VecEnv
        Entorno de demostración con renderizado.
    episodio : int
        Número de episodio actual (para mostrar en consola).
    deterministic : bool
        Si True, siempre elige la acción de mayor Q-valor.

    Retorna
    -------
    dict con estadísticas del episodio.
    """
    observacion = env.reset()
    recompensa_total = 0.0
    n_pasos = 0
    conteo_acciones: Counter = Counter()
    inicio = time.time()
    terminado = False

    print(f"\n  [Episodio {episodio}] Iniciando...")

    while not terminado:
        # Selección de acción: la política decide qué hacer
        # deterministic=True → elige siempre la acción con mayor Q(s,a)
        # Esto es pura explotación: epsilon=0, sin exploración
        accion, _estado = modelo.predict(observacion, deterministic=deterministic)

        # Ejecutar la acción en el entorno
        observacion, recompensa, done_vec, info = env.step(accion)

        recompensa_total += float(recompensa[0])
        n_pasos += 1

        # Registrar qué acción se tomó
        accion_id = int(accion[0])
        conteo_acciones[accion_id] += 1

        terminado = bool(done_vec[0])

    duracion = time.time() - inicio

    # Calcular las 3 acciones más usadas
    top_acciones = conteo_acciones.most_common(3)

    return {
        "episodio": episodio,
        "recompensa_total": recompensa_total,
        "n_pasos": n_pasos,
        "duracion_segundos": duracion,
        "top_acciones": top_acciones,
    }


def imprimir_resultado_episodio(resultado: dict) -> None:
    """Imprime el resumen de un episodio de forma legible."""
    ep = resultado["episodio"]
    recompensa = resultado["recompensa_total"]
    pasos = resultado["n_pasos"]
    duracion = resultado["duracion_segundos"]
    top_acciones = resultado["top_acciones"]

    print(f"\n  {'─' * 50}")
    print(f"  Episodio {ep} completado:")
    print(f"    Recompensa total : {recompensa:.1f}")
    print(f"    Número de pasos  : {pasos}")
    print(f"    Duración         : {duracion:.1f} segundos")
    print(f"    Acciones top-3   :")
    for accion_id, conteo in top_acciones:
        nombre = NOMBRES_ACCIONES.get(accion_id, f"ACCION_{accion_id}")
        porcentaje = 100 * conteo / pasos
        print(f"      {nombre:>12}: {conteo:>5} veces ({porcentaje:.1f}%)")


def imprimir_resumen_final(resultados: list[dict]) -> None:
    """Imprime el resumen estadístico de todos los episodios."""
    import numpy as np

    recompensas = [r["recompensa_total"] for r in resultados]
    pasos = [r["n_pasos"] for r in resultados]

    print(f"\n{'=' * 55}")
    print(f"  RESUMEN DE DEMOSTRACIÓN ({len(resultados)} episodios)")
    print(f"{'=' * 55}")
    print(f"  Recompensa media : {np.mean(recompensas):.1f} ± {np.std(recompensas):.1f}")
    print(f"  Recompensa máx.  : {np.max(recompensas):.1f}")
    print(f"  Recompensa mín.  : {np.min(recompensas):.1f}")
    print(f"  Pasos medios     : {np.mean(pasos):.0f}")
    print(f"{'=' * 55}\n")


def main() -> None:
    """Función principal del script de demostración."""
    parser = construir_parser()
    args = parser.parse_args()

    # ----------------------------------------------------------------
    # 1. Verificar que el modelo existe
    # ----------------------------------------------------------------
    ruta_modelo = Path(args.model_path)
    if not ruta_modelo.exists():
        print(f"[ERROR] No se encontró el modelo en: {ruta_modelo}")
        print("Entrena primero: python train.py")
        sys.exit(1)

    print(f"\n{'=' * 55}")
    print("  DEMOSTRACIÓN - Agente DQN en Atari Assault")
    print(f"{'=' * 55}")
    print(f"  Modelo      : {ruta_modelo}")
    print(f"  Entorno     : {args.env_id}")
    print(f"  Episodios   : {args.episodes}")
    print(f"  Determinista: {args.deterministic}")
    print(f"{'=' * 55}\n")

    # ----------------------------------------------------------------
    # 2. Cargar el modelo entrenado
    # ----------------------------------------------------------------
    print("[INFO] Cargando modelo entrenado...")
    try:
        from stable_baselines3 import DQN
        modelo = DQN.load(str(ruta_modelo), verbose=0)
        print(f"[OK] Modelo cargado desde: {ruta_modelo}")
        print(f"[INFO] Dispositivo: {modelo.device}")
        print(f"[INFO] Política: {type(modelo.policy).__name__}")
    except Exception as e:
        print(f"[ERROR] No se pudo cargar el modelo: {e}")
        sys.exit(1)

    # ----------------------------------------------------------------
    # 3. Crear entorno con renderizado visual
    # ----------------------------------------------------------------
    print(f"\n[INFO] Iniciando entorno con renderizado visual...")
    print("[INFO] Se abrirá una ventana con el juego Assault.\n")

    from src.envs import make_demo_env

    try:
        env = make_demo_env(env_id=args.env_id, seed=args.seed)
    except Exception as e:
        print(f"[ERROR] No se pudo crear el entorno: {e}")
        sys.exit(1)

    # ----------------------------------------------------------------
    # 4. Ejecutar episodios de demostración
    # ----------------------------------------------------------------
    resultados = []

    try:
        for ep in range(1, args.episodes + 1):
            resultado = ejecutar_episodio(
                modelo=modelo,
                env=env,
                episodio=ep,
                deterministic=args.deterministic,
            )
            resultados.append(resultado)
            imprimir_resultado_episodio(resultado)

    except KeyboardInterrupt:
        print("\n[INFO] Demostración interrumpida por el usuario.")

    finally:
        env.close()

    # ----------------------------------------------------------------
    # 5. Mostrar resumen final
    # ----------------------------------------------------------------
    if resultados:
        imprimir_resumen_final(resultados)

    print("[OK] Demostración finalizada.")


if __name__ == "__main__":
    main()
