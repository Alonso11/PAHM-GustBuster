"""
src/utils.py
============
Funciones utilitarias para el proyecto RL Atari Assault.

Incluye:
  - Carga y fusión de configuración YAML + argumentos CLI
  - Creación automática de directorios
  - Configuración de semillas para reproducibilidad
  - Formateo de resultados
"""

from __future__ import annotations

import os
import json
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml


def cargar_config(ruta_yaml: str = "config.yaml") -> Dict[str, Any]:
    """
    Carga la configuración desde un archivo YAML.

    Parámetros
    ----------
    ruta_yaml : str
        Ruta al archivo de configuración.

    Retorna
    -------
    dict con todos los parámetros de configuración.
    """
    ruta = Path(ruta_yaml)
    if not ruta.exists():
        print(f"[ADVERTENCIA] No se encontró '{ruta_yaml}'. Usando valores por defecto.")
        return {}

    with open(ruta, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    return config


def fusionar_config_con_args(config: Dict[str, Any], args: object) -> Dict[str, Any]:
    """
    Fusiona la configuración YAML con los argumentos de línea de comandos.
    Los argumentos CLI tienen prioridad sobre el YAML.

    Parámetros
    ----------
    config : dict
        Configuración cargada del YAML.
    args : argparse.Namespace
        Argumentos de línea de comandos.

    Retorna
    -------
    dict con la configuración final fusionada.
    """
    args_dict = vars(args)
    config_final = config.copy()

    for clave, valor in args_dict.items():
        # Solo sobrescribir si el argumento fue explícitamente proporcionado
        # (distinto de None o diferente del valor YAML)
        if valor is not None:
            config_final[clave] = valor

    return config_final


def crear_directorios(rutas: list[str]) -> None:
    """
    Crea los directorios necesarios si no existen.

    Parámetros
    ----------
    rutas : list[str]
        Lista de rutas de directorios a crear.
    """
    for ruta in rutas:
        Path(ruta).mkdir(parents=True, exist_ok=True)


def fijar_semillas(seed: int) -> None:
    """
    Fija las semillas de todos los generadores pseudoaleatorios
    para garantizar reproducibilidad.

    Parámetros
    ----------
    seed : int
        Semilla a usar en Python, NumPy y (si está disponible) PyTorch.

    Nota: En RL la reproducibilidad exacta no siempre es posible debido
    a operaciones no deterministas en GPU, pero fijar semillas minimiza
    la varianza entre corridas.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def guardar_json(datos: Dict[str, Any], ruta: str) -> None:
    """
    Guarda un diccionario como archivo JSON con formato legible.

    Parámetros
    ----------
    datos : dict
        Datos a guardar.
    ruta : str
        Ruta del archivo de salida.
    """
    ruta_path = Path(ruta)
    ruta_path.parent.mkdir(parents=True, exist_ok=True)

    with open(ruta_path, "w", encoding="utf-8") as f:
        json.dump(datos, f, indent=2, ensure_ascii=False, default=str)

    print(f"[OK] Resultados guardados en: {ruta}")


def imprimir_resumen_config(config: Dict[str, Any]) -> None:
    """
    Imprime un resumen legible de la configuración de entrenamiento.

    Parámetros
    ----------
    config : dict
        Configuración del experimento.
    """
    print("\n" + "=" * 60)
    print("  CONFIGURACIÓN DEL EXPERIMENTO - RL Atari Assault")
    print("=" * 60)
    print(f"  Entorno          : {config.get('env_id', 'N/A')}")
    print(f"  Algoritmo        : {config.get('algo', 'N/A').upper()}")
    print(f"  Total timesteps  : {config.get('total_timesteps', 'N/A'):,}")
    print(f"  Semilla          : {config.get('seed', 'N/A')}")
    print(f"  Learning rate    : {config.get('learning_rate', 'N/A')}")
    print(f"  Buffer size      : {config.get('buffer_size', 'N/A'):,}")
    print(f"  Batch size       : {config.get('batch_size', 'N/A')}")
    print(f"  Gamma (descuento): {config.get('gamma', 'N/A')}")
    print(f"  Epsilon inicial  : {config.get('exploration_initial_eps', 'N/A')}")
    print(f"  Epsilon final    : {config.get('exploration_final_eps', 'N/A')}")
    print(f"  Proyecto W&B     : {config.get('wandb_project', 'N/A')}")
    print(f"  Nombre corrida   : {config.get('run_name', 'N/A')}")
    print("=" * 60 + "\n")


def imprimir_conceptos_rl() -> None:
    """
    Imprime una explicación de los conceptos RL aplicados en Assault.
    Útil como recordatorio educativo al iniciar el entrenamiento.
    """
    print("\n" + "=" * 60)
    print("  CONCEPTOS RL EN ASSAULT")
    print("=" * 60)
    print("  AGENTE      → El vehículo controlado por el modelo DQN")
    print("  ENTORNO     → El videojuego Assault (Gymnasium/ALE)")
    print("  OBSERVACIÓN → Imagen del juego 84x84 px, 4 frames apilados")
    print("  ACCIÓN      → Una de 7 acciones: NOOP, FIRE, UP, RIGHT,")
    print("                LEFT, RIGHTFIRE, LEFTFIRE")
    print("  RECOMPENSA  → Puntos al destruir enemigos / sobrevivir")
    print("  POLÍTICA    → Red CNN que mapea observación → acción")
    print("  FUNCIÓN Q   → Valor esperado de (estado, acción)")
    print("  REPLAY BUF  → Memoria de experiencias pasadas (s,a,r,s')")
    print("  TARGET NET  → Red auxiliar para estabilizar el aprendizaje")
    print("  EXPLORACIÓN → Epsilon: probabilidad de acción aleatoria")
    print("=" * 60 + "\n")
