# Etapa 0 — DQN para AirRaid (Atari)
## EL5857 Aprendizaje Automático, TEC, I Semestre 2026

### Descripción

Agente **Double DQN** entrenado para jugar **AirRaid** del catálogo de Atari/Gymnasium.
AirRaid es un juego de defensa aérea donde el jugador controla un cañón en la base
de la pantalla y debe derribar aviones enemigos que descienden desde arriba.

---

### Estructura de archivos

```
stage0_airraid/
├── config.json        # Hiperparámetros y configuración centralizada (NFR-1)
├── train_dqn.py       # Script de entrenamiento headless
├── demo_dqn.py        # Script de demostración (carga checkpoint, no aprende)
├── test_dqn.py        # Pruebas unitarias con pytest (NFR-6)
├── AI_AUDIT.md        # Auditoría de uso de IA (CON-4)
├── checkpoints/       # Directorio auto-creado durante entrenamiento
└── README.md          # Este archivo
```

---

### Instalación de dependencias

```bash
pip install gymnasium[atari,accept-rom-license] torch wandb pytest
# Si falla la ROM de Atari:
pip install ale-py
python -m ale_py.roms  # instala las ROMs
```

---

### Uso

#### Entrenamiento (headless, sin renderizado)

```bash
python train_dqn.py --config config.json
```

#### Entrenamiento con renderizado visual (modo debug)

```bash
python train_dqn.py --config config.json --debug
```

#### Reanudar desde checkpoint

```bash
python train_dqn.py --config config.json --resume checkpoints/ckpt_00500000.pt
```

#### Demostración con modelo entrenado

```bash
python demo_dqn.py --checkpoint checkpoints/ckpt_02000000.pt --episodes 5
```

#### Ejecutar pruebas unitarias

```bash
pytest test_dqn.py -v
```

---

### Hiperparámetros recomendados para explorar primero

| Hiperparámetro | Valor por defecto | Por qué explorarlo |
|---|---|---|
| `learning_rate` | `1e-4` | El LR más sensible; probar `5e-5` y `5e-4` |
| `epsilon_decay_steps` | `500000` | Si decae muy rápido → explotación prematura |
| `batch_size` | `32` | `64` puede mejorar gradientes con GPU |
| `target_update_freq` | `1000` | Valores más altos = targets más estables |
| `gamma` | `0.99` | Probar `0.95` si el agente ignora recompensas lejanas |

**Orden sugerido de exploración:**
1. Primero ajustar `learning_rate` (impacto mayor en convergencia).
2. Luego `epsilon_decay_steps` (balance exploración/explotación).
3. Finalmente `target_update_freq` si hay inestabilidad.

---

### W&B Dashboard

Cada ejecución registra automáticamente en Weights & Biases:
- `episode/reward` — recompensa acumulada por episodio
- `episode/length` — duración del episodio en pasos
- `episode/epsilon` — valor de epsilon al final del episodio
- `step/loss` — pérdida Huber promedio (últimos 100 pasos)
- `step/epsilon` — decaimiento de epsilon
- `step/buffer_size` — tamaño actual del replay buffer
- `step/steps_per_sec` — velocidad de entrenamiento

---

### Hardware y tiempos estimados (NFR-7)

| Hardware | Tiempo estimado (2M pasos) |
|---|---|
| CPU (i7) | ~12-20 horas |
| GPU T4 (Colab) | ~3-5 horas |
| GPU A100 (Colab Pro) | ~1-2 horas |

Se recomienda usar **Google Colab** con GPU T4 o superior.
