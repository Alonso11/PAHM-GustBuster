# Stage 0 — Fabián Boxing DQN

Entrega individual de la Etapa 0 (inducción a RL) del Proyecto 2.

- **Juego:** ALE/Boxing-v5
- **Algoritmo:** DQN (Deep Q-Network)
- **Biblioteca:** Stable-Baselines3
- **Política:** `CnnPolicy` sobre observación `84x84x4` (escala de grises, 4 frames apilados)
- **Modelo seleccionado:** `boxing_dqn_final.zip` (1,000,000 pasos)

## Setup

Instalar las dependencias de Atari en el entorno del proyecto:

```bash
pip install "stable-baselines3[extra]" ale-py shimmy "autorom[accept-rom-license]" wandb
AutoROM --accept-license
```

## Modelos

El **modelo final** `boxing_dqn_final.zip` ya viene versionado en `models/`, así que la
demo corre sin descargar nada. Los modelos del **sweep** no están en el repo: bajarlos
de W&B a `models/` antes de usarlos (ver `models/README.md`).
Dashboard: https://wandb.ai/fabi-goque-tec/boxing-dqn

## Demo

Ejecuta la política aprendida en modo determinista con renderizado (`--slow` ≈ 50 FPS).

`--model` recibe la ruta **relativa al directorio actual, sin la extensión `.zip`**
(SB3 la agrega): `DQN.load()` no antepone `models/`.

```bash
# Agente óptimo (1M pasos) — desde la raíz del repo
uv run python Etapa0_Fabian/fabian_boxing/scripts/demo.py \
  --model Etapa0_Fabian/fabian_boxing/models/boxing_dqn_final --slow

# Equivalente, entrando a la carpeta del deliverable
cd Etapa0_Fabian/fabian_boxing
uv run python scripts/demo.py --model models/boxing_dqn_final --slow
```

Modelos del sweep (solo tras descargarlos de W&B a `models/`):

```bash
uv run python Etapa0_Fabian/fabian_boxing/scripts/demo.py \
  --model Etapa0_Fabian/fabian_boxing/models/sweep-baseline_final --slow
```

## Entrenar

Valores por defecto en `scripts/train.py` (ver `configs/boxing_dqn.json`),
sobreescribibles por CLI:

```bash
uv run python Etapa0_Fabian/fabian_boxing/scripts/train.py --steps 1000000 --lr 1e-4 --gamma 0.99 --run-name boxing-dqn-1M
```

## Resultados

Análisis completo (sweep empírico de 5 configuraciones, glosario de conceptos y
relación con la Etapa 3) en:

- `results/boxing_analysis.md`

### Sweep comparativo (20,000 pasos por configuración)

| Corrida | LR (η) | γ | Buffer | Lote | Diagnóstico |
|---|:---:|:---:|:---:|:---:|---|
| `sweep-baseline` | 1e-4 | 0.99 | 100k | 32 | Línea base estable; el agente se acerca coherentemente al oponente |
| `sweep-gamma-0.70` | 1e-4 | 0.70 | 100k | 32 | Miopía: no encadena golpes |
| `sweep-lr-1e-3` | 1e-3 | 0.99 | 100k | 32 | Actualización agresiva; picos de pérdida, riesgo de divergencia |
| `sweep-tiny-buffer` | 1e-4 | 0.99 | 1k | 32 | Correlación temporal; el agente se estanca en esquinas |
| `sweep-tiny-batch` | 1e-4 | 0.99 | 100k | 4 | Gradientes ruidosos; movimientos entrecortados |

Curvas y telemetría completas: https://wandb.ai/fabi-goque-tec/boxing-dqn
