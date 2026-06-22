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

Todos los hiperparámetros se leen desde `configs/boxing_dqn.json` (NFR-1: fuente única),
sobreescribibles por CLI:

```bash
uv run python Etapa0_Fabian/fabian_boxing/scripts/train.py --steps 1000000 --run-name boxing-dqn-1M
```

Soporta `--config <path>` para usar un config distinto, `--seed <int>` (NFR-4),
`--lr`, `--gamma`, `--buffer-size`, `--batch-size`, `--learning-starts`, `--resume`.

## Barrido de hiperparámetros (sweep)

El sweep empírico de 5 configuraciones está formalizado en `configs/sweep_configs.json`
y se ejecuta con:

```bash
cd Etapa0_Fabian/fabian_boxing
uv run python scripts/sweep.py
uv run python scripts/sweep.py --timesteps 20000 --seed 42
```

Cada configuración varía un solo hiperparámetro con `configs/sweep_configs.json`, corre
20 000 pasos, y se registra en W&B con `run_name` distintivo.

## Evaluación con telemetría (NFR-2)

Para registrar la **curva de recompensa por episodio** del modelo versionado en W&B
(separado del entrenamiento, headless, FR-19):

```bash
cd Etapa0_Fabian/fabian_boxing
uv run python scripts/eval_to_wandb.py --episodes 20 --run-name boxing-eval-final
```

Resultado del modelo entregado (`boxing_dqn_final.zip`, 1M pasos): **recompensa media
+25.85, win rate 20/20**. Run público:
https://wandb.ai/fabi-goque-tec/boxing-dqn/runs/jab1hchf

## Pruebas unitarias (NFR-6)

```bash
cd Etapa0_Fabian/fabian_boxing
uv run pytest tests/ -v
```

8 tests cubren: validez y claves del config, semilla entera, shape de observación
`(84, 84, 4)`, carga del modelo, acción válida y reproducibilidad de la política
determinista. Ver `tests/README.md`.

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

Curvas y telemetría completas (entrenamiento): https://wandb.ai/fabi-goque-tec/boxing-dqn
Curva de recompensa de evaluación del modelo final: https://wandb.ai/fabi-goque-tec/boxing-dqn/runs/jab1hchf
