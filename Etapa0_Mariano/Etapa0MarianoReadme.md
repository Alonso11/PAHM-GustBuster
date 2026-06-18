# Etapa 0 – Inducción al Aprendizaje Reforzado
### Mariano Mora | Proyecto 2 AA | TEC Costa Rica

---

## 1. ¿Qué hace el script?

`freeway_dqn.py` implementa un agente de aprendizaje reforzado basado en **Deep Q-Network (DQN)** que aprende a jugar el juego de Atari **Freeway** usando la biblioteca Stable Baselines 3 (SB3). El juego consiste en cruzar un pollo a través de una carretera con tráfico — la recompensa es la cantidad de cruces exitosos por episodio.

El script tiene tres modos de operación:

**Modo `sweep`** — Ejecuta un barrido bayesiano de hiperparámetros usando Weights & Biases. Entrena múltiples agentes con combinaciones distintas de hiperparámetros (`learning_rate`, `batch_size`, `gamma`, `exploration_fraction`, `target_update_interval`) y registra las métricas de cada run para identificar la combinación óptima antes de comprometer tiempo en un entrenamiento completo.

**Modo `train`** — Entrena al agente con los hiperparámetros definidos en `BASE_HYPERPARAMS` por la cantidad de timesteps indicada. Durante el entrenamiento se registran en W&B las curvas de recompensa por episodio (`reward/ep_reward_mean`, `reward/ep_reward_min`, `reward/ep_reward_max`), la pérdida TD (`loss/td_loss`), los valores Q medios y el epsilon de exploración. Se guardan checkpoints cada 50,000 timesteps y el modelo final en `./models/dqn_freeway_final`.

**Modo `demo`** — Carga el modelo entrenado y lo ejecuta en tiempo real con una ventana gráfica, sin aprendizaje adicional. El agente juega de forma determinista usando la política aprendida.

El script respeta los principios SOLID: cada clase tiene una única responsabilidad (`Config` para constantes, `WNBNamingService` para nomenclatura, `WandbMetricsCallback` para recompensas, `WandbLossCallback` para pérdida, `AgentManager` para el ciclo de vida del agente). Los runs y sweeps siguen nomenclatura secuencial estricta (`Run 01`, `Run 02`, `Sweep 01`, etc.) dentro del proyecto W&B `"Etapa 0 Proyecto 2 AA Mariano Mora"`.

---

## 2. Dependencias

### Python
Se recomienda Python 3.10 o superior.

### Librerías principales

```bash
pip install stable-baselines3[extra]
pip install gymnasium[atari]
pip install ale-py
pip install wandb
pip install numpy
pip install pygame
```

### AutoROM (necesario para los juegos de Atari)

```bash
pip install autorom
AutoROM --accept-license
```

### Verificar CUDA (opcional pero recomendado)
El script corre automáticamente en GPU si PyTorch detecta CUDA disponible. Para verificar:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

---

## 3. Comandos de terminal

### Sweep de hiperparámetros

Sweep de prueba rápida (1 run, 50,000 timesteps):
```bash
python freeway_dqn.py --mode sweep --sweep_runs 1 --sweep_timesteps 50000
```

Sweep recomendado antes del entrenamiento completo (25 runs, 100,000 timesteps por run, ~2.5 horas):
```bash
python freeway_dqn.py --mode sweep --sweep_runs 25 --sweep_timesteps 100000
```

Sweep en background para no depender de la terminal:
```bash
nohup python freeway_dqn.py --mode sweep --sweep_runs 25 --sweep_timesteps 100000 > sweep.log 2>&1 &
```

Sweep en modo offline (sube todo al terminar, útil con conexión inestable):
```bash
WANDB_MODE=offline python freeway_dqn.py --mode sweep --sweep_runs 25 --sweep_timesteps 100000
wandb sync ./wandb/
```

### Entrenamiento completo

Entrenamiento estándar (1,000,000 timesteps, ~1 hora en GPU):
```bash
python freeway_dqn.py --mode train --timesteps 1000000
```

Entrenamiento extendido (3,000,000 timesteps, ~3 horas en GPU):
```bash
python freeway_dqn.py --mode train --timesteps 3000000
```

Entrenamiento en background:
```bash
nohup python freeway_dqn.py --mode train --timesteps 1000000 > train.log 2>&1 &
```

Monitorear progreso del log en tiempo real:
```bash
tail -f train.log
```

### Demo

```bash
python freeway_dqn.py --mode demo
```

Se abre una ventana gráfica con el agente jugando en tiempo real. Cerrar con `Ctrl+C`.

---

## 4. AI Audit

Esta sección documenta el uso de Claude (Anthropic) como asistente durante el desarrollo de la Etapa 0.

### Estrategias de prompteo utilizadas

**Contexto acumulativo** — Se inició la conversación subiendo el script base junto con la imagen del enunciado de la tarea. Esto permitió que el asistente entendiera simultáneamente el código existente y los requisitos académicos, evitando tener que explicar ambos por separado.

**Solicitudes con criterios de aceptación explícitos** — En lugar de pedir mejoras genéricas, las solicitudes incluían criterios concretos y verificables: *"que pase pylint con más de 8 de 10"*, *"que respete los principios SOLID"*, *"que registre curvas de pérdida y recompensa en W&B"*. Esto guió al asistente hacia soluciones que podían validarse objetivamente.

**Preguntas de verificación antes de aceptar cambios** — Antes de aplicar cambios al código, se cuestionó si las métricas realmente se verían en el sweep o solo en el train. Esto llevó a descubrir que faltaba `sync_tensorboard=True` en el `wandb.init` del sweep y que la pérdida se leía en el momento equivocado.

**Separación entre preguntas conceptuales y técnicas** — Las dudas conceptuales (¿cuánto tiempo tarda?, ¿qué tan lejos llega DQN en Freeway?, ¿vale la pena entrenar 10M timesteps?) se hicieron por separado de las solicitudes de código, lo que permitió obtener respuestas más directas y contextualizadas.

### Estrategias de debugging

**Compartir capturas de pantalla del dashboard de W&B** — Se subieron imágenes de las curvas y el parallel coordinates directamente al chat para que el asistente interpretara los resultados. Esto fue más eficiente que describir los gráficos con texto y permitió validar que el entrenamiento estaba funcionando correctamente.

**Compartir errores de terminal directamente** — Los errores de red de W&B y el problema del demo pegado en `VecTransposeImage` se compartieron como capturas, lo que permitió diagnósticos precisos sin ambigüedad.

**Validación con pylint en el contenedor** — El asistente corrió pylint directamente contra el código en cada iteración, lo que garantizó que los cambios no introdujeran nuevos problemas y que el puntaje se mantuviera en 10/10 durante todo el proceso.

**Preguntas de seguimiento para entender el por qué** — Cuando algo no funcionaba como se esperaba (por ejemplo, la pérdida no aparecía en el sweep), se preguntó la causa raíz antes de pedir la corrección. Esto generó explicaciones que ayudaron a entender mejor la relación entre `sync_tensorboard`, el logger de SB3 y el timing del registro de métricas.
