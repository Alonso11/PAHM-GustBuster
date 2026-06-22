# Reporte de Análisis: Etapa 0 (Inducción a RL Realizada)

Este archivo documenta la finalización de la **Etapa 0** del Proyecto 2 (*Inducción al aprendizaje reforzado*). En esta etapa se implementó y experimentó con un agente basado en Deep Q-Networks (DQN) entrenando sobre el juego de Atari **`ALE/Boxing-v5`** usando la biblioteca *Stable-Baselines3* y registrando telemetría en *Weights & Biases*.

---

## 🚀 Guía de Ejecución Rápida

Para reproducir los resultados o visualizar las diferentes políticas del agente en tiempo real, colócate en la carpeta del módulo:
```bash
cd Etapa0_Fabian/fabian_boxing
```

### 1. Sistema de Demostración (Análisis Cualitativo)
Ejecuta el agente en modo determinista (explotando al máximo la política aprendida) con renderizado visual. La bandera `--slow` limita la visualización a ~50 FPS para permitir la observación humana:

* **Agente Óptimo Completamente Entrenado (1M pasos):**
  ```bash
  uv run python scripts/demo.py --model models/boxing_dqn_final --slow
  ```
* **Línea Base del Sweep (Inicio de coordinación, 20k pasos):**
  ```bash
  uv run python scripts/demo.py --model models/sweep-baseline_final --slow
  ```
* **Modelo Miope / Corto Plazo (Sin secuencias largas, $\gamma=0.70$):**
  ```bash
  uv run python scripts/demo.py --model models/sweep-gamma-0.70_final --slow
  ```
* **Modelo con Tasa de Aprendizaje Alta (Movimientos inestables/erráticos, $\eta=10^{-3}$):**
  ```bash
  uv run python scripts/demo.py --model models/sweep-lr-1e-3_final --slow
  ```
* **Modelo con Buffer Pequeño (Sesgo de correlación temporal, $|D|=1k$):**
  ```bash
  uv run python scripts/demo.py --model models/sweep-tiny-buffer_final --slow
  ```
* **Modelo con Lote Pequeño (Actualizaciones con alto ruido en gradiente, $|B|=4$):**
  ```bash
  uv run python scripts/demo.py --model models/sweep-tiny-batch_final --slow
  ```

### 2. Sistema de Entrenamiento
Si deseas lanzar un nuevo entrenamiento, puedes usar los valores por defecto (establecidos en `train.py`) o configurar tus propios hiperparámetros desde la consola:
```bash
uv run python scripts/train.py --steps 20000 --lr 1e-4 --gamma 0.99 --run-name mi-corrida-prueba
```

---

## 📊 Matriz Comparativa de Resultados (Sweep Empírico)

Se ejecutaron 5 configuraciones distintas por **20,000 pasos** para contrastar la teoría del Aprendizaje por Refuerzo con la práctica. Los logs completos y gráficas interactivas están en el proyecto:
* **W&B Project**: [boxing-dqn en Weights & Biases](https://wandb.ai/fabi-goque-tec/boxing-dqn)

| Corrida | Tasa Aprendizaje ($\eta$) | Descuento ($\gamma$) | Buffer ($|D|$) | Lote ($|B|$) | Enlace W&B | Diagnóstico Cuantitativo y Cualitativo |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`sweep-baseline`** | `1e-4` | `0.99` | `100k` | `32` | [W&B Run](https://wandb.ai/fabi-goque-tec/boxing-dqn/runs/gvg67yey) | **Línea base estable**. Pérdida acotada, decaimiento regular de exploración. El agente comienza a acercarse coherentemente al oponente. |
| **`sweep-gamma-0.70`** | `1e-4` | `0.70` | `100k` | `32` | [W&B Run](https://wandb.ai/fabi-goque-tec/boxing-dqn/runs/sd8mrv6a) | **Miopía**. El valor objetivo decae rápido, resultando en pérdidas artificialmente bajas. El agente no encadena golpes ni acorrrala. |
| **`sweep-lr-1e-3`** | `1e-3` | `0.99` | `100k` | `32` | [W&B Run](https://wandb.ai/fabi-goque-tec/boxing-dqn/runs/cj8h8pz5) | **Actualización agresiva**. Mayor ruido y picos de pérdida. Riesgo de divergencia y oscilaciones cíclicas de rendimiento. |
| **`sweep-tiny-buffer`** | `1e-4` | `0.99` | `1k` | `32` | [W&B Run](https://wandb.ai/fabi-goque-tec/boxing-dqn/runs/axurnkdb) | **Correlación temporal**. Los mini-batches contienen datos sucesivos muy parecidos. La pérdida fluctúa de forma inestable. El agente se estanca en esquinas. |
| **`sweep-tiny-batch`** | `1e-4` | `0.99` | `100k` | `4` | [W&B Run](https://wandb.ai/fabi-goque-tec/boxing-dqn/runs/15watxq8) | **Gradientes ruidosos**. Muestrear 4 transiciones genera varianza enorme y curvas de pérdida (`train/loss`) muy ruidosas. Movimientos entrecortados. |

---

## 🧠 Glosario de Conceptos Clave Evaluados

1. **Política ($\pi$)**: El mapeo del estado visual preprocesado de $84\times84\times4$ (fotogramas apilados para capturar la velocidad de los boxeadores) a las acciones posibles. En este proyecto, se implementa mediante la red neuronal convolucional `CnnPolicy`.
2. **Retorno Descontado ($G_t$)**: La recompensa acumulada a largo plazo descontada por $\gamma$. Con $\gamma = 0.99$, el horizonte efectivo de planificación es de $\approx 100$ pasos (unos 8 segundos de juego), lo que permite al agente aprender secuencias complejas.
3. **Replay Buffer**: Memoria histórica que almacena las transiciones del juego. Al muestrear lotes uniformes y aleatorios, se rompe la correlación temporal de los fotogramas consecutivos y se estabiliza matemáticamente el gradiente del optimizador Adam.
4. **Compromiso Exploración-Explotación ($\epsilon$-greedy)**: Mecanismo que obliga al agente a tomar acciones aleatorias (probabilidad $\epsilon$) para descubrir nuevas dinámicas de juego, decayendo linealmente hasta un $5\%$ para garantizar que el agente siga adaptándose.

---

## 🔬 Relación de cara a la Etapa 3 (Control Robusto del Péndulo)

Los conceptos derivados de esta inducción se aplicarán en la etapa de control robusto del Péndulo Amortiguado con Hélice (PAHM):
* **Observación**: En lugar de píxeles, el estado de PAHM es el vector continuo $[\theta, \dot{\theta}]$ más las estimaciones del viento latente.
* **Recompensa**: Deberás diseñar analíticamente la función de costo (ej. penalizar el error cuadrático del ángulo con respecto a la referencia y la amplitud del control $u^2$).
* **Redes**: Se cambiará `CnnPolicy` por `MlpPolicy` (Perceptrón Multicapa) al tratarse de variables de estado continuas en vez de imágenes.
