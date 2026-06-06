# 🎮 RL Atari Assault — Etapa 0: Inducción al Aprendizaje Reforzado

Proyecto individual para la **Etapa 0** del Proyecto 2 del curso EL 5857 Aprendizaje Automático (ITCR, I Semestre 2026). Implementa un agente **DQN (Deep Q-Learning)** que aprende a jugar el videojuego Atari **Assault** usando Gymnasium y Stable Baselines3, con registro de experimentos en **Weights & Biases (W&B)**.

---

## 1. Descripción del proyecto

Este proyecto entrena un agente de aprendizaje reforzado profundo que aprende a jugar **Assault** (`ALE/Assault-v5`) desde cero, usando únicamente la imagen del juego como observación. El objetivo es comprender experimentalmente los conceptos fundamentales de RL antes de abordar el problema de control continuo del PAHM en las etapas siguientes.

---

## 2. Objetivo académico

> Familiarizarse con los conceptos fundamentales del aprendizaje reforzado (política, función de valor, repositorio de experiencia, exploración-explotación) en un entorno visual y motivador.

---

## 3. Juego seleccionado: Assault

**Assault** fue seleccionado porque:
- Tiene espacio de acciones pequeño (7 acciones discretas) → ideal para DQN.
- Presenta un balance natural de exploración: disparar, moverse, sobrevivir.
- No está sobredocumentado (no es Pong, Breakout ni Space Invaders).
- El entrenamiento converge en un tiempo razonable (1–2 horas en GPU).

### ¿En qué consiste Assault?

El jugador controla un vehículo terrestre que se mueve lateralmente. Una nave nodriza sobrevuela la escena y despliega drones enemigos que atacan al jugador. El objetivo es destruir la mayor cantidad de enemigos posible mientras se esquivan sus disparos.

| Acción | Valor | Descripción |
|:---|:---:|:---|
| NOOP | 0 | No hace nada |
| FIRE | 1 | Dispara hacia arriba |
| UP | 2 | Mueve el vehículo hacia arriba |
| RIGHT | 3 | Mueve a la derecha |
| LEFT | 4 | Mueve a la izquierda |
| RIGHTFIRE | 5 | Mueve a la derecha y dispara |
| LEFTFIRE | 6 | Mueve a la izquierda y dispara |

---

## 4. Conceptos de Aprendizaje Reforzado aplicados

### 🤖 Agente
El vehículo controlado por la red neuronal DQN. En cada paso de tiempo, el agente recibe una observación (imagen del juego) y decide qué acción tomar.

### 🌍 Entorno
El videojuego Assault ejecutado dentro del emulador ALE (Arcade Learning Environment), encapsulado por Gymnasium. El entorno recibe la acción del agente y devuelve la siguiente observación y la recompensa.

### 👁️ Estado / Observación
La imagen actual del juego, preprocesada a 84×84 píxeles en escala de grises. Para que el agente pueda percibir movimiento (velocidad de los proyectiles, dirección de los enemigos), se **apilan los últimos 4 fotogramas**, formando una observación de forma `(4, 84, 84)`.

### 🎯 Acción
Una de las 7 acciones discretas disponibles. El agente selecciona la acción que maximiza el valor Q estimado: `argmax_a Q(s, a)`.

### 💰 Recompensa
Puntos obtenidos al destruir enemigos. La señal de recompensa es rara y esparsa: el agente puede pasar muchos pasos sin recibir ninguna recompensa, lo que hace el problema desafiante.

### 📋 Política (π)
La función que mapea observaciones a acciones: `π(s) → a`. En DQN, la política es implícita: se elige la acción con mayor valor Q. Formalmente: `π(s) = argmax_a Q(s, a; θ)`.

### 📊 Función Q
`Q(s, a)` estima el retorno esperado (suma de recompensas futuras descontadas) si se toma la acción `a` en el estado `s` y luego se sigue la política óptima. La red neuronal aprende a aproximar esta función usando la ecuación de Bellman:

```
Q(s, a) ← r + γ · max_a' Q(s', a'; θ⁻)
```

donde `θ⁻` son los pesos de la **red objetivo** (congelada temporalmente).

### 🗃️ Replay Buffer (Repositorio de Experiencia)
Una memoria que almacena transiciones pasadas `(s, a, r, s', done)`. En cada actualización, se muestrea un mini-batch **aleatorio** del buffer. Esto rompe la correlación temporal entre muestras consecutivas y hace el entrenamiento más estable.

### 🎯 Target Network (Red Objetivo)
Una copia "congelada" de la red Q que se actualiza periódicamente (cada `target_update_interval` pasos). Fijar los objetivos de aprendizaje temporalmente estabiliza el entrenamiento, evitando que la red persiga un objetivo que cambia en cada paso.

### 🔍 Exploración vs Explotación
El dilema central de RL: ¿el agente debe explorar acciones nuevas (y posiblemente descubrir mejores estrategias) o explotar lo que ya sabe (y obtener recompensa segura)?

**DQN usa ε-greedy**: con probabilidad ε elige una acción aleatoria (exploración); con probabilidad (1-ε) elige la acción con mayor Q-valor (explotación). Epsilon decae gradualmente durante el entrenamiento:

```
Inicio: ε = 1.0  → 100% aleatorio (exploración pura)
Final:  ε = 0.01 → 1% aleatorio (casi pura explotación)
```

---

## 5. Instalación paso a paso

### Requisitos previos
- Python 3.10 o superior
- pip actualizado
- (Recomendado) GPU NVIDIA con CUDA para entrenamiento más rápido

```bash
# 1. Clonar o descargar el proyecto
cd rl-atari-assault

# 2. Crear entorno virtual
python -m venv .venv

# 3. Activar entorno virtual
# En Linux/macOS:
source .venv/bin/activate
# En Windows PowerShell:
# .venv\Scripts\Activate.ps1

# 4. Actualizar pip
pip install --upgrade pip

# 5. Instalar dependencias
pip install -r requirements.txt
```

### Verificar instalación

```bash
python -c "import gymnasium; import stable_baselines3; import ale_py; print('Todo OK')"
```

---

## 6. Instalación de ROMs de Atari

Las ROMs se instalan automáticamente al instalar `gymnasium[accept-rom-license]`. Si hay problemas:

```bash
# Verificar que ale-py está instalado
pip install ale-py

# Instalar ROMs (acepta la licencia)
pip install gymnasium[accept-rom-license]

# Verificar que Assault está disponible
python -c "import gymnasium; env = gymnasium.make('ALE/Assault-v5'); print('ROM OK'); env.close()"
```

Si persiste el error `NoROMError`:
```bash
python -c "import ale_py; ale_py.ALEInterface().loadROM('assault')"
```

---

## 7. Configuración de Weights & Biases

W&B registra todas las métricas de entrenamiento en tiempo real y permite comparar experimentos.

```bash
# 1. Crear cuenta gratuita en https://wandb.ai
# 2. Obtener API key en https://wandb.ai/authorize
# 3. Iniciar sesión
wandb login
# (pegar el API key cuando se solicite)
```

Una vez iniciado el entrenamiento, ir a `https://wandb.ai/<tu-usuario>/rl-atari-assault` para ver:

| Métrica | Descripción | ¿Qué esperar? |
|:---|:---|:---|
| `train/episode_reward` | Recompensa por episodio | Aumenta gradualmente |
| `train/mean_reward_100ep` | Media de los últimos 100 episodios | Curva creciente y suave |
| `train/epsilon` | Tasa de exploración actual | Decae de 1.0 a 0.01 |
| `train/loss` | Pérdida de la red Q | Decrece y luego oscila |
| `train/episode_length` | Pasos por episodio | Aumenta al aprender a sobrevivir |

---

## 8. Cómo entrenar

### Entrenamiento básico (1M pasos)
```bash
python train.py
```

### Entrenamiento con parámetros personalizados
```bash
python train.py \
  --env-id ALE/Assault-v5 \
  --total-timesteps 1000000 \
  --learning-rate 1e-4 \
  --buffer-size 100000 \
  --batch-size 32 \
  --gamma 0.99 \
  --seed 42 \
  --wandb-project rl-atari-assault
```

### Modo debug con renderizado (solo para verificar que funciona)
```bash
python train.py --debug-render --total-timesteps 10000
```

> ⚠️ El renderizado durante el entrenamiento reduce la velocidad ~10x. Usarlo solo para depuración.

---

## 9. Cómo reanudar el entrenamiento

Los checkpoints se guardan automáticamente en `checkpoints/` cada 50,000 pasos.

```bash
# Ver checkpoints disponibles
ls checkpoints/

# Reanudar desde un checkpoint específico
python train.py --resume-from checkpoints/assault_checkpoint_500000_steps.zip

# Reanudar y ajustar parámetros
python train.py \
  --resume-from checkpoints/assault_checkpoint_500000_steps.zip \
  --total-timesteps 2000000
```

---

## 10. Cómo correr la demostración

Una vez que el entrenamiento haya guardado un modelo:

```bash
# Demostración con el mejor modelo
python demo.py --model-path models/best_model.zip

# Configurar número de episodios
python demo.py --model-path models/best_model.zip --episodes 5

# Usar checkpoint intermedio
python demo.py --model-path checkpoints/assault_checkpoint_500000_steps.zip --episodes 3
```

Se abrirá una ventana mostrando al agente jugar Assault en tiempo real. Al final de cada episodio se imprime la recompensa obtenida y las acciones más usadas.

---

## 11. Cómo evaluar

```bash
# Evaluación estándar (20 episodios)
python evaluate.py --model-path models/best_model.zip --episodes 20

# Evaluación extendida
python evaluate.py --model-path models/best_model.zip --episodes 50

# Con renderizado visual
python evaluate.py --model-path models/best_model.zip --episodes 5 --render
```

Los resultados se guardan en `logs/evaluation_results.json`:
```json
{
  "recompensa_media": 450.5,
  "recompensa_std": 120.3,
  "recompensa_minima": 200.0,
  "recompensa_maxima": 780.0,
  "longitud_media_episodio": 1250.0
}
```

---

## 12. Recomendaciones de hiperparámetros

| Hiperparámetro | Valor recomendado | Efecto al aumentar |
|:---|:---:|:---|
| `learning_rate` | `1e-4` | Más rápido pero inestable |
| `buffer_size` | `100000` | Más diversidad, más RAM |
| `batch_size` | `32` | Más estable, más lento |
| `gamma` | `0.99` | Más énfasis en futuro lejano |
| `exploration_fraction` | `0.1` | Más tiempo explorando |
| `target_update_interval` | `10000` | Más estabilidad, convergencia más lenta |

Para hardware limitado, reducir `buffer_size` a `50000` y `total_timesteps` a `500000`.

---

## 13. Problemas comunes y soluciones

| Problema | Causa | Solución |
|:---|:---|:---|
| `NoROMError` | ROMs no instaladas | `pip install gymnasium[accept-rom-license]` |
| `CUDA out of memory` | GPU sin suficiente VRAM | Reducir `buffer_size` o `batch_size` |
| `SDL_Init failed` | Sin pantalla en demo | Verificar display o usar SSH con X11 |
| `wandb: ERROR` | API key no configurado | Ejecutar `wandb login` |
| Entrenamiento muy lento | Sin GPU | Usar Google Colab con GPU T4 |

---

## 14. Interpretación de gráficas en W&B

### Curva de recompensa (`train/episode_reward`)
- **Primeros 50,000 pasos**: recompensa muy baja o cero (el agente no ha aprendido nada, aún explora).
- **Entre 50,000 y 300,000 pasos**: la recompensa empieza a crecer irregularmente.
- **Después de 500,000 pasos**: la recompensa media debería estabilizarse en un nivel claramente superior al aleatorio.

### Curva de pérdida (`train/loss`)
- Al inicio puede ser grande o erática.
- Debe decrecer y luego oscilar en valores relativamente bajos.
- Si la pérdida diverge (crece indefinidamente), reducir `learning_rate`.

### Epsilon (`train/epsilon`)
- Empieza en 1.0 y decae linealmente hasta 0.01.
- El decaimiento ocurre durante el `exploration_fraction` del entrenamiento total.
- Ver este decaimiento confirma que la exploración funciona correctamente.

---

## 15. Posibles mejoras futuras

1. **Más timesteps**: entrenar por 5M–10M pasos para mayor rendimiento.
2. **Double DQN**: usar `use_double_dqn=True` (disponible en SB3) para estimaciones más precisas de Q.
3. **Prioritized Replay**: muestrear transiciones difíciles con mayor frecuencia.
4. **Grabar videos**: usar `gymnasium.wrappers.RecordVideo` para capturar episodios.
5. **Búsqueda de hiperparámetros**: usar W&B Sweeps para automatizar la búsqueda.
6. **Entornos vectorizados**: usar `n_envs > 1` para paralelizar la recolección de experiencia.
7. **Comparar DQN vs Double DQN**: ejecutar con mismas semillas y comparar curvas en W&B.

---

## 16. Evidencias esperadas para entrega

- [ ] Capturas del dashboard de W&B con curvas de recompensa
- [ ] Captura de la curva de pérdida de entrenamiento
- [ ] Archivo `models/best_model.zip` (modelo guardado)
- [ ] Checkpoints en `checkpoints/`
- [ ] Resultados de evaluación en `logs/evaluation_results.json`
- [ ] Video o demostración en vivo del agente jugando Assault
- [ ] Este README con instrucciones claras

---

## 17. Estructura del proyecto

```
rl-atari-assault/
├── README.md              ← Este archivo
├── requirements.txt       ← Dependencias
├── config.yaml            ← Configuración por defecto
├── train.py               ← Sistema de entrenamiento
├── demo.py                ← Sistema de demostración
├── evaluate.py            ← Evaluación cuantitativa
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── envs.py            ← Creación del entorno Atari
│   ├── callbacks.py       ← Callbacks para W&B y progreso
│   ├── utils.py           ← Utilidades generales
│   └── logging_utils.py   ← Integración con W&B
├── models/                ← Modelos guardados (.zip)
├── checkpoints/           ← Checkpoints periódicos
├── logs/                  ← Logs y resultados de evaluación
└── videos/                ← Videos grabados (opcional)
```

---

## 18. Flujo completo de uso

```bash
# 1. Configurar entorno
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Configurar W&B
wandb login

# 3. Entrenar (sin renderizado, máximo rendimiento)
python train.py --total-timesteps 1000000

# 4. Reanudar si se interrumpió
python train.py --resume-from checkpoints/assault_checkpoint_500000_steps.zip

# 5. Evaluar el modelo guardado
python evaluate.py --model-path models/best_model.zip --episodes 20

# 6. Ver demostración en tiempo real
python demo.py --model-path models/best_model.zip --episodes 5
```

---

*Proyecto para EL 5857 Aprendizaje Automático — ITCR I Semestre 2026*
