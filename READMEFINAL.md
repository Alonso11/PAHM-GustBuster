# README DEL REPOSITORIO - PROYECTO 2 APRENDIZAJE AUTOMÁTICO
Repositorio para el proyecto sobre aprendizaje reforzado 

## Integrantes 

- Fabián Alonso Gómez Quesada 2021022735
- David Andrés Leitón Flores 2021103803
- Mariano Andrés Mora León 2023066684
- Leonardo Pérez Sandoval 2021123224
- Alejandro Vázquez Jiménez 2020007275

## Preparación del entorno 
```
uv sync        # Instala todas las dependencias desde uv.lock

```

## Estructura del repositorio 

Se debe descargar la carpeta Datos.zip en la raiz del repositorio. Se puede hacer mediante el siguiente comando o de manera manual descargando el archivo zip desde el tec digital. EL repositorio ya incluye la carpeta Datos ubicada correctamente, este paso es solamente necesario si ese no fuera el caso. 

```
bash scripts/setup_data.sh
```

El directorio local despúes de clonar el repo debe tener la siguiente estructura: 
```text
.
├── Etapa0_Alejandro/
│   └── alejandro_qbert/
├── Etapa0_David/
│   └── rl-atari-assault/
├── Etapa0_Fabian/
│   └── fabian_boxing/
├── Etapa0_Leonardo/
├── Etapa0_Mariano/
├── configs/
├── data/
│   └── data/
├── gym_wrapper/
├── pahm_model/
├── results/
├── scripts/
├── wandb/
├── .gitignore
├── .python-version
├── Informe_Proyecto_2_AA_Aprendizaje_Automático.pdf
├── README.md
├── READMEFINAL.md
├── proy2.pdf
├── pyproject.toml
├── requirements.txt
└── uv.lock
```

## Ejecución de la etapa 0 
Para la ejecución de los juegos desde la raiz del proyecto, se requieren los siguientes comandos: 
### Descargar la biblioteca para integrar SB3 con ale-py 

```
pip install "stable-baselines3[extra]" ale-py shimmy "autorom[accept-rom-license]" wandb
AutoROM --accept-license
```

### Boxing 

```
python Etapa0_Fabian/fabian_boxing/scripts/demo.py --model Etapa0_Fabian/fabian_boxing/models/boxing_dqn_final --slow
```

### Assault 

```
python Etapa0_David/rl-atari-assault/demo.py --model-path Etapa0_David/rl-atari-assault/models/best_model.zip
```

### Freeway 

```
cd Etapa0_Mariano/
python freeway_dqn.py --mode demo 
```

### AirRaid 

```
cd Etapa0_Leonardo/
python demo_dqn.py --checkpoint checkpoints/ckpt_02000000.pt --episodes 5
```

### Qbert 

```
python Etapa0_Alejandro/alejandro_qbert/scripts/demo_qbert_dqn.py --model Etapa0_Alejandro/alejandro_qbert/models/qbert_dqn_alejandro_400k.zip
```

Modelo entrenado (W&B Artifact):
```
vasquezale0817-itcr/pahm-proyecto2-stage0/qbert_dqn_alejandro_400k:v0
```

Dashboard W&B:
```
https://wandb.ai/vasquezale0817-itcr/pahm-proyecto2-stage0
```

## Ejecución de la etapa 1 

Inventario de datos (genera reporte exploratorio)
```
uv run python scripts/data_inventory.py
```
Crear particiones train/val/test
```
uv run python scripts/make_splits.py
```
ODE baseline (física sin viento)
```
uv run python scripts/run_ode_baseline.py
```
Calcular residuos
```
uv run python scripts/compute_residuals.py
``` 
Verificación end-to-end
```
uv run python scripts/verify_pipeline.py
```
Entrenar el estimador de viento 
```
uv run python pahm_model/train_wind_estimator.py \
  --config configs/stage1_tbptt.json \
  --checkpoint-dir results/stage1/run_tbptt \
  --run-name stage1-tbptt
```
Evaluar el modelo 
```
uv run python pahm_model/evaluate_stage1.py \
  --config configs/stage1_tbptt.json \
  --checkpoint results/stage1/run_tbptt/best_model.pt \
  --output results/stage1/run_tbptt/comparison_table.csv
```

## Ejecución de la etapa 2 

Extraer viento
```
uv run python pahm_model/extract_wind_signals.py --config configs/stage2_config.json -v
```
Extraer features
```
uv run python pahm_model/build_wind_features.py --config configs/stage2_config.json -v
```
Entrenar GMM (incluyendo BIC sweep automático)
```
uv run python pahm_model/train_gmm.py --config configs/stage2_config.json -v
```
Entrenar VAE (opcional) 

```
uv run python pahm_model/train_vae.py \
  --config configs/stage2_config.json -v
```

## Ejecución de la etapa 3 / Demostración del sistema funcional 

Para ver el controlador ingenuo (Naive): 

```
cd gym_wrapper && python3 demo_rl.py \
    --ode_model ../pahm_model/pahm_fast_v2_best.pth \
    --rl_model ../results/stage3/pahm_naive_ppo_1781912608/final_model_naive.zip
```

Para ver el controlador robusto: 

```
cd gym_wrapper && python3 demo_rl.py \
    --ode_model ../pahm_model/pahm_ode_v4_best.pth \
    --rl_model ../results/stage3/pahm_robust_process_ppo_1781915165/final_model_robust.zip
```

## AI AUDIT 

Esta sección documenta la metodología de trabajo asistido por Inteligencia Artificial empleada durante el desarrollo del Proyecto 2. El proceso no se limitó a una herramienta única, sino a un ecosistema sinérgico de asistentes especializados, cada uno cumpliendo una función crítica en el ciclo de vida del desarrollo.

### Ecosistema de Herramientas IA
Para optimizar el flujo de trabajo, se integraron las siguientes herramientas:
* **Claude (Anthropic):** Utilizado como arquitecto principal y estratega de alto nivel. Su capacidad de razonamiento contextual fue fundamental para entender el código base y los requisitos académicos complejos a partir de capturas de pantalla y archivos de configuración.
* **ChatGPT (OpenAI):** Empleado como copiloto para tareas de generación de código iterativo y resolución de errores sintácticos rápidos, permitiendo un desarrollo más ágil.
* **Gemini (Google) & Gemini CLI:** Aprovechado para consultas rápidas integradas directamente en la terminal, lo que minimizó el cambio de contexto al realizar diagnósticos rápidos en el entorno local.
* **GitHub Copilot:** Actuó como asistente de autocompletado en tiempo real, manteniendo la coherencia estilística del código y acelerando la implementación de patrones repetitivos (boilerplate).

### Metodología de Interacción
La eficacia de estas herramientas dependió de una estrategia de "Prompting Estructural", basada en tres pilares:

1. **Contextualización Total:** En lugar de solicitar parches aislados, se alimentó a las IAs con un contexto acumulativo. Al subir scripts base, logs de terminal y capturas de pantalla de los requisitos, se evitó la ambigüedad, permitiendo que la IA propusiera soluciones alineadas con la arquitectura global del proyecto.
2. **Criterios de Aceptación Objetivos:** Se aplicó una técnica de "solicitud basada en resultados". Se establecieron restricciones estrictas como *“que cumpla con pylint 10/10”*, *“que respete los principios SOLID”* o *“que integre logs en W&B”*. Esto transformó la asistencia en una validación técnica, forzando a la IA a priorizar la calidad sobre la inmediatez.
3. **Separación de Esferas:** Se estableció una distinción clara entre consultas conceptuales (viabilidad algorítmica, estimación de tiempos de entrenamiento) y tareas técnicas (. Esta separación permitió obtener respuestas conceptuales más profundas y soluciones de código más directas.

### Estrategias de Depuración y Mejora Continua
La IA no solo sirvió para escribir código, sino como un auditor de calidad constante:

* **Validación de Dashboards:** Mediante el análisis visual de las curvas de W&B enviadas al chat, se logró diagnosticar problemas de timing en el registro de métricas mucho antes de que se convirtieran en cuellos de botella del proyecto.
* **Debugging de Terminal:** El uso de Gemini CLI para interpretar errores de red o excepciones de ejecución permitió resolver problemas en el contenedor sin necesidad de abandonar el flujo de trabajo.
* **Cuestionamiento de la Causa Raíz:** En lugar de buscar soluciones paliativas, se instó a los modelos a explicar el "porqué" de cada error. Este enfoque transformó el debugging en una instancia de aprendizaje. 
