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

Se debe descargar la carpeta Datos.zip en la raiz del repositorio. Se puede hacer mediante el siguiente comando o de manera manual descargando el archivo zip desde el tec digital. El repositorio ya incluye la carpeta Datos ubicada correctamente; este paso es solamente necesario si ese no fuera el caso.

```
bash scripts/setup_data.sh
```

El directorio local después de clonar el repo debe tener la siguiente estructura:
```text
.
├── AI_AUDIT.md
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
│   └── stage2/          ← consumidor FR-11: wind_sampler.py, gmm_model.py, ...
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
Para la ejecución de los juegos desde la raíz del proyecto, se requieren los siguientes comandos:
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
python Etapa0_Alejandro/alejandro_qbert/scripts/demo_qbert_dqn.py \
    --model Etapa0_Alejandro/alejandro_qbert/models/qbert_dqn_alejandro_400k_fixed.zip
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
Evaluar el modelo (comparación ODE pura / ODE+residual / ODE+estimador)
```
uv run python pahm_model/evaluate_stage1.py \
  --config configs/stage1_tbptt.json \
  --checkpoint results/stage1/run_tbptt/best_model.pt \
  --output results/stage1/run_tbptt/comparison_table.csv
```

## Ejecución de la etapa 2

Extraer señales de viento estimadas τ̂_w(t) para todas las trayectorias
```
uv run python pahm_model/extract_wind_signals.py --config configs/stage2_config.json -v
```
Extraer features (17 características estadísticas y espectrales por ventana)
```
uv run python pahm_model/build_wind_features.py --config configs/stage2_config.json -v
```
Entrenar GMM con BIC sweep automático (produce `results/stage2/gmm/gmm_k4.pkl`)
```
uv run python pahm_model/train_gmm.py --config configs/stage2_config.json -v
```
Entrenar VAE (opcional, produce `results/stage2/vae/vae_d8.pt`)
```
uv run python pahm_model/train_vae.py \
  --config configs/stage2_config.json -v
```
Construir dataset sintético etiquetado para validación ARI/NMI (FR-10)
```
uv run python pahm_model/build_synthetic_labeled.py --config configs/stage2_config.json -v
```

## Ejecución de la etapa 3 / Demostración del sistema funcional

### Conexión Etapa 2 → Etapa 3 (FR-11)

El módulo `pahm_model/stage2/wind_sampler.py` implementa `WindPerturbationSampler`,
el consumidor de la representación GMM de la Etapa 2. Este sampler carga el modelo
`results/stage2/gmm/gmm_k4.pkl`, muestrea un régimen de viento de sus componentes,
extrae targets interpretables (sesgo, amplitud, frecuencia dominante) y sintetiza
series temporalmente suaves via proceso OU. La clase `PAHMRLEnv` en
`gym_wrapper/pahm_rl_env.py` acepta `wind_source="gmm_sampler"` para inyectar estas
perturbaciones durante el entrenamiento RL.

### Entrenamiento del controlador ingenuo (sin viento)

```
cd gym_wrapper && python3 train_rl.py \
    --model ../pahm_model/pahm_ode_v4_best.pth \
    --variant naive \
    --algo ppo \
    --total_timesteps 500000
```

### Entrenamiento del controlador robusto con patrones analíticos (WindProcess)

```
cd gym_wrapper && python3 train_rl.py \
    --model ../pahm_model/pahm_ode_v4_best.pth \
    --variant robust \
    --wind_source process \
    --algo ppo \
    --total_timesteps 500000
```

### Entrenamiento del controlador robusto con GMM de Etapa 2 (FR-11)

El siguiente comando usa directamente el `WindPerturbationSampler` que consume
el GMM entrenado en la Etapa 2. Las perturbaciones son muestreadas de los 4
componentes aprendidos (calma, ráfaga, sostenido, turbulento) en lugar de los
patrones analíticos fijos de `WindProcess`.

```
cd gym_wrapper && python3 train_rl.py \
    --model ../pahm_model/pahm_ode_v4_best.pth \
    --variant robust \
    --wind_source gmm_sampler \
    --gmm_path ../results/stage2/gmm/gmm_k4.pkl \
    --scaler_path ../results/stage2/gmm/scaler.npz \
    --algo ppo \
    --total_timesteps 500000
```

### Evaluación cuantitativa naive vs robusto (FR-18)

```
cd gym_wrapper && SDL_VIDEODRIVER=dummy python3 evaluate_rl.py \
    --ode-model ../pahm_model/pahm_ode_v4_best.pth \
    --naive-model ../results/stage3/pahm_naive_ppo_1781912608/final_model_naive.zip \
    --robust-model ../results/stage3/pahm_robust_process_ppo_1781915165/final_model_robust.zip \
    --wind-source process \
    --episodes-per-case 5 \
    --out-dir ../results/stage3/evaluation
```

### Demo interactiva: controlador ingenuo

```
cd gym_wrapper && python3 demo_rl.py \
    --ode_model ../pahm_model/pahm_fast_v2_best.pth \
    --rl_model ../results/stage3/pahm_naive_ppo_1781912608/final_model_naive.zip
```

### Demo interactiva: controlador robusto

```
cd gym_wrapper && python3 demo_rl.py \
    --ode_model ../pahm_model/pahm_ode_v4_best.pth \
    --rl_model ../results/stage3/pahm_robust_process_ppo_1781915165/final_model_robust.zip
```

### Demo interactiva: controlador robusto gmm

```
cd gym_wrapper && python3 demo_rl.py \
    --ode_model ../pahm_model/pahm_ode_v4_best.pth \
    --rl_model ../results/stage3/pahm_robust_process_gmm/final_model_robust.zip
```
