# README DEL REPOSITORIO - PROYECTO 2 APRENDIZAJE AUTOMÁTICO
Repositorio para el proyecto sobre aprendizaje reforzado 

## Integrantes 

Fabián Alonso Gómez Quesada 2021022735
David Andrés Leitón Flores 2021103803
Mariano Andrés Mora León 2023066684
Leonardo Pérez Sandoval 2021123224
Alejandro Vázquez Jiménez 2020007275

## Preparación del entorno 
```
uv sync        # Instala todas las dependencias desde uv.lock

```

## Estructura del repositorio 

Se debe descargar la carpeta Datos.zip en la raiz del repositorio. Se puede hacer mediante el siguiente comando o de manera manual: 

```
bash scripts/setup_data.sh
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
python freeway_qdn.py --mode demo 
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

## Ejecución de la etapa 1 


## Ejecución de la etapa 2 


## Ejecución de la etapa 3 


## Demostración del sistema funcional 


## AI AUDIT 
