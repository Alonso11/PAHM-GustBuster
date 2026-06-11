# Boxing DQN — Modelos

Modelo seleccionado: `boxing_dqn_final.zip` (1,000,000 pasos).

Los pesos **no se versionan en Git** (los `.zip` están en `.gitignore`): el modelo final
pesa ~14 MB y los checkpoints intermedios superan los 500 MB en conjunto. La fuente
primaria es **Weights & Biases**.

## Fuente primaria (W&B)

- Entidad: `fabi-goque-tec`
- Proyecto: `boxing-dqn`
- Dashboard: https://wandb.ai/fabi-goque-tec/boxing-dqn

Los modelos del *sweep* comparados en el análisis también están registrados ahí:
`sweep-baseline_final`, `sweep-gamma-0.70_final`, `sweep-lr-1e-3_final`,
`sweep-tiny-buffer_final`, `sweep-tiny-batch_final`.

## Ruta local esperada

Tras descargar/entrenar, los `.zip` deben quedar en esta carpeta, por ejemplo:

```text
stage0/fabian_boxing/models/boxing_dqn_final.zip
```

para que los comandos de `demo.py` y `evaluate` los encuentren.
