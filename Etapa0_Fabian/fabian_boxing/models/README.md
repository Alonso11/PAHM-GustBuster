# Boxing DQN — Modelos

Modelo seleccionado: `boxing_dqn_final.zip` (1,000,000 pasos).

El **modelo final** `boxing_dqn_final.zip` (~26 MB) **sí está versionado** en esta
carpeta, para que la demo funcione sin depender de W&B. El resto de los `.zip`
(checkpoints intermedios, >500 MB en conjunto; modelos del sweep) **no** se versionan
(siguen en `.gitignore`) y su fuente primaria es **Weights & Biases**.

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
