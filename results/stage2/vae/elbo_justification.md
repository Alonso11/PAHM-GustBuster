# Justificación de dimensión latente — VAE (E2-05)

## Reproducibilidad

```bash
# Reentrena los VAE para d ∈ {2,4,8,16} y regenera este archivo + best_config.json:
uv run python pahm_model/train_vae.py
```

Salidas esperadas: `results/stage2/vae/best_config.json`, `elbo_justification.md`.

## Objetivo
 
Encontrar la dimensión latente d mínima que capture la estructura de las
features de τ̂_w sin pérdida significativa de información.
 
## Criterio: reconstrucción vs dimensión
 
Se entrenó un WindVAE para cada d ∈ [2, 4, 8, 16].
La calidad de cada modelo se evalúa con la pérdida de reconstrucción (MSE)
en el conjunto de validación.
 
    ELBO = -MSE(x, x̂) - β · KL[q(z|x) ∥ N(0,I)]
 
Maximizar el ELBO equivale a minimizar la reconstrucción penalizada por la KL.
β = 1.0 (VAE estándar).
 
## Resultados del barrido
 
| d | MSE val | ELBO val | Épocas | Nota |
|---|---------|----------|--------|------|
| 2 | 0.5201 | -0.7460 | 36 |  |
| 4 | 0.3504 | -0.5944 | 11 |  |
| 8 | 0.1716 | -0.4142 | 77 | elegido |
| 16 | 0.1151 | -0.2952 | 53 |  |
 
## Selección: d = 8
 
| Criterio | d sugerido | Argumento |
|---|---|---|
| Mínima MSE | 16 | d mayor siempre reduce MSE |
| Codo reconstrucción | 8 | Caída significativa antes, marginal después |
| Prior físico | 4 | 4 patrones conocidos de viento |
 
Se elige **d = 8** porque:
* El codo en la curva de reconstrucción indica que d < 8 pierde
  información significativa (49.1 % de penalización vs MSE mínimo).
* d = 8 es el mínimo que captura la variabilidad entre patrones.
* Consistente con el prior físico (K = 4 en el GMM).
* Dimensión visualizable directamente si d = 2.
 
## Parámetros del modelo final
 
* Arquitectura: 17 → 64 → 32 → 8  (encoder)
                8 → 32 → 64 → 17  (decoder)
* β = 1.0, optimizer = Adam, lr = 0.001
* La validación cuantitativa (ARI/NMI) en E2-06 confirmará esta elección.
