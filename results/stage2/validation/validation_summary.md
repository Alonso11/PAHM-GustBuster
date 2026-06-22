# Resumen de validación — E2-06

## Reproducibilidad

```bash
# Reentrena GMM y VAE (E2-04, E2-05), genera el dataset sintético etiquetado
# (E2-03) si no existe y ejecuta la validación ARI/NMI (E2-06):
uv run python pahm_model/train_gmm.py
uv run python pahm_model/train_vae.py
uv run python pahm_model/run_validation.py
```

Salidas esperadas:
- `results/stage2/gmm/gmm_k*.pkl`, `results/stage2/vae/best_config.json`
- `results/stage2/validation/validation_results.json` (este resumen)

## Métricas sobre datos sintéticos etiquetados

| Modelo | ARI | NMI | ARI ≥ 0.3 |
|--------|-----|-----|-----------|
| GMM | 0.4133 | 0.5938 | ✓ |
| VAE | 0.5225 | 0.5742 | ✓ |

## Modelo ganador: VAE

ARI = 0.5225  |  NMI = 0.5742

## Interpretación

- **ARI ≥ 0.3**: la representación recupera estructura no trivial de los
  patrones de viento conocidos (FR-10 satisfecho).
- **ARI < 0.3**: la representación no discrimina los patrones con esta
  configuración de clustering.
- El procedimiento idéntico aplicado a datos reales (sin etiqueta) produce
  el análisis exploratorio en `validation_results.json`.

## Implicaciones para E2-07

El modelo con mayor ARI/NMI se recomienda como muestreador en E2-07 (FR-11),
ya que su espacio latente / componentes se alinean mejor con los regímenes
físicos de perturbación.
