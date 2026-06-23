# Resumen de validación — E2-06

## Métricas sobre datos sintéticos etiquetados

| Modelo | ARI | NMI | ARI ≥ 0.3 |
|--------|-----|-----|-----------|
| GMM | 0.4034 | 0.5862 | ✓ |
| VAE | 0.4893 | 0.5983 | ✓ |

## Modelo ganador: VAE

ARI = 0.4893  |  NMI = 0.5983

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
