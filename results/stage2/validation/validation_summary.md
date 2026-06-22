# Resumen de validación — E2-06

## Métricas sobre datos sintéticos etiquetados

| Modelo | ARI | NMI | ARI ≥ 0.3 |
|--------|-----|-----|-----------|
| GMM (K=4) | 0.4133 | 0.5938 | ✓ |
| VAE (d=8) | 0.4893 | 0.5983 | ✓ |

## Modelo ganador: VAE (d=8)

ARI = 0.4893  |  NMI = 0.5983

## Texto para el Informe (Sección 1.3 — junto a Fig. 13)

> Sobre el conjunto sintético etiquetado, el GMM (K=4) obtuvo ARI=0.4133,
> NMI=0.5938, mientras que el VAE (d=8) obtuvo ARI=0.4893, NMI=0.5983,
> superando el umbral de recuperación de estructura (ARI≥0.3) en ambos casos.
> El VAE resulta el modelo ganador.

Los números completos (matrices de confusión e histograma por clúster en datos
reales) se encuentran en `results/stage2/validation/validation_results.json`.

## Reproducibilidad

```bash
# Reentrena GMM y VAE (E2-04, E2-05) y ejecuta la validación ARI/NMI (E2-06):
uv run python pahm_model/train_gmm.py
uv run python pahm_model/train_vae.py
uv run python pahm_model/run_validation.py
```

Salidas esperadas:
- `results/stage2/gmm/gmm_k*.pkl`, `results/stage2/vae/best_config.json`
- `results/stage2/validation/validation_results.json` (números ARI/NMI)
- `results/stage2/validation/validation_summary.md` (este resumen)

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
