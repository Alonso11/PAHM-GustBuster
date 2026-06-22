# Justificación de complejidad — GMM (E2-04)

## Reproducibilidad

```bash
# Reentrena los GMM para K=2..12 y regenera este archivo + el selector por BIC:
uv run python pahm_model/train_gmm.py
```

Salidas esperadas: `results/stage2/gmm/gmm_k{2..12}.pkl`, `bic_justification.md`.

## Criterio principal: BIC
 
El Criterio de Información Bayesiano equilibra bondad de ajuste y complejidad:
 
    BIC = -2 log(L̂) + p log(n)
 
con n = 8202 ventanas y p parámetros.
 
## Resultados del barrido
 
| K | BIC | AIC | Nota |
|---|-----|-----|------|
| 2 | -96,916.2 | -99,307.4 |  |
| 3 | -158,752.1 | -162,342.3 |  |
| 4 | -210,849.8 | -215,639.1 | elegido |
| 5 | -235,378.7 | -241,367.0 |  |
| 6 | -253,258.0 | -260,445.4 |  |
| 7 | -263,716.4 | -272,102.9 |  |
| 8 | -276,635.7 | -286,221.3 |  |
| 9 | -294,479.5 | -305,264.2 |  |
| 10 | -313,024.6 | -325,008.4 |  |
| 11 | -313,352.5 | -326,535.3 |  |
| 12 | -318,599.1 | -332,981.0 |  |
 
## Análisis ΔBIC — mejora marginal
 
| Paso | ΔBIC | % del rango |
|------|------|-------------|
| 2→3 | 61,835.9 | 27.9% |
| 3→4 | 52,097.7 | 23.5% |
| 4→5 | 24,528.8 | 11.1% |
| 5→6 | 17,879.3 | 8.1% |
| 6→7 | 10,458.4 | 4.7% |
| 7→8 | 12,919.3 | 5.8% |
| 8→9 | 17,843.8 | 8.0% |
| 9→10 | 18,545.1 | 8.4% |
| 10→11 | 327.8 | 0.1% |
| 11→12 | 5,246.7 | 2.4% |
 
## Criterios de selección
 
| Criterio | K elegido | Justificación |
|---|---|---|
| BIC mínimo absoluto | 12 | Límite del rango — BIC no converge |
| Codo ΔBIC (umbral 15 %) | 5 | Primera caída significativa de mejora marginal |
| Prior físico | 4 | 4 patrones conocidos: calm/gust/sustained/turbulent |
 
## Elección final: K = 4
 
Se elige K = 4 por prior físico, consistente con el codo ΔBIC.
El BIC no encontró mínimo en el rango testado porque los datos reales tienen
variabilidad intra-patrón (distintas duraciones, amplitudes y onsets) que el
GMM puede seguir modelando. Componentes adicionales (K > 4) capturan
subtipos, no nuevos regímenes físicos.
 
* BIC en K = 4: -210,849.8
* Parámetros del modelo: 683
* Tipo de covarianza: `full`
 
La validación cuantitativa (ARI/NMI en E2-06) confirmará o refutará esta elección.
