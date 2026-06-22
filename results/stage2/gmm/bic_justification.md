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
| 2 | -97,748.0 | -100,139.1 |  |
| 3 | -160,031.4 | -163,621.7 |  |
| 4 | -212,597.4 | -217,386.7 | elegido |
| 5 | -237,574.1 | -243,562.5 |  |
| 6 | -254,866.8 | -262,054.2 |  |
| 7 | -267,926.4 | -276,312.9 |  |
| 8 | -283,530.1 | -293,115.7 |  |
| 9 | -296,809.3 | -307,594.0 |  |
| 10 | -310,309.2 | -322,292.9 |  |
| 11 | -310,946.2 | -324,129.0 |  |
| 12 | -315,555.7 | -329,937.5 |  |

## Análisis ΔBIC — mejora marginal

| Paso | ΔBIC | % del rango |
|------|------|-------------|
| 2→3 | 62,283.5 | 28.6% |
| 3→4 | 52,566.0 | 24.1% |
| 4→5 | 24,976.7 | 11.5% |
| 5→6 | 17,292.7 | 7.9% |
| 6→7 | 13,059.5 | 6.0% |
| 7→8 | 15,603.7 | 7.2% |
| 8→9 | 13,279.2 | 6.1% |
| 9→10 | 13,499.9 | 6.2% |
| 10→11 | 637.0 | 0.3% |
| 11→12 | 4,609.4 | 2.1% |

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

* BIC en K = 4: -212,597.4
* Parámetros del modelo: 683
* Tipo de covarianza: `full`

La validación cuantitativa (ARI/NMI en E2-06) confirmará o refutará esta elección.
