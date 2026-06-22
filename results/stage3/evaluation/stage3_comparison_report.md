# Comparacion Stage 3 - naive vs robust

## Protocolo

- Algoritmo: `PPO`.
- Fuente de viento: `process`.
- Episodios por caso: 3.
- Pasos maximos por episodio: 500.
- Setpoints evaluados [deg]: [-30.0, 0.0, 30.0].
- Escenarios de viento: calm, gust, sustained, turbulent.
- Criterio de asentamiento: error absoluto <= 5.0 deg durante 50 pasos consecutivos.
- Tiempo total de evaluacion: 40.5 s.

Comando reproducible:

```bash
SDL_VIDEODRIVER=dummy uv run python gym_wrapper/evaluate_rl.py \
  --wind-source process \
  --ode-model pahm_model/pahm_ode_v4_best.pth \
  --config gym_wrapper/config.json \
  --naive-model results/stage3/pahm_naive_ppo_1781912608/final_model_naive.zip \
  --robust-model results/stage3/pahm_robust_process_ppo_1781915165/final_model_robust.zip \
  --theta-refs-deg=-30,0,30 \
  --episodes-per-case 3 \
  --max-steps 500 \
  --out-dir results/stage3/evaluation
```

## Resultado global

| Politica | Episodios | RMSE deg | MAE deg | Error final deg | Sobreimpulso deg | Frac. asentada | Frac. terminada | Return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| naive | 36 | 31.37 | 27.79 | 33.76 | 6.42 | 0.25 | 0.08 | 400.87 |
| robust | 36 | 22.35 | 19.86 | 14.85 | 9.55 | 0.33 | 0.00 | 581.15 |

### Lectura principal

- La politica robusta reduce RMSE global en 28.8% respecto a la naive.
- La politica robusta reduce MAE global en 28.5% respecto a la naive.
- La politica robusta reduce el error final en 56.0% respecto a la naive.
- El retorno medio de la robusta cambia en +45.0% respecto a la naive.
- La politica robusta debe reportarse como mejor en seguimiento si estas mejoras se sostienen, aunque el sobreimpulso tambien debe discutirse.

## Resumen por patron

| Politica | Patron | Episodios | RMSE deg | MAE deg | Error final deg | Sobreimpulso deg | Frac. asentada | t_asent. s | Frac. terminada | Return |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| naive | calm | 9 | 20.01 | 20.01 | 20.01 | 0.00 | 0.33 | 0.00 | 0.00 | 478.67 |
| naive | gust | 9 | 32.17 | 26.55 | 27.18 | 10.45 | 0.33 | 0.00 | 0.00 | 405.43 |
| naive | sustained | 9 | 28.37 | 26.35 | 26.59 | 3.25 | 0.33 | 0.00 | 0.00 | 437.06 |
| naive | turbulent | 9 | 44.91 | 38.26 | 61.26 | 11.96 | 0.00 | n/a | 0.33 | 282.34 |
| robust | calm | 9 | 15.05 | 13.88 | 13.19 | 7.86 | 0.33 | 0.56 | 0.00 | 681.28 |
| robust | gust | 9 | 18.54 | 15.87 | 12.76 | 7.86 | 0.33 | 0.56 | 0.00 | 654.73 |
| robust | sustained | 9 | 25.04 | 23.48 | 23.03 | 7.86 | 0.33 | 0.56 | 0.00 | 500.61 |
| robust | turbulent | 9 | 30.75 | 26.23 | 10.41 | 14.63 | 0.33 | 0.78 | 0.00 | 488.01 |

## Interpretacion

- RMSE/MAE miden error de seguimiento durante el episodio completo.
- Error final mide que tan cerca termina la politica del setpoint.
- Sobreimpulso se calcula como exceso maximo en la direccion del setpoint.
- Frac. terminada indica episodios que alcanzaron condicion de terminacion antes de `max_steps`; valores altos son negativos.
- Si la politica robusta no supera a la naive, debe reportarse como limitacion y no ocultarse.

## Artefactos

- `stage3_episode_metrics.csv`: metricas por episodio.
- `stage3_summary_by_pattern.csv`: agregados por politica y patron.
- `stage3_evaluation_results.json`: resultados completos y configuracion.
