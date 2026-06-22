# Comparacion Stage 3 - naive vs robust

## Protocolo

- Algoritmo: `PPO`.
- Fuente de viento: `process`.
- Episodios por caso: 5.
- Pasos maximos por episodio: 500.
- Setpoints evaluados [deg]: [30.0, 60.0, 90.0].
- Escenarios de viento: calm, gust, sustained, turbulent.
- Criterio de asentamiento: error absoluto <= 5.0 deg durante 50 pasos consecutivos.
- Tiempo total de evaluacion: 125.5 s.

Comando reproducible:

```bash
SDL_VIDEODRIVER=dummy uv run python gym_wrapper/evaluate_rl.py \
  --wind-source process \
  --ode-model pahm_model/pahm_ode_v4_best.pth \
  --config gym_wrapper/config.json \
  --naive-model results/stage3/pahm_naive_ppo_1781912608/final_model_naive.zip \
  --robust-model results/stage3/pahm_robust_process_ppo_1781915165/final_model_robust.zip \
  --theta-refs-deg=30,60,90 \
  --episodes-per-case 5 \
  --max-steps 500 \
  --out-dir results/stage3/evaluation
```

## Resultado global

| Politica | Episodios | RMSE deg | MAE deg | Error final deg | Sobreimpulso deg | Frac. asentada | Frac. terminada | Return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| naive | 60 | 10.44 | 8.54 | 7.89 | 10.68 | 0.00 | 0.00 | 877.37 |
| robust | 60 | 14.62 | 13.72 | 13.92 | 5.66 | 0.00 | 0.00 | 721.83 |

### Lectura principal

- La politica robusta reduce RMSE global en -40.1% respecto a la naive.
- La politica robusta reduce MAE global en -60.6% respecto a la naive.
- La politica robusta reduce el error final en -76.5% respecto a la naive.
- El retorno medio de la robusta cambia en -17.7% respecto a la naive.
- La politica robusta debe reportarse como mejor en seguimiento si estas mejoras se sostienen, aunque el sobreimpulso tambien debe discutirse.

## Resumen por patron

| Politica | Patron | Episodios | RMSE deg | MAE deg | Error final deg | Sobreimpulso deg | Frac. asentada | t_asent. s | Frac. terminada | Return |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| naive | calm | 15 | 10.57 | 8.87 | 8.06 | 7.86 | 0.00 | n/a | 0.00 | 870.84 |
| naive | gust | 15 | 10.46 | 8.71 | 8.06 | 7.86 | 0.00 | n/a | 0.00 | 873.91 |
| naive | sustained | 15 | 10.22 | 8.48 | 7.61 | 7.86 | 0.00 | n/a | 0.00 | 881.19 |
| naive | turbulent | 15 | 10.51 | 8.12 | 7.82 | 19.17 | 0.00 | n/a | 0.00 | 883.55 |
| robust | calm | 15 | 15.58 | 14.88 | 14.64 | 1.19 | 0.00 | n/a | 0.00 | 690.03 |
| robust | gust | 15 | 15.35 | 14.58 | 14.64 | 5.01 | 0.00 | n/a | 0.00 | 697.89 |
| robust | sustained | 15 | 13.74 | 12.91 | 12.30 | 1.19 | 0.00 | n/a | 0.00 | 750.51 |
| robust | turbulent | 15 | 13.82 | 12.52 | 14.10 | 15.25 | 0.00 | n/a | 0.00 | 748.90 |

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
