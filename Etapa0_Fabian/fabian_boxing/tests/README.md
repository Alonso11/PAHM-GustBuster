# Tests del entregable Boxing DQN (Etapa 0)

Cubren los puntos de NFR-6 adaptados a Boxing:
- validez y claves obligatorias del `configs/boxing_dqn.json` (NFR-1 + NFR-4),
- la semilla es un entero configurado (NFR-4),
- `make_env` produce observaciones `(4, 84, 84)` (NFR-6 b),
- el modelo versionado carga y `predict` devuelve una acción válida (NFR-6 c),
- la política determinista es reproducible (NFR-4).

## Ejecutar

```bash
cd Etapa0_Fabian/fabian_boxing
uv run pytest tests/ -v          # o el venv que tenga stable-baselines3 + ale-py
```