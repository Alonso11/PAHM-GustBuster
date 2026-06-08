#!/usr/bin/env bash
# Version: 1.0.0
# Co-authored-by: Fabián Alonso Gómez Quesada <Alonso11> and GLM (opencode-go/glm-5.1)
#
# setup_env.sh — Set up the Python environment using uv.
# Usage: bash scripts/setup_env.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "=== Setting up Python environment with uv ==="

cd "$PROJECT_ROOT"

if ! command -v uv &>/dev/null; then
    echo "Error: uv is not installed. Install it from https://docs.astral.sh/uv/"
    exit 1
fi

echo "[1/3] Installing Python 3.12..."
uv python install 3.12

echo "[2/3] Creating virtual environment and installing dependencies..."
uv sync

echo "[3/3] Verifying installation..."
uv run python -c "import torch; import pandas; import numpy; import matplotlib; print('All dependencies OK')"

echo ""
echo "--- Device detection ---"
uv run python pahm_model/env_utils.py

echo ""
echo "Environment ready. Activate with:  source .venv/bin/activate"
echo "Or run scripts with:                uv run python <script>"