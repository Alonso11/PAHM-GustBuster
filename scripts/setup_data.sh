#!/usr/bin/env bash
# Version: 1.0.0
# Co-authored-by: Fabián Alonso Gómez Quesada <Alonso11> and GLM (opencode-go/glm-5.1)
#
# setup_data.sh — Download and extract the PAHM dataset.
# Usage: bash scripts/setup_data.sh [DATA_ZIP_PATH]
#
# The PAHM dataset is hosted on the TEC Digital course page:
#   https://tecdigital.tec.ac.cr/dotlrn/classes/E/EL5857/S-1-2026.CA.EL5857.1/file-storage/#/240791733
# If DATA_ZIP_PATH is not provided, the script looks for Datos.zip
# in the project root parent directory, then in the project root.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
DATA_DIR="$PROJECT_ROOT/data/data"

echo "=== Setting up PAHM dataset ==="

# Determine source zip
if [ $# -ge 1 ]; then
    ZIP_PATH="$1"
else
    PARENT_DIR="$(dirname "$PROJECT_ROOT")"
    if [ -f "$PARENT_DIR/Datos.zip" ]; then
        ZIP_PATH="$PARENT_DIR/Datos.zip"
    elif [ -f "$PROJECT_ROOT/Datos.zip" ]; then
        ZIP_PATH="$PROJECT_ROOT/Datos.zip"
    else
        echo "Error: Datos.zip not found. Provide the path as argument:"
        echo "  bash scripts/setup_data.sh /path/to/Datos.zip"
        exit 1
    fi
fi

if [ ! -f "$ZIP_PATH" ]; then
    echo "Error: File not found: $ZIP_PATH"
    exit 1
fi

# Check for zstd (needed to decompress .tar.zst)
if ! command -v zstd &>/dev/null; then
    echo "Error: zstd is not installed. Install it with:"
    echo "  sudo apt install zstd    (Debian/Ubuntu)"
    echo "  brew install zstd         (macOS)"
    exit 1
fi

echo "[1/4] Extracting Datos.zip..."
TMP_DIR=$(mktemp -d)
unzip -o "$ZIP_PATH" -d "$TMP_DIR" >/dev/null

echo "[2/4] Decompressing data_proy2.tar.zst..."
zstd -d "$TMP_DIR/Datos/data_proy2.tar.zst" -o "$TMP_DIR/data_proy2.tar" --force

echo "[3/4] Extracting CSV files..."
mkdir -p "$DATA_DIR"
tar -xf "$TMP_DIR/data_proy2.tar" -C "$TMP_DIR"

# The tar contains ./data/*.csv — move them to our data/data/
INNER_DATA="$TMP_DIR/data"
if [ -d "$INNER_DATA" ]; then
    cp "$INNER_DATA"/*.csv "$DATA_DIR/"
else
    echo "Error: Unexpected archive structure. Expected ./data/ inside tar."
    ls "$TMP_DIR"
    rm -rf "$TMP_DIR"
    exit 1
fi

echo "[4/4] Cleaning up temporary files..."
rm -rf "$TMP_DIR"

COUNT=$(ls "$DATA_DIR"/*.csv 2>/dev/null | wc -l)
echo ""
echo "Dataset ready. $COUNT CSV files in $DATA_DIR"