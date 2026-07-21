#!/usr/bin/env bash
# Orquesta la ejecucion completa del pipeline paso00 -> paso06.
# Refleja exactamente los comandos documentados en README.md ("Ejecucion del
# pipeline de preprocesamiento"). Usa la estructura data/raw|processed|external
# en todos los pasos.
# Uso: bash scripts/run_pipeline.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

echo "=== [1/9] paso00: descarga REE ==="
python scripts/paso00_descarga_ree.py

echo "=== [2/9] paso00b: descarga clima (Open-Meteo) ==="
python scripts/paso00b_descarga_clima.py

echo "=== [3/9] paso00c: generacion calendario laboral/festivo ==="
python scripts/paso00c_genera_calendario.py

echo "=== [4/9] paso01: extraccion y calidad ==="
python scripts/paso01_extraccion_calidad.py

echo "=== [5/9] paso02: EDA demanda ==="
python scripts/paso02_eda_demanda.py --data-dir data/processed --out-dir results/figures/eda_demanda

echo "=== [6/9] paso03: EDA clima ==="
python scripts/paso03_eda_clima.py --data-dir data/external --out-dir results/figures/eda_clima

echo "=== [7/9] paso04: merge variables exogenas ==="
python scripts/paso04_merge_exogenas.py

echo "=== [8/9] paso05: merge demanda + exogenas ==="
python scripts/paso05_merge_demanda.py

echo "=== [9/9] paso06: feature engineering ==="
python scripts/paso06_feature_engineering.py

echo "=== Pipeline completo. dataset_modelado_final.csv listo para notebooks/modelado_comparativo.ipynb ==="
