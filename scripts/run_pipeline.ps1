# Orquesta la ejecucion completa del pipeline paso00 -> paso06.
# Equivalente en PowerShell de scripts/run_pipeline.sh - mismo orden, mismos
# comandos (ver README.md "Ejecucion del pipeline de preprocesamiento").
# Uso (desde la raiz del repo, con el venv activado):
#   .\scripts\run_pipeline.ps1
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "=== [1/9] paso00: descarga REE ==="
python scripts/paso00_descarga_ree.py

Write-Host "=== [2/9] paso00b: descarga clima (Open-Meteo) ==="
python scripts/paso00b_descarga_clima.py

Write-Host "=== [3/9] paso00c: generacion calendario laboral/festivo ==="
python scripts/paso00c_genera_calendario.py

Write-Host "=== [4/9] paso01: extraccion y calidad ==="
python scripts/paso01_extraccion_calidad.py

Write-Host "=== [5/9] paso02: EDA demanda ==="
python scripts/paso02_eda_demanda.py --data-dir data/processed --out-dir results/figures/eda_demanda

Write-Host "=== [6/9] paso03: EDA clima ==="
python scripts/paso03_eda_clima.py --data-dir data/external --out-dir results/figures/eda_clima

Write-Host "=== [7/9] paso04: merge variables exogenas ==="
python scripts/paso04_merge_exogenas.py

Write-Host "=== [8/9] paso05: merge demanda + exogenas ==="
python scripts/paso05_merge_demanda.py

Write-Host "=== [9/9] paso06: feature engineering ==="
python scripts/paso06_feature_engineering.py

Write-Host "=== Pipeline completo. dataset_modelado_final.csv listo para notebooks/modelado_comparativo.ipynb ==="
