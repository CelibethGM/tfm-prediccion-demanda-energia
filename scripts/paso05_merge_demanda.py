"""
________________________________________________________________________________
TFM - Prediccion de Demanda Electrica a Corto Plazo en Espana
PASO 05: Integracion de la Serie de Demanda con Variables Exogenas
________________________________________________________________________________
Autores:
    - Renzo Armijo
    - Celibeth Gonzalez
    - Miguel Guerra

Descripcion:
    Combina la serie de demanda electrica limpia con el dataset
    de variables exogenas (clima + calendario) mediante un merge
    temporal (inner join por datetime). Genera el dataset de
    modelado base con la variable objetivo y todas las covariables
    exogenas alineadas horariamente.

Fuentes:
    - REE / Redeia (2015-2025) - serie limpia del paso 01
    - Open-Meteo + calendario  - variables exogenas del paso 04

Entradas:
    - data/processed/demanda_ES_2015_2025_clean.csv
      Columnas requeridas: datetime, demanda_corregida

    - data/processed/exogenas_peninsula_2015_2025.csv
      Columnas requeridas: datetime y variables exogenas

Salidas:
    - data/processed/dataset_modelado_base.csv

Columnas de salida:
    datetime            - Marca temporal UTC
    target_demand_mw    - Variable objetivo: demanda electrica en MW
    [columnas exogenas] - Variables climaticas y calendarias

Dependencias:
    pip install pandas
________________________________________________________________________________
"""

import os
import pandas as pd

# ________________________________________________________________________________
# CONFIGURACION
# ________________________________________________________________________________

ARCHIVO_DEMANDA  = "data/processed/demanda_ES_2015_2025_clean.csv"
ARCHIVO_EXOGENAS = "data/processed/exogenas_peninsula_2015_2025.csv"
ARCHIVO_SALIDA   = "data/processed/dataset_modelado_base.csv"

# ________________________________________________________________________________
# CARGA DE DATOS
# ________________________________________________________________________________

print("________________________________________________________________________________")
print("Cargando datasets...")
print("________________________________________________________________________________")

if not os.path.exists(ARCHIVO_DEMANDA):
    raise FileNotFoundError(f"Archivo no encontrado: {ARCHIVO_DEMANDA}")

if not os.path.exists(ARCHIVO_EXOGENAS):
    raise FileNotFoundError(f"Archivo no encontrado: {ARCHIVO_EXOGENAS}")

df_demanda = pd.read_csv(ARCHIVO_DEMANDA)

columnas_demanda = ["datetime", "demanda_corregida"]
faltantes = [c for c in columnas_demanda if c not in df_demanda.columns]
if faltantes:
    raise ValueError(f"Columnas faltantes en el CSV de demanda: {faltantes}")

df_exo = pd.read_csv(ARCHIVO_EXOGENAS)

if "datetime" not in df_exo.columns:
    raise ValueError("El CSV de exogenas no contiene la columna 'datetime'.")

# ________________________________________________________________________________
# NORMALIZACION DE FECHAS
# ________________________________________________________________________________

df_demanda["datetime"] = pd.to_datetime(df_demanda["datetime"], utc=True)
df_exo["datetime"]     = pd.to_datetime(df_exo["datetime"], utc=True)

# ________________________________________________________________________________
# SELECCION Y RENOMBRADO DE LA VARIABLE OBJETIVO
# ________________________________________________________________________________

df_demanda = df_demanda[["datetime", "demanda_corregida"]].rename(
    columns={"demanda_corregida": "target_demand_mw"}
)

# ________________________________________________________________________________
# MERGE DEMANDA + EXOGENAS
# ________________________________________________________________________________

print("Ejecutando merge demanda + exogenas...")

df = pd.merge(df_demanda, df_exo, on="datetime", how="inner")
df = df.sort_values("datetime")

# ________________________________________________________________________________
# AUDITORIA DE CONTINUIDAD TEMPORAL
# ________________________________________________________________________________

rango = pd.date_range(
    start=df["datetime"].min(),
    end=df["datetime"].max(),
    freq="h",
    tz="UTC"
)

horas_faltantes = rango.difference(df["datetime"])
print(f"Horas faltantes en el rango: {len(horas_faltantes)}")

duplicados = df.duplicated(subset=["datetime"]).sum()
print(f"Duplicados en datetime     : {duplicados}")

# ________________________________________________________________________________
# VALIDACION FINAL
# ________________________________________________________________________________

print("Validando dataset de modelado base...")
print(f"Registros finales : {len(df):,}")
print("Nulos por columna:")
print(df.isnull().sum().to_string())

# ________________________________________________________________________________
# ESTADISTICOS DE LA VARIABLE OBJETIVO
# ________________________________________________________________________________

print("Estadisticos de target_demand_mw:")
print(df["target_demand_mw"].describe().to_string())

# ________________________________________________________________________________
# EXPORTACION
# ________________________________________________________________________________

print("Guardando dataset de modelado base...")
df.to_csv(ARCHIVO_SALIDA, index=False)

# ________________________________________________________________________________
# RESUMEN
# ________________________________________________________________________________

print("________________________________________________________________________________")
print("Paso 05 completado")
print("________________________________________________________________________________")
print(f"Archivo generado  : {ARCHIVO_SALIDA}")
print(f"Registros totales : {len(df):,}")
print(f"Columnas totales  : {len(df.columns)}")
print("Columnas incluidas:")
for col in df.columns:
    print(f"  - {col}")
