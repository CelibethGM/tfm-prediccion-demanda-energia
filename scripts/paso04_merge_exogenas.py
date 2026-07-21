"""
________________________________________________________________________________
TFM - Prediccion de Demanda Electrica a Corto Plazo en Espana
PASO 04: Integracion de Variables Exogenas (Clima + Calendario)
________________________________________________________________________________
Autores:
    - Renzo Armijo
    - Celibeth Gonzalez
    - Miguel Guerra

Descripcion:
    Combina el dataset climatico promedio peninsular con el calendario
    laboral espanol mediante un merge temporal (inner join por datetime).
    Genera el dataset unificado de variables exogenas listo para ser
    integrado con la serie de demanda en el paso siguiente.

Fuentes:
    - Open-Meteo Historical API - variables meteorologicas
    - Calendario oficial de festivos nacionales de Espana

Entradas:
    - data/external/clima_peninsula_promedio_2015_2025.csv
      Columnas requeridas: datetime, temperature_2m,
      relative_humidity_2m, wind_speed_10m, precipitation

    - data/external/calendario_espana_2015_2025.csv
      Columnas requeridas: datetime y variables calendarias

Salidas:
    - data/processed/exogenas_peninsula_2015_2025.csv

Columnas de salida:
    datetime            - Marca temporal UTC
    temperature_2m      - Temperatura a 2m (grados C)
    relative_humidity_2m - Humedad relativa a 2m (%)
    wind_speed_10m      - Velocidad del viento a 10m (km/h)
    precipitation       - Precipitacion acumulada (mm)
    [columnas calendario]

Dependencias:
    pip install pandas
________________________________________________________________________________
"""

import os
import pandas as pd

# ________________________________________________________________________________
# CONFIGURACION
# ________________________________________________________________________________

ARCHIVO_CLIMA      = "data/external/clima_peninsula_promedio_2015_2025.csv"
ARCHIVO_CALENDARIO = "data/external/calendario_espana_2015_2025.csv"
ARCHIVO_SALIDA     = "data/processed/exogenas_peninsula_2015_2025.csv"

# ________________________________________________________________________________
# CARGA DE DATOS
# ________________________________________________________________________________

print("________________________________________________________________________________")
print("Cargando datasets...")
print("________________________________________________________________________________")

if not os.path.exists(ARCHIVO_CLIMA):
    raise FileNotFoundError(f"Archivo no encontrado: {ARCHIVO_CLIMA}")

if not os.path.exists(ARCHIVO_CALENDARIO):
    raise FileNotFoundError(f"Archivo no encontrado: {ARCHIVO_CALENDARIO}")

df_clima = pd.read_csv(ARCHIVO_CLIMA)

columnas_clima = [
    "datetime", "temperature_2m", "relative_humidity_2m",
    "wind_speed_10m", "precipitation"
]
faltantes = [c for c in columnas_clima if c not in df_clima.columns]
if faltantes:
    raise ValueError(f"Columnas faltantes en el CSV de clima: {faltantes}")

df_cal = pd.read_csv(ARCHIVO_CALENDARIO)

if "datetime" not in df_cal.columns:
    raise ValueError("El CSV de calendario no contiene la columna 'datetime'.")

# ________________________________________________________________________________
# NORMALIZACION DE FECHAS
# ________________________________________________________________________________

df_clima["datetime"] = pd.to_datetime(df_clima["datetime"], utc=True)
df_cal["datetime"]   = pd.to_datetime(df_cal["datetime"], utc=True)

# ________________________________________________________________________________
# MERGE CLIMA + CALENDARIO
# ________________________________________________________________________________

print("Ejecutando merge clima + calendario...")

df = pd.merge(df_clima, df_cal, on="datetime", how="inner")
df = df.sort_values("datetime")

registros_antes = len(df)
df = df.drop_duplicates(subset=["datetime"])
registros_despues = len(df)

print(f"Duplicados eliminados: {registros_antes - registros_despues}")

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

# ________________________________________________________________________________
# VALIDACION FINAL
# ________________________________________________________________________________

print("Validando dataset exogeno integrado...")
print(f"Registros finales : {len(df):,}")
print("Nulos por columna:")
print(df.isnull().sum().to_string())

# ________________________________________________________________________________
# EXPORTACION
# ________________________________________________________________________________

print("Guardando dataset exogeno...")
df.to_csv(ARCHIVO_SALIDA, index=False)

# ________________________________________________________________________________
# RESUMEN
# ________________________________________________________________________________

print("________________________________________________________________________________")
print("Paso 04 completado")
print("________________________________________________________________________________")
print(f"Archivo generado  : {ARCHIVO_SALIDA}")
print(f"Registros totales : {len(df):,}")
print(f"Columnas totales  : {len(df.columns)}")
print("Columnas incluidas:")
for col in df.columns:
    print(f"  - {col}")
