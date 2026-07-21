"""
________________________________________________________________________________
TFM - Prediccion de Demanda Electrica a Corto Plazo en Espana
PASO 00b: Descarga de Variables Climaticas (Open-Meteo Historical API)
________________________________________________________________________________
Autores:
    - Renzo Armijo
    - Celibeth Gonzalez
    - Miguel Guerra

Descripcion:
    Descarga variables meteorologicas horarias para cinco puntos
    representativos de la Peninsula Iberica (Madrid, Bilbao, Valencia,
    Sevilla, Galicia) desde la API historica de Open-Meteo para el
    periodo 2015-2025. Genera un dataset regional (una fila por
    region y hora) y un dataset promediado a nivel peninsular (media
    simple de las cinco regiones por hora), que es el que consumen
    los pasos posteriores del pipeline como variable exogena.

Fuentes:
    - Open-Meteo Historical API: https://archive-api.open-meteo.com/v1/archive
      Variables: temperature_2m, relative_humidity_2m, wind_speed_10m,
                 precipitation
      Puntos: Madrid, Bilbao, Valencia, Sevilla, Galicia

Entradas:
    - Sin entradas externas. Descarga directa desde la API.

Salidas:
    - data/external/clima_peninsula_regiones_2015_2025.csv
    - data/external/clima_peninsula_promedio_2015_2025.csv

Columnas generadas:
    datetime              - Marca temporal UTC
    temperature_2m        - Temperatura a 2m (grados C)
    relative_humidity_2m  - Humedad relativa a 2m (%)
    wind_speed_10m        - Velocidad del viento a 10m (km/h)
    precipitation         - Precipitacion acumulada (mm)
    region                - Punto peninsular de medicion (solo en el CSV regional)

Dependencias:
    pip install pandas numpy openmeteo-requests requests-cache retry-requests
________________________________________________________________________________
"""

import os

try:
    import openmeteo_requests
except ImportError as e:
    raise ImportError(
        "Instalar con: pip install openmeteo-requests"
    ) from e

import pandas as pd
import numpy as np
import requests_cache
from retry_requests import retry

# ________________________________________________________________________________
# CONFIGURACION
# ________________________________________________________________________________

OUTPUT_DIR = "data/external"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SALIDA_REGIONES  = os.path.join(OUTPUT_DIR, "clima_peninsula_regiones_2015_2025.csv")
SALIDA_PROMEDIO  = os.path.join(OUTPUT_DIR, "clima_peninsula_promedio_2015_2025.csv")

# Puntos representativos de la peninsula iberica
PUNTOS = {
    "Madrid": (40.4168, -3.7038),
    "Bilbao": (43.2630, -2.9350),
    "Valencia": (39.4699, -0.3763),
    "Sevilla": (37.3891, -5.9845),
    "Galicia": (42.8782, -8.5448)
}

START_DATE = "2015-01-01"
END_DATE   = "2025-12-31"

VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "precipitation"
]

# ________________________________________________________________________________
# CLIENTE OPEN-METEO
# ________________________________________________________________________________

cache_session = requests_cache.CachedSession(
    '.cache',
    expire_after=-1
)

retry_session = retry(
    cache_session,
    retries=5,
    backoff_factor=0.2
)

openmeteo = openmeteo_requests.Client(
    session=retry_session
)

url = "https://archive-api.open-meteo.com/v1/archive"

# ________________________________________________________________________________
# DESCARGA
# ________________________________________________________________________________

dfs = []

for nombre, (lat, lon) in PUNTOS.items():

    print("=" * 60)
    print(f"Descargando clima: {nombre}")
    print("=" * 60)

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": VARIABLES
    }

    responses = openmeteo.weather_api(
        url,
        params=params
    )

    response = responses[0]

    hourly = response.Hourly()

    hourly_data = {
        "datetime": pd.date_range(
            start=pd.to_datetime(
                hourly.Time(),
                unit="s",
                utc=True
            ),
            end=pd.to_datetime(
                hourly.TimeEnd(),
                unit="s",
                utc=True
            ),
            freq=pd.Timedelta(
                seconds=hourly.Interval()
            ),
            inclusive="left"
        )
    }

    hourly_data["temperature_2m"] = (
        hourly.Variables(0).ValuesAsNumpy()
    )

    hourly_data["relative_humidity_2m"] = (
        hourly.Variables(1).ValuesAsNumpy()
    )

    hourly_data["wind_speed_10m"] = (
        hourly.Variables(2).ValuesAsNumpy()
    )

    hourly_data["precipitation"] = (
        hourly.Variables(3).ValuesAsNumpy()
    )

    df = pd.DataFrame(hourly_data)

    df["region"] = nombre

    dfs.append(df)

# ________________________________________________________________________________
# DATASET COMPLETO
# ________________________________________________________________________________

df_all = pd.concat(
    dfs,
    ignore_index=True
)

# Guardar dataset completo regional
df_all.to_csv(
    SALIDA_REGIONES,
    index=False
)

print("\nDataset regional guardado.")

# ________________________________________________________________________________
# PROMEDIO PENINSULAR
# ________________________________________________________________________________

print("\nCalculando clima promedio peninsular...")

df_peninsula = (
    df_all
    .groupby("datetime")[
        [
            "temperature_2m",
            "relative_humidity_2m",
            "wind_speed_10m",
            "precipitation"
        ]
    ]
    .mean()
    .reset_index()
)

# ________________________________________________________________________________
# GUARDAR CSV FINAL
# ________________________________________________________________________________

df_peninsula.to_csv(
    SALIDA_PROMEDIO,
    index=False
)

print("\n" + "=" * 60)
print("DESCARGA COMPLETADA")
print("=" * 60)

print(
    f"Registros finales: "
    f"{len(df_peninsula):,}"
)

print("\nPrimeras filas:")
print(df_peninsula.head())
