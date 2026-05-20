"""
________________________________________________________________________________
TFM - Prediccion de Demanda Electrica a Corto Plazo en Espana
PASO 00: Descarga de Datos de Demanda Real desde la API de REE/Redeia
________________________________________________________________________________
Autores:
    - Renzo Armijo
    - Celibeth Gonzalez
    - Miguel Guerra

Descripcion:
    Descarga la serie horaria de demanda electrica peninsular espanola
    desde la API publica de REE/Redeia (apidatos.ree.es) para el periodo
    2015-2025, con resolucion horaria y ambito geografico peninsular.
    Los datos se almacenan en formato CSV y Excel.

Fuentes:
    - REE / Redeia API: https://apidatos.ree.es
      Indicador: demanda/evolucion
      Ambito: sistema electrico peninsular (geo_ids=8741)
      Resolucion: horaria (time_trunc=hour)

Entradas:
    - Sin entradas externas. Descarga directa desde la API.

Salidas:
    - demanda_real_2015_2025.csv
    - demanda_real_2015_2025.xlsx

Columnas generadas:
    datetime           - Marca temporal UTC sin zona horaria (YYYY-MM-DD HH:MM:SS)
    demanda_real_mw    - Demanda real peninsular en MW

Dependencias:
    pip install pandas requests openpyxl
________________________________________________________________________________
"""

import os
import time
import requests
import pandas as pd

from calendar import monthrange

# ________________________________________________________________________________
# CONFIGURACION
# ________________________________________________________________________________

BASE_URL = "https://apidatos.ree.es/es/datos/demanda/evolucion"

HEADERS = {
    "Accept": "application/json",
    "User-Agent": "Mozilla/5.0"
}

OUTPUT_DIR = r"E:\UNIR\TFM\test codigo\data_Horaria_2015_2025"

os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_CSV = os.path.join(OUTPUT_DIR, "demanda_real_2015_2025.csv")

OUTPUT_EXCEL = os.path.join(OUTPUT_DIR, "demanda_real_2015_2025.xlsx")

START_YEAR = 2015
END_YEAR   = 2025

# ________________________________________________________________________________
# CONTENEDOR DE DATOS
# ________________________________________________________________________________

all_dataframes = []

# ________________________________________________________________________________
# FUNCION: CONSULTA MENSUAL A LA API
# ________________________________________________________________________________

def consultar_mes(year, month):
    """
    Consulta la API de REE para un mes concreto y retorna un DataFrame
    con la demanda horaria real. Retorna None si la consulta falla.
    """

    print(f"Consultando: {year}-{month:02d}")

    last_day   = monthrange(year, month)[1]
    start_date = f"{year}-{month:02d}-01T00:00"
    end_date   = f"{year}-{month:02d}-{last_day}T23:59"

    params = {
        "start_date": start_date,
        "end_date":   end_date,
        "time_trunc": "hour",
        "geo_trunc":  "electric_system",
        "geo_limit":  "peninsular",
        "geo_ids":    "8741"
    }

    try:
        response = requests.get(
            BASE_URL,
            params=params,
            headers=HEADERS,
            timeout=60
        )

        if response.status_code != 200:
            print(f"  Error HTTP {response.status_code} en {year}-{month:02d}")
            return None

        data = response.json()
        rows = []

        # Extraer unicamente series de demanda
        for serie in data["included"]:
            nombre_serie = serie["type"]
            if "demanda" not in nombre_serie.lower():
                continue
            for v in serie["attributes"]["values"]:
                rows.append({
                    "datetime":        v.get("datetime"),
                    "demanda_real_mw": v.get("value")
                })

        if not rows:
            print(f"  Sin datos para {year}-{month:02d}")
            return None

        df = pd.DataFrame(rows)

        # Normalizar datetime a UTC sin zona horaria
        df["datetime"] = (
            pd.to_datetime(df["datetime"], utc=True)
            .dt.tz_convert(None)
        )

        df = df.sort_values("datetime")

        print(f"  Registros descargados: {len(df)}")

        return df

    except Exception as e:
        print(f"  Error en {year}-{month:02d}: {e}")
        return None

# ________________________________________________________________________________
# DESCARGA MASIVA POR MES
# ________________________________________________________________________________

print("Iniciando descarga masiva REE (2015-2025)...")

for year in range(START_YEAR, END_YEAR + 1):
    for month in range(1, 13):
        df_mes = consultar_mes(year, month)
        if df_mes is not None:
            all_dataframes.append(df_mes)
        time.sleep(2)  # Pausa para respetar limites de la API

# ________________________________________________________________________________
# VALIDACION POST-DESCARGA
# ________________________________________________________________________________

if len(all_dataframes) == 0:
    raise ValueError("No se descargo ningun dato. Verificar conectividad con la API.")

# ________________________________________________________________________________
# CONSOLIDACION Y LIMPIEZA
# ________________________________________________________________________________

print("Consolidando dataframes mensuales...")

df_final = pd.concat(all_dataframes, ignore_index=True)

df_final = df_final.dropna(subset=["datetime"])
df_final = df_final.sort_values(by="datetime")

registros_antes = len(df_final)
df_final = df_final.drop_duplicates(subset=["datetime"])
registros_despues = len(df_final)

df_final = df_final.reset_index(drop=True)

# ________________________________________________________________________________
# RESUMEN DEL DATASET FINAL
# ________________________________________________________________________________

print("________________________________________________________________________________")
print("Dataset final")
print("________________________________________________________________________________")
print(f"Registros totales : {len(df_final):,}")
print(f"Duplicados eliminados : {registros_antes - registros_despues}")
print(f"Rango temporal inicio : {df_final['datetime'].min()}")
print(f"Rango temporal fin    : {df_final['datetime'].max()}")

# ________________________________________________________________________________
# EXPORTACION
# ________________________________________________________________________________

print("Guardando CSV...")
df_final.to_csv(OUTPUT_CSV, index=False)
print(f"CSV: {OUTPUT_CSV}")

print("Guardando Excel...")
df_final.to_excel(OUTPUT_EXCEL, index=False)
print(f"Excel: {OUTPUT_EXCEL}")

print("________________________________________________________________________________")
print("Paso 00 completado")
print("________________________________________________________________________________")
