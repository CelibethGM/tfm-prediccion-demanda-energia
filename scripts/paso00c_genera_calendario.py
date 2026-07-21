"""
________________________________________________________________________________
TFM - Prediccion de Demanda Electrica a Corto Plazo en Espana
PASO 00c: Generacion del Calendario Laboral y Festivo de Espana
________________________________________________________________________________
Autores:
    - Renzo Armijo
    - Celibeth Gonzalez
    - Miguel Guerra

Descripcion:
    Genera un calendario horario (2015-2025) con variables temporales
    (hora, dia de la semana, mes, año, estacion), festivos nacionales
    de Espana (libreria holidays) y variables ciclicas (seno/coseno de
    hora, dia de la semana y mes). Es la fuente de las variables
    calendarias que se integran con el clima en el paso 04.

Fuentes:
    - Libreria `holidays` (paquete Python) - festivos nacionales de Espana

Entradas:
    - Sin entradas externas. Generacion programatica del rango horario
      y de los festivos nacionales.

Salidas:
    - data/external/calendario_espana_2015_2025.csv

Columnas generadas:
    datetime           - Marca temporal UTC horaria
    hour               - Hora del dia (0-23)
    day_of_week        - Dia de la semana (0=lunes, 6=domingo)
    day_name           - Nombre del dia de la semana
    month              - Mes (1-12)
    month_name         - Nombre del mes
    year                - Anio
    day_of_year        - Dia del anio (1-366)
    week_of_year       - Semana del anio (ISO)
    quarter            - Trimestre (1-4)
    is_weekend         - Indicador de fin de semana
    season             - Estacion del anio (Winter/Spring/Summer/Autumn)
    is_holiday_spain   - Indicador de festivo nacional espanol
    is_working_day     - Indicador de dia laboral (no fin de semana ni festivo)
    hour_sin/hour_cos  - Codificacion ciclica de la hora
    dow_sin/dow_cos    - Codificacion ciclica del dia de la semana
    month_sin/month_cos - Codificacion ciclica del mes

Dependencias:
    pip install pandas numpy holidays
________________________________________________________________________________
"""

import os
import pandas as pd
import holidays
import numpy as np

# ________________________________________________________________________________
# CONFIGURACION
# ________________________________________________________________________________

START_DATE = "2015-01-01 00:00:00"
END_DATE   = "2025-12-31 23:00:00"

OUTPUT_DIR = "data/external"
os.makedirs(OUTPUT_DIR, exist_ok=True)

ARCHIVO_SALIDA = os.path.join(OUTPUT_DIR, "calendario_espana_2015_2025.csv")

# ________________________________________________________________________________
# GENERAR RANGO HORARIO
# ________________________________________________________________________________

print("=" * 60)
print("Generando calendario horario Espana...")
print("=" * 60)

datetime_range = pd.date_range(
    start=START_DATE,
    end=END_DATE,
    freq="h",
    tz="UTC"
)

df = pd.DataFrame({
    "datetime": datetime_range
})

print(f"Registros generados: {len(df):,}")

# ________________________________________________________________________________
# VARIABLES TEMPORALES
# ________________________________________________________________________________

print("\nGenerando variables temporales...")

# Hora
df["hour"] = df["datetime"].dt.hour

# Dia semana
df["day_of_week"] = (
    df["datetime"]
    .dt.dayofweek
)

# Nombre dia
df["day_name"] = (
    df["datetime"]
    .dt.day_name()
)

# Mes
df["month"] = (
    df["datetime"]
    .dt.month
)

# Nombre mes
df["month_name"] = (
    df["datetime"]
    .dt.month_name()
)

# Anio
df["year"] = (
    df["datetime"]
    .dt.year
)

# Dia anio
df["day_of_year"] = (
    df["datetime"]
    .dt.dayofyear
)

# Semana anio
df["week_of_year"] = (
    df["datetime"]
    .dt.isocalendar()
    .week
    .astype(int)
)

# Quarter
df["quarter"] = (
    df["datetime"]
    .dt.quarter
)

# Fin semana
df["is_weekend"] = (
    df["day_of_week"]
    .isin([5, 6])
    .astype(int)
)

# ________________________________________________________________________________
# ESTACIONES
# ________________________________________________________________________________

print("Generando estaciones...")

def obtener_estacion(mes):

    if mes in [12, 1, 2]:
        return "Winter"

    elif mes in [3, 4, 5]:
        return "Spring"

    elif mes in [6, 7, 8]:
        return "Summer"

    else:
        return "Autumn"

df["season"] = (
    df["month"]
    .apply(obtener_estacion)
)

# ________________________________________________________________________________
# FESTIVOS NACIONALES
# ________________________________________________________________________________

print("Generando festivos nacionales...")

es_holidays = holidays.Spain(
    years=range(2015, 2026)
)

df["date_only"] = (
    df["datetime"]
    .dt.date
)

df["is_holiday_spain"] = (
    df["date_only"]
    .isin(es_holidays)
    .astype(int)
)

# Dia laboral
df["is_working_day"] = (
    (df["is_weekend"] == 0)
    &
    (df["is_holiday_spain"] == 0)
).astype(int)

# ________________________________________________________________________________
# VARIABLES CICLICAS
# ________________________________________________________________________________

print("Generando variables ciclicas...")

# Hora
df["hour_sin"] = (
    np.sin(2 * np.pi * df["hour"] / 24)
)

df["hour_cos"] = (
    np.cos(2 * np.pi * df["hour"] / 24)
)

# Dia semana
df["dow_sin"] = (
    np.sin(2 * np.pi * df["day_of_week"] / 7)
)

df["dow_cos"] = (
    np.cos(2 * np.pi * df["day_of_week"] / 7)
)

# Mes
df["month_sin"] = (
    np.sin(2 * np.pi * df["month"] / 12)
)

df["month_cos"] = (
    np.cos(2 * np.pi * df["month"] / 12)
)

# ________________________________________________________________________________
# LIMPIEZA
# ________________________________________________________________________________

df = df.drop(columns=["date_only"])

# ________________________________________________________________________________
# GUARDAR CSV
# ________________________________________________________________________________

print("\nGuardando calendario final...")

df.to_csv(
    ARCHIVO_SALIDA,
    index=False
)

# ________________________________________________________________________________
# RESUMEN
# ________________________________________________________________________________

print("\n" + "=" * 60)
print("CALENDARIO GENERADO")
print("=" * 60)

print(f"Archivo: {ARCHIVO_SALIDA}")

print(f"Registros: {len(df):,}")

print("\nColumnas:")

for c in df.columns:
    print(f" - {c}")

print("\nPrimeras filas:")
print(df.head())
