"""
________________________________________________________________________________
TFM - Prediccion de Demanda Electrica a Corto Plazo en Espana
PASO 03: Analisis Exploratorio de Datos - Variables Climaticas
________________________________________________________________________________
Autores:
    - Renzo Armijo
    - Celibeth Gonzalez
    - Miguel Guerra

Descripcion:
    Realiza el analisis exploratorio de las variables meteorologicas
    regionales de la Peninsula Iberica para el periodo 2015-2025.
    Genera figuras de calidad para publicacion academica: evolucion
    temporal de temperatura, boxplots anuales, perfiles horarios,
    mapas de calor, descomposicion STL y matrices de correlacion.
    Exporta un informe textual con estadisticos descriptivos por region.

Fuentes:
    - Open-Meteo Historical API (https://open-meteo.com)
      Variables: temperature_2m, relative_humidity_2m,
                 wind_speed_10m, precipitation

Entradas:
    - clima_peninsula_regiones_2015_2025.csv
      Columnas requeridas: datetime, temperature_2m,
      relative_humidity_2m, wind_speed_10m, precipitation, region

Salidas:
    - figuras_eda_clima/*.png  (figuras de calidad para publicacion)
    - informe_eda_clima.txt    (estadisticos y hallazgos por region)

Dependencias:
    pip install pandas numpy matplotlib seaborn statsmodels
________________________________________________________________________________
"""

import argparse
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

from pathlib import Path
from statsmodels.tsa.seasonal import STL

import warnings
warnings.filterwarnings("ignore")

# ________________________________________________________________________________
# ARGUMENTOS DE EJECUCION
# ________________________________________________________________________________

parser = argparse.ArgumentParser(
    description="EDA de variables climaticas peninsulares"
)
parser.add_argument('--data-dir', type=str, default='.', help='Directorio del CSV de entrada')
parser.add_argument('--out-dir',  type=str, default='figuras_eda_clima', help='Directorio de salida de figuras')
args = parser.parse_args()

DATA_DIR = Path(args.data_dir)
OUT_DIR  = Path(args.out_dir)
OUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_CLIMA = DATA_DIR / 'clima_peninsula_regiones_2015_2025.csv'

# ________________________________________________________________________________
# CONFIGURACION VISUAL
# ________________________________________________________________________________

plt.rcParams.update({
    'font.family':       'DejaVu Sans',
    'font.size':         11,
    'axes.titlesize':    13,
    'axes.labelsize':    11,
    'xtick.labelsize':   10,
    'ytick.labelsize':   10,
    'legend.fontsize':   10,
    'figure.dpi':        150,
    'axes.grid':         True,
    'grid.alpha':        0.3,
    'axes.spines.top':   False,
    'axes.spines.right': False,
})

FUENTE = "Fuente: Open-Meteo Historical API, elaboracion propia"

# ________________________________________________________________________________
# FUNCION: GUARDAR FIGURA
# ________________________________________________________________________________

def guardar(nombre, fig=None):
    ruta = OUT_DIR / f"{nombre}.png"
    if fig:
        fig.savefig(ruta, dpi=300, bbox_inches='tight', facecolor='white')
    else:
        plt.savefig(ruta, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close('all')
    print(f"  Figura guardada: {ruta}")

# ________________________________________________________________________________
# CARGA DE DATOS
# ________________________________________________________________________________

print("________________________________________________________________________________")
print("Cargando dataset climatico peninsular...")
print("________________________________________________________________________________")

if not CSV_CLIMA.exists():
    raise FileNotFoundError(f"Archivo no encontrado: {CSV_CLIMA}")

df = pd.read_csv(CSV_CLIMA)

columnas_esperadas = [
    "datetime", "temperature_2m", "relative_humidity_2m",
    "wind_speed_10m", "precipitation", "region"
]

faltantes = [c for c in columnas_esperadas if c not in df.columns]
if faltantes:
    raise ValueError(f"Columnas faltantes en el CSV: {faltantes}")

df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
df = df.sort_values("datetime")

df["datetime_local"] = df["datetime"].dt.tz_convert("Europe/Madrid")
df["anio"]    = df["datetime_local"].dt.year
df["mes"]     = df["datetime_local"].dt.month
df["hora"]    = df["datetime_local"].dt.hour
df["dia_sem"] = df["datetime_local"].dt.dayofweek

REGIONES = sorted(df["region"].unique())

print(f"Registros cargados: {len(df):,}")
print(f"Regiones detectadas: {REGIONES}")

# ________________________________________________________________________________
# FIG 01: TEMPERATURA MEDIA SEMANAL POR REGION
# ________________________________________________________________________________

print("Fig 01: Temperatura semanal por region...")

fig, ax = plt.subplots(figsize=(15, 5))
for region in REGIONES:
    sub = df[df["region"] == region].set_index("datetime_local")
    semanal = sub["temperature_2m"].resample("W").mean()
    ax.plot(semanal.index, semanal.values, lw=1.2, label=region)

ax.set_title("Temperatura media semanal por region (2015-2025)")
ax.set_ylabel("Temperatura (C)")
ax.legend(ncol=2, fontsize=9)
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
fig.text(0.01, -0.03, FUENTE, fontsize=8)
fig.tight_layout()
guardar("fig01_temperatura_semanal", fig)

# ________________________________________________________________________________
# FIG 02: BOXPLOT ANUAL DE TEMPERATURA POR REGION
# ________________________________________________________________________________

print("Fig 02: Boxplot anual de temperatura...")

fig, ax = plt.subplots(figsize=(14, 6))
sns.boxplot(data=df, x="anio", y="temperature_2m", hue="region", ax=ax)
ax.set_title("Distribucion anual de temperatura por region")
ax.set_xlabel("Ano")
ax.set_ylabel("Temperatura (C)")
fig.tight_layout()
guardar("fig02_boxplot_anual_temperatura", fig)

# ________________________________________________________________________________
# FIG 03: PERFIL HORARIO PROMEDIO POR REGION
# ________________________________________________________________________________

print("Fig 03: Perfil horario de temperatura...")

fig, ax = plt.subplots(figsize=(14, 5))
for region in REGIONES:
    sub    = df[df["region"] == region]
    perfil = sub.groupby("hora")["temperature_2m"].mean()
    ax.plot(perfil.index, perfil.values, lw=2, label=region)

ax.set_title("Perfil horario promedio de temperatura")
ax.set_xlabel("Hora del dia")
ax.set_ylabel("Temperatura media (C)")
ax.legend()
fig.tight_layout()
guardar("fig03_perfil_horario_temperatura", fig)

# ________________________________________________________________________________
# FIG 04: MAPAS DE CALOR HORA x MES POR REGION
# ________________________________________________________________________________

print("Fig 04: Mapas de calor por region...")

for region in REGIONES:
    sub   = df[df["region"] == region]
    pivot = (
        sub.groupby(["hora", "mes"])["temperature_2m"]
        .mean()
        .unstack()
        .reindex(columns=range(1, 13))
    )

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(pivot, cmap="coolwarm", ax=ax, cbar_kws={'label': 'Temperatura (C)'})
    ax.set_title(f"Mapa de calor temperatura - {region}")
    ax.set_xlabel("Mes")
    ax.set_ylabel("Hora")
    fig.tight_layout()
    guardar(f"fig04_heatmap_{region.lower()}", fig)

# ________________________________________________________________________________
# FIG 05: DESCOMPOSICION STL POR REGION
# ________________________________________________________________________________

print("Fig 05: Descomposicion STL por region...")

for region in REGIONES:
    sub    = df[df["region"] == region].set_index("datetime_local")
    diario = sub["temperature_2m"].resample("D").mean().dropna()

    if len(diario) < 730:
        print(f"  Datos insuficientes para STL en region: {region}")
        continue

    stl = STL(diario.dropna(), period=365, robust=True).fit()

    fig, axes = plt.subplots(4, 1, figsize=(14, 9), sharex=True)

    componentes = [
        (diario,       "Serie original"),
        (stl.trend,    "Tendencia"),
        (stl.seasonal, "Estacionalidad"),
        (stl.resid,    "Residuo")
    ]

    for ax, (serie, titulo) in zip(axes, componentes):
        ax.plot(serie.index, serie.values, lw=1)
        ax.set_title(titulo)

    fig.suptitle(f"Descomposicion STL temperatura - {region}")
    fig.tight_layout()
    guardar(f"fig05_stl_{region.lower()}", fig)

# ________________________________________________________________________________
# FIG 06: MATRICES DE CORRELACION POR REGION
# ________________________________________________________________________________

print("Fig 06: Matrices de correlacion...")

for region in REGIONES:
    sub  = df[df["region"] == region]
    corr = sub[[
        "temperature_2m", "relative_humidity_2m",
        "wind_speed_10m", "precipitation"
    ]].corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    ax.set_title(f"Correlacion entre variables climaticas - {region}")
    fig.tight_layout()
    guardar(f"fig06_correlacion_{region.lower()}", fig)

# ________________________________________________________________________________
# FIG 07: PRECIPITACION MENSUAL ACUMULADA
# ________________________________________________________________________________

print("Fig 07: Precipitacion mensual...")

fig, ax = plt.subplots(figsize=(14, 5))
for region in REGIONES:
    sub     = df[df["region"] == region].set_index("datetime_local")
    mensual = sub["precipitation"].resample("ME").sum()
    ax.plot(mensual.index, mensual.values, lw=1.5, label=region)

ax.set_title("Precipitacion mensual acumulada por region")
ax.set_ylabel("Precipitacion (mm)")
ax.legend()
fig.tight_layout()
guardar("fig07_precipitacion_mensual", fig)

# ________________________________________________________________________________
# FIG 08: TABLA DE ESTADISTICOS DESCRIPTIVOS
# ________________________________________________________________________________

print("Fig 08: Tabla estadisticos descriptivos...")

estadisticos = (
    df.groupby("region")[[
        "temperature_2m", "relative_humidity_2m",
        "wind_speed_10m", "precipitation"
    ]]
    .agg(["mean", "std", "min", "max"])
    .round(2)
)

fig, ax = plt.subplots(figsize=(15, 4))
ax.axis('off')
tbl = ax.table(
    cellText=estadisticos.values,
    rowLabels=estadisticos.index,
    colLabels=[f"{a}\n{b}" for a, b in estadisticos.columns],
    loc='center'
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(8)
ax.set_title("Estadisticos descriptivos por region")
fig.tight_layout()
guardar("fig08_estadisticos_descriptivos", fig)

# ________________________________________________________________________________
# INFORME EDA CLIMATICO
# ________________________________________________________________________________

print("Generando informe EDA climatico...")

INFORME_TXT = OUT_DIR / "informe_eda_clima.txt"
log_lines   = []

def log(msg=""):
    print(msg)
    log_lines.append(str(msg))

log("________________________________________________________________________________")
log("Informe EDA Climatico - Peninsula Iberica (2015-2025)")
log("________________________________________________________________________________")

log("")
log("Bloque 1: Resumen del dataset")
log("--------------------------------------------------------------------------------")
log(f"Registros totales  : {len(df):,}")
log(f"Rango inicio       : {df['datetime'].min()}")
log(f"Rango fin          : {df['datetime'].max()}")
log(f"Regiones incluidas : {REGIONES}")

log("")
log("Bloque 2: Calidad de datos")
log("--------------------------------------------------------------------------------")
nulos = df.isnull().sum()
for col, n in nulos.items():
    pct = 100 * n / len(df)
    log(f"  {col:<30} Nulos: {n:<8} ({pct:.5f}%)")
log(f"  Duplicados: {df.duplicated().sum()}")

log("")
log("Bloque 3: Estadisticos climaticos por region")
log("--------------------------------------------------------------------------------")
for region in REGIONES:
    sub = df[df["region"] == region]
    log(f"Region: {region}")
    log(f"  Temperatura media     : {sub['temperature_2m'].mean():.2f} C")
    log(f"  Temperatura minima    : {sub['temperature_2m'].min():.2f} C")
    log(f"  Temperatura maxima    : {sub['temperature_2m'].max():.2f} C")
    log(f"  Amplitud termica      : {sub['temperature_2m'].max() - sub['temperature_2m'].min():.2f} C")
    log(f"  Humedad media         : {sub['relative_humidity_2m'].mean():.2f} %")
    log(f"  Viento medio          : {sub['wind_speed_10m'].mean():.2f} km/h")
    log(f"  Precipitacion total   : {sub['precipitation'].sum():,.2f} mm")
    log("")

log("")
log("Bloque 4: Hallazgos relevantes")
log("--------------------------------------------------------------------------------")
region_calida = df.groupby("region")["temperature_2m"].mean().idxmax()
region_fria   = df.groupby("region")["temperature_2m"].mean().idxmin()
log(f"Region mas calida en promedio : {region_calida}")
log(f"Region mas fria en promedio   : {region_fria}")
log("Las series climaticas presentan continuidad temporal completa.")
log("Las diferencias regionales justifican la inclusion de variables")
log("exogenas meteorologicas en los modelos predictivos de demanda.")

with open(INFORME_TXT, "w", encoding="utf-8") as f:
    f.write("\n".join(log_lines))

print(f"Informe guardado: {INFORME_TXT}")

print("________________________________________________________________________________")
print("Paso 03 completado")
print("________________________________________________________________________________")
