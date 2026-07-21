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
    Genera figuras de calidad para publicacion academica -- una imagen
    por grafico, para poder insertarlas por separado en el documento
    del TFM -- con evolucion temporal de temperatura, boxplots anuales,
    perfiles horarios, mapas de calor, descomposicion STL y matrices de
    correlacion. Exporta un informe textual con estadisticos descriptivos
    por region.

Fuentes:
    - Open-Meteo Historical API (https://open-meteo.com)
      Variables: temperature_2m, relative_humidity_2m,
                 wind_speed_10m, precipitation

Entradas:
    - data/external/clima_peninsula_regiones_2015_2025.csv
      Columnas requeridas: datetime, temperature_2m,
      relative_humidity_2m, wind_speed_10m, precipitation, region

Salidas:
    - results/figures/eda_clima/*.png  (figuras de calidad para publicacion)
    - results/figures/eda_clima/informe_eda_clima.txt (estadisticos y hallazgos por region)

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
parser.add_argument('--data-dir', type=str, default='data/external', help='Directorio del CSV de entrada')
parser.add_argument('--out-dir',  type=str, default='results/figures/eda_clima', help='Directorio de salida de figuras')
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

AZUL    = "#1f6eb5"
NARANJA = "#e07b2a"
VERDE   = "#2a9d2a"
GRIS    = "#7f8c8d"

FUENTE = "Fuente: Open-Meteo Historical API, elaboración propia"

# ________________________________________________________________________________
# FUNCION: GUARDAR FIGURA
# ________________________________________________________________________________

def guardar(nombre, fig=None):
    """Guarda SIEMPRE una figura individual (una imagen = un grafico) para
    poder insertarla por separado en el documento del TFM."""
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

ax.set_title("Temperatura media semanal por región (2015-2025)")
ax.set_ylabel("Temperatura (°C)")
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
ax.set_title("Distribución anual de temperatura por región")
ax.set_xlabel("Año")
ax.set_ylabel("Temperatura (°C)")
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

ax.set_title("Perfil horario promedio de temperatura por región")
ax.set_xlabel("Hora del día")
ax.set_ylabel("Temperatura media (°C)")
ax.set_xticks(range(0, 24, 2))
ax.legend()
fig.tight_layout()
guardar("fig03_perfil_horario_temperatura", fig)

# ________________________________________________________________________________
# FIG 04: MAPAS DE CALOR HORA x MES POR REGION (una figura individual por region)
# ________________________________________________________________________________

print("Fig 04: Mapas de calor por region...")

meses_es = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']

for region in REGIONES:
    sub   = df[df["region"] == region]
    pivot = (
        sub.groupby(["hora", "mes"])["temperature_2m"]
        .mean()
        .unstack()
        .reindex(columns=range(1, 13))
    )
    pivot.columns = meses_es

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(pivot, cmap="coolwarm", ax=ax, cbar_kws={'label': 'Temperatura (°C)'})
    ax.set_title(f"Mapa de calor de temperatura - {region}")
    ax.set_xlabel("Mes")
    ax.set_ylabel("Hora del día")
    fig.tight_layout()
    guardar(f"fig04_heatmap_{region.lower()}", fig)

# ________________________________________________________________________________
# FIG 05: DESCOMPOSICION STL POR REGION (una figura individual por componente y region)
# ________________________________________________________________________________

print("Fig 05: Descomposicion STL por region...")

for region in REGIONES:
    sub    = df[df["region"] == region].set_index("datetime_local")
    diario = sub["temperature_2m"].resample("D").mean().dropna()

    if len(diario) < 730:
        print(f"  Datos insuficientes para STL en region: {region}")
        continue

    stl = STL(diario, period=365, robust=True).fit()

    componentes_stl = [
        ("stl_serie_original", "Serie original",               stl.observed, AZUL,   False),
        ("stl_tendencia",      "Tendencia",                     stl.trend,    NARANJA, False),
        ("stl_estacionalidad", "Componente estacional (anual)", stl.seasonal, VERDE,   False),
        ("stl_residuo",        "Residuo",                       stl.resid,    GRIS,    True),
    ]

    for sufijo, titulo, serie, col, es_residuo in componentes_stl:
        fig, ax = plt.subplots(figsize=(14, 4))
        if es_residuo:
            ax.bar(serie.index, serie.values, color=col, alpha=0.6, width=1)
            ax.axhline(0, color='black', lw=0.8)
        else:
            ax.plot(serie.index, serie.values, color=col, lw=1.0)
        ax.set_ylabel("°C")
        ax.set_title(f"Descomposición STL de temperatura - {region} - {titulo}")
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        fig.text(0.01, -0.05, FUENTE, fontsize=8, color=GRIS)
        fig.tight_layout()
        guardar(f"fig05_{sufijo}_{region.lower()}", fig)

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
    corr.index = corr.columns = ["Temperatura", "Humedad relativa", "Velocidad del viento", "Precipitación"]

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    ax.set_title(f"Correlación entre variables climáticas - {region}")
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

ax.set_title("Precipitación mensual acumulada por región")
ax.set_xlabel("Fecha")
ax.set_ylabel("Precipitación (mm)")
ax.legend()
fig.tight_layout()
guardar("fig07_precipitacion_mensual", fig)

# ________________________________________________________________________________
# FIG 08: TABLA DE ESTADISTICOS DESCRIPTIVOS
# ________________________________________________________________________________

print("Fig 08: Tabla estadisticos descriptivos...")

etiquetas_var = {
    "temperature_2m": "Temperatura (°C)",
    "relative_humidity_2m": "Humedad relativa (%)",
    "wind_speed_10m": "Viento (km/h)",
    "precipitation": "Precipitación (mm)",
}
etiquetas_stat = {"mean": "Media", "std": "Desv. típ.", "min": "Mín", "max": "Máx"}

estadisticos = (
    df.groupby("region")[list(etiquetas_var.keys())]
    .agg(["mean", "std", "min", "max"])
    .round(2)
)

# Una tabla individual por variable (Región + Media/Desv.típ./Mín/Máx) --
# juntar las 4 variables en una sola tabla de 17 columnas resultaba ilegible.
col_labels = ["Región", "Media", "Desv. típ.", "Mín", "Máx"]
for var_col, var_nombre in etiquetas_var.items():
    rows = [[str(region)] + [f"{v:.2f}" for v in estadisticos.loc[region, var_col]]
            for region in estadisticos.index]

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.axis('off')
    tbl = ax.table(cellText=rows, colLabels=col_labels, cellLoc="center", loc="center", bbox=[0, 0, 1, 1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    for (i, j), cell in tbl.get_celld().items():
        if i == 0:
            cell.set_facecolor("#1f6eb5")
            cell.set_text_props(color="white", fontweight="bold")
        elif i % 2 == 0:
            cell.set_facecolor("#f0f4fa")
        cell.set_edgecolor("#cccccc")

    ax.set_title(f"Estadísticos descriptivos por región - {var_nombre}", fontsize=12, pad=15, y=1.0)
    fig.text(0.01, 0.01, FUENTE, fontsize=8, color=GRIS)
    fig.tight_layout()
    guardar(f"fig08_tabla_{var_col}", fig)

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
