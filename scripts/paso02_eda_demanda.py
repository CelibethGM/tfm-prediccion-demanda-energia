"""
________________________________________________________________________________
TFM - Prediccion de Demanda Electrica a Corto Plazo en Espana
PASO 02: Analisis Exploratorio de Datos - Demanda Electrica
________________________________________________________________________________
Autores:
    - Renzo Armijo
    - Celibeth Gonzalez
    - Miguel Guerra

Descripcion:
    Realiza el analisis exploratorio de la serie temporal de demanda
    electrica peninsular espanola (2015-2025). Genera figuras de
    calidad para publicacion academica: evolucion temporal, perfiles
    horarios y diarios, estacionalidad, autocorrelacion y descomposicion
    STL. Exporta un informe textual con los hallazgos principales.

Fuentes:
    - REE / Redeia (2015-2025) - serie limpia producida en el paso 01

Entradas:
    - demanda_ES_2015_2025_clean.csv
      Columnas requeridas: datetime, demanda_corregida

Salidas:
    - figuras_eda_demanda/*.png  (figuras de calidad para publicacion)
    - informe_eda_demanda.txt    (estadisticos y hallazgos)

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
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.tsa.seasonal import STL

import warnings
warnings.filterwarnings("ignore")

# ________________________________________________________________________________
# ARGUMENTOS DE EJECUCION
# ________________________________________________________________________________

parser = argparse.ArgumentParser(
    description="EDA de demanda electrica peninsular espanola"
)
parser.add_argument('--data-dir', type=str, default='.', help='Directorio del CSV de entrada')
parser.add_argument('--out-dir',  type=str, default='figuras_eda_demanda', help='Directorio de salida de figuras')
args = parser.parse_args()

DATA_DIR = Path(args.data_dir)
OUT_DIR  = Path(args.out_dir)
OUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_DEMANDA = DATA_DIR / 'demanda_ES_2015_2025_clean.csv'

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

FUENTE = "Fuente: REE/Redeia (2015-2025), elaboracion propia"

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
print("Cargando dataset de demanda...")
print("________________________________________________________________________________")

if not CSV_DEMANDA.exists():
    raise FileNotFoundError(f"Archivo no encontrado: {CSV_DEMANDA}")

df = pd.read_csv(CSV_DEMANDA)

if "demanda_corregida" not in df.columns:
    raise ValueError("El CSV no contiene la columna 'demanda_corregida'.")

df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
df = df.sort_values("datetime")

df["datetime_local"] = df["datetime"].dt.tz_convert("Europe/Madrid")
df["anio"]    = df["datetime_local"].dt.year
df["mes"]     = df["datetime_local"].dt.month
df["hora"]    = df["datetime_local"].dt.hour
df["dia_sem"] = df["datetime_local"].dt.dayofweek

print(f"Registros cargados: {len(df):,}")

# ________________________________________________________________________________
# FIG 01: EVOLUCION TEMPORAL SEMANAL
# ________________________________________________________________________________

print("Fig 01: Evolucion temporal semanal...")

serie_semanal = (
    df.set_index("datetime_local")["demanda_corregida"]
    .resample("W").mean()
)

fig, ax = plt.subplots(figsize=(15, 5))
ax.plot(serie_semanal.index, serie_semanal.values, lw=1.2, color="#1f77b4")
ax.set_title("Demanda electrica semanal media - Peninsula Iberica (2015-2025)")
ax.set_ylabel("Demanda (MW)")
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
fig.text(0.01, -0.03, FUENTE, fontsize=8)
fig.tight_layout()
guardar("fig01_evolucion_semanal", fig)

# ________________________________________________________________________________
# FIG 02: BOXPLOT ANUAL
# ________________________________________________________________________________

print("Fig 02: Boxplot anual...")

fig, ax = plt.subplots(figsize=(14, 6))
sns.boxplot(data=df, x="anio", y="demanda_corregida", ax=ax, color="#4c72b0")
ax.set_title("Distribucion anual de la demanda electrica (2015-2025)")
ax.set_xlabel("Ano")
ax.set_ylabel("Demanda (MW)")
fig.tight_layout()
guardar("fig02_boxplot_anual", fig)

# ________________________________________________________________________________
# FIG 03: PERFIL HORARIO PROMEDIO
# ________________________________________________________________________________

print("Fig 03: Perfil horario promedio...")

perfil_horario = df.groupby("hora")["demanda_corregida"].mean()

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(perfil_horario.index, perfil_horario.values, lw=2, color="#2ca02c")
ax.set_title("Perfil horario promedio de demanda electrica")
ax.set_xlabel("Hora del dia")
ax.set_ylabel("Demanda media (MW)")
ax.set_xticks(range(0, 24))
fig.tight_layout()
guardar("fig03_perfil_horario", fig)

# ________________________________________________________________________________
# FIG 04: PERFIL DIARIO SEMANAL
# ________________________________________________________________________________

print("Fig 04: Perfil diario semanal...")

dias = ["Lunes", "Martes", "Miercoles", "Jueves", "Viernes", "Sabado", "Domingo"]
perfil_dia = df.groupby(["dia_sem", "hora"])["demanda_corregida"].mean().unstack()

fig, ax = plt.subplots(figsize=(14, 6))
for dia in range(7):
    ax.plot(range(24), perfil_dia.loc[dia], label=dias[dia], lw=1.5)
ax.set_title("Perfil horario por dia de la semana")
ax.set_xlabel("Hora del dia")
ax.set_ylabel("Demanda media (MW)")
ax.set_xticks(range(0, 24))
ax.legend(ncol=4)
fig.tight_layout()
guardar("fig04_perfil_diario_semanal", fig)

# ________________________________________________________________________________
# FIG 05: HEATMAP HORA x MES
# ________________________________________________________________________________

print("Fig 05: Heatmap hora por mes...")

pivot = df.groupby(["hora", "mes"])["demanda_corregida"].mean().unstack()
pivot = pivot.reindex(columns=range(1, 13))

fig, ax = plt.subplots(figsize=(12, 6))
sns.heatmap(
    pivot,
    cmap="YlOrRd",
    ax=ax,
    cbar_kws={'label': 'Demanda media (MW)'}
)
ax.set_title("Mapa de calor - demanda media por hora y mes")
ax.set_xlabel("Mes")
ax.set_ylabel("Hora")
fig.tight_layout()
guardar("fig05_heatmap_hora_mes", fig)

# ________________________________________________________________________________
# FIG 06: DESCOMPOSICION STL
# ________________________________________________________________________________

print("Fig 06: Descomposicion STL...")

serie_diaria = (
    df.set_index("datetime_local")["demanda_corregida"]
    .resample("D").mean()
    .dropna()
)

if len(serie_diaria) >= 730:
    stl = STL(serie_diaria, period=365, robust=True).fit()

    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)

    componentes = [
        (serie_diaria,  "Serie original"),
        (stl.trend,     "Tendencia"),
        (stl.seasonal,  "Estacionalidad"),
        (stl.resid,     "Residuo")
    ]

    for ax, (serie, titulo) in zip(axes, componentes):
        ax.plot(serie.index, serie.values, lw=1)
        ax.set_title(titulo)

    fig.suptitle("Descomposicion STL - Demanda electrica diaria")
    fig.tight_layout()
    guardar("fig06_descomposicion_stl", fig)
else:
    print("  Datos insuficientes para descomposicion STL (se requieren al menos 2 anos).")

# ________________________________________________________________________________
# FIG 07: AUTOCORRELACION (ACF) Y AUTOCORRELACION PARCIAL (PACF)
# ________________________________________________________________________________

print("Fig 07: ACF y PACF...")

serie_acf = (
    df.set_index("datetime_local")["demanda_corregida"]
    .resample("h").mean()
    .dropna()
)

nlags = 168  # Una semana en horas

acf_vals  = acf(serie_acf,  nlags=nlags, fft=True)
pacf_vals = pacf(serie_acf, nlags=nlags)

fig, axes = plt.subplots(2, 1, figsize=(14, 7))

axes[0].stem(range(len(acf_vals)),  acf_vals,  markerfmt=" ", basefmt="-")
axes[0].set_title("Funcion de autocorrelacion (ACF) - hasta lag 168h")
axes[0].set_xlabel("Lag (horas)")
axes[0].set_ylabel("ACF")

axes[1].stem(range(len(pacf_vals)), pacf_vals, markerfmt=" ", basefmt="-")
axes[1].set_title("Funcion de autocorrelacion parcial (PACF) - hasta lag 168h")
axes[1].set_xlabel("Lag (horas)")
axes[1].set_ylabel("PACF")

fig.tight_layout()
guardar("fig07_acf_pacf", fig)

# ________________________________________________________________________________
# INFORME EDA
# ________________________________________________________________________________

print("Generando informe EDA...")

INFORME_TXT = OUT_DIR / "informe_eda_demanda.txt"
log_lines   = []

def log(msg=""):
    print(msg)
    log_lines.append(str(msg))

log("________________________________________________________________________________")
log("Informe EDA - Demanda Electrica Peninsular Espana (2015-2025)")
log("________________________________________________________________________________")

log("")
log("Bloque 1: Resumen del dataset")
log("--------------------------------------------------------------------------------")
log(f"Registros totales  : {len(df):,}")
log(f"Rango inicio       : {df['datetime'].min()}")
log(f"Rango fin          : {df['datetime'].max()}")

log("")
log("Bloque 2: Calidad de datos")
log("--------------------------------------------------------------------------------")
nulos = df["demanda_corregida"].isnull().sum()
log(f"Nulos en demanda_corregida : {nulos}")
log(f"Horas imputadas            : {df['imputado'].sum() if 'imputado' in df.columns else 'N/A'}")
log(f"Outliers corregidos        : {df['es_outlier'].sum() if 'es_outlier' in df.columns else 'N/A'}")

log("")
log("Bloque 3: Estadisticos descriptivos")
log("--------------------------------------------------------------------------------")
desc = df["demanda_corregida"].describe()
for stat, val in desc.items():
    log(f"  {stat:<10} {val:>12.2f} MW")

log("")
log("Bloque 4: Hallazgos relevantes")
log("--------------------------------------------------------------------------------")

mes_max = df.groupby("mes")["demanda_corregida"].mean().idxmax()
mes_min = df.groupby("mes")["demanda_corregida"].mean().idxmin()
hora_max = df.groupby("hora")["demanda_corregida"].mean().idxmax()
hora_min = df.groupby("hora")["demanda_corregida"].mean().idxmin()

log(f"Mes de mayor demanda media   : {mes_max}")
log(f"Mes de menor demanda media   : {mes_min}")
log(f"Hora de mayor demanda media  : {hora_max}:00")
log(f"Hora de menor demanda media  : {hora_min}:00")
log("La serie presenta estacionalidad diaria, semanal y anual.")
log("La descomposicion STL confirma una tendencia estable con ciclo estacional dominante.")

with open(INFORME_TXT, "w", encoding="utf-8") as f:
    f.write("\n".join(log_lines))

print(f"Informe guardado: {INFORME_TXT}")

print("________________________________________________________________________________")
print("Paso 02 completado")
print("________________________________________________________________________________")
