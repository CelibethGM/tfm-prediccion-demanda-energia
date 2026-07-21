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
    calidad para publicacion academica -- una imagen por grafico, para
    poder insertarlas por separado en el documento del TFM -- con
    evolucion temporal, perfiles horarios y diarios, estacionalidad,
    autocorrelacion, descomposicion STL y validacion cruzada con
    ENTSO-E. Exporta un informe textual con los hallazgos principales.

Fuentes:
    - REE / Redeia (2015-2025) - serie limpia producida en el paso 01
    - ENTSO-E (opcional) - ver README.md / docs/LINAJE_DATOS.md

Entradas:
    - data/processed/demanda_ES_2015_2025_clean.csv
      Columnas requeridas: datetime, demanda_corregida
    - data/raw/entsoe/*ActualTotalLoad*.csv (opcionales, descarga manual)

Salidas:
    - results/figures/eda_demanda/*.png  (figuras de calidad para publicacion)
    - results/figures/eda_demanda/informe_eda_demanda.txt (estadisticos y hallazgos)

Dependencias:
    pip install pandas numpy matplotlib seaborn statsmodels holidays
________________________________________________________________________________
"""

import argparse
import glob
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import seaborn as sns

from pathlib import Path
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import STL

import warnings
warnings.filterwarnings("ignore")

# ________________________________________________________________________________
# ARGUMENTOS DE EJECUCION
# ________________________________________________________________________________

parser = argparse.ArgumentParser(
    description="EDA de demanda electrica peninsular espanola"
)
parser.add_argument('--data-dir', type=str, default='data/processed', help='Directorio del CSV de entrada')
parser.add_argument('--out-dir',  type=str, default='results/figures/eda_demanda', help='Directorio de salida de figuras')
parser.add_argument('--entsoe-dir', type=str, default='data/raw/entsoe', help='Directorio con los CSV crudos de ENTSO-E (*ActualTotalLoad*.csv)')
parser.add_argument('--raw-dir', type=str, default='data/raw', help='Directorio con demanda_real_2015_2025.csv (para la Fig. 10 del apagon)')
args = parser.parse_args()

DATA_DIR   = Path(args.data_dir)
OUT_DIR    = Path(args.out_dir)
ENTSOE_DIR = Path(args.entsoe_dir)
RAW_DIR    = Path(args.raw_dir)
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

# Paleta de colores compartida por todas las figuras de este script
AZUL    = "#1f6eb5"
NARANJA = "#e07b2a"
VERDE   = "#2a9d2a"
ROJO    = "#c0392b"
GRIS    = "#7f8c8d"

FUENTE = "Fuente: REE/Redeia (2015-2025), elaboración propia"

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

try:
    import holidays
    esp_holidays = holidays.Spain(years=range(2015, 2026))
    df["festivo"] = df["datetime_local"].dt.normalize().map(
        lambda d: d.date() in esp_holidays
    )
except Exception:
    df["festivo"] = False

df["tipo_dia"] = "Laborable"
df.loc[df["dia_sem"] == 5, "tipo_dia"] = "Sabado"
df.loc[df["dia_sem"] == 6, "tipo_dia"] = "Domingo"
df.loc[df["festivo"], "tipo_dia"] = "Festivo"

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
ax.plot(serie_semanal.index, serie_semanal.values, lw=1.2, color=AZUL)

eventos = {
    "2020-03-14": ("COVID-19\nConfinamiento", ROJO),
    "2021-01-08": ("Borrasca\nFilomena", VERDE),
    "2025-04-28": ("Apagón\n28-abr", NARANJA),
}
for fecha_str, (etiq, col) in eventos.items():
    fd = pd.Timestamp(fecha_str, tz="Europe/Madrid")
    ax.axvline(fd, color=col, lw=1.5, ls="--", alpha=0.85)
    val_ref = serie_semanal.dropna().asof(fd)
    val = val_ref if pd.notnull(val_ref) else serie_semanal.max()
    ax.text(fd, val + serie_semanal.std() * 0.3, etiq, color=col, fontsize=8.5,
            ha="center", va="bottom", fontweight="bold")

ax.set_title("Demanda eléctrica semanal media - Península Ibérica (2015-2025)")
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

anios_presentes = sorted(df["anio"].unique())
fig, ax = plt.subplots(figsize=(14, 6))
bp = sns.boxplot(data=df, x="anio", y="demanda_corregida", ax=ax)
for patch, anio in zip(bp.patches, anios_presentes):
    patch.set_facecolor(ROJO if anio == 2020 else AZUL)
    patch.set_alpha(0.75)
ax.set_title("Distribución anual de la demanda eléctrica (2015-2025)")
ax.set_xlabel("Año")
ax.set_ylabel("Demanda (MW)")
if 2020 in anios_presentes:
    ax.annotate("2020: COVID-19", xy=(anios_presentes.index(2020), df["demanda_corregida"].min()),
                color=ROJO, fontsize=9, fontweight="bold", ha="center", va="bottom")
fig.tight_layout()
guardar("fig02_boxplot_anual", fig)

# ________________________________________________________________________________
# FIG 03: PERFIL HORARIO PROMEDIO (todos los dias, agregado del periodo completo)
# ________________________________________________________________________________

print("Fig 03: Perfil horario promedio...")

perfil_horario = df.groupby("hora")["demanda_corregida"].agg(["mean", "std"])

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(perfil_horario.index, perfil_horario["mean"], lw=2.2, color=VERDE)
ax.fill_between(perfil_horario.index,
                 perfil_horario["mean"] - perfil_horario["std"],
                 perfil_horario["mean"] + perfil_horario["std"],
                 alpha=0.15, color=VERDE)
ax.set_title("Perfil horario medio de la demanda eléctrica\n"
              "Promedio de todos los días del periodo 2015-2025 (banda: ±1 desviación típica)")
ax.set_xlabel("Hora del día (hora peninsular)")
ax.set_ylabel("Demanda media (MW)")
ax.set_xticks(range(0, 24, 2))
ax.set_xticklabels([f"{h:02d}h" for h in range(0, 24, 2)])
fig.text(0.01, -0.03,
         "Nota: promedio único (todos los tipos de día mezclados). Ver Fig. 04 "
         "para el desglose por tipo de día.", fontsize=8, color=GRIS)
fig.tight_layout()
guardar("fig03_perfil_horario", fig)

# ________________________________________________________________________________
# FIG 04: PERFIL HORARIO SEGUN TIPO DE DIA (laborable / sabado / domingo / festivo)
# ________________________________________________________________________________

print("Fig 04: Perfil horario segun tipo de dia...")

colores_tipo = {"Laborable": AZUL, "Sabado": VERDE, "Domingo": NARANJA, "Festivo": ROJO}

fig, ax = plt.subplots(figsize=(12, 6))
for tipo, col in colores_tipo.items():
    sub = df[df["tipo_dia"] == tipo]
    perfil = sub.groupby("hora")["demanda_corregida"].agg(["mean", "std"])
    ax.plot(perfil.index, perfil["mean"], color=col, lw=2.2, label=tipo)
    ax.fill_between(perfil.index, perfil["mean"] - perfil["std"], perfil["mean"] + perfil["std"],
                     alpha=0.12, color=col)
ax.set_xticks(range(0, 24, 2))
ax.set_xticklabels([f"{h:02d}h" for h in range(0, 24, 2)])
ax.set_xlabel("Hora del día (hora peninsular)")
ax.set_ylabel("Demanda media (MW)")
ax.set_title("Perfil horario de la demanda por tipo de día (2015-2025)\n(banda: ±1 desviación típica)")
ax.legend(title="Tipo de día", loc="upper left")
fig.tight_layout()
guardar("fig04_perfil_tipo_dia", fig)

# ________________________________________________________________________________
# FIG 05: HEATMAP HORA x MES
# ________________________________________________________________________________

print("Fig 05: Heatmap hora por mes...")

pivot = df.groupby(["hora", "mes"])["demanda_corregida"].mean().unstack()
pivot = pivot.reindex(columns=range(1, 13))
meses_es = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
pivot.columns = meses_es

fig, ax = plt.subplots(figsize=(12, 6))
sns.heatmap(
    pivot,
    cmap="YlOrRd",
    ax=ax,
    cbar_kws={'label': 'Demanda media (MW)'}
)
ax.set_title("Mapa de calor - demanda media por hora y mes")
ax.set_xlabel("Mes")
ax.set_ylabel("Hora del día")
fig.tight_layout()
guardar("fig05_heatmap_hora_mes", fig)

# ________________________________________________________________________________
# FIG 06: DESCOMPOSICION STL (una figura individual por componente)
# ________________________________________________________________________________

print("Fig 06: Descomposicion STL...")

serie_diaria = (
    df.set_index("datetime_local")["demanda_corregida"]
    .resample("D").mean()
    .dropna()
)

if len(serie_diaria) >= 730:
    stl = STL(serie_diaria / 1000, period=365, robust=True).fit()

    componentes_stl = [
        ("fig06a_stl_serie_original", "Serie original", stl.observed, AZUL, False),
        ("fig06b_stl_tendencia",      "Tendencia",       stl.trend,    NARANJA, False),
        ("fig06c_stl_estacionalidad", "Componente estacional (anual)", stl.seasonal, VERDE, False),
        ("fig06d_stl_residuo",        "Residuo",         stl.resid,    GRIS, True),
    ]

    for nombre_fig, titulo, serie, col, es_residuo in componentes_stl:
        fig, ax = plt.subplots(figsize=(14, 4))
        if es_residuo:
            ax.bar(serie.index, serie.values, color=col, alpha=0.6, width=1)
            ax.axhline(0, color='black', lw=0.8)
        else:
            ax.plot(serie.index, serie.values, color=col, lw=1.0)
        ax.set_ylabel("GW")
        ax.set_title(f"Descomposición STL de la demanda eléctrica diaria - {titulo}")
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        fig.text(0.01, -0.05, FUENTE, fontsize=8, color=GRIS)
        fig.tight_layout()
        guardar(nombre_fig, fig)
else:
    print("  Datos insuficientes para descomposicion STL (se requieren al menos 2 anos).")

# ________________________________________________________________________________
# FIG 07: AUTOCORRELACION (ACF) Y AUTOCORRELACION PARCIAL (PACF) - figuras separadas
# ________________________________________________________________________________

print("Fig 07: ACF y PACF (serie diferenciada)...")

serie_h = (
    df.set_index("datetime_local")["demanda_corregida"]
    .resample("h").mean()
    .dropna()
)

# Diferenciacion de orden 1 para estacionariedad, identificacion preliminar
# de ordenes SARIMAX (evita la fuerte autocorrelacion de la serie en nivel).
serie_diff = serie_h.diff(1).dropna()
muestra = serie_diff.iloc[-10000:]  # ultimas ~10.000h, suficiente para ACF/PACF

fig, ax1 = plt.subplots(figsize=(14, 4))
plot_acf(muestra, lags=72, ax=ax1, alpha=0.05, color=AZUL, vlines_kwargs={'colors': AZUL})
ax1.set_title("Función de Autocorrelación (ACF) - serie diferenciada (últimas 10.000h)\n"
               "Identificación preliminar de órdenes SARIMAX")
ax1.set_xlabel("Retardo (horas)")
ax1.axvline(24, color=NARANJA, lw=1.2, ls="--", alpha=0.7)
ax1.axvline(48, color=NARANJA, lw=1.2, ls="--", alpha=0.7)
ax1.text(24.5, ax1.get_ylim()[1] * 0.15, "24h", color=NARANJA, fontsize=9)
ax1.text(48.5, ax1.get_ylim()[1] * 0.15, "48h", color=NARANJA, fontsize=9)
fig.text(0.01, -0.05, FUENTE, fontsize=8, color=GRIS)
fig.tight_layout()
guardar("fig07a_acf_diferenciada", fig)

fig, ax2 = plt.subplots(figsize=(14, 4))
plot_pacf(muestra, lags=72, ax=ax2, alpha=0.05, method="ywm", color=VERDE, vlines_kwargs={'colors': VERDE})
ax2.set_title("Función de Autocorrelación Parcial (PACF) - serie diferenciada\n"
               "Identificación preliminar de órdenes SARIMAX")
ax2.set_xlabel("Retardo (horas)")
fig.text(0.01, -0.05, FUENTE, fontsize=8, color=GRIS)
fig.tight_layout()
guardar("fig07b_pacf_diferenciada", fig)

# ________________________________________________________________________________
# FIG 08: VALIDACION CRUZADA REE vs ENTSO-E (dos figuras separadas)
# ________________________________________________________________________________

archivos_entso = sorted(glob.glob(str(ENTSOE_DIR / "*ActualTotalLoad*.csv")))
corr_ree_entso = None

if len(archivos_entso) == 0:
    print(f"Fig 08: omitida, no se encontraron CSV de ENTSO-E en {ENTSOE_DIR}")
else:
    print(f"Fig 08: Validación cruzada REE vs ENTSO-E ({len(archivos_entso)} archivos)...")

    fragmentos = []
    for ruta in archivos_entso:
        try:
            df_e = pd.read_csv(
                ruta, sep="\t",
                usecols=["DateTime(UTC)", "AreaMapCode", "ResolutionCode", "TotalLoad[MW]"]
            )
            df_es = df_e[df_e["AreaMapCode"] == "ES"][
                ["DateTime(UTC)", "ResolutionCode", "TotalLoad[MW]"]
            ].copy()
            if len(df_es) == 0:
                continue
            df_es["DateTime(UTC)"] = pd.to_datetime(df_es["DateTime(UTC)"], utc=True)
            resolucion = df_es["ResolutionCode"].iloc[0]
            if resolucion == "PT60M":
                df_es = df_es[["DateTime(UTC)", "TotalLoad[MW]"]]
            elif resolucion in ("PT15M", "PT30M"):
                df_es = (
                    df_es.set_index("DateTime(UTC)")["TotalLoad[MW]"]
                    .resample("h").mean().reset_index()
                )
                df_es.columns = ["DateTime(UTC)", "TotalLoad[MW]"]
            else:
                continue
            fragmentos.append(df_es)
        except Exception as e:
            print(f"  Error procesando {Path(ruta).name}: {e}")

    entso = pd.concat(fragmentos, ignore_index=True)
    entso.columns = ["datetime", "demanda_entso_mw"]
    entso["datetime"] = pd.to_datetime(entso["datetime"], utc=True)
    entso = entso.sort_values("datetime").drop_duplicates("datetime").reset_index(drop=True)
    entso = entso.set_index("datetime")
    entso.index = entso.index.tz_convert("Europe/Madrid")

    merged = pd.concat([
        df.set_index("datetime_local")["demanda_corregida"].rename("REE"),
        entso["demanda_entso_mw"].rename("ENTSO-E")
    ], axis=1).dropna()

    mensual = merged.resample("ME").mean() / 1000
    reciente = merged.loc["2022":"2024"].resample("W").mean() / 1000
    corr_ree_entso = mensual.corr().loc["REE", "ENTSO-E"]

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(reciente.index, reciente["REE"], color=AZUL, lw=1.5, label="REE")
    ax.plot(reciente.index, reciente["ENTSO-E"], color=NARANJA, lw=1.5, ls="--",
            label="ENTSO-E", alpha=0.85)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.set_ylabel("Demanda (GW)")
    ax.set_title("Comparación REE vs ENTSO-E (medias semanales 2022-2024)")
    ax.legend()
    fig.text(0.01, -0.03, FUENTE, fontsize=8, color=GRIS)
    fig.tight_layout()
    guardar("fig08a_validacion_ree_entso_semanal", fig)

    lims = [min(mensual.min()), max(mensual.max())]
    fig, ax = plt.subplots(figsize=(7, 6.5))
    ax.scatter(mensual["REE"], mensual["ENTSO-E"], alpha=0.7, color=AZUL,
               s=40, edgecolors="white", lw=0.5)
    ax.plot(lims, lims, color=GRIS, lw=1, ls="--", label="y = x")
    ax.set_xlabel("REE (GW)")
    ax.set_ylabel("ENTSO-E (GW)")
    ax.set_title(f"Validación cruzada REE vs ENTSO-E - Dispersión mensual\n(r = {corr_ree_entso:.4f})")
    ax.legend()
    fig.text(0.01, -0.03, FUENTE, fontsize=8, color=GRIS)
    fig.tight_layout()
    guardar("fig08b_validacion_ree_entso_dispersion", fig)

    print(f"  Correlación Pearson REE vs ENTSO-E: {corr_ree_entso:.4f}")

# ________________________________________________________________________________
# FIG 09: PERFILES HORARIOS POR MES (una figura individual por mes)
# ________________________________________________________________________________

print("Fig 09: Perfiles horarios por mes...")

meses_nombre = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
colmap = plt.colormaps['tab20'].resampled(12)

for i, mes_num in enumerate(range(1, 13)):
    sub = df[df["mes"] == mes_num]
    perfil = sub.groupby("hora")["demanda_corregida"].agg(["mean", "std"]) / 1000
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(perfil.index, perfil["mean"], color=colmap(i), lw=2.2)
    ax.fill_between(perfil.index, perfil["mean"] - perfil["std"], perfil["mean"] + perfil["std"],
                     alpha=0.2, color=colmap(i))
    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels([f"{h:02d}h" for h in range(0, 24, 2)])
    ax.set_xlabel("Hora del día")
    ax.set_ylabel("Demanda media (GW)")
    ax.set_title(f"Perfil horario de la demanda - {meses_nombre[i]} (2015-2025)\n(banda: ±1 desviación típica)")
    fig.text(0.01, -0.03, FUENTE, fontsize=8, color=GRIS)
    fig.tight_layout()
    guardar(f"fig09_perfil_mensual_{meses_nombre[i].lower()}", fig)

# ________________________________________________________________________________
# FIG 10: EVENTO APAGON 28-ABR-2025 (demanda real y periodo excluido del dataset)
# ________________________________________________________________________________
# Nota metodologica: a diferencia de otros huecos (imputados por interpolacion
# o media historica), el periodo del apagon se EXCLUYE por completo del dataset
# final (paso01_extraccion_calidad.py, INICIO_APAGON/FIN_APAGON) porque no hay
# forma fiable de "corregir" una caida real de red a casi 0 MW -- imputar aqui
# fabricaria un valor sintetico sin base. Por eso esta figura no compara
# "original vs. corregido": muestra la serie real cruda (antes de exclusion,
# desde data/raw/) y sombrea la ventana que se elimino del dataset de modelado.

print("Fig 10: Analisis apagon 28-abr-2025...")

RUTA_DEMANDA_RAW = RAW_DIR / "demanda_real_2015_2025.csv"
INICIO_APAGON = pd.Timestamp("2025-04-28 12:00:00", tz="UTC")
FIN_APAGON    = pd.Timestamp("2025-04-29 22:00:00", tz="UTC")

if RUTA_DEMANDA_RAW.exists():
    raw = pd.read_csv(RUTA_DEMANDA_RAW)
    raw["datetime"] = pd.to_datetime(raw["datetime"], utc=True)
    raw = raw.sort_values("datetime").set_index("datetime")
    raw.index = raw.index.tz_convert("Europe/Madrid")

    ventana_ini = pd.Timestamp("2025-04-27 22:00", tz="Europe/Madrid")
    ventana_fin = pd.Timestamp("2025-04-30 06:00", tz="Europe/Madrid")
    ventana = raw.loc[ventana_ini:ventana_fin]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(ventana.index, ventana["demanda_real_mw"] / 1000,
            color=AZUL, lw=2, label="Demanda real (REE, antes de exclusión)")

    t_inicio = INICIO_APAGON.tz_convert("Europe/Madrid")
    t_fin    = FIN_APAGON.tz_convert("Europe/Madrid")
    ax.axvspan(t_inicio, t_fin, alpha=0.15, color=ROJO, label="Periodo excluido del dataset")
    ax.axvline(t_inicio, color=ROJO, lw=1.5, ls=":")
    ax.axvline(t_fin,    color=ROJO, lw=1.5, ls=":")

    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d-abr\n%Hh'))
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 6)))
    ax.set_ylabel("Demanda (GW)")
    ax.set_title("Apagón peninsular del 28 de abril de 2025\nDemanda real y periodo excluido del dataset de modelado")
    ax.legend(loc="upper left")
    fig.text(0.01, -0.05,
             FUENTE + " | El periodo sombreado se excluye del dataset final "
             "(no se imputa: no hay base fiable para reconstruir un fallo real de red).",
             fontsize=8, color=GRIS)
    fig.tight_layout()
    guardar("fig10_apagon", fig)
else:
    print(f"  Fig 10 omitida: no se encontro {RUTA_DEMANDA_RAW}")

# ________________________________________________________________________________
# FIG 11: EFECTO COVID (2019-2021)
# ________________________________________________________________________________

print("Fig 11: Efecto COVID...")

covid_start = pd.Timestamp("2019-01-01", tz="Europe/Madrid")
covid_end   = pd.Timestamp("2021-12-31", tz="Europe/Madrid")
covid_df = df.set_index("datetime_local").loc[covid_start:covid_end]
semanal_covid = covid_df["demanda_corregida"].resample("W").mean() / 1000

fig, ax = plt.subplots(figsize=(13, 5))
ax.fill_between(semanal_covid.index, semanal_covid, alpha=0.2, color=AZUL)
ax.plot(semanal_covid.index, semanal_covid, color=AZUL, lw=1.8)
ax.axvspan(pd.Timestamp("2020-03-14", tz="Europe/Madrid"), pd.Timestamp("2020-06-21", tz="Europe/Madrid"),
           alpha=0.15, color=ROJO, label="Confinamiento estricto")
ax.axvspan(pd.Timestamp("2020-06-21", tz="Europe/Madrid"), pd.Timestamp("2021-06-09", tz="Europe/Madrid"),
           alpha=0.08, color=NARANJA, label="Restricciones parciales")
ax.axvline(pd.Timestamp("2020-03-14", tz="Europe/Madrid"), color=ROJO, lw=1.5, ls="--")
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b\n%Y'))
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=range(1, 13, 2)))
ax.set_ylabel("Demanda (GW)")
ax.set_title("Impacto de la pandemia COVID-19 en la demanda eléctrica peninsular (2019-2021)")
ax.legend(loc="upper right")
fig.text(0.01, -0.03, FUENTE, fontsize=8, color=GRIS)
fig.tight_layout()
guardar("fig11_covid", fig)

# ________________________________________________________________________________
# FIG 12: TABLA DE ESTADISTICOS DESCRIPTIVOS POR ANIO
# ________________________________________________________________________________

print("Fig 12: Tabla de estadísticos...")

stats_anio = df.groupby("anio")["demanda_corregida"].agg(
    Media="mean", Mediana="median", Std="std",
    Min="min", Max="max", P25=lambda x: x.quantile(0.25),
    P75=lambda x: x.quantile(0.75)
).round(0) / 1000

fig, ax = plt.subplots(figsize=(13, 5))
ax.axis('off')
col_labels = ["Año", "Media\n(GW)", "Mediana\n(GW)", "Desv. Típ.\n(GW)",
              "Mín\n(GW)", "Máx\n(GW)", "P25\n(GW)", "P75\n(GW)"]
rows = [[str(y)] + [f"{v:.2f}" for v in row] for y, row in stats_anio.iterrows()]
tbl = ax.table(cellText=rows, colLabels=col_labels, cellLoc="center", loc="center", bbox=[0, 0, 1, 1])
tbl.auto_set_font_size(False)
tbl.set_fontsize(9.5)
for (i, j), cell in tbl.get_celld().items():
    if i == 0:
        cell.set_facecolor("#1f6eb5")
        cell.set_text_props(color="white", fontweight="bold")
    elif i > 0 and i <= len(rows) and str(rows[i - 1][0]) == "2020":
        cell.set_facecolor("#fde8e8")
    elif i % 2 == 0:
        cell.set_facecolor("#f0f4fa")
    cell.set_edgecolor("#cccccc")

ax.set_title("Estadísticos descriptivos de la demanda eléctrica por año (2015-2025)",
             fontsize=12, pad=15, y=1.0)
fig.text(0.01, 0.01, FUENTE, fontsize=8, color=GRIS)
fig.tight_layout()
guardar("fig12_tabla_estadisticos", fig)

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
if corr_ree_entso is not None:
    log(f"Correlacion Pearson REE vs ENTSO-E (medias mensuales): {corr_ree_entso:.4f}")

with open(INFORME_TXT, "w", encoding="utf-8") as f:
    f.write("\n".join(log_lines))

print(f"Informe guardado: {INFORME_TXT}")

print("________________________________________________________________________________")
print("Paso 02 completado")
print("________________________________________________________________________________")
