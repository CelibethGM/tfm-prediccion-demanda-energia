"""
________________________________________________________________________________
TFM - Prediccion de Demanda Electrica a Corto Plazo en Espana
PASO 01: Extraccion, Integracion y Control de Calidad de Datos
________________________________________________________________________________
Autores:
    - Renzo Armijo
    - Celibeth Gonzalez
    - Miguel Guerra

Descripcion:
    Carga la serie horaria descargada desde REE/Redeia, realiza validacion
    cruzada con datos ENTSO-E, completa huecos temporales mediante
    imputacion, excluye el periodo del apagon nacional del 28 de abril de
    2025 y corrige outliers estadisticos por hora del dia. Genera el
    dataset limpio de demanda y un informe de calidad.

Fuentes:
    - REE / Redeia (2015-2025) - fuente primaria
    - ENTSO-E                  - validacion cruzada secundaria

Entradas:
    - data/raw/demanda_real_2015_2025.csv
      Columnas requeridas: datetime, demanda_real_mw

    - data/raw/entsoe/*ActualTotalLoad*.csv (opcionales)
      Columnas requeridas: DateTime(UTC), AreaMapCode,
                           ResolutionCode, TotalLoad[MW]

Salidas:
    - data/processed/demanda_ES_2015_2025_clean.csv
    - results/reports/informe_calidad.txt

Columnas de salida:
    datetime           - Marca temporal UTC
    demanda_corregida  - Demanda en MW tras imputacion y correccion de outliers
    demanda_mw         - Demanda original REE en MW
    imputado           - Booleano: fila imputada por hueco temporal
    es_outlier         - Booleano: fila identificada como outlier
    es_apagon          - Booleano: fila excluida por apagon nacional

Metodologia:
    - REE como fuente principal de la serie de demanda
    - ENTSO-E como validacion cruzada (correlacion Pearson esperada > 0.995)
    - Imputacion por interpolacion lineal para huecos de hasta 3 horas
    - Imputacion por media historica horaria para huecos mayores
    - Exclusion total del periodo 28-abr-2025 12:00 UTC al 29-abr-2025 22:00 UTC
    - Deteccion de outliers por z-score mensual (umbral 3.5)
    - Correccion de outliers por mediana de vecinos horarios en ventana de 21 dias

Dependencias:
    pip install pandas numpy scipy
________________________________________________________________________________
"""

import pandas as pd
import numpy as np
import glob
import os
import warnings

from scipy import stats

warnings.filterwarnings("ignore")

# ________________________________________________________________________________
# CONFIGURACION
# ________________________________________________________________________________

ARCHIVO_REE    = "data/raw/demanda_real_2015_2025.csv"
CARPETA_ENTSO  = "data/raw/entsoe/"
SALIDA_CLEAN   = "data/processed/demanda_ES_2015_2025_clean.csv"
SALIDA_INFORME = "results/reports/informe_calidad.txt"

Z_SCORE_UMBRAL = 3.5

# Periodo del apagon nacional peninsular
INICIO_APAGON = pd.Timestamp("2025-04-28 12:00:00", tz="UTC")
FIN_APAGON    = pd.Timestamp("2025-04-29 22:00:00", tz="UTC")

# ________________________________________________________________________________
# LOGGING
# ________________________________________________________________________________

log_lines = []

def log(msg=""):
    print(msg)
    log_lines.append(str(msg))

# ________________________________________________________________________________
# BLOQUE 1: CARGA DATASET REE
# ________________________________________________________________________________

log("________________________________________________________________________________")
log("Bloque 1: Carga dataset REE")
log("________________________________________________________________________________")

if not os.path.exists(ARCHIVO_REE):
    raise FileNotFoundError(f"Archivo no encontrado: {ARCHIVO_REE}")

ree = pd.read_csv(ARCHIVO_REE)

columnas_esperadas = ["datetime", "demanda_real_mw"]
if not all(c in ree.columns for c in columnas_esperadas):
    raise ValueError(f"El archivo debe contener las columnas: {columnas_esperadas}")

ree["datetime"] = pd.to_datetime(ree["datetime"], utc=True)
ree = (
    ree
    .sort_values("datetime")
    .drop_duplicates("datetime")
    .reset_index(drop=True)
)
ree.columns = ["datetime", "demanda_mw"]

log(f"Registros REE         : {len(ree):,}")
log(f"Rango temporal inicio : {ree['datetime'].min()}")
log(f"Rango temporal fin    : {ree['datetime'].max()}")
log(f"Valores nulos         : {ree['demanda_mw'].isnull().sum()}")

# ________________________________________________________________________________
# BLOQUE 2: VALIDACION CRUZADA ENTSO-E
# ________________________________________________________________________________

log("")
log("________________________________________________________________________________")
log("Bloque 2: Validacion cruzada ENTSO-E")
log("________________________________________________________________________________")

archivos_entso = sorted(
    glob.glob(os.path.join(CARPETA_ENTSO, "*ActualTotalLoad*.csv"))
)

log(f"Archivos ENTSO-E encontrados: {len(archivos_entso)}")

fragmentos = []

for ruta in archivos_entso:
    try:
        df = pd.read_csv(
            ruta,
            sep="\t",
            usecols=["DateTime(UTC)", "AreaMapCode", "ResolutionCode", "TotalLoad[MW]"]
        )

        df_es = df[df["AreaMapCode"] == "ES"][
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
                df_es
                .set_index("DateTime(UTC)")["TotalLoad[MW]"]
                .resample("h")
                .mean()
                .reset_index()
            )
            df_es.columns = ["DateTime(UTC)", "TotalLoad[MW]"]
        else:
            continue

        fragmentos.append(df_es)

    except Exception as e:
        log(f"  Error procesando {os.path.basename(ruta)}: {e}")

if len(fragmentos) > 0:
    entso = pd.concat(fragmentos, ignore_index=True)
    entso.columns = ["datetime", "demanda_entso_mw"]
    entso["datetime"] = pd.to_datetime(entso["datetime"], utc=True)
    entso = (
        entso
        .sort_values("datetime")
        .drop_duplicates("datetime")
        .reset_index(drop=True)
    )

    log(f"Registros ENTSO-E consolidados: {len(entso):,}")

    solapamiento = pd.merge(ree, entso, on="datetime", how="inner")

    mascara_apagon = (
        (solapamiento["datetime"] >= INICIO_APAGON) &
        (solapamiento["datetime"] <= FIN_APAGON)
    )
    solapamiento_limpio = solapamiento[~mascara_apagon]

    if len(solapamiento_limpio) > 0:
        diff = (
            solapamiento_limpio["demanda_mw"] -
            solapamiento_limpio["demanda_entso_mw"]
        ).abs()

        corr = solapamiento_limpio["demanda_mw"].corr(
            solapamiento_limpio["demanda_entso_mw"]
        )

        log(f"Horas comparadas           : {len(solapamiento_limpio):,}")
        log(f"Horas excluidas (apagon)   : {mascara_apagon.sum()}")
        log(f"Correlacion Pearson        : {corr:.6f}")
        log(f"Diferencia media           : {diff.mean():.2f} MW")
        log(f"Diferencia maxima          : {diff.max():.2f} MW")

        if corr > 0.995:
            log("Validacion cruzada: satisfactoria (Pearson > 0.995)")
        else:
            log("Validacion cruzada: correlacion inferior al umbral esperado (0.995)")
else:
    log("No se encontraron archivos ENTSO-E validos. La validacion cruzada no se ejecuto.")

# ________________________________________________________________________________
# BLOQUE 3: DATASET PRINCIPAL
# ________________________________________________________________________________

log("")
log("________________________________________________________________________________")
log("Bloque 3: Dataset principal")
log("________________________________________________________________________________")

df = ree.copy()
log(f"Registros iniciales: {len(df):,}")

# ________________________________________________________________________________
# BLOQUE 4: AUDITORIA TEMPORAL
# ________________________________________________________________________________

log("")
log("________________________________________________________________________________")
log("Bloque 4: Auditoria temporal")
log("________________________________________________________________________________")

rango_completo = pd.date_range(
    start=df["datetime"].min(),
    end=df["datetime"].max(),
    freq="h",
    tz="UTC"
)

horas_faltantes = rango_completo[~rango_completo.isin(df["datetime"])]

log(f"Horas esperadas  : {len(rango_completo):,}")
log(f"Horas presentes  : {len(df):,}")
log(f"Horas faltantes  : {len(horas_faltantes)}")

# ________________________________________________________________________________
# BLOQUE 5: IMPUTACION DE HUECOS TEMPORALES
# ________________________________________________________________________________

log("")
log("________________________________________________________________________________")
log("Bloque 5: Imputacion de huecos temporales")
log("________________________________________________________________________________")

df = df.set_index("datetime")
df = df.reindex(rango_completo)
df.index.name = "datetime"

n_nulos_antes = df["demanda_mw"].isnull().sum()
log(f"Nulos antes imputacion: {n_nulos_antes}")

df["imputado"] = df["demanda_mw"].isnull()

# Interpolacion lineal para huecos cortos (hasta 3 horas)
df["demanda_mw"] = df["demanda_mw"].interpolate(method="time", limit=3)

def rellenar_por_hora_historica(serie, ventana_dias=7):
    """
    Rellena nulos restantes usando la media de los valores
    de la misma hora en un entorno de +/- ventana_dias dias.
    """
    serie = serie.copy()
    nulos = serie[serie.isnull()].index
    for idx in nulos:
        candidatos = []
        for delta in range(1, ventana_dias + 1):
            for signo in [-1, 1]:
                vecino = idx + pd.Timedelta(days=delta * signo)
                if vecino in serie.index and not pd.isnull(serie[vecino]):
                    candidatos.append(serie[vecino])
        if candidatos:
            serie[idx] = np.mean(candidatos)
    return serie

df["demanda_mw"] = rellenar_por_hora_historica(df["demanda_mw"])

n_nulos_despues = df["demanda_mw"].isnull().sum()
log(f"Nulos tras imputacion : {n_nulos_despues}")
log(f"Valores imputados     : {n_nulos_antes - n_nulos_despues}")

# ________________________________________________________________________________
# BLOQUE 6: EXCLUSION DEL APAGON NACIONAL
# ________________________________________________________________________________

log("")
log("________________________________________________________________________________")
log("Bloque 6: Exclusion del apagon nacional (28-abr-2025)")
log("________________________________________________________________________________")

df = df.reset_index()

mascara_apagon = (
    (df["datetime"] >= INICIO_APAGON) &
    (df["datetime"] <= FIN_APAGON)
)

horas_apagon = mascara_apagon.sum()
log(f"Horas excluidas por apagon: {horas_apagon}")

df = df[~mascara_apagon].copy()
df["es_apagon"] = False

log(f"Registros tras exclusion: {len(df):,}")

# ________________________________________________________________________________
# BLOQUE 7: DETECCION Y CORRECCION DE OUTLIERS
# ________________________________________________________________________________

log("")
log("________________________________________________________________________________")
log("Bloque 7: Deteccion y correccion de outliers")
log("________________________________________________________________________________")

df["mes"] = df["datetime"].dt.to_period("M")

df["z_score"] = df.groupby("mes")["demanda_mw"].transform(
    lambda x: np.abs(stats.zscore(x, nan_policy="omit"))
)

df["es_outlier"] = df["z_score"] > Z_SCORE_UMBRAL
n_outliers = df["es_outlier"].sum()
log(f"Outliers detectados (z > {Z_SCORE_UMBRAL}): {n_outliers}")

def imputar_outlier_por_hora(fila, df_full, ventana_dias=21):
    """
    Sustituye el valor de una fila outlier por la mediana de
    los valores validos de la misma hora en una ventana de +/-
    ventana_dias dias.
    """
    if not fila["es_outlier"]:
        return fila["demanda_mw"]

    hora_objetivo = fila["datetime"].hour
    t_ini = fila["datetime"] - pd.Timedelta(days=ventana_dias)
    t_fin = fila["datetime"] + pd.Timedelta(days=ventana_dias)

    vecinos = df_full[
        (df_full["datetime"] >= t_ini) &
        (df_full["datetime"] <= t_fin) &
        (df_full["datetime"].dt.hour == hora_objetivo) &
        (~df_full["es_outlier"])
    ]["demanda_mw"]

    if len(vecinos) > 0:
        return vecinos.median()

    return fila["demanda_mw"]

df["demanda_corregida"] = df.apply(
    lambda row: imputar_outlier_por_hora(row, df),
    axis=1
)

log("Correccion de outliers aplicada.")

# ________________________________________________________________________________
# BLOQUE 8: ESTADISTICOS FINALES
# ________________________________________________________________________________

log("")
log("________________________________________________________________________________")
log("Bloque 8: Estadisticos finales")
log("________________________________________________________________________________")

log(f"Registros finales         : {len(df):,}")
log(f"Nulos en demanda_corregida: {df['demanda_corregida'].isnull().sum()}")
log(f"Horas imputadas           : {df['imputado'].sum()}")
log(f"Outliers corregidos       : {df['es_outlier'].sum()}")

log("")
log("Estadisticos descriptivos - demanda_corregida:")
desc = df["demanda_corregida"].describe()
for stat, val in desc.items():
    log(f"  {stat:<10} {val:>12.2f}")

# ________________________________________________________________________________
# BLOQUE 9: EXPORTACION
# ________________________________________________________________________________

log("")
log("________________________________________________________________________________")
log("Bloque 9: Exportacion")
log("________________________________________________________________________________")

salida = df[[
    "datetime",
    "demanda_corregida",
    "demanda_mw",
    "imputado",
    "es_outlier",
    "es_apagon"
]].copy()

salida.to_csv(SALIDA_CLEAN, index=False)
log(f"CSV guardado : {SALIDA_CLEAN}")

with open(SALIDA_INFORME, "w", encoding="utf-8") as f:
    f.write("\n".join(log_lines))

log(f"Informe guardado: {SALIDA_INFORME}")

log("")
log("________________________________________________________________________________")
log("Paso 01 completado")
log("________________________________________________________________________________")
