"""
________________________________________________________________________________
TFM - Prediccion de Demanda Electrica a Corto Plazo en Espana
PASO 06: Feature Engineering - Variables Temporales y Lag Features
________________________________________________________________________________
Autores:
    - Renzo Armijo
    - Celibeth Gonzalez
    - Miguel Guerra

Descripcion:
    Genera variables derivadas de la serie temporal de demanda
    para enriquecer el dataset de modelado. Incluye variables
    de retardo (lag features) a 1h, 24h y 168h, y medias moviles
    de 24h y 168h. Elimina las filas con nulos generados por
    los desplazamientos temporales. Produce el dataset final
    listo para el entrenamiento de los modelos.

Fuentes:
    - Dataset de modelado base producido en el paso 05

Entradas:
    - data/processed/dataset_modelado_base.csv
      Columnas requeridas: datetime, target_demand_mw

Salidas:
    - data/processed/dataset_modelado_final.csv

Variables generadas:
    lag_1             - Demanda 1 hora anterior (MW)
    lag_24            - Demanda 24 horas anterior (MW)
    lag_168           - Demanda 168 horas anterior - 1 semana (MW)
    rolling_mean_24   - Media movil de las ultimas 24 horas (MW)
    rolling_mean_168  - Media movil de las ultimas 168 horas (MW)

Dependencias:
    pip install pandas
________________________________________________________________________________
"""

import pandas as pd

# ________________________________________________________________________________
# CONFIGURACION
# ________________________________________________________________________________

ARCHIVO_ENTRADA = "data/processed/dataset_modelado_base.csv"
ARCHIVO_SALIDA  = "data/processed/dataset_modelado_final.csv"

# ________________________________________________________________________________
# CARGA DE DATOS
# ________________________________________________________________________________

print("________________________________________________________________________________")
print("Cargando dataset de modelado base...")
print("________________________________________________________________________________")

df = pd.read_csv(ARCHIVO_ENTRADA)
df["datetime"] = pd.to_datetime(df["datetime"], utc=True)

print(f"Registros iniciales: {len(df):,}")

# ________________________________________________________________________________
# LAG FEATURES
# ________________________________________________________________________________

print("Generando lag features...")

df["lag_1"]   = df["target_demand_mw"].shift(1)    # 1 hora anterior
df["lag_24"]  = df["target_demand_mw"].shift(24)   # mismo periodo del dia anterior
df["lag_168"] = df["target_demand_mw"].shift(168)  # mismo periodo de la semana anterior

# ________________________________________________________________________________
# MEDIAS MOVILES
# ________________________________________________________________________________

print("Generando medias moviles...")

df["rolling_mean_24"]  = df["target_demand_mw"].rolling(window=24).mean()   # 24 horas
df["rolling_mean_168"] = df["target_demand_mw"].rolling(window=168).mean()  # 1 semana

# ________________________________________________________________________________
# ELIMINACION DE NULOS GENERADOS POR DESPLAZAMIENTOS
# ________________________________________________________________________________

print("Eliminando filas con nulos generados por los desplazamientos temporales...")

n_antes   = len(df)
df        = df.dropna()
n_despues = len(df)

print(f"Filas eliminadas: {n_antes - n_despues}")

# ________________________________________________________________________________
# VALIDACION FINAL
# ________________________________________________________________________________

print("Validando dataset final...")
print(f"Registros finales : {len(df):,}")
print("Nulos por columna:")
print(df.isnull().sum().to_string())

# ________________________________________________________________________________
# EXPORTACION
# ________________________________________________________________________________

print("Guardando dataset de modelado final...")
df.to_csv(ARCHIVO_SALIDA, index=False)

# ________________________________________________________________________________
# RESUMEN
# ________________________________________________________________________________

print("________________________________________________________________________________")
print("Paso 06 completado")
print("________________________________________________________________________________")
print(f"Archivo generado  : {ARCHIVO_SALIDA}")
print(f"Registros totales : {len(df):,}")
print(f"Columnas totales  : {len(df.columns)}")
print("Variables generadas:")
for v in ["lag_1", "lag_24", "lag_168", "rolling_mean_24", "rolling_mean_168"]:
    print(f"  - {v}")
