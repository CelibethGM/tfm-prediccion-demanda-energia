# TFM - Predicción de Demanda Eléctrica a Corto Plazo en España

**Trabajo de Fin de Máster - Máster en Inteligencia Artificial**

Proyecto de modelado predictivo comparativo para la demanda eléctrica
peninsular española a corto plazo (horizontes de 1h, 6h y 24h).
Compara tres familias de modelos: SARIMAX, XGBoost y LSTM multivariable.
Incorpora variables exógenas meteorológicas y calendarias, y aplica
técnicas de explicabilidad (XAI) mediante valores SHAP.

**Autores**
- Renzo Armijo
- Celibeth González
- Miguel Guerra

---

## Estructura del repositorio

```
tfm-demanda-electrica-espana/
|
|-- data/
|   |-- raw/                                      <- Datos crudos REE (no versionados)
|   |   +-- entsoe/                               <- CSV mensuales ActualTotalLoad (validacion cruzada, opcional)
|   |-- processed/                                <- Datasets limpios y de modelado
|   |   |-- demanda_ES_2015_2025_clean.csv
|   |   |-- exogenas_peninsula_2015_2025.csv
|   |   |-- dataset_modelado_base.csv
|   |   +-- dataset_modelado_final.csv            <- Entrada del notebook
|   +-- external/                                 <- Fuentes externas
|       |-- clima_peninsula_promedio_2015_2025.csv
|       |-- clima_peninsula_regiones_2015_2025.csv
|       +-- calendario_espana_2015_2025.csv
|
|-- scripts/                                      <- Pipeline de preprocesamiento
|   |-- paso00_descarga_ree.py
|   |-- paso00b_descarga_clima.py
|   |-- paso00c_genera_calendario.py
|   |-- paso01_extraccion_calidad.py
|   |-- paso02_eda_demanda.py
|   |-- paso03_eda_clima.py
|   |-- paso04_merge_exogenas.py
|   |-- paso05_merge_demanda.py
|   +-- paso06_feature_engineering.py
|
|-- notebooks/
|   |-- modelado_comparativo.ipynb                <- SARIMAX | XGBoost | LSTM
|   +-- modelado_comparativo.py                   <- Version en script del mismo notebook (ver nota abajo)
|
|-- results/
|   |-- figures/                                  <- Figuras generadas (no versionadas)
|   +-- reports/
|       +-- informe_calidad.txt
|
|-- docs/
|-- .gitignore
|-- requirements.txt
+-- README.md
```

---

## Fuentes de datos

| Fuente | Uso | Periodo | Descarga |
|---|---|---|---|
| REE / Redeia (`apidatos.ree.es`) | Serie horaria de demanda - fuente primaria | 2015-2025 | Automatizada (`scripts/paso00_descarga_ree.py`, API pública sin autenticación) |
| ENTSO-E (`ActualTotalLoad_6.1.A_r3`) | Validación cruzada de la serie de demanda | 2015-2025 | **Manual** (ver nota abajo) |
| Open-Meteo Historical API | Variables meteorológicas por región | 2015-2025 | Automatizada (`scripts/paso00b_descarga_clima.py`, API pública sin autenticación) |
| Calendario oficial de festivos nacionales | Variables calendarias codificadas | 2015-2025 | Automatizada (`scripts/paso00c_genera_calendario.py`, librería `holidays`) |

**Nota sobre ENTSO-E:** a diferencia de REE y Open-Meteo, la ENTSO-E
Transparency Platform no tiene un endpoint público sin autenticación, por lo
que este paso no está automatizado con un script `paso00x_*`. Para
reproducir la validación cruzada:

1. Iniciar sesión en https://transparency.entsoe.eu/
2. Ir al File Library, carpeta `ActualTotalLoad_6.1.A_r3`:
   https://transparency.entsoe.eu/fileLibrary/fileBrowserMode?appState=%7B%22path%22%3A%22%2FTP_export%2FActualTotalLoad_6.1.A_r3%2F%22%7D
3. Descargar los ZIP mensuales 2015-2025, descomprimirlos y colocar los CSV
   (`*_ActualTotalLoad_6.1.A_r3.csv`) en `data/raw/entsoe/` (carpeta
   gitignored, igual que el resto de `data/raw/`)

Si esta carpeta no existe o está vacía, tanto `paso01_extraccion_calidad.py`
como `paso02_eda_demanda.py` lo detectan y omiten la validación cruzada sin
error — REE sigue siendo la fuente primaria de demanda con o sin ENTSO-E.
Ver runbook completo en `docs/LINAJE_DATOS.md`.

---

## Requisitos

- **Python 3.10 a 3.12** (no usar 3.13/3.14: a fecha de este README, TensorFlow
  no publica wheels para esas versiones y `pip install -r requirements.txt`
  falla con "Could not find a version that satisfies the requirement
  tensorflow"). Verificar versiones instaladas en Windows con `py -0p`.
- pip

```bash
pip install -r requirements.txt
```

Con entorno virtual (recomendado):

```bash
# Windows - especificar la versión de Python explícitamente si el default
# del sistema es 3.13/3.14 (ver nota de Requisitos arriba)
py -3.12 -m venv venv
venv\Scripts\activate

# Linux / macOS
python3.12 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

**Nota GPU (Windows):** TensorFlow >= 2.11 no soporta GPU nativo en Windows
(requiere WSL2 o el plugin TensorFlow-DirectML). El notebook detecta esto
automáticamente (`tf.config.list_physical_devices('GPU')`) y usa CPU tanto
para el LSTM como para XGBoost (`XGB_DEVICE` reutiliza esa misma detección) —
el entrenamiento funciona igual, solo más lento.

---

## Ejecución del pipeline de preprocesamiento

Los scripts deben ejecutarse en orden. Cada paso genera los archivos
que el siguiente necesita como entrada.

**Atajo:** en vez de ejecutar cada `pasoNN_*.py` manualmente, hay un
orquestador que corre los 9 pasos en orden con el venv activado:

```powershell
# PowerShell (Windows) - nativo, no requiere Git Bash
.\scripts\run_pipeline.ps1
# Si PowerShell bloquea el script por politica de ejecucion:
powershell -ExecutionPolicy Bypass -File .\scripts\run_pipeline.ps1
```

```bash
# Git Bash / WSL / Linux / macOS
bash scripts/run_pipeline.sh
```

### Paso 00 - Descarga de datos REE

```bash
python scripts/paso00_descarga_ree.py
```

- Requiere conexión a internet
- Salida en `data/raw/`: `demanda_real_2015_2025.csv` y `.xlsx`

### Paso 00b - Descarga de variables climáticas (Open-Meteo)

```bash
python scripts/paso00b_descarga_clima.py
```

- Requiere conexión a internet
- Descarga clima horario (2015-2025) para 5 puntos peninsulares (Madrid,
  Bilbao, Valencia, Sevilla, Galicia) desde la API histórica de Open-Meteo
- Salidas en `data/external/`: `clima_peninsula_regiones_2015_2025.csv` y
  `clima_peninsula_promedio_2015_2025.csv`

### Paso 00c - Generación del calendario laboral y festivo

```bash
python scripts/paso00c_genera_calendario.py
```

- No requiere conexión a internet (usa la librería `holidays`)
- Genera el calendario horario (2015-2025) con festivos nacionales de
  España y variables temporales/cíclicas
- Salida: `data/external/calendario_espana_2015_2025.csv`

### Paso 01 - Extracción y control de calidad

```bash
python scripts/paso01_extraccion_calidad.py
```

- Requiere: `data/raw/demanda_real_2015_2025.csv`
- Los archivos ENTSO-E (`data/raw/entsoe/*ActualTotalLoad*.csv`) son opcionales
  y de descarga manual (ver sección "Fuentes de datos" arriba); si no están
  disponibles la validación cruzada se omite sin error
- Salidas: `data/processed/demanda_ES_2015_2025_clean.csv` y `results/reports/informe_calidad.txt`

### Paso 02 - EDA demanda eléctrica

```bash
python scripts/paso02_eda_demanda.py \
  --data-dir data/processed \
  --out-dir  results/figures/eda_demanda \
  --entsoe-dir data/raw/entsoe \
  --raw-dir data/raw
```

- Requiere: `data/processed/demanda_ES_2015_2025_clean.csv` y (para la
  Fig. 10 del apagón) `data/raw/demanda_real_2015_2025.csv`
- Genera figuras individuales (una imagen = un gráfico) de: evolución
  temporal con marcadores de eventos (COVID-19, borrasca Filomena, apagón
  28-abr), boxplot anual (con 2020 resaltado), perfil horario general y por
  tipo de día (laborable/sábado/domingo/festivo, con banda ±1 desviación
  típica), heatmap hora x mes, descomposición STL (por componente), ACF/PACF
  sobre la serie diferenciada (identificación de órdenes SARIMAX), perfiles
  horarios por mes, análisis del apagón del 28-abr-2025 (demanda real y
  periodo excluido del dataset — no se imputa, se excluye por completo) y
  efecto de la pandemia COVID-19 (2019-2021)
- Si `data/raw/entsoe/*ActualTotalLoad*.csv` está disponible, genera además
  las figuras de validación cruzada REE vs ENTSO-E (comparación semanal +
  dispersión mensual con correlación de Pearson); si no está disponible,
  esas figuras se omiten sin error
- Genera también una tabla de estadísticos descriptivos por año

### Paso 03 - EDA variables climáticas

```bash
python scripts/paso03_eda_clima.py \
  --data-dir data/external \
  --out-dir  results/figures/eda_clima
```

- Requiere: `data/external/clima_peninsula_regiones_2015_2025.csv`
- Genera figuras individuales por región: temperatura semanal, boxplot
  anual, perfil horario, mapas de calor hora x mes, descomposición STL (por
  componente y región), matriz de correlación entre variables climáticas,
  precipitación mensual acumulada y tablas de estadísticos descriptivos
  (una tabla por variable: temperatura, humedad, viento, precipitación)

### Paso 04 - Integración de variables exógenas

```bash
python scripts/paso04_merge_exogenas.py
```

- Requiere: `data/external/clima_peninsula_promedio_2015_2025.csv` y `data/external/calendario_espana_2015_2025.csv`
- Salida: `data/processed/exogenas_peninsula_2015_2025.csv`
- Los paths de entrada/salida se configuran en la cabecera del script

### Paso 05 - Integración demanda + exógenas

```bash
python scripts/paso05_merge_demanda.py
```

- Requiere: `data/processed/demanda_ES_2015_2025_clean.csv` y `data/processed/exogenas_peninsula_2015_2025.csv`
- Salida: `data/processed/dataset_modelado_base.csv`

### Paso 06 - Feature engineering

```bash
python scripts/paso06_feature_engineering.py
```

- Requiere: `data/processed/dataset_modelado_base.csv`
- Salida: `data/processed/dataset_modelado_final.csv`

---

## Ejecución del notebook de modelado

El notebook toma como entrada `data/processed/dataset_modelado_final.csv`
y ejecuta los tres modelos comparativos.

```bash
jupyter notebook notebooks/modelado_comparativo.ipynb
```

O con JupyterLab:

```bash
jupyter lab notebooks/modelado_comparativo.ipynb
```

**Alternativa sin Jupyter:** `notebooks/modelado_comparativo.py` es una
versión en script de línea de comandos con exactamente la misma lógica,
mismo orden y mismos parámetros que el notebook — útil para ejecución
desatendida o para depurar sin depender de un kernel de Jupyter:

```bash
python notebooks/modelado_comparativo.py
```

Si se edita la lógica de modelado en uno de los dos archivos, el cambio debe
replicarse en el otro; no se generan automáticamente entre sí.

El notebook incluye las siguientes secciones:

| Sección | Descripción |
|---|---|
| 0. Instalación de dependencias | Verificación del entorno (Colab / local) |
| 0.1 Configuración de calidad de figuras | DPI, formato PNG + SVG, helper `guardar_figura()` |
| 1. Carga y preparación del dataset | Lectura y validación de `dataset_modelado_final.csv` |
| 2. Feature Engineering | Variables de contexto (COVID, crisis energética) |
| 3. Particionado temporal | Train 2015-2022 / Val 2023 / Test 2024-2025 |
| 4. Modelo SARIMAX | Test ADF, ACF/PACF, entrenamiento y evaluación con variables exógenas |
| 5. Modelo XGBoost | Entrenamiento y evaluación multihorizonte |
| 6. Modelo LSTM Multivariado | Arquitectura TensorFlow/Keras, entrenamiento y evaluación |
| 7. Evaluación comparativa | Tabla MAE/RMSE/MAPE/R2 por modelo y horizonte (1h, 6h, 24h) |
| 8. Explicabilidad (XAI) | SHAP (XGBoost) y análisis de gradientes (LSTM) |
| 9. Visualizaciones finales | Predicción vs real, dispersión, MAPE estacional/horario |
| 10. Guardar modelos y resultados | Persistencia de los tres modelos y métricas finales |

Todas las figuras se guardan de forma **individual** (una imagen = un gráfico,
para poder insertarlas por separado en el documento del TFM) en **PNG + SVG a
600 dpi** mediante el helper `guardar_figura()` definido en la sección 0.1 del
notebook. 600 dpi es el valor confirmado en el notebook del entrenamiento
final. Rutas relativas a `notebooks/`:

- `../results/figures/sarimax_acf.{png,svg}`, `../results/figures/sarimax_pacf.{png,svg}` — ACF/PACF de la serie (sección SARIMAX)
- `../results/reports/tabla_comparativa_TFM.csv` — métricas MAE/RMSE/MAPE/R2 por modelo y horizonte
- `../results/figures/comparativa_mae.{png,svg}`, `../results/figures/comparativa_rmse.{png,svg}`, `../results/figures/comparativa_mape.{png,svg}`, `../results/figures/comparativa_r2.{png,svg}` — comparativa individual por métrica y modelo (horizonte 1h, test)
- `../results/figures/shap_summary_bar.{png,svg}`, `../results/figures/shap_beeswarm.{png,svg}` — SHAP (XGBoost)
- `../results/figures/shap_dependence_<feature>.{png,svg}` — dependencia SHAP para las top features (incluye `temperature_2m`)
- `../results/reports/shap_importance_xgboost.csv` — importancia de variables SHAP
- `../results/figures/lstm_gradientes_features.{png,svg}`, `../results/figures/lstm_gradientes_temporal.{png,svg}` — sensibilidad por gradientes (LSTM)
- `../results/figures/lstm_gradientes_heatmap_bloques.{png,svg}` — heatmap de gradientes LSTM por bloque diario (top 12 features)
- `../results/figures/prediccion_serie_completa.{png,svg}`, `../results/figures/prediccion_zoom_invierno.{png,svg}`, `../results/figures/prediccion_zoom_verano.{png,svg}` — predicción vs real, los tres modelos
- `../results/figures/dispersion_xgboost.{png,svg}`, `../results/figures/dispersion_lstm.{png,svg}` — dispersión real vs predicho
- `../results/figures/mape_mensual.{png,svg}`, `../results/figures/mape_horario.{png,svg}` — error estacional por mes/hora

---

## Flujo completo

```
[API REE]          [ENTSO-E]     [Open-Meteo]       [holidays]
    |                  |               |                 |
paso00             (validacion)   paso00b_clima     paso00c_calendario
    |                  |               |                 |
    |                  |               v                 v
    |                  |          paso03_eda             |
    v                  v               |                 v
paso01 <---------------+          paso04_merge ----------+
    |                                   |
paso02_eda                              v
                               paso05_merge_demanda
                                        |
                                        v
                               paso06_feature_engineering
                                        |
                                        v
                            data/processed/dataset_modelado_final.csv
                                        |
                                        v
                            notebooks/modelado_comparativo.ipynb
                             SARIMAX | XGBoost | LSTM
```

---

## Descripción de los datasets

| Archivo | Filas | Descripción |
|---|---|---|
| `demanda_ES_2015_2025_clean.csv` | 96,397 | Serie horaria limpia con flags de calidad |
| `exogenas_peninsula_2015_2025.csv` | 96,432 | Variables climáticas + calendarias |
| `dataset_modelado_base.csv` | 96,396 | Merge demanda + exógenas |
| `dataset_modelado_final.csv` | 96,228 | Dataset con lag features y medias móviles |
| `clima_peninsula_promedio_2015_2025.csv` | 96,432 | Promedio climático horario peninsular |
| `clima_peninsula_regiones_2015_2025.csv` | 482,160 | Variables climáticas por región (5 regiones) |
| `calendario_espana_2015_2025.csv` | 96,432 | Festivos y variables temporales codificadas |

---

## Resultados del control de calidad

| Indicador | Valor |
|---|---|
| Registros REE descargados | 96,432 |
| Correlación Pearson REE vs ENTSO-E | 0.9975 |
| Horas faltantes en la serie | 0 |
| Valores imputados | 0 |
| Horas excluidas por apagón (28-abr-2025) | 35 |
| Outliers corregidos | 1 |
| Registros finales | 96,397 |
| Demanda media | 27,725.84 MW |
| Demanda mínima | 13,998.70 MW |
| Demanda máxima | 41,483.00 MW |

---

## Licencia

Proyecto académico - uso educativo e investigador.
Datos provenientes de fuentes públicas con acceso abierto:
REE/Redeia, ENTSO-E y Open-Meteo.
