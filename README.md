# TFM - Prediccion de Demanda Electrica a Corto Plazo en Espana

**Trabajo de Fin de Master - Master en Inteligencia Artificial**

Proyecto de modelado predictivo comparativo para la demanda electrica
peninsular espanola a corto plazo (horizontes de 1h, 6h y 24h).
Compara tres familias de modelos: SARIMAX, XGBoost y LSTM multivariable.
Incorpora variables exogenas meteorologicas y calendarias, y aplica
tecnicas de explicabilidad (XAI) mediante valores SHAP.

**Autores**
- Renzo Armijo
- Celibeth Gonzalez
- Miguel Guerra

---

## Estructura del repositorio

```
tfm-demanda-electrica-espana/
|
|-- data/
|   |-- raw/                                      <- Datos crudos REE (no versionados)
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
|   |-- paso01_extraccion_calidad.py
|   |-- paso02_eda_demanda.py
|   |-- paso03_eda_clima.py
|   |-- paso04_merge_exogenas.py
|   |-- paso05_merge_demanda.py
|   +-- paso06_feature_engineering.py
|
|-- notebooks/
|   +-- modelado_comparativo.ipynb                <- SARIMAX | XGBoost | LSTM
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

| Fuente | Uso | Periodo |
|---|---|---|
| REE / Redeia (`apidatos.ree.es`) | Serie horaria de demanda - fuente primaria | 2015-2025 |
| ENTSO-E (`ActualTotalLoad`) | Validacion cruzada de la serie de demanda | 2015-2025 |
| Open-Meteo Historical API | Variables meteorologicas por region | 2015-2025 |
| Calendario oficial de festivos nacionales | Variables calendarias codificadas | 2015-2025 |

---

## Requisitos

- Python 3.10 o superior
- pip

```bash
pip install -r requirements.txt
```

Con entorno virtual (recomendado):

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

---

## Ejecucion del pipeline de preprocesamiento

Los scripts deben ejecutarse en orden. Cada paso genera los archivos
que el siguiente necesita como entrada.

### Paso 00 - Descarga de datos REE

```bash
python scripts/paso00_descarga_ree.py
```

- Requiere conexion a internet
- Salida en `data/raw/`: `demanda_real_2015_2025.csv` y `.xlsx`
- Ajustar la variable `OUTPUT_DIR` dentro del script segun el entorno

### Paso 01 - Extraccion y control de calidad

```bash
python scripts/paso01_extraccion_calidad.py
```

- Requiere: `data/raw/demanda_real_2015_2025.csv`
- Los archivos ENTSO-E son opcionales; si no estan disponibles la validacion cruzada se omite
- Salidas: `data/processed/demanda_ES_2015_2025_clean.csv` y `results/reports/informe_calidad.txt`

### Paso 02 - EDA demanda electrica

```bash
python scripts/paso02_eda_demanda.py \
  --data-dir data/processed \
  --out-dir  results/figures/eda_demanda
```

- Requiere: `data/processed/demanda_ES_2015_2025_clean.csv`
- Genera figuras de evolucion temporal, perfiles, STL, ACF/PACF

### Paso 03 - EDA variables climaticas

```bash
python scripts/paso03_eda_clima.py \
  --data-dir data/external \
  --out-dir  results/figures/eda_clima
```

- Requiere: `data/external/clima_peninsula_regiones_2015_2025.csv`
- Genera figuras por region: temperatura, mapas de calor, STL, correlaciones

### Paso 04 - Integracion de variables exogenas

```bash
python scripts/paso04_merge_exogenas.py
```

- Requiere: `data/external/clima_peninsula_promedio_2015_2025.csv` y `calendario_espana_2015_2025.csv`
- Salida: `exogenas_peninsula_2015_2025.csv`
- Los paths de entrada/salida se configuran en la cabecera del script

### Paso 05 - Integracion demanda + exogenas

```bash
python scripts/paso05_merge_demanda.py
```

- Requiere: `data/processed/demanda_ES_2015_2025_clean.csv` y `exogenas_peninsula_2015_2025.csv`
- Salida: `dataset_modelado_base.csv`

### Paso 06 - Feature engineering

```bash
python scripts/paso06_feature_engineering.py
```

- Requiere: `dataset_modelado_base.csv`
- Salida: `data/processed/dataset_modelado_final.csv`

---

## Ejecucion del notebook de modelado

El notebook toma como entrada `data/processed/dataset_modelado_final.csv`
y ejecuta los tres modelos comparativos.

```bash
jupyter notebook notebooks/modelado_comparativo.ipynb
```

O con JupyterLab:

```bash
jupyter lab notebooks/modelado_comparativo.ipynb
```

El notebook incluye las siguientes secciones:

| Seccion | Descripcion |
|---|---|
| 0. Dependencias | Importaciones y verificacion del entorno |
| 1. Configuracion | Rutas, horizontes, features y semilla |
| 2. Carga de datos | Lectura y validacion del dataset final |
| 3. Division temporal | Train 2015-2022 / Val 2023 / Test 2024-2025 |
| 4. Metricas | Funcion MAE, RMSE, MAPE, R2 |
| 5. SARIMAX | Entrenamiento y prediccion con variables exogenas |
| 6. XGBoost | Entrenamiento, prediccion y analisis SHAP |
| 7. LSTM | Arquitectura PyTorch, entrenamiento y prediccion |
| 8. Tabla comparativa | Resultados por modelo y horizonte |
| 9. Visualizacion | Curvas, prediccion vs real, RMSE comparativo |
| 10. Resumen | Mejor modelo por horizonte |

Salidas generadas por el notebook:

- `results/reports/metricas_comparativas.csv`
- `results/figures/shap_xgboost.png`
- `results/figures/lstm_curvas_aprendizaje.png`
- `results/figures/prediccion_vs_real_lstm.png`
- `results/figures/comparativa_rmse.png`

---

## Flujo completo

```
[API REE]          [ENTSO-E]       [Open-Meteo]     [Calendario]
    |                  |                |                 |
paso00             (validacion)         |                 |
    |                  |           paso03_eda             |
    v                  v                |                 v
paso01 <---------------+           paso04_merge ----------+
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

## Descripcion de los datasets

| Archivo | Filas | Descripcion |
|---|---|---|
| `demanda_ES_2015_2025_clean.csv` | 96,397 | Serie horaria limpia con flags de calidad |
| `exogenas_peninsula_2015_2025.csv` | 96,432 | Variables climaticas + calendarias |
| `dataset_modelado_base.csv` | 96,396 | Merge demanda + exogenas |
| `dataset_modelado_final.csv` | 96,228 | Dataset con lag features y medias moviles |
| `clima_peninsula_promedio_2015_2025.csv` | 96,432 | Promedio climatico horario peninsular |
| `clima_peninsula_regiones_2015_2025.csv` | 482,160 | Variables climaticas por region (5 regiones) |
| `calendario_espana_2015_2025.csv` | 96,432 | Festivos y variables temporales codificadas |

---

## Resultados del control de calidad

| Indicador | Valor |
|---|---|
| Registros REE descargados | 96,432 |
| Correlacion Pearson REE vs ENTSO-E | 0.9975 |
| Horas faltantes en la serie | 0 |
| Valores imputados | 0 |
| Horas excluidas por apagon (28-abr-2025) | 35 |
| Outliers corregidos | 1 |
| Registros finales | 96,397 |
| Demanda media | 27,725.84 MW |
| Demanda minima | 13,998.70 MW |
| Demanda maxima | 41,483.00 MW |

---

## Licencia

Proyecto academico - uso educativo e investigador.
Datos provenientes de fuentes publicas con acceso abierto:
REE/Redeia, ENTSO-E y Open-Meteo.
