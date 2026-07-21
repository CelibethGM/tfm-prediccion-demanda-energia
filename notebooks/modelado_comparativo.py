"""Version en script de notebooks/modelado_comparativo.ipynb.

Ejecuta exactamente la misma logica que el notebook (mismo orden de celdas,
mismos parametros de SARIMAX/XGBoost/LSTM, mismas rutas de salida), pero como
proceso de linea de comandos: no depende de un kernel de Jupyter (que a veces
falla) y permite ver el progreso en tiempo real en la terminal.

No reemplaza al notebook -- es una copia funcionalmente identica pensada para
ejecucion desatendida / diagnóstico. Si se edita, se debe replicar
el cambio aqui tambien (no se generan automaticamente entre si).

Uso (desde cualquier carpeta, con el venv activado):
    python notebooks/modelado_comparativo.py
"""
import os
import sys
import time
from pathlib import Path

# ── Working directory: identico al cwd del kernel del notebook (notebooks/) ─
# para que todas las rutas relativas ('../data/...', '../results/...',
# 'modelos_guardados/...') se resuelvan exactamente igual que en el .ipynb.
NOTEBOOKS_DIR = Path(__file__).resolve().parent
os.chdir(NOTEBOOKS_DIR)

# ── Backend no interactivo: para que plt.show() no abra una ventana
# grafica y bloquee la ejecución en un script sin entorno gráfico.
import matplotlib
matplotlib.use('Agg')


def seccion(titulo):
    ts = time.strftime('%Y-%m-%d %H:%M:%S')
    print(f'\n{"=" * 78}\n[{ts}] {titulo}\n{"=" * 78}', flush=True)


t0 = time.time()
seccion('INICIO - notebooks/modelado_comparativo.py')

# ============================================================================
# 1. Carga y preparacion del dataset
# ============================================================================
seccion('1. Carga y preparacion del dataset')

# ── Deteccion de GPU - compatible con entornos con y sin GPU ────────
import subprocess

def detectar_gpu():
    """Devuelve True si hay GPU CUDA disponible en el sistema."""
    try:
        subprocess.check_output(['nvidia-smi'], stderr=subprocess.DEVNULL)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False

GPU_DISPONIBLE = detectar_gpu()
print(f'GPU CUDA disponible: {GPU_DISPONIBLE}', flush=True)

# ── Configuracion TensorFlow ─────────────────────────────
import tensorflow as tf

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f'TensorFlow usara GPU: {[g.name for g in gpus]}', flush=True)
else:
    print('TensorFlow usara CPU', flush=True)

XGB_DEVICE = 'cuda' if GPU_DISPONIBLE else 'cpu'
print(f'XGBoost device: {XGB_DEVICE}', flush=True)

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ── Cargar dataset ───────────────────────────────────────
df = pd.read_csv('../data/processed/dataset_modelado_final.csv', sep=',')
df['datetime'] = pd.to_datetime(df['datetime'], utc=True)

print(f'Shape: {df.shape}', flush=True)
print(f'Periodo: {df["datetime"].min().date()} -> {df["datetime"].max().date()}', flush=True)
print(f'Valores nulos: {df.isnull().sum().sum()}', flush=True)
print(df.head(3), flush=True)

# ============================================================================
# 2. Feature Engineering
# ============================================================================
seccion('2. Feature Engineering')

covid_start  = pd.Timestamp('2020-03-14', tz='UTC')
covid_end    = pd.Timestamp('2021-06-21', tz='UTC')
crisis_start = pd.Timestamp('2022-01-01', tz='UTC')
crisis_end   = pd.Timestamp('2022-12-31', tz='UTC')

df['covid']             = ((df['datetime'] >= covid_start) & (df['datetime'] <= covid_end)).astype(int)
df['crisis_energetica'] = ((df['datetime'] >= crisis_start) & (df['datetime'] <= crisis_end)).astype(int)

print('Variables de contexto anadidas:', flush=True)
print(df.groupby('year')[['covid', 'crisis_energetica']].sum(), flush=True)

# ============================================================================
# 3. Particionado temporal
# ============================================================================
seccion('3. Particionado temporal')

train = df[df['datetime'] < '2023-01-01'].copy()
val   = df[(df['datetime'] >= '2023-01-01') & (df['datetime'] < '2024-01-01')].copy()
test  = df[df['datetime'] >= '2024-01-01'].copy()

n_train, n_val, n_test = len(train), len(val), len(test)
train['trend'] = np.linspace(0, 1, n_train)
val['trend']   = np.linspace(1, 1 + n_val / n_train, n_val)
test['trend']  = np.linspace(1 + n_val / n_train, 1 + (n_val + n_test) / n_train, n_test)

for name, subset in [('TRAIN', train), ('VAL', val), ('TEST', test)]:
    print(f'{name}: {subset["datetime"].min().date()} -> {subset["datetime"].max().date()}'
          f' | {len(subset):,} horas', flush=True)

# ============================================================================
# 0.1 Configuracion de calidad de figuras (PNG + SVG a 600 dpi)
# ============================================================================
import matplotlib.pyplot as plt

CARPETA_FIGURAS = '../results/figures'
os.makedirs(CARPETA_FIGURAS, exist_ok=True)
DPI_FIGURA = 600

def guardar_figura(nombre_base, fig=None, pie='Fuente: elaboración propia.'):
    """Guarda la figura activa (o `fig`) en PNG y SVG a DPI_FIGURA."""
    target = fig if fig is not None else plt.gcf()
    if pie:
        target.text(0.5, -0.02, pie, ha='center', va='top', fontsize=8, color='#555555')
    for ext in ('png', 'svg'):
        target.savefig(f'{CARPETA_FIGURAS}/{nombre_base}.{ext}', dpi=DPI_FIGURA, bbox_inches='tight')
    print(f'Figura guardada: {nombre_base}.png + {nombre_base}.svg', flush=True)

print(f'Resolucion de guardado: {DPI_FIGURA} dpi (PNG + SVG) -> {os.path.abspath(CARPETA_FIGURAS)}', flush=True)

# ============================================================================
# 4. Modelo SARIMAX
# ============================================================================
seccion('4. Modelo SARIMAX')

from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

serie = train['target_demand_mw']
adf = adfuller(serie, autolag='AIC')
print(f'ADF Statistic : {adf[0]:.4f}', flush=True)
print(f'p-value       : {adf[1]:.4f}', flush=True)
print('Conclusion: serie', 'ESTACIONARIA (d=0)' if adf[1] < 0.05 else 'NO estacionaria (diferenciar)', flush=True)

fig, ax = plt.subplots(figsize=(14, 4))
plot_acf(serie.iloc[:24 * 7 * 4], lags=48, ax=ax, title='ACF - primeras 4 semanas')
plt.tight_layout()
guardar_figura('sarimax_acf', fig=fig,
               pie='Figura. Función de autocorrelación (ACF) de la demanda. Fuente: elaboración propia.')

fig, ax = plt.subplots(figsize=(14, 4))
plot_pacf(serie.iloc[:24 * 7 * 4], lags=48, ax=ax, title='PACF - primeras 4 semanas')
plt.tight_layout()
guardar_figura('sarimax_pacf', fig=fig,
               pie='Figura. Función de autocorrelación parcial (PACF) de la demanda. Fuente: elaboración propia.')

from statsmodels.tsa.statespace.sarimax import SARIMAX
from datetime import datetime

EXOG_COLS = [
    'temperature_2m', 'relative_humidity_2m', 'wind_speed_10m', 'precipitation',
    'is_working_day', 'is_holiday_spain', 'is_weekend',
    'hour_cos', 'dow_cos', 'month_sin', 'month_cos',
    'covid', 'crisis_energetica'
]

endog_train = train['target_demand_mw'].values
exog_train  = train[EXOG_COLS].values
exog_val    = val[EXOG_COLS].values
exog_test   = test[EXOG_COLS].values
y_val_sar   = val['target_demand_mw'].values
y_test_sar  = test['target_demand_mw'].values

print(f'Variables exogenas SARIMAX ({len(EXOG_COLS)}): {EXOG_COLS}', flush=True)

print('Inicio entrenamiento SARIMAX:', datetime.now().strftime('%Y-%m-%d %H:%M:%S'), flush=True)
modelo_sarimax = SARIMAX(
    endog=endog_train,
    exog=exog_train,
    order=(2, 0, 1),
    seasonal_order=(1, 0, 1, 24),
    trend='t',
    enforce_stationarity=False,
    enforce_invertibility=False
)
resultado_sarimax = modelo_sarimax.fit(disp=True, maxiter=200)
print(resultado_sarimax.summary(), flush=True)
print('Fin entrenamiento SARIMAX:', datetime.now().strftime('%Y-%m-%d %H:%M:%S'), flush=True)

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def metricas(y_true, y_pred, nombre, horizonte='1h'):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2   = r2_score(y_true, y_pred)
    print(f'  {nombre} [{horizonte}] -> MAE: {mae:,.0f} MW | RMSE: {rmse:,.0f} MW | MAPE: {mape:.2f}% | R2: {r2:.3f}', flush=True)
    return {'MAE': round(mae, 1), 'RMSE': round(rmse, 1), 'MAPE': round(mape, 2), 'R2': round(r2, 4)}

def prediccion_multihorizonte_sarimax(resultado, exog_steps, y_true, nombre_split):
    """Prediccion recursiva SARIMAX para horizontes 1h, 6h, 24h."""
    resultados = {}
    pred_1h = resultado.forecast(steps=len(y_true), exog=exog_steps)
    resultados['1h'] = metricas(y_true, pred_1h, f'SARIMAX {nombre_split}', '1h')
    for h, label in [(6, '6h'), (24, '24h')]:
        y_h    = y_true[h:]
        pred_h = pred_1h[:-h]
        resultados[label] = metricas(y_h, pred_h, f'SARIMAX {nombre_split}', label)
    return resultados, pred_1h

print('Evaluando SARIMAX en validacion...', flush=True)
res_val_sar, pred_val_sar = prediccion_multihorizonte_sarimax(
    resultado_sarimax, exog_val, y_val_sar, 'Val-2023')

print('Evaluando SARIMAX en test...', flush=True)
res_test_sar, pred_test_sar = prediccion_multihorizonte_sarimax(
    resultado_sarimax, exog_test, y_test_sar, 'Test-2024-2025')

# ============================================================================
# 5. Modelo XGBoost
# ============================================================================
seccion('5. Modelo XGBoost')

import xgboost as xgb

DROP_COLS = ['datetime', 'day_name', 'month_name', 'season', 'year', 'target_demand_mw']

X_train_xgb = train.drop(columns=DROP_COLS)
y_train_xgb = train['target_demand_mw']
X_val_xgb   = val.drop(columns=DROP_COLS)
y_val_xgb   = val['target_demand_mw']
X_test_xgb  = test.drop(columns=DROP_COLS)
y_test_xgb  = test['target_demand_mw']

print(f'Features XGBoost: {X_train_xgb.shape[1]}', flush=True)
print(list(X_train_xgb.columns), flush=True)

modelo_xgb = xgb.XGBRegressor(
    n_estimators=2000,
    learning_rate=0.05,
    max_depth=7,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    random_state=42,
    eval_metric='rmse',
    early_stopping_rounds=50,
    device=XGB_DEVICE
)

modelo_xgb.fit(
    X_train_xgb, y_train_xgb,
    eval_set=[(X_val_xgb, y_val_xgb)],
    verbose=100
)
print(f'Mejor iteracion: {modelo_xgb.best_iteration}', flush=True)

def prediccion_multihorizonte_xgb(modelo, X_val, y_val, X_test, y_test):
    """Evaluacion XGBoost en horizontes 1h, 6h, 24h."""
    resultados_val, resultados_test = {}, {}

    pred_val  = modelo.predict(X_val)
    pred_test = modelo.predict(X_test)

    y_v = y_val.values if hasattr(y_val, 'values') else y_val
    y_t = y_test.values if hasattr(y_test, 'values') else y_test

    for h, label in [(1, '1h'), (6, '6h'), (24, '24h')]:
        if h == 1:
            resultados_val[label]  = metricas(y_v, pred_val, 'XGBoost Val', label)
            resultados_test[label] = metricas(y_t, pred_test, 'XGBoost Test', label)
        else:
            resultados_val[label]  = metricas(y_v[h:], pred_val[:-h], 'XGBoost Val', label)
            resultados_test[label] = metricas(y_t[h:], pred_test[:-h], 'XGBoost Test', label)

    return resultados_val, resultados_test, pred_val, pred_test

res_val_xgb, res_test_xgb, pred_val_xgb, pred_test_xgb = prediccion_multihorizonte_xgb(
    modelo_xgb, X_val_xgb, y_val_xgb, X_test_xgb, y_test_xgb)

# ============================================================================
# 6. Modelo LSTM Multivariado
# ============================================================================
seccion('6. Modelo LSTM Multivariado')

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import MinMaxScaler

tf.random.set_seed(42)
np.random.seed(42)

DROP_COLS_LSTM = ['datetime', 'day_name', 'month_name', 'season', 'year', 'target_demand_mw']

X_train_l = train.drop(columns=DROP_COLS_LSTM).values
y_train_l = train['target_demand_mw'].values
X_val_l   = val.drop(columns=DROP_COLS_LSTM).values
y_val_l   = val['target_demand_mw'].values
X_test_l  = test.drop(columns=DROP_COLS_LSTM).values
y_test_l  = test['target_demand_mw'].values

scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()
X_train_sc = scaler_X.fit_transform(X_train_l)
X_val_sc   = scaler_X.transform(X_val_l)
X_test_sc  = scaler_X.transform(X_test_l)
y_train_sc = scaler_y.fit_transform(y_train_l.reshape(-1, 1)).flatten()
y_val_sc   = scaler_y.transform(y_val_l.reshape(-1, 1)).flatten()
y_test_sc  = scaler_y.transform(y_test_l.reshape(-1, 1)).flatten()

print(f'Features LSTM: {X_train_l.shape[1]}', flush=True)

WINDOW = 168  # 1 semana

def crear_secuencias(X, y, window):
    Xs, ys = [], []
    for i in range(len(X) - window):
        Xs.append(X[i:i + window])
        ys.append(y[i + window])
    return np.array(Xs), np.array(ys)

X_tr_seq, y_tr_seq = crear_secuencias(X_train_sc, y_train_sc, WINDOW)
X_vl_seq, y_vl_seq = crear_secuencias(X_val_sc,   y_val_sc,   WINDOW)
X_ts_seq, y_ts_seq = crear_secuencias(X_test_sc,  y_test_sc,  WINDOW)

print(f'Secuencias train: {X_tr_seq.shape}', flush=True)
print(f'Secuencias val:   {X_vl_seq.shape}', flush=True)
print(f'Secuencias test:  {X_ts_seq.shape}', flush=True)

n_features = X_tr_seq.shape[2]

modelo_lstm = Sequential([
    LSTM(64, return_sequences=True, input_shape=(WINDOW, n_features)),
    Dropout(0.2),
    BatchNormalization(),
    LSTM(32, return_sequences=False),
    Dropout(0.2),
    Dense(16, activation='relu'),
    Dense(1)
])

modelo_lstm.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss='mse')
modelo_lstm.summary()

callbacks = [
    EarlyStopping(patience=10, restore_best_weights=True, monitor='val_loss'),
    ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-6, monitor='val_loss')
]

batch_size = 512 if GPU_DISPONIBLE else 256
print(f'Entrenando LSTM (ventana=168h, batch_size={batch_size})...', flush=True)

history = modelo_lstm.fit(
    X_tr_seq, y_tr_seq,
    validation_data=(X_vl_seq, y_vl_seq),
    epochs=60,
    batch_size=batch_size,
    callbacks=callbacks,
    verbose=2   # 1 linea por epoch
)
print(f'Mejor epoch: {np.argmin(history.history["val_loss"]) + 1}', flush=True)

def prediccion_multihorizonte_lstm(modelo, X_vl_seq, y_vl_seq, X_ts_seq, y_ts_seq):
    """Evaluacion LSTM en horizontes 1h, 6h, 24h con desplazamiento."""
    def desnorm(arr):
        return scaler_y.inverse_transform(arr.reshape(-1, 1)).flatten()

    pred_vl_sc = modelo.predict(X_vl_seq, verbose=0)
    pred_ts_sc = modelo.predict(X_ts_seq, verbose=0)

    pred_vl = desnorm(pred_vl_sc)
    pred_ts = desnorm(pred_ts_sc)
    y_vl_r  = desnorm(y_vl_seq)
    y_ts_r  = desnorm(y_ts_seq)

    res_val, res_test = {}, {}
    for h, label in [(1, '1h'), (6, '6h'), (24, '24h')]:
        if h == 1:
            res_val[label]  = metricas(y_vl_r, pred_vl, 'LSTM Val', label)
            res_test[label] = metricas(y_ts_r, pred_ts, 'LSTM Test', label)
        else:
            res_val[label]  = metricas(y_vl_r[h:], pred_vl[:-h], 'LSTM Val', label)
            res_test[label] = metricas(y_ts_r[h:], pred_ts[:-h], 'LSTM Test', label)

    return res_val, res_test, pred_vl, pred_ts, y_vl_r, y_ts_r

res_val_lstm, res_test_lstm, pred_val_lstm, pred_test_lstm, y_val_lstm, y_test_lstm = \
    prediccion_multihorizonte_lstm(modelo_lstm, X_vl_seq, y_vl_seq, X_ts_seq, y_ts_seq)

# ============================================================================
# 7. Evaluacion comparativa - MAE, RMSE, MAPE por horizonte
# ============================================================================
seccion('7. Evaluacion comparativa')

registros = []
for modelo_nombre, res_val, res_test in [
    ('SARIMAX', res_val_sar, res_test_sar),
    ('XGBoost', res_val_xgb, res_test_xgb),
    ('LSTM',    res_val_lstm, res_test_lstm)
]:
    for h in ['1h', '6h', '24h']:
        registros.append({
            'Modelo': modelo_nombre,
            'Horizonte': h,
            'MAE_val':   res_val[h]['MAE'],
            'RMSE_val':  res_val[h]['RMSE'],
            'MAPE_val':  res_val[h]['MAPE'],
            'R2_val':    res_val[h]['R2'],
            'MAE_test':  res_test[h]['MAE'],
            'RMSE_test': res_test[h]['RMSE'],
            'MAPE_test': res_test[h]['MAPE'],
            'R2_test':   res_test[h]['R2'],
        })

df_comp = pd.DataFrame(registros)

print('_' * 80, flush=True)
print('  TABLA COMPARATIVA - TEST 2024-2025', flush=True)
print('_' * 80, flush=True)
print(df_comp[['Modelo', 'Horizonte', 'MAE_test', 'RMSE_test', 'MAPE_test']].to_string(index=False), flush=True)

print('\n' + '_' * 80, flush=True)
print('  MEJORA RELATIVA VS SARIMAX (baseline) - TEST', flush=True)
print('_' * 80, flush=True)
for h in ['1h', '6h', '24h']:
    base = df_comp[(df_comp.Modelo == 'SARIMAX') & (df_comp.Horizonte == h)].iloc[0]
    print(f'\n  Horizonte {h}:', flush=True)
    for m in ['XGBoost', 'LSTM']:
        row = df_comp[(df_comp.Modelo == m) & (df_comp.Horizonte == h)].iloc[0]
        for met in ['MAE', 'RMSE', 'MAPE']:
            mejora = (base[f'{met}_test'] - row[f'{met}_test']) / base[f'{met}_test'] * 100
            print(f'    {m} {met}: {mejora:+.1f}%', flush=True)

df_comp.to_csv('../results/reports/tabla_comparativa_TFM.csv', index=False)
print('Tabla guardada: tabla_comparativa_TFM.csv', flush=True)

# --- Figuras individuales: comparativa de metricas por modelo (horizonte 1h, test) ---
df_comp_1h = df_comp[df_comp['Horizonte'] == '1h'].set_index('Modelo')
modelos_orden = ['SARIMAX', 'XGBoost', 'LSTM']
colores_barras = ['#c0392b', '#1f6eb5', '#e07b2a']

metricas_barras = {
    'MAE':  ('comparativa_mae',  'MAE (MW)',  'MAE_test'),
    'RMSE': ('comparativa_rmse', 'RMSE (MW)', 'RMSE_test'),
    'MAPE': ('comparativa_mape', 'MAPE (%)',  'MAPE_test'),
    'R2':   ('comparativa_r2',   'R2',        'R2_test'),
}

for titulo, (archivo, ylabel, columna) in metricas_barras.items():
    valores = df_comp_1h.loc[modelos_orden, columna].values
    fig, ax = plt.subplots(figsize=(7, 5.5))
    barras = ax.bar(modelos_orden, valores, color=colores_barras)
    for barra, val in zip(barras, valores):
        ax.text(barra.get_x() + barra.get_width() / 2, barra.get_height(),
                f'{val:,.3f}' if titulo == 'R2' else f'{val:,.0f}',
                ha='center', va='bottom', fontsize=10)
    ax.set_ylabel(ylabel)
    ax.set_title(f'Comparativa de {titulo} por modelo - Test 2024-2025')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    guardar_figura(archivo, fig=fig,
                   pie=f'Figura. Comparativa de {titulo} por modelo - Test 2024-2025. Fuente: elaboración propia.')

# ============================================================================
# 8. Explicabilidad (XAI)
# ============================================================================
seccion('8.1 SHAP - XGBoost')

import json
import shap

shap.initjs()

# Workaround: XGBoost >= 2.x serializa base_score como '[valor]' (soporte
# multi-target), y SHAP 0.52.0 espera un float plano
import re as _re
_bst = modelo_xgb.get_booster()
_cfg = json.loads(_bst.save_config())
_bs = _cfg['learner']['learner_model_param']['base_score']
_m = _re.match(r'^\[(.*)\]$', _bs)
if _m:
    _cfg['learner']['learner_model_param']['base_score'] = _m.group(1)
    _bst.load_config(json.dumps(_cfg))

explainer  = shap.TreeExplainer(modelo_xgb)
idx_sample = np.random.choice(len(X_test_xgb), size=min(2000, len(X_test_xgb)), replace=False)
X_shap     = X_test_xgb.iloc[idx_sample]
shap_vals  = explainer.shap_values(X_shap)

fig = plt.figure(figsize=(10, 8))
shap.summary_plot(shap_vals, X_shap, plot_type='bar', show=False)
plt.title('Importancia global de variables - XGBoost (SHAP)', fontsize=13)
plt.tight_layout()
guardar_figura('shap_summary_bar', fig=fig,
               pie='Figura. Importancia global de variables SHAP - XGBoost. Fuente: elaboración propia.')

fig = plt.figure(figsize=(10, 8))
shap.summary_plot(shap_vals, X_shap, show=False)
plt.title('Distribución de valores SHAP - XGBoost', fontsize=13)
plt.tight_layout()
guardar_figura('shap_beeswarm', fig=fig,
               pie='Figura. Distribución de valores SHAP - XGBoost. Fuente: elaboración propia.')

shap_importance = pd.DataFrame({
    'feature': X_test_xgb.columns,
    'mean_abs_shap': np.abs(shap_vals).mean(axis=0)
}).sort_values('mean_abs_shap', ascending=False)

print('Top 10 variables por importancia SHAP:', flush=True)
print(shap_importance.head(10).to_string(index=False), flush=True)
shap_importance.to_csv('../results/reports/shap_importance_xgboost.csv', index=False)
print('Guardado: shap_importance_xgboost.csv', flush=True)

# --- Figuras individuales: dependencia SHAP para las top features ---
top_features_shap = list(shap_importance.head(6)['feature'])
if 'temperature_2m' in X_shap.columns and 'temperature_2m' not in top_features_shap:
    top_features_shap.append('temperature_2m')

for feat in top_features_shap:
    fig, ax = plt.subplots(figsize=(8, 6))
    shap.dependence_plot(feat, shap_vals, X_shap, ax=ax, show=False)
    ax.set_title(f'Dependencia SHAP - {feat}', fontsize=12)
    plt.tight_layout()
    guardar_figura(f'shap_dependence_{feat}', fig=fig,
                   pie=f'Figura. Gráfico de dependencia SHAP de {feat}. Fuente: elaboración propia.')

seccion('8.2 Analisis de gradientes - LSTM')

feature_names = list(train.drop(columns=DROP_COLS_LSTM).columns)
n_features_lstm = len(feature_names)

idx_grad = np.random.choice(len(X_ts_seq), size=min(500, len(X_ts_seq)), replace=False)
X_grad_sample = tf.constant(X_ts_seq[idx_grad], dtype=tf.float32)

with tf.GradientTape() as tape:
    tape.watch(X_grad_sample)
    pred = modelo_lstm(X_grad_sample, training=False)

grads = tape.gradient(pred, X_grad_sample).numpy()

grad_por_feature  = np.abs(grads).mean(axis=(0, 1))
grad_por_timestep = np.abs(grads).mean(axis=(0, 2))

idx_sorted = np.argsort(grad_por_feature)[::-1][:15]
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(
    [feature_names[i] for i in idx_sorted][::-1],
    grad_por_feature[idx_sorted][::-1],
    color='darkorange'
)
ax.set_title('Importancia por feature - Gradientes LSTM', fontsize=12)
ax.set_xlabel('Gradiente medio absoluto')
ax.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
guardar_figura('lstm_gradientes_features', fig=fig,
               pie='Figura. Importancia por feature (gradientes LSTM). Fuente: elaboración propia.')

horas = np.arange(-WINDOW + 1, 1)
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(horas[-48:], grad_por_timestep[-48:], color='steelblue', linewidth=2)
ax.fill_between(horas[-48:], grad_por_timestep[-48:], alpha=0.3, color='steelblue')
for h_mark, label in [(-1, 't-1h'), (-6, 't-6h'), (-24, 't-24h'), (-48, 't-48h')]:
    ax.axvline(x=h_mark, color='red', linestyle='--', alpha=0.6)
    ax.text(h_mark + 0.3, grad_por_timestep[-48:].max() * 0.9, label, color='red', fontsize=8)
ax.set_title('Relevancia temporal - últimas 48h', fontsize=12)
ax.set_xlabel('Horas relativas al instante de predicción')
ax.set_ylabel('Gradiente medio absoluto')
ax.grid(True, alpha=0.3)
plt.tight_layout()
guardar_figura('lstm_gradientes_temporal', fig=fig,
               pie='Figura. Relevancia temporal de las últimas 48h (gradientes LSTM). Fuente: elaboración propia.')

# --- Figura individual: heatmap de gradientes por bloque diario (top 12 features) ---
grad_heatmap = np.abs(grads).mean(axis=0)  # (WINDOW, n_features)
n_bloques = WINDOW // 24
grad_por_bloque = grad_heatmap[:n_bloques * 24].reshape(n_bloques, 24, n_features_lstm).mean(axis=1)

top12_idx   = np.argsort(grad_por_feature)[::-1][:12]
top12_names = [feature_names[i] for i in top12_idx]

fig, ax = plt.subplots(figsize=(11, 7))
im = ax.imshow(grad_por_bloque[:, top12_idx].T, aspect='auto', cmap='YlOrRd', interpolation='nearest')
ax.set_xticks(range(n_bloques))
ax.set_xticklabels([f't-{(n_bloques - i) * 24}h\na t-{(n_bloques - 1 - i) * 24}h' for i in range(n_bloques)],
                    fontsize=9)
ax.set_yticks(range(len(top12_names)))
ax.set_yticklabels(top12_names, fontsize=9)
ax.set_title('Heatmap de gradientes LSTM (features por bloque diario)', fontsize=12)
ax.grid(False)
plt.colorbar(im, ax=ax, label='Gradiente medio absoluto')
plt.tight_layout()
guardar_figura('lstm_gradientes_heatmap_bloques', fig=fig,
               pie='Figura. Heatmap de gradientes del LSTM por bloque diario. Fuente: elaboración propia.')

# ============================================================================
# 9. Visualizaciones finales para el TFM
# ============================================================================
seccion('9. Visualizaciones finales')

fechas_test      = test['datetime'].values
fechas_test_lstm = fechas_test[WINDOW:]
y_test_sar_arr   = test['target_demand_mw'].values
lims = [y_test_xgb.min(), y_test_xgb.max()]

fig, ax = plt.subplots(figsize=(18, 5))
ax.plot(fechas_test,      y_test_sar_arr,   color='black',      lw=0.7, label='Real',    alpha=0.9)
ax.plot(fechas_test,      pred_test_sar,    color='indianred',  lw=0.7, label='SARIMAX', alpha=0.7)
ax.plot(fechas_test,      pred_test_xgb,    color='steelblue',  lw=0.7, label='XGBoost', alpha=0.7)
ax.plot(fechas_test_lstm, pred_test_lstm,   color='darkorange', lw=0.7, label='LSTM',    alpha=0.7)
ax.set_title('Predicción vs Real - Test 2024-2025 (serie completa)', fontsize=12)
ax.set_ylabel('Demanda (MW)')
ax.legend(loc='upper right', ncol=4)
ax.grid(True, alpha=0.3)
plt.tight_layout()
guardar_figura('prediccion_serie_completa', fig=fig,
               pie='Figura. Predicción vs real en la serie completa de test. Fuente: elaboración propia.')

mask_inv      = (fechas_test >= np.datetime64('2024-01-15')) & (fechas_test <= np.datetime64('2024-01-29'))
mask_inv_lstm = (fechas_test_lstm >= np.datetime64('2024-01-15')) & (fechas_test_lstm <= np.datetime64('2024-01-29'))
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(fechas_test[mask_inv], y_test_sar_arr[mask_inv],  color='black',      lw=1.5, label='Real')
ax.plot(fechas_test[mask_inv], pred_test_sar[mask_inv],   color='indianred',  lw=1.2, label='SARIMAX', alpha=0.8)
ax.plot(fechas_test[mask_inv], pred_test_xgb[mask_inv],   color='steelblue',  lw=1.2, label='XGBoost', alpha=0.8)
ax.plot(fechas_test_lstm[mask_inv_lstm], pred_test_lstm[mask_inv_lstm], color='darkorange', lw=1.2, label='LSTM', alpha=0.8)
ax.set_title('Zoom - Invierno (15-29 ene 2024)', fontsize=12)
ax.set_ylabel('Demanda (MW)')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
guardar_figura('prediccion_zoom_invierno', fig=fig,
               pie='Figura. Detalle de predicción en invierno. Fuente: elaboración propia.')

mask_ver      = (fechas_test >= np.datetime64('2024-07-15')) & (fechas_test <= np.datetime64('2024-07-29'))
mask_ver_lstm = (fechas_test_lstm >= np.datetime64('2024-07-15')) & (fechas_test_lstm <= np.datetime64('2024-07-29'))
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(fechas_test[mask_ver], y_test_sar_arr[mask_ver],  color='black',      lw=1.5, label='Real')
ax.plot(fechas_test[mask_ver], pred_test_sar[mask_ver],   color='indianred',  lw=1.2, label='SARIMAX', alpha=0.8)
ax.plot(fechas_test[mask_ver], pred_test_xgb[mask_ver],   color='steelblue',  lw=1.2, label='XGBoost', alpha=0.8)
ax.plot(fechas_test_lstm[mask_ver_lstm], pred_test_lstm[mask_ver_lstm], color='darkorange', lw=1.2, label='LSTM', alpha=0.8)
ax.set_title('Zoom - Verano (15-29 jul 2024)', fontsize=12)
ax.set_ylabel('Demanda (MW)')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
guardar_figura('prediccion_zoom_verano', fig=fig,
               pie='Figura. Detalle de predicción en verano. Fuente: elaboración propia.')

fig, ax = plt.subplots(figsize=(7, 7))
ax.scatter(y_test_xgb, pred_test_xgb, alpha=0.05, s=1, color='steelblue')
ax.plot(lims, lims, 'r--', lw=1.5, label='Predicción perfecta')
ax.set_title('XGBoost - Real vs Predicho (test)', fontsize=12)
ax.set_xlabel('Real (MW)'); ax.set_ylabel('Predicho (MW)')
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
plt.tight_layout()
guardar_figura('dispersion_xgboost', fig=fig,
               pie='Figura. Dispersión real vs predicho (XGBoost). Fuente: elaboración propia.')

fig, ax = plt.subplots(figsize=(7, 7))
ax.scatter(y_test_lstm, pred_test_lstm, alpha=0.05, s=1, color='darkorange')
ax.plot(lims, lims, 'r--', lw=1.5, label='Predicción perfecta')
ax.set_title('LSTM - Real vs Predicho (test)', fontsize=12)
ax.set_xlabel('Real (MW)'); ax.set_ylabel('Predicho (MW)')
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
plt.tight_layout()
guardar_figura('dispersion_lstm', fig=fig,
               pie='Figura. Dispersión real vs predicho (LSTM). Fuente: elaboración propia.')

df_err = pd.DataFrame({
    'datetime': fechas_test,
    'real':     y_test_sar_arr,
    'sar':      pred_test_sar,
    'xgb':      pred_test_xgb,
}).set_index('datetime')

df_err_lstm = pd.DataFrame({
    'datetime': fechas_test_lstm,
    'lstm':     pred_test_lstm,
    'real_l':   y_test_lstm
}).set_index('datetime')
df_err = df_err.join(df_err_lstm, how='left')

df_err['mape_sar']  = np.abs((df_err.real   - df_err.sar)  / df_err.real)   * 100
df_err['mape_xgb']  = np.abs((df_err.real   - df_err.xgb)  / df_err.real)   * 100
df_err['mape_lstm'] = np.abs((df_err.real_l - df_err.lstm)  / df_err.real_l) * 100

df_err.index = pd.to_datetime(df_err.index)
meses_nombre = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
mape_mes  = df_err.groupby(df_err.index.month)[['mape_sar', 'mape_xgb', 'mape_lstm']].mean()
mape_hora = df_err.groupby(df_err.index.hour)[['mape_sar', 'mape_xgb', 'mape_lstm']].mean()

fig, ax = plt.subplots(figsize=(14, 6))
x = np.arange(12); w = 0.25
ax.bar(x - w, mape_mes.mape_sar,  w, label='SARIMAX',   color='indianred',  alpha=0.85)
ax.bar(x,     mape_mes.mape_xgb,  w, label='XGBoost',   color='steelblue',  alpha=0.85)
ax.bar(x + w, mape_mes.mape_lstm, w, label='LSTM 168h', color='darkorange', alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(meses_nombre)
ax.set_title('MAPE mensual por modelo - Test 2024-2025', fontsize=12)
ax.set_ylabel('MAPE (%)')
ax.legend(); ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
guardar_figura('mape_mensual', fig=fig,
               pie='Figura. MAPE mensual por modelo. Fuente: elaboración propia.')

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(mape_hora.index, mape_hora.mape_sar,  color='indianred',  lw=2, label='SARIMAX',   marker='o', ms=4)
ax.plot(mape_hora.index, mape_hora.mape_xgb,  color='steelblue',  lw=2, label='XGBoost',   marker='o', ms=4)
ax.plot(mape_hora.index, mape_hora.mape_lstm, color='darkorange', lw=2, label='LSTM 168h', marker='o', ms=4)
ax.set_title('MAPE por hora del día - Test 2024-2025', fontsize=12)
ax.set_xlabel('Hora del día'); ax.set_ylabel('MAPE (%)')
ax.set_xticks(range(0, 24))
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
guardar_figura('mape_horario', fig=fig,
               pie='Figura. MAPE por hora del día. Fuente: elaboración propia.')

estaciones = {'Invierno': [12, 1, 2], 'Primavera': [3, 4, 5], 'Verano': [6, 7, 8], 'Otoño': [9, 10, 11]}
df_err['mes'] = df_err.index.month
print('_' * 55, flush=True)
print('  MAPE por estación - Test 2024-2025', flush=True)
print('_' * 55, flush=True)
print(f'{"Estación":<12} {"SARIMAX":>10} {"XGBoost":>10} {"LSTM":>10}', flush=True)
print('-' * 55, flush=True)
for est, meses in estaciones.items():
    mask = df_err.mes.isin(meses)
    s = df_err.loc[mask, 'mape_sar'].mean()
    x_ = df_err.loc[mask, 'mape_xgb'].mean()
    l = df_err.loc[mask, 'mape_lstm'].mean()
    print(f'{est:<12} {s:>9.2f}% {x_:>9.2f}% {l:>9.2f}%', flush=True)

# ============================================================================
# 10. Guardar modelos y resultados
# ============================================================================
seccion('10. Guardar modelos y resultados')

import joblib

os.makedirs('modelos_guardados', exist_ok=True)

resultado_sarimax.save('modelos_guardados/sarimax_final.pkl')
with open('modelos_guardados/sarimax_exog_cols.json', 'w') as f:
    json.dump(EXOG_COLS, f, indent=2)
print('SARIMAX guardado', flush=True)

modelo_xgb.save_model('modelos_guardados/xgboost_final.json')
with open('modelos_guardados/xgboost_features.json', 'w') as f:
    json.dump(list(X_train_xgb.columns), f, indent=2)
print('XGBoost guardado', flush=True)

modelo_lstm.save('modelos_guardados/lstm_final.keras')
joblib.dump(scaler_X, 'modelos_guardados/lstm_scaler_X.pkl')
joblib.dump(scaler_y, 'modelos_guardados/lstm_scaler_y.pkl')
lstm_cfg = {'window_size': WINDOW, 'n_features': n_features}
with open('modelos_guardados/lstm_config.json', 'w') as f:
    json.dump(lstm_cfg, f, indent=2)
print('LSTM guardado', flush=True)

resultados = {
    modelo: {
        horizonte: {
            'val':  res_val[horizonte],
            'test': res_test[horizonte]
        }
        for horizonte in ['1h', '6h', '24h']
    }
    for modelo, res_val, res_test in [
        ('SARIMAX', res_val_sar,  res_test_sar),
        ('XGBoost', res_val_xgb,  res_test_xgb),
        ('LSTM',    res_val_lstm, res_test_lstm),
    ]
}
with open('modelos_guardados/resultados_finales.json', 'w', encoding='utf-8') as f:
    json.dump(resultados, f, indent=2, ensure_ascii=False)
print('Todos los artefactos guardados en modelos_guardados/', flush=True)
print('Archivos generados:', flush=True)
for fname in sorted(os.listdir('modelos_guardados')):
    print(f'  {fname}', flush=True)

elapsed = time.time() - t0
seccion(f'FIN - completado en {elapsed/60:.1f} min')
