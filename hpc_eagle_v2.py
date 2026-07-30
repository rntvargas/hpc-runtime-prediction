"""
============================================================================
HPC Runtime Prediction v2 - MODELO MEJORADO
============================================================================
Mejoras sobre v1:
  1. Log-transform del target (runtime) para manejar skewness extrema
  2. Features de usuario (runtime histórico mediano, frecuencia de submissions)
  3. Features temporales (hora, día de semana, mes)
  4. Features derivadas (processors_per_node, ratio features)
  5. Encoding de QoS y Account
  6. Árboles más profundos, más estimadores
  7. Fix del bug de energy savings > 100%
  8. Análisis de múltiples safety margins
  9. Comparación con/sin log-transform
============================================================================
"""

import os, sys, time, warnings
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings('ignore')
try:
    plt.style.use('seaborn-v0_8-whitegrid')
except Exception:
    try:
        plt.style.use('seaborn-whitegrid')
    except Exception:
        plt.style.use('default')

# ============================================================================
PARQUET_FILE = sys.argv[1] if len(sys.argv) > 1 else "eagle_data.parquet"
RESULTS_DIR = "results_v2"
RANDOM_STATE = 42
TEST_SIZE = 0.2
POWER_PER_TASK_WATTS = 100
SAMPLE_SIZE = 300_000

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================================
# PASO 1: CARGA Y LIMPIEZA BÁSICA
# ============================================================================
def load_and_clean(filepath):
    print("=" * 70)
    print("PASO 1: CARGA Y LIMPIEZA")
    print("=" * 70)

    if not os.path.exists(filepath):
        print(f"\n[ERROR] Parquet file '{filepath}' not found!")
        print("Please download the NREL Eagle Jobs dataset (eagle_data.parquet) from:")
        print("  https://data.openei.org/submissions/5860")
        print("and place it in the project root directory.\n")
        sys.exit(1)

    df = pd.read_parquet(filepath)
    print(f"  Cargado: {len(df):,} jobs")

    # Renombrar
    df = df.rename(columns={
        'wallclock_req': 'time_limit',
        'run_time': 'runtime_real',
        'processors_req': 'ntasks',
        'nodes_req': 'nodes',
        'gpus_req': 'gpus',
        'mem_req': 'mem_req',
    })

    # Solo COMPLETED
    df = df[df['state'] == 'COMPLETED'].copy()
    print(f"  Completados: {len(df):,}")

    # Convertir tiempos a horas
    df['time_limit'] = df['time_limit'] / 3600.0
    df['runtime_real'] = df['runtime_real'] / 3600.0

    # Filtros
    df = df.dropna(subset=['time_limit', 'runtime_real', 'ntasks', 'nodes'])
    df = df[df['runtime_real'] > 0]
    df = df[df['time_limit'] > 0]
    df = df[df['runtime_real'] <= df['time_limit'] * 1.01]

    print(f"  Después de filtros: {len(df):,}")
    return df


# ============================================================================
# PASO 2: FEATURE ENGINEERING AVANZADO
# ============================================================================
def engineer_features(df):
    print("\n" + "=" * 70)
    print("PASO 2: FEATURE ENGINEERING AVANZADO")
    print("=" * 70)

    # --- Features derivadas ---
    df['procs_per_node'] = np.where(df['nodes'] > 0, df['ntasks'] / df['nodes'], df['ntasks'])
    df['total_cores'] = df['ntasks']
    df['has_gpu'] = (df['gpus'] > 0).astype(int)
    df['has_mem_req'] = (df['mem_req'] > 0).astype(int)
    df['log_ntasks'] = np.log1p(df['ntasks'])
    df['log_nodes'] = np.log1p(df['nodes'])
    df['log_time_limit'] = np.log1p(df['time_limit'])
    df['log_mem_req'] = np.log1p(df['mem_req'])

    # --- Features temporales desde submit_time ---
    if 'submit_time' in df.columns and df['submit_time'].dtype != 'object':
        df['hour'] = df['submit_time'].dt.hour
        df['day_of_week'] = df['submit_time'].dt.dayofweek  # 0=Monday
        df['month'] = df['submit_time'].dt.month
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_night'] = ((df['hour'] >= 22) | (df['hour'] <= 6)).astype(int)
        print("  [OK] Features temporales: hour, day_of_week, month, is_weekend, is_night")

    # --- Features de usuario (historical encoding) ---
    # Para evitar data leakage, usamos estadísticas del training set después del split
    # Aquí solo preparamos user_id numérico
    if 'user' in df.columns:
        user_counts = df['user'].value_counts()
        df['user_job_count'] = df['user'].map(user_counts)
        df['log_user_job_count'] = np.log1p(df['user_job_count'])
        print(f"  [OK] User features: {df['user'].nunique():,} usuarios únicos")

    # --- QoS encoding ---
    if 'qos' in df.columns:
        qos_counts = df['qos'].value_counts()
        print(f"  [OK] QoS values: {dict(qos_counts.head(5))}")

    # --- Muestreo ---
    if SAMPLE_SIZE and len(df) > SAMPLE_SIZE:
        df = df.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE)
        print(f"  Muestreado a {SAMPLE_SIZE:,}")

    return df


# ============================================================================
# PASO 3: PREPARAR DATOS ML CON USER HISTORY (leak-safe)
# ============================================================================
def prepare_ml_data(df):
    print("\n" + "=" * 70)
    print("PASO 3: PREPARACIÓN DE DATOS ML")
    print("=" * 70)

    # Target: log-transform
    df['log_runtime'] = np.log1p(df['runtime_real'])

    # --- Split PRIMERO para evitar data leakage ---
    train_df, test_df = train_test_split(df, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    print(f"  Split: Train={len(train_df):,} | Test={len(test_df):,}")

    # --- Calcular user history stats SOLO del training set ---
    if 'user' in train_df.columns:
        user_stats = train_df.groupby('user').agg(
            user_median_runtime=('runtime_real', 'median'),
            user_mean_runtime=('runtime_real', 'mean'),
            user_std_runtime=('runtime_real', 'std'),
            user_median_utilization=('runtime_real', lambda x: (x / train_df.loc[x.index, 'time_limit']).median()),
            user_n_jobs=('runtime_real', 'count')
        ).reset_index()

        user_stats['user_std_runtime'] = user_stats['user_std_runtime'].fillna(0)
        user_stats['log_user_median_runtime'] = np.log1p(user_stats['user_median_runtime'])

        # Merge con train y test
        train_df = train_df.merge(user_stats, on='user', how='left')
        test_df = test_df.merge(user_stats, on='user', how='left')

        # Para usuarios nuevos en test (no vistos en train), usar medianas globales
        global_median_rt = train_df['runtime_real'].median()
        global_median_util = (train_df['runtime_real'] / train_df['time_limit']).median()

        for col, fill_val in [
            ('user_median_runtime', global_median_rt),
            ('user_mean_runtime', train_df['runtime_real'].mean()),
            ('user_std_runtime', 0),
            ('user_median_utilization', global_median_util),
            ('user_n_jobs', 1),
            ('log_user_median_runtime', np.log1p(global_median_rt)),
        ]:
            if col in test_df.columns:
                test_df[col] = test_df[col].fillna(fill_val)
                train_df[col] = train_df[col].fillna(fill_val)

        print(f"  [OK] User history features añadidas (leak-safe)")
        n_new_users = test_df['user_median_runtime'].isna().sum()
        print(f"    Usuarios nuevos en test (fallback a global): {n_new_users}")

    # --- Features numéricas ---
    num_features = [
        'ntasks', 'nodes', 'gpus', 'mem_req', 'time_limit',
        'procs_per_node', 'has_gpu', 'has_mem_req',
        'log_ntasks', 'log_nodes', 'log_time_limit', 'log_mem_req',
    ]

    # Temporales
    temporal = ['hour', 'day_of_week', 'month', 'is_weekend', 'is_night']
    num_features += [f for f in temporal if f in train_df.columns]

    # User history
    user_feats = ['user_median_runtime', 'user_mean_runtime', 'user_std_runtime',
                  'user_median_utilization', 'user_n_jobs', 'log_user_median_runtime']
    num_features += [f for f in user_feats if f in train_df.columns]

    # Solo features que existen
    num_features = [f for f in num_features if f in train_df.columns]

    # --- Partition one-hot ---
    top_parts = train_df['partition'].value_counts().head(10).index.tolist()
    for part_df in [train_df, test_df]:
        part_df['partition_clean'] = part_df['partition'].apply(
            lambda x: x if x in top_parts else 'other')

    part_train = pd.get_dummies(train_df['partition_clean'], prefix='part')
    part_test = pd.get_dummies(test_df['partition_clean'], prefix='part')

    # Alinear columnas
    for col in part_train.columns:
        if col not in part_test.columns:
            part_test[col] = 0
    for col in part_test.columns:
        if col not in part_train.columns:
            part_train[col] = 0
    part_test = part_test[part_train.columns]

    cat_features = list(part_train.columns)

    # --- QoS one-hot ---
    if 'qos' in train_df.columns:
        top_qos = train_df['qos'].value_counts().head(5).index.tolist()
        for qdf in [train_df, test_df]:
            qdf['qos_clean'] = qdf['qos'].apply(lambda x: x if x in top_qos else 'other')
        qos_train = pd.get_dummies(train_df['qos_clean'], prefix='qos')
        qos_test = pd.get_dummies(test_df['qos_clean'], prefix='qos')
        for col in qos_train.columns:
            if col not in qos_test.columns:
                qos_test[col] = 0
        for col in qos_test.columns:
            if col not in qos_train.columns:
                qos_train[col] = 0
        qos_test = qos_test[qos_train.columns]
        cat_features += list(qos_train.columns)
    else:
        qos_train = pd.DataFrame(index=train_df.index)
        qos_test = pd.DataFrame(index=test_df.index)

    # --- Normalización ---
    scaler = MinMaxScaler()
    X_train_num = pd.DataFrame(
        scaler.fit_transform(train_df[num_features]),
        columns=num_features, index=train_df.index
    )
    X_test_num = pd.DataFrame(
        scaler.transform(test_df[num_features]),
        columns=num_features, index=test_df.index
    )

    # Combinar
    X_train = pd.concat([X_train_num,
                         part_train.set_index(train_df.index),
                         qos_train.set_index(train_df.index)], axis=1)
    X_test = pd.concat([X_test_num,
                        part_test.set_index(test_df.index),
                        qos_test.set_index(test_df.index)], axis=1)

    feature_names = list(X_train.columns)

    # Targets
    y_train = train_df['runtime_real'].values
    y_test = test_df['runtime_real'].values
    y_train_log = train_df['log_runtime'].values
    y_test_log = test_df['log_runtime'].values

    print(f"  Features totales: {len(feature_names)}")
    print(f"    Numéricas: {len(num_features)}")
    print(f"    Categóricas: {len(cat_features)}")

    return (X_train, X_test, y_train, y_test, y_train_log, y_test_log,
            feature_names, num_features, scaler, train_df, test_df)


# ============================================================================
# PASO 4: ENTRENAR MODELOS
# ============================================================================
def train_models(X_train, X_test, y_train, y_test, y_train_log, y_test_log, feature_names):
    print("\n" + "=" * 70)
    print("PASO 4: ENTRENAMIENTO DE MODELOS")
    print("=" * 70)

    results = {}

    # --- Baseline: Mean ---
    y_pred_mean = np.full_like(y_test, y_train.mean())
    results['Mean Predictor'] = {
        'MAE': mean_absolute_error(y_test, y_pred_mean),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_mean)),
        'R2': r2_score(y_test, y_pred_mean),
        'preds': y_pred_mean
    }

    # --- Baseline: User Estimate ---
    tl_idx = feature_names.index('time_limit')
    ratios = y_train / (X_train.iloc[:, tl_idx].values + 1e-10)
    factor = np.median(ratios)
    y_pred_ue = X_test.iloc[:, tl_idx].values * factor
    results['User Estimate'] = {
        'MAE': mean_absolute_error(y_test, y_pred_ue),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_ue)),
        'R2': r2_score(y_test, y_pred_ue),
        'preds': y_pred_ue
    }

    # =====================================================
    # MODELOS SIN LOG-TRANSFORM (como v1 pero con más features)
    # =====================================================
    print("\n  --- Modelos en escala original ---")

    print("  Random Forest (200 trees, depth=15)...")
    t0 = time.time()
    rf = RandomForestRegressor(
        n_estimators=200, max_depth=15, min_samples_split=10,
        min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    results['RF (original)'] = {
        'MAE': mean_absolute_error(y_test, y_pred_rf),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_rf)),
        'R2': r2_score(y_test, y_pred_rf),
        'preds': y_pred_rf, 'model': rf, 'time': time.time()-t0
    }
    print(f"    R²={results['RF (original)']['R2']:.4f}, MAE={results['RF (original)']['MAE']:.2f}h "
          f"({results['RF (original)']['time']:.1f}s)")

    print("  Gradient Boosting (200 trees, depth=7)...")
    t0 = time.time()
    gb = GradientBoostingRegressor(
        n_estimators=200, max_depth=7, learning_rate=0.1,
        subsample=0.8, min_samples_leaf=10, random_state=RANDOM_STATE
    )
    gb.fit(X_train, y_train)
    y_pred_gb = gb.predict(X_test)
    results['GB (original)'] = {
        'MAE': mean_absolute_error(y_test, y_pred_gb),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_gb)),
        'R2': r2_score(y_test, y_pred_gb),
        'preds': y_pred_gb, 'model': gb, 'time': time.time()-t0
    }
    print(f"    R²={results['GB (original)']['R2']:.4f}, MAE={results['GB (original)']['MAE']:.2f}h "
          f"({results['GB (original)']['time']:.1f}s)")

    # =====================================================
    # MODELOS CON LOG-TRANSFORM
    # =====================================================
    print("\n  --- Modelos con log-transform del target ---")

    print("  RF-Log (200 trees, depth=15)...")
    t0 = time.time()
    rf_log = RandomForestRegressor(
        n_estimators=200, max_depth=15, min_samples_split=10,
        min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=-1
    )
    rf_log.fit(X_train, y_train_log)
    y_pred_rf_log_raw = rf_log.predict(X_test)
    y_pred_rf_log = np.expm1(y_pred_rf_log_raw)  # Invertir log1p
    y_pred_rf_log = np.maximum(y_pred_rf_log, 0)
    results['RF (log)'] = {
        'MAE': mean_absolute_error(y_test, y_pred_rf_log),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_rf_log)),
        'R2': r2_score(y_test, y_pred_rf_log),
        'preds': y_pred_rf_log, 'model': rf_log, 'time': time.time()-t0,
        'log_model': True
    }
    print(f"    R²={results['RF (log)']['R2']:.4f}, MAE={results['RF (log)']['MAE']:.2f}h "
          f"({results['RF (log)']['time']:.1f}s)")

    print("  GB-Log (300 trees, depth=7)...")
    t0 = time.time()
    gb_log = GradientBoostingRegressor(
        n_estimators=300, max_depth=7, learning_rate=0.1,
        subsample=0.8, min_samples_leaf=10, random_state=RANDOM_STATE
    )
    gb_log.fit(X_train, y_train_log)
    y_pred_gb_log_raw = gb_log.predict(X_test)
    y_pred_gb_log = np.expm1(y_pred_gb_log_raw)
    y_pred_gb_log = np.maximum(y_pred_gb_log, 0)
    results['GB (log)'] = {
        'MAE': mean_absolute_error(y_test, y_pred_gb_log),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_gb_log)),
        'R2': r2_score(y_test, y_pred_gb_log),
        'preds': y_pred_gb_log, 'model': gb_log, 'time': time.time()-t0,
        'log_model': True
    }
    print(f"    R²={results['GB (log)']['R2']:.4f}, MAE={results['GB (log)']['MAE']:.2f}h "
          f"({results['GB (log)']['time']:.1f}s)")

    # --- TABLA II ---
    print(f"\n  {'='*65}")
    print(f"  TABLA II: RUNTIME PREDICTION PERFORMANCE (N_test={len(y_test):,})")
    print(f"  {'='*65}")
    table2 = pd.DataFrame([
        {'Model': n, 'MAE (hrs)': f"{r['MAE']:.2f}",
         'RMSE (hrs)': f"{r['RMSE']:.2f}", 'R²': f"{r['R2']:.3f}"}
        for n, r in results.items()
    ])
    print(f"  {table2.to_string(index=False)}")
    table2.to_csv(f"{RESULTS_DIR}/table2_model_performance.csv", index=False)

    # Mejor modelo
    best_name = max(
        [(n, r['R2']) for n, r in results.items() if n not in ['Mean Predictor', 'User Estimate']],
        key=lambda x: x[1]
    )[0]
    print(f"\n  [BEST] Mejor modelo: {best_name}")
    base_mae = results['Mean Predictor']['MAE']
    best_mae = results[best_name]['MAE']
    print(f"    Mejora vs Mean: {(1-best_mae/base_mae)*100:.1f}%")

    return results, best_name


# ============================================================================
# PASO 5: FIGURAS DE PREDICCIÓN
# ============================================================================
def prediction_figures(y_test, results, best_name):
    print("\n" + "=" * 70)
    print("PASO 5: FIGURAS DE PREDICCIÓN")
    print("=" * 70)

    # Fig 1: Actual vs Predicted (mejores 2 modelos)
    model_names = ['RF (original)', best_name] if best_name != 'RF (original)' else ['RF (original)', 'GB (log)']
    # Use only models that exist
    model_names = [m for m in model_names if m in results]
    if len(model_names) < 2:
        model_names = [n for n in results if n not in ['Mean Predictor', 'User Estimate']][:2]

    fig, axes = plt.subplots(1, len(model_names), figsize=(8*len(model_names), 7))
    if len(model_names) == 1:
        axes = [axes]

    for idx, name in enumerate(model_names):
        ax = axes[idx]
        preds = results[name]['preds']
        si = np.random.RandomState(42).choice(len(y_test), min(8000, len(y_test)), replace=False)

        ax.scatter(y_test[si], preds[si], alpha=0.1, s=6, color='steelblue')
        lim = np.percentile(np.concatenate([y_test[si], preds[si]]), 99) * 1.1
        ax.plot([0, lim], [0, lim], 'r--', linewidth=1.5, label='Ideal (y=x)')

        m, b = np.polyfit(y_test[si], preds[si], 1)
        xl = np.linspace(0, lim, 100)
        ax.plot(xl, m*xl+b, 'g-', linewidth=1.5, label=f'Fit: y={m:.2f}x+{b:.2f}')

        ax.set_xlabel('Actual Runtime (hours)', fontsize=12)
        ax.set_ylabel('Predicted Runtime (hours)', fontsize=12)
        ax.set_title(f'{name}\nR²={results[name]["R2"]:.3f}, MAE={results[name]["MAE"]:.2f}h',
                     fontsize=12)
        ax.legend(fontsize=10)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)

    plt.suptitle('Actual vs Predicted Runtime (NREL Eagle - Real Data)', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/fig1_actual_vs_predicted.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("  [OK] fig1_actual_vs_predicted.png")


# ============================================================================
# PASO 6: FEATURE IMPORTANCE
# ============================================================================
def feature_importance(results, feature_names, best_name):
    print("\n" + "=" * 70)
    print("PASO 6: FEATURE IMPORTANCE (Figura 2)")
    print("=" * 70)

    # Use the best model that has a .model key
    model_key = best_name if 'model' in results.get(best_name, {}) else 'RF (original)'
    model = results[model_key]['model']
    importances = model.feature_importances_

    # Agrupar particiones y qos
    grouped = {}
    part_total, qos_total = 0, 0
    for fname, imp in zip(feature_names, importances):
        if fname.startswith('part_'):
            part_total += imp
        elif fname.startswith('qos_'):
            qos_total += imp
        else:
            grouped[fname] = imp
    if part_total > 0:
        grouped['partition (agg.)'] = part_total
    if qos_total > 0:
        grouped['qos (agg.)'] = qos_total

    # Top 15
    sorted_feats = sorted(grouped.items(), key=lambda x: x[1], reverse=True)[:15]
    names = [f[0] for f in sorted_feats]
    values = [f[1] for f in sorted_feats]

    print(f"\n  Feature Importances ({model_key}):")
    for n, v in sorted_feats:
        print(f"    {n:35s}: {v:.4f} ({v*100:.1f}%)")

    fig, ax = plt.subplots(figsize=(11, 7))
    bars = ax.barh(range(len(names)), values, color='steelblue', edgecolor='white')
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=10)
    ax.set_xlabel('Feature Importance', fontsize=12)
    ax.set_title(f'Feature Importances - {model_key}\n(NREL Eagle - Real Data)', fontsize=14)
    ax.invert_yaxis()

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height()/2,
                f'{val:.3f} ({val*100:.1f}%)', va='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/fig2_feature_importances.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("  [OK] fig2_feature_importances.png")

    pd.DataFrame({'Feature': names, 'Importance': values}).to_csv(
        f"{RESULTS_DIR}/feature_importances.csv", index=False)
    return grouped


# ============================================================================
# PASO 7: ABLATION STUDY
# ============================================================================
def ablation_study(X_train, X_test, y_train_log, y_test, feature_names):
    print("\n" + "=" * 70)
    print("PASO 7: ABLATION STUDY (Tabla III)")
    print("=" * 70)

    # Full model (log)
    rf_full = RandomForestRegressor(
        n_estimators=200, max_depth=15, min_samples_split=10,
        min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=-1
    )
    rf_full.fit(X_train, y_train_log)
    preds_full = np.expm1(rf_full.predict(X_test))
    preds_full = np.maximum(preds_full, 0)
    r2_full = r2_score(y_test, preds_full)
    mae_full = mean_absolute_error(y_test, preds_full)

    ablation = [{'Feature Removed': 'None (Full Model)', 'R²': r2_full,
                 'ΔR²': 0.0, 'MAE': mae_full, 'ΔMAE': 0.0}]
    print(f"  Full model: R²={r2_full:.4f}, MAE={mae_full:.2f}h")

    # Features a probar (agrupadas)
    feature_groups = {
        'time_limit': ['time_limit', 'log_time_limit'],
        'ntasks': ['ntasks', 'log_ntasks', 'total_cores'],
        'nodes': ['nodes', 'log_nodes', 'procs_per_node'],
        'mem_req': ['mem_req', 'log_mem_req', 'has_mem_req'],
        'gpus': ['gpus', 'has_gpu'],
        'temporal': ['hour', 'day_of_week', 'month', 'is_weekend', 'is_night'],
        'user_history': ['user_median_runtime', 'user_mean_runtime', 'user_std_runtime',
                         'user_median_utilization', 'user_n_jobs', 'log_user_median_runtime'],
        'partition': [f for f in feature_names if f.startswith('part_')],
        'qos': [f for f in feature_names if f.startswith('qos_')],
    }

    for group_name, group_cols in feature_groups.items():
        cols_to_remove = [feature_names.index(c) for c in group_cols if c in feature_names]
        if not cols_to_remove:
            continue

        cols_keep = [i for i in range(len(feature_names)) if i not in cols_to_remove]
        if len(cols_keep) == 0:
            continue

        rf_abl = RandomForestRegressor(
            n_estimators=200, max_depth=15, min_samples_split=10,
            min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=-1
        )
        rf_abl.fit(X_train.iloc[:, cols_keep], y_train_log)
        preds_abl = np.expm1(rf_abl.predict(X_test.iloc[:, cols_keep]))
        preds_abl = np.maximum(preds_abl, 0)
        r2_abl = r2_score(y_test, preds_abl)
        mae_abl = mean_absolute_error(y_test, preds_abl)

        ablation.append({
            'Feature Removed': group_name,
            'R²': r2_abl,
            'ΔR²': r2_abl - r2_full,
            'MAE': mae_abl,
            'ΔMAE': mae_abl - mae_full
        })
        print(f"  Sin {group_name:20s}: R²={r2_abl:.4f} (ΔR²={r2_abl-r2_full:+.4f}), "
              f"MAE={mae_abl:.2f}h (ΔMAE={mae_abl-mae_full:+.2f}h)")

    abl_df = pd.DataFrame(ablation)
    abl_df.to_csv(f"{RESULTS_DIR}/table3_ablation_study.csv", index=False)
    return abl_df


# ============================================================================
# PASO 8: ENERGY OPTIMIZATION (FIXED)
# ============================================================================
def energy_optimization(y_test, best_preds, X_test, feature_names, scaler, num_features):
    print("\n" + "=" * 70)
    print("PASO 8: ENERGY OPTIMIZATION")
    print("=" * 70)

    # Des-normalizar
    tl_idx_num = num_features.index('time_limit')
    nt_idx_num = num_features.index('ntasks')

    tl_idx_feat = feature_names.index('time_limit')
    nt_idx_feat = feature_names.index('ntasks')

    tl_min, tl_max = scaler.data_min_[tl_idx_num], scaler.data_max_[tl_idx_num]
    nt_min, nt_max = scaler.data_min_[nt_idx_num], scaler.data_max_[nt_idx_num]

    time_limits = X_test.iloc[:, tl_idx_feat].values * (tl_max - tl_min) + tl_min
    ntasks = X_test.iloc[:, nt_idx_feat].values * (nt_max - nt_min) + nt_min
    ntasks = np.maximum(ntasks, 1)

    # Análisis con MÚLTIPLES safety margins
    print(f"\n  {'Margin':>8s} {'Savings':>10s} {'Exceeded':>10s} {'Shortfall':>12s}")
    print(f"  {'-'*44}")

    margin_results = []
    for margin in [1.05, 1.10, 1.20, 1.30, 1.50, 2.00]:
        adjusted = np.minimum(best_preds * margin, time_limits)
        adjusted = np.maximum(adjusted, 0)  # Fix: no negativos

        # Savings
        weighted_savings = (np.sum((time_limits - adjusted) * ntasks) /
                            np.sum(time_limits * ntasks) * 100)
        weighted_savings = np.clip(weighted_savings, 0, 100)  # Fix: cap at 100%

        # Exceeded
        exceeded = (y_test > adjusted).sum()
        exceeded_pct = exceeded / len(y_test) * 100

        # Shortfall
        if exceeded > 0:
            shortfall = (y_test[y_test > adjusted] - adjusted[y_test > adjusted]).mean() * 60
        else:
            shortfall = 0

        margin_results.append({
            'margin': margin, 'savings_pct': weighted_savings,
            'exceeded_pct': exceeded_pct, 'shortfall_min': shortfall
        })
        print(f"  {margin:>7.0%} {weighted_savings:>9.1f}% {exceeded_pct:>9.1f}% {shortfall:>10.1f} min")

    # Guardar
    pd.DataFrame(margin_results).to_csv(f"{RESULTS_DIR}/energy_margin_analysis.csv", index=False)

    # Usar margin con < 5% exceeded
    safe_margins = [m for m in margin_results if m['exceeded_pct'] < 5]
    if safe_margins:
        best_margin = safe_margins[0]  # Menor margin que es seguro
        print(f"\n  [BEST] Mejor margin seguro (<5% exceeded): {best_margin['margin']:.0%}")
        print(f"    Ahorro: {best_margin['savings_pct']:.1f}%, "
              f"Exceeded: {best_margin['exceeded_pct']:.1f}%")
    else:
        best_margin = margin_results[-1]
        print(f"\n  [WARN] Ningún margin logra <5% exceeded. Usando {best_margin['margin']:.0%}")

    # Figura 3 con el margin seleccionado
    margin = best_margin['margin']
    adjusted = np.minimum(best_preds * margin, time_limits)
    adjusted = np.maximum(adjusted, 0)

    savings_pct = np.where(
        time_limits > 0,
        np.clip((time_limits - adjusted) / time_limits * 100, 0, 100),
        0
    )

    weighted = best_margin['savings_pct']

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(savings_pct[savings_pct > 0], bins=50, color='steelblue',
            edgecolor='white', alpha=0.85)
    ax.axvline(weighted, color='red', linestyle='--', linewidth=2,
               label=f'Weighted Mean: {weighted:.1f}%')
    ax.set_xlabel('Energy Savings (%)', fontsize=12)
    ax.set_ylabel('Number of Jobs', fontsize=12)
    ax.set_title(f'Distribution of Energy Savings (margin={margin:.0%})\n'
                 f'(NREL Eagle - Real Data)', fontsize=14)
    ax.set_xlim(0, 100)
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/fig3_energy_savings.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("  [OK] fig3_energy_savings.png")

    return best_margin


# ============================================================================
# PASO 9: ERROR ANALYSIS
# ============================================================================
def error_analysis(y_test, results, best_name):
    print("\n" + "=" * 70)
    print("PASO 9: ERROR ANALYSIS (Figura 4)")
    print("=" * 70)

    preds = results[best_name]['preds']
    errors = preds - y_test

    # Rangos más informativos
    thresholds = [0.5, 4.0]  # horas
    groups = [
        (f'Short\n(<{thresholds[0]}h)', y_test < thresholds[0]),
        (f'Medium\n({thresholds[0]}-{thresholds[1]}h)',
         (y_test >= thresholds[0]) & (y_test < thresholds[1])),
        (f'Long\n(>{thresholds[1]}h)', y_test >= thresholds[1])
    ]

    cat_errors, cat_labels = [], []
    for label, mask in groups:
        if mask.sum() > 0:
            cat_errors.append(errors[mask])
            cat_labels.append(label)
            mae = np.mean(np.abs(errors[mask]))
            mape = np.mean(np.abs(errors[mask]) / np.maximum(y_test[mask], 0.01)) * 100
            print(f"  {label.replace(chr(10),' '):25s}: N={mask.sum():,}, "
                  f"MAE={mae:.2f}h, MAPE={mape:.1f}%")

    fig, ax = plt.subplots(figsize=(10, 7))
    bp = ax.boxplot(cat_errors, labels=cat_labels, patch_artist=True,
                    showfliers=True, flierprops=dict(marker='.', markersize=2, alpha=0.2))
    for patch, c in zip(bp['boxes'], ['#a8d8ea', '#fcbad3', '#aa96da']):
        patch.set_facecolor(c)
    ax.axhline(0, color='red', linestyle='--', linewidth=1, label='No Error')
    ax.set_ylabel('Prediction Error (hours)', fontsize=12)
    ax.set_xlabel('Actual Runtime Range', fontsize=12)
    ax.set_title(f'Prediction Errors by Runtime Range ({best_name})\n'
                 f'(NREL Eagle - Real Data)', fontsize=14)
    ax.legend()

    for i, errs in enumerate(cat_errors):
        ax.annotate(f'Median: {np.median(errs):+.2f}h\nMAE: {np.mean(np.abs(errs)):.2f}h\n'
                    f'N={len(errs):,}',
                    xy=(i+1, ax.get_ylim()[1]*0.82), ha='center', fontsize=8, style='italic',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/fig4_error_analysis.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("  [OK] fig4_error_analysis.png")


# ============================================================================
# PASO 10: DATASET STATISTICS TABLE
# ============================================================================
def dataset_statistics(df):
    print("\n" + "=" * 70)
    print("PASO 10: TABLA I - ESTADÍSTICAS")
    print("=" * 70)

    cols = {
        'ntasks (processors)': 'ntasks',
        'nodes': 'nodes',
        'gpus': 'gpus',
        'mem_req (MB)': 'mem_req',
        'time_limit (hrs)': 'time_limit',
        'runtime_real (hrs)': 'runtime_real',
    }

    rows = []
    for label, col in cols.items():
        if col in df.columns:
            s = df[col]
            rows.append({'Feature': label, 'Mean': f"{s.mean():.2f}",
                         'Median': f"{s.median():.2f}", 'Std Dev': f"{s.std():.2f}",
                         'Min': f"{s.min():.4f}", 'Max': f"{s.max():.2f}"})

    stats = pd.DataFrame(rows)
    print(f"  {stats.to_string(index=False)}")
    stats.to_csv(f"{RESULTS_DIR}/table1_dataset_statistics.csv", index=False)

    overest = (df['runtime_real'] < df['time_limit']).mean() * 100
    util = (df['runtime_real'] / df['time_limit']).median() * 100
    print(f"\n  Overestimación: {overest:.1f}% | Utilización mediana: {util:.1f}%")
    print(f"  Runtime mediana: {df['runtime_real'].median()*60:.1f} min")


# ============================================================================
# MAIN
# ============================================================================
def main():
    print("=" * 70)
    print("HPC RUNTIME PREDICTION v2 - MODELO MEJORADO")
    print("=" * 70)

    df = load_and_clean(PARQUET_FILE)
    df = engineer_features(df)
    dataset_statistics(df)

    (X_train, X_test, y_train, y_test, y_train_log, y_test_log,
     feat_names, num_feats, scaler, train_df, test_df) = prepare_ml_data(df)

    results, best_name = train_models(
        X_train, X_test, y_train, y_test, y_train_log, y_test_log, feat_names)

    prediction_figures(y_test, results, best_name)
    feature_importance(results, feat_names, best_name)
    ablation_study(X_train, X_test, y_train_log, y_test, feat_names)

    best_preds = results[best_name]['preds']
    energy = energy_optimization(y_test, best_preds, X_test, feat_names, scaler, num_feats)
    error_analysis(y_test, results, best_name)

    # Summary
    print("\n" + "=" * 70)
    print("RESUMEN FINAL")
    print("=" * 70)
    for n, r in results.items():
        print(f"  {n:20s}: MAE={r['MAE']:.2f}h, R²={r['R2']:.3f}")
    print(f"\n  Mejor: {best_name}")
    print(f"  Energy savings ({energy['margin']:.0%} margin): {energy['savings_pct']:.1f}%")
    print(f"  Jobs exceeded: {energy['exceeded_pct']:.1f}%")

    print(f"\n  [OK] Resultados en '{RESULTS_DIR}/'")
    for f in sorted(os.listdir(RESULTS_DIR)):
        print(f"    {f}")


if __name__ == "__main__":
    main()
