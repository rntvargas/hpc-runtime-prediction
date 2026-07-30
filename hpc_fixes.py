"""
Fixes para el paper:
1. Calcular overestimation real (incluyendo TIMEOUT)
2. Cross-validation con std
3. Ablation en RF-original (no RF-log)
4. Cold-start analysis
"""
import os, time, warnings, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings('ignore')
import sys
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
RANDOM_STATE = 42
RESULTS_DIR = "results_v3"
os.makedirs(RESULTS_DIR, exist_ok=True)

PARQUET_FILE = sys.argv[1] if len(sys.argv) > 1 else "eagle_data.parquet"

# ============================================================
# 1. OVERESTIMATION REAL (incluyendo TIMEOUT)
# ============================================================
print("=" * 60)
print("FIX 1: OVERESTIMATION REAL")
print("=" * 60)

if not os.path.exists(PARQUET_FILE):
    print(f"\n[ERROR] Parquet file '{PARQUET_FILE}' not found!")
    print("Please download the NREL Eagle Jobs dataset (eagle_data.parquet) from:")
    print("  https://data.openei.org/submissions/5860")
    print("and place it in the project root directory.\n")
    sys.exit(1)

df_full = pd.read_parquet(PARQUET_FILE)
states = df_full['state'].value_counts()
print(f"\nEstados de TODOS los jobs:")
for s, c in states.items():
    print(f"  {s:20s}: {c:>10,} ({c/len(df_full)*100:.1f}%)")

total_ran = states.get('COMPLETED', 0) + states.get('TIMEOUT', 0)
completed = states.get('COMPLETED', 0)
timeout = states.get('TIMEOUT', 0)
pct_under = completed / total_ran * 100 if total_ran > 0 else 0

print(f"\n  Jobs que ejecutaron (COMPLETED + TIMEOUT): {total_ran:,}")
print(f"  Terminaron antes del límite (COMPLETED): {completed:,} ({pct_under:.1f}%)")
print(f"  Excedieron el límite (TIMEOUT): {timeout:,} ({100-pct_under:.1f}%)")

# Among completed only
df = df_full[df_full['state'] == 'COMPLETED'].copy()
df['wallclock_req'] = df['wallclock_req'] / 3600.0
df['run_time'] = df['run_time'] / 3600.0
df = df.dropna(subset=['wallclock_req', 'run_time'])
df = df[(df['run_time'] > 0) & (df['wallclock_req'] > 0)]
df = df[df['run_time'] <= df['wallclock_req'] * 1.01]

utilization = df['run_time'] / df['wallclock_req']
print(f"\n  Entre COMPLETADOS:")
print(f"    Utilización mediana: {utilization.median()*100:.1f}%")
print(f"    Utilización media: {utilization.mean()*100:.1f}%")
print(f"    Runtime mediana: {df['run_time'].median()*60:.1f} min")
print(f"    Time limit mediana: {df['wallclock_req'].median():.1f} h")

with open(f"{RESULTS_DIR}/fix1_overestimation.txt", "w") as f:
    f.write(f"total_jobs = {len(df_full):,}\n")
    f.write(f"completed = {completed:,}\n")
    f.write(f"timeout = {timeout:,}\n")
    f.write(f"pct_finished_before_limit = {pct_under:.1f}%\n")
    f.write(f"pct_timeout = {100-pct_under:.1f}%\n")
    f.write(f"median_utilization = {utilization.median()*100:.1f}%\n")

del df_full  # liberar memoria

# ============================================================
# 2. PREPARAR DATOS
# ============================================================
print("\n" + "=" * 60)
print("PREPARANDO DATOS (300K sample)")
print("=" * 60)

df = df.rename(columns={'wallclock_req': 'time_limit', 'run_time': 'runtime_real',
                         'processors_req': 'ntasks', 'nodes_req': 'nodes',
                         'gpus_req': 'gpus', 'mem_req': 'mem_req'})

SAMPLE = 300_000
df = df.sample(n=SAMPLE, random_state=RANDOM_STATE)

# Feature engineering
df['procs_per_node'] = np.where(df['nodes'] > 0, df['ntasks'] / df['nodes'], df['ntasks'])
df['has_gpu'] = (df['gpus'] > 0).astype(int)
df['has_mem_req'] = (df['mem_req'] > 0).astype(int)
df['log_ntasks'] = np.log1p(df['ntasks'])
df['log_nodes'] = np.log1p(df['nodes'])
df['log_time_limit'] = np.log1p(df['time_limit'])
df['log_mem_req'] = np.log1p(df['mem_req'])

if 'submit_time' in df.columns and df['submit_time'].dtype != 'object':
    df['hour'] = df['submit_time'].dt.hour
    df['day_of_week'] = df['submit_time'].dt.dayofweek
    df['month'] = df['submit_time'].dt.month
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['is_night'] = ((df['hour'] >= 22) | (df['hour'] <= 6)).astype(int)

user_counts = df['user'].value_counts()
df['user_job_count'] = df['user'].map(user_counts)
df['log_user_job_count'] = np.log1p(df['user_job_count'])

# Split
train_df, test_df = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE)

# User history (leak-safe)
user_stats = train_df.groupby('user').agg(
    user_median_runtime=('runtime_real', 'median'),
    user_mean_runtime=('runtime_real', 'mean'),
    user_std_runtime=('runtime_real', 'std'),
    user_median_utilization=('runtime_real', lambda x: (x / train_df.loc[x.index, 'time_limit']).median()),
    user_n_jobs=('runtime_real', 'count')
).reset_index()
user_stats['user_std_runtime'] = user_stats['user_std_runtime'].fillna(0)
user_stats['log_user_median_runtime'] = np.log1p(user_stats['user_median_runtime'])

train_df = train_df.merge(user_stats, on='user', how='left')
test_df = test_df.merge(user_stats, on='user', how='left')

global_med_rt = train_df['runtime_real'].median()
global_med_util = (train_df['runtime_real'] / train_df['time_limit']).median()
for col, fv in [('user_median_runtime', global_med_rt), ('user_mean_runtime', train_df['runtime_real'].mean()),
                ('user_std_runtime', 0), ('user_median_utilization', global_med_util),
                ('user_n_jobs', 1), ('log_user_median_runtime', np.log1p(global_med_rt))]:
    train_df[col] = train_df[col].fillna(fv)
    test_df[col] = test_df[col].fillna(fv)

# Mark cold-start users
test_users_in_train = set(user_stats['user'].values)
test_df['is_cold_start'] = ~test_df['user'].isin(test_users_in_train)

# Features
num_features = ['ntasks', 'nodes', 'gpus', 'mem_req', 'time_limit',
                'procs_per_node', 'has_gpu', 'has_mem_req',
                'log_ntasks', 'log_nodes', 'log_time_limit', 'log_mem_req',
                'hour', 'day_of_week', 'month', 'is_weekend', 'is_night',
                'user_median_runtime', 'user_mean_runtime', 'user_std_runtime',
                'user_median_utilization', 'user_n_jobs', 'log_user_median_runtime']
num_features = [f for f in num_features if f in train_df.columns]

top_parts = train_df['partition'].value_counts().head(10).index.tolist()
for d in [train_df, test_df]:
    d['partition_clean'] = d['partition'].apply(lambda x: x if x in top_parts else 'other')
part_train = pd.get_dummies(train_df['partition_clean'], prefix='part')
part_test = pd.get_dummies(test_df['partition_clean'], prefix='part')
for c in part_train.columns:
    if c not in part_test.columns: part_test[c] = 0
for c in part_test.columns:
    if c not in part_train.columns: part_train[c] = 0
part_test = part_test[part_train.columns]

if 'qos' in train_df.columns:
    top_qos = train_df['qos'].value_counts().head(5).index.tolist()
    for d in [train_df, test_df]:
        d['qos_clean'] = d['qos'].apply(lambda x: x if x in top_qos else 'other')
    qos_train = pd.get_dummies(train_df['qos_clean'], prefix='qos')
    qos_test = pd.get_dummies(test_df['qos_clean'], prefix='qos')
    for c in qos_train.columns:
        if c not in qos_test.columns: qos_test[c] = 0
    for c in qos_test.columns:
        if c not in qos_train.columns: qos_train[c] = 0
    qos_test = qos_test[qos_train.columns]
else:
    qos_train = pd.DataFrame(index=train_df.index)
    qos_test = pd.DataFrame(index=test_df.index)

scaler = MinMaxScaler()
X_train_num = pd.DataFrame(scaler.fit_transform(train_df[num_features]), columns=num_features, index=train_df.index)
X_test_num = pd.DataFrame(scaler.transform(test_df[num_features]), columns=num_features, index=test_df.index)

X_train = pd.concat([X_train_num, part_train.set_index(train_df.index), qos_train.set_index(train_df.index)], axis=1)
X_test = pd.concat([X_test_num, part_test.set_index(test_df.index), qos_test.set_index(test_df.index)], axis=1)
feature_names = list(X_train.columns)

y_train = train_df['runtime_real'].values
y_test = test_df['runtime_real'].values

print(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")
print(f"  Features: {len(feature_names)}")

# ============================================================
# 3. CROSS-VALIDATION (5-fold)
# ============================================================
print("\n" + "=" * 60)
print("FIX 2: CROSS-VALIDATION CON STD")
print("=" * 60)

# Use subset for CV speed
cv_size = min(100_000, len(X_train))
cv_idx = np.random.RandomState(42).choice(len(X_train), cv_size, replace=False)
X_cv = X_train.iloc[cv_idx]
y_cv = y_train[cv_idx]

models_cv = {
    'RF (original)': RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_split=10,
                                            min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=-1),
    'GB (original)': GradientBoostingRegressor(n_estimators=200, max_depth=7, learning_rate=0.1,
                                                subsample=0.8, min_samples_leaf=10, random_state=RANDOM_STATE),
}

cv_results = []
for name, model in models_cv.items():
    print(f"\n  {name} - 5-fold CV (N={cv_size:,})...")
    t0 = time.time()

    mae_scores = -cross_val_score(model, X_cv, y_cv, cv=5, scoring='neg_mean_absolute_error', n_jobs=-1)
    r2_scores = cross_val_score(model, X_cv, y_cv, cv=5, scoring='r2', n_jobs=-1)

    elapsed = time.time() - t0
    cv_results.append({
        'Model': name,
        'MAE_mean': mae_scores.mean(), 'MAE_std': mae_scores.std(),
        'R2_mean': r2_scores.mean(), 'R2_std': r2_scores.std(),
    })
    print(f"    MAE = {mae_scores.mean():.2f} ± {mae_scores.std():.2f} h")
    print(f"    R²  = {r2_scores.mean():.3f} ± {r2_scores.std():.3f}")
    print(f"    ({elapsed:.1f}s)")

cv_df = pd.DataFrame(cv_results)
cv_df.to_csv(f"{RESULTS_DIR}/fix2_cross_validation.csv", index=False)
print(f"\n{cv_df.to_string(index=False)}")

# ============================================================
# 4. ABLATION ON RF-ORIGINAL (not RF-log)
# ============================================================
print("\n" + "=" * 60)
print("FIX 3: ABLATION EN RF-ORIGINAL")
print("=" * 60)

rf_full = RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_split=10,
                                 min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=-1)
rf_full.fit(X_train, y_train)
preds_full = rf_full.predict(X_test)
r2_full = r2_score(y_test, preds_full)
mae_full = mean_absolute_error(y_test, preds_full)

ablation = [{'Group': 'None (Full Model)', 'R2': r2_full, 'dR2': 0.0, 'MAE': mae_full, 'dMAE': 0.0}]
print(f"  Full RF-original: R²={r2_full:.4f}, MAE={mae_full:.2f}h")

feature_groups = {
    'time_limit': ['time_limit', 'log_time_limit'],
    'ntasks': ['ntasks', 'log_ntasks', 'procs_per_node'],
    'nodes': ['nodes', 'log_nodes'],
    'mem_req': ['mem_req', 'log_mem_req', 'has_mem_req'],
    'gpus': ['gpus', 'has_gpu'],
    'temporal': ['hour', 'day_of_week', 'month', 'is_weekend', 'is_night'],
    'user_history': ['user_median_runtime', 'user_mean_runtime', 'user_std_runtime',
                     'user_median_utilization', 'user_n_jobs', 'log_user_median_runtime'],
    'partition': [f for f in feature_names if f.startswith('part_')],
    'qos': [f for f in feature_names if f.startswith('qos_')],
}

for gname, gcols in feature_groups.items():
    cols_rm = [feature_names.index(c) for c in gcols if c in feature_names]
    if not cols_rm: continue
    cols_keep = [i for i in range(len(feature_names)) if i not in cols_rm]

    rf_abl = RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_split=10,
                                    min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=-1)
    rf_abl.fit(X_train.iloc[:, cols_keep], y_train)
    preds_abl = rf_abl.predict(X_test.iloc[:, cols_keep])
    r2_abl = r2_score(y_test, preds_abl)
    mae_abl = mean_absolute_error(y_test, preds_abl)

    ablation.append({'Group': gname, 'R2': r2_abl, 'dR2': r2_abl - r2_full,
                     'MAE': mae_abl, 'dMAE': mae_abl - mae_full})
    print(f"  Sin {gname:20s}: R²={r2_abl:.4f} (Δ={r2_abl-r2_full:+.4f}), MAE={mae_abl:.2f}h")

abl_df = pd.DataFrame(ablation).sort_values('dR2')
abl_df.to_csv(f"{RESULTS_DIR}/fix3_ablation_rf_original.csv", index=False)

# ============================================================
# 5. COLD-START ANALYSIS
# ============================================================
print("\n" + "=" * 60)
print("FIX 4: COLD-START ANALYSIS")
print("=" * 60)

cold = test_df['is_cold_start'].values
n_cold = cold.sum()
n_warm = (~cold).sum()

if n_cold > 0:
    mae_cold = mean_absolute_error(y_test[cold], preds_full[cold])
    mae_warm = mean_absolute_error(y_test[~cold], preds_full[~cold])
    r2_cold = r2_score(y_test[cold], preds_full[cold]) if n_cold > 10 else float('nan')
    r2_warm = r2_score(y_test[~cold], preds_full[~cold])
    print(f"  Usuarios con historial: N={n_warm:,}, MAE={mae_warm:.2f}h, R²={r2_warm:.4f}")
    print(f"  Usuarios nuevos (cold): N={n_cold:,}, MAE={mae_cold:.2f}h, R²={r2_cold:.4f}")
else:
    print(f"  No hay usuarios cold-start en test (todos tienen historial)")
    mae_warm = mean_absolute_error(y_test, preds_full)
    r2_warm = r2_score(y_test, preds_full)

# Analyze by user experience level
user_exp = test_df['user_n_jobs'].values
for label, mask in [('Novice (<100 jobs)', user_exp < 100),
                    ('Regular (100-1000)', (user_exp >= 100) & (user_exp < 1000)),
                    ('Expert (>1000)', user_exp >= 1000)]:
    if mask.sum() > 10:
        mae_g = mean_absolute_error(y_test[mask], preds_full[mask])
        r2_g = r2_score(y_test[mask], preds_full[mask])
        print(f"  {label:25s}: N={mask.sum():,}, MAE={mae_g:.2f}h, R²={r2_g:.4f}")

# ============================================================
print("\n" + "=" * 60)
print("[OK] TODOS LOS FIXES COMPLETOS")
print(f"  Resultados en '{RESULTS_DIR}/'")
print("=" * 60)
for f in sorted(os.listdir(RESULTS_DIR)):
    print(f"  {f}")
