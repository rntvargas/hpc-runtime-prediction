"""
Experimentos adicionales para responder Reviewer 5:
1. User-median baseline (predecir mediana histórica del usuario)
2. Ablation en temporal split
"""
import os, warnings, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

warnings.filterwarnings('ignore')
import sys
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
RANDOM_STATE = 42
os.makedirs('results_revision', exist_ok=True)

PARQUET_FILE = sys.argv[1] if len(sys.argv) > 1 else "eagle_data.parquet"

print("="*60)
print("CARGANDO DATOS")
print("="*60)

if not os.path.exists(PARQUET_FILE):
    print(f"\n[ERROR] Parquet file '{PARQUET_FILE}' not found!")
    print("Please download the NREL Eagle Jobs dataset (eagle_data.parquet) from:")
    print("  https://data.openei.org/submissions/5860")
    print("and place it in the project root directory.\n")
    sys.exit(1)

df = pd.read_parquet(PARQUET_FILE)
df = df[df['state'] == 'COMPLETED'].copy()
df = df.rename(columns={'wallclock_req':'time_limit','run_time':'runtime_real',
                         'processors_req':'ntasks','nodes_req':'nodes',
                         'gpus_req':'gpus','mem_req':'mem_req'})
df['time_limit'] = df['time_limit']/3600
df['runtime_real'] = df['runtime_real']/3600
df = df.dropna(subset=['time_limit','runtime_real','ntasks','nodes','submit_time'])
df = df[(df['runtime_real']>0)&(df['time_limit']>0)]
df = df[df['runtime_real']<=df['time_limit']*1.01]
df = df.sample(n=300_000, random_state=RANDOM_STATE)
print(f"Dataset: {len(df):,} jobs")

# Feature engineering
df['log_time_limit'] = np.log1p(df['time_limit'])
df['log_ntasks'] = np.log1p(df['ntasks'])
df['log_nodes'] = np.log1p(df['nodes'])
df['log_mem_req'] = np.log1p(df['mem_req'])
df['procs_per_node'] = np.where(df['nodes']>0, df['ntasks']/df['nodes'], df['ntasks'])
df['has_gpu'] = (df['gpus']>0).astype(int)
df['has_mem_req'] = (df['mem_req']>0).astype(int)
df['hour'] = df['submit_time'].dt.hour
df['day_of_week'] = df['submit_time'].dt.dayofweek
df['month'] = df['submit_time'].dt.month
df['is_weekend'] = (df['day_of_week']>=5).astype(int)
df['is_night'] = ((df['hour']>=22)|(df['hour']<=6)).astype(int)

def compute_user_stats(train_df):
    stats = train_df.groupby('user').agg(
        user_median_runtime=('runtime_real','median'),
        user_mean_runtime=('runtime_real','mean'),
        user_std_runtime=('runtime_real','std'),
        user_median_utilization=('runtime_real', lambda x: (x/train_df.loc[x.index,'time_limit']).median()),
        user_n_jobs=('runtime_real','count')
    ).reset_index()
    stats['user_std_runtime'] = stats['user_std_runtime'].fillna(0)
    stats['log_user_median_runtime'] = np.log1p(stats['user_median_runtime'])
    return stats

NUM_FEATURES = ['ntasks','nodes','gpus','mem_req','time_limit',
                'procs_per_node','has_gpu','has_mem_req',
                'log_ntasks','log_nodes','log_time_limit','log_mem_req',
                'hour','day_of_week','month','is_weekend','is_night',
                'user_median_runtime','user_mean_runtime','user_std_runtime',
                'user_median_utilization','user_n_jobs','log_user_median_runtime']

def prepare_split(train_df, test_df):
    stats = compute_user_stats(train_df)
    train_df = train_df.merge(stats, on='user', how='left')
    test_df = test_df.merge(stats, on='user', how='left')
    gm = train_df['runtime_real'].median()
    gu = (train_df['runtime_real']/train_df['time_limit']).median()
    for col, fv in [('user_median_runtime',gm),('user_mean_runtime',train_df['runtime_real'].mean()),
                    ('user_std_runtime',0),('user_median_utilization',gu),
                    ('user_n_jobs',1),('log_user_median_runtime',np.log1p(gm))]:
        train_df[col] = train_df[col].fillna(fv)
        test_df[col] = test_df[col].fillna(fv)
    return train_df, test_df, stats

# ============================================================
# EXPERIMENT 1: USER-MEDIAN BASELINE
# ============================================================
print("\n"+"="*60)
print("EXP 1: USER-MEDIAN BASELINE")
print("="*60)

train_r, test_r = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE)
train_r, test_r, user_stats_r = prepare_split(train_r.copy(), test_r.copy())

y_test = test_r['runtime_real'].values

# Baseline 1: global mean
y_mean = np.full(len(y_test), train_r['runtime_real'].mean())
mae_mean = mean_absolute_error(y_test, y_mean)
r2_mean = r2_score(y_test, y_mean)
print(f"  Mean predictor:      MAE={mae_mean:.2f}h, R²={r2_mean:.3f}")

# Baseline 2: user median (the missing baseline)
y_user_med = test_r['user_median_runtime'].values
mae_user_med = mean_absolute_error(y_test, y_user_med)
r2_user_med = r2_score(y_test, y_user_med)
print(f"  User-median baseline: MAE={mae_user_med:.2f}h, R²={r2_user_med:.3f}  <- NEW")

# RF full model for comparison
num_features = [f for f in NUM_FEATURES if f in train_r.columns]
rf = RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_split=10,
                            min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=-1)
rf.fit(train_r[num_features], train_r['runtime_real'])
y_rf = rf.predict(test_r[num_features])
mae_rf = mean_absolute_error(y_test, y_rf)
r2_rf = r2_score(y_test, y_rf)
print(f"  Random Forest (full): MAE={mae_rf:.2f}h, R²={r2_rf:.3f}")
print(f"\n  RF improvement over user-median: ΔR²={r2_rf-r2_user_med:+.3f}, ΔMAE={mae_rf-mae_user_med:+.2f}h")

with open('results_revision/baseline_comparison.txt', 'w') as f:
    f.write(f"mean_MAE={mae_mean:.2f}, mean_R2={r2_mean:.3f}\n")
    f.write(f"user_median_MAE={mae_user_med:.2f}, user_median_R2={r2_user_med:.3f}\n")
    f.write(f"RF_MAE={mae_rf:.2f}, RF_R2={r2_rf:.3f}\n")
    f.write(f"RF_over_user_median_dR2={r2_rf-r2_user_med:+.3f}\n")

# ============================================================
# EXPERIMENT 2: ABLATION ON TEMPORAL SPLIT
# ============================================================
print("\n"+"="*60)
print("EXP 2: ABLATION ON TEMPORAL SPLIT")
print("="*60)

cutoff = pd.Timestamp('2022-01-01')
train_t = df[df['submit_time']<cutoff].copy()
test_t = df[df['submit_time']>=cutoff].copy()
print(f"  Train: {len(train_t):,} | Test: {len(test_t):,}")

train_t, test_t, user_stats_t = prepare_split(train_t, test_t)

# Add partition/qos encoding
top_p = train_t['partition'].value_counts().head(10).index.tolist()
for d in [train_t, test_t]:
    d['partition_clean'] = d['partition'].apply(lambda x: x if x in top_p else 'other')
pt = pd.get_dummies(train_t['partition_clean'], prefix='part')
pte = pd.get_dummies(test_t['partition_clean'], prefix='part')
for c in pt.columns:
    if c not in pte.columns: pte[c]=0
for c in pte.columns:
    if c not in pt.columns: pt[c]=0
pte = pte[pt.columns]

train_X = pd.concat([train_t[num_features].reset_index(drop=True), 
                      pt.reset_index(drop=True)], axis=1)
test_X = pd.concat([test_t[num_features].reset_index(drop=True),
                     pte.reset_index(drop=True)], axis=1)
feature_names_all = list(train_X.columns)
y_train_t = train_t['runtime_real'].values
y_test_t = test_t['runtime_real'].values

# Full model
rf_t = RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_split=10,
                              min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=-1)
rf_t.fit(train_X, y_train_t)
preds_full = rf_t.predict(test_X)
r2_full_t = r2_score(y_test_t, preds_full)
mae_full_t = mean_absolute_error(y_test_t, preds_full)
print(f"\n  Full RF (temporal): R²={r2_full_t:.4f}, MAE={mae_full_t:.2f}h")

# Ablation
feature_groups = {
    'time_limit': ['time_limit','log_time_limit'],
    'ntasks': ['ntasks','log_ntasks','procs_per_node'],
    'nodes': ['nodes','log_nodes'],
    'mem_req': ['mem_req','log_mem_req','has_mem_req'],
    'gpus': ['gpus','has_gpu'],
    'temporal': ['hour','day_of_week','month','is_weekend','is_night'],
    'user_history': ['user_median_runtime','user_mean_runtime','user_std_runtime',
                     'user_median_utilization','user_n_jobs','log_user_median_runtime'],
    'partition': [f for f in feature_names_all if f.startswith('part_')],
}

ablation_results = [{'Group':'None (Full)','R2':r2_full_t,'dR2':0.0,'MAE':mae_full_t,'dMAE':0.0}]
for gname, gcols in feature_groups.items():
    cols_rm = [i for i,f in enumerate(feature_names_all) if f in gcols]
    if not cols_rm: continue
    cols_keep = [i for i in range(len(feature_names_all)) if i not in cols_rm]
    rf_a = RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_split=10,
                                  min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=-1)
    rf_a.fit(train_X.iloc[:,cols_keep], y_train_t)
    p = rf_a.predict(test_X.iloc[:,cols_keep])
    r2_a = r2_score(y_test_t, p)
    mae_a = mean_absolute_error(y_test_t, p)
    ablation_results.append({'Group':gname,'R2':r2_a,'dR2':r2_a-r2_full_t,'MAE':mae_a,'dMAE':mae_a-mae_full_t})
    print(f"  Sin {gname:20s}: R²={r2_a:.4f} (Δ={r2_a-r2_full_t:+.4f}), MAE={mae_a:.2f}h")

abl_df = pd.DataFrame(ablation_results).sort_values('dR2')
abl_df.to_csv('results_revision/ablation_temporal.csv', index=False)
print(f"\n[OK] Guardado en results_revision/")
