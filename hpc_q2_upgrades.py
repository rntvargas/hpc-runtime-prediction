"""
Q2 UPGRADES:
1. Temporal split (train <2022, test >=2022) 
2. MLP Neural Network baseline
3. HistGradientBoosting (sklearn's XGBoost-like)
4. Bootstrap confidence intervals
5. New comparison table + figure
"""
import os, time, warnings, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                               HistGradientBoostingRegressor)
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings('ignore')
import sys
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
try:
    plt.style.use('seaborn-v0_8-whitegrid')
except Exception:
    try:
        plt.style.use('seaborn-whitegrid')
    except Exception:
        plt.style.use('default')

RANDOM_STATE = 42
RESULTS = "results_q2"
os.makedirs(RESULTS, exist_ok=True)

PARQUET_FILE = sys.argv[1] if len(sys.argv) > 1 else "eagle_data.parquet"

# ============================================================
# LOAD & PREP (same as before)
# ============================================================
print("=" * 60)
print("CARGANDO Y PREPARANDO DATOS")
print("=" * 60)

if not os.path.exists(PARQUET_FILE):
    print(f"\n[ERROR] Parquet file '{PARQUET_FILE}' not found!")
    print("Please download the NREL Eagle Jobs dataset (eagle_data.parquet) from:")
    print("  https://data.openei.org/submissions/5860")
    print("and place it in the project root directory.\n")
    sys.exit(1)

df = pd.read_parquet(PARQUET_FILE)
df = df[df['state'] == 'COMPLETED'].copy()
df = df.rename(columns={'wallclock_req': 'time_limit', 'run_time': 'runtime_real',
                         'processors_req': 'ntasks', 'nodes_req': 'nodes',
                         'gpus_req': 'gpus', 'mem_req': 'mem_req'})
df['time_limit'] = df['time_limit'] / 3600.0
df['runtime_real'] = df['runtime_real'] / 3600.0
df = df.dropna(subset=['time_limit', 'runtime_real', 'ntasks', 'nodes', 'submit_time'])
df = df[(df['runtime_real'] > 0) & (df['time_limit'] > 0)]
df = df[df['runtime_real'] <= df['time_limit'] * 1.01]
print(f"  Dataset limpio: {len(df):,} jobs")
print(f"  Rango temporal: {df['submit_time'].min()} -> {df['submit_time'].max()}")

# Feature engineering
df['procs_per_node'] = np.where(df['nodes'] > 0, df['ntasks'] / df['nodes'], df['ntasks'])
df['has_gpu'] = (df['gpus'] > 0).astype(int)
df['has_mem_req'] = (df['mem_req'] > 0).astype(int)
df['log_ntasks'] = np.log1p(df['ntasks'])
df['log_nodes'] = np.log1p(df['nodes'])
df['log_time_limit'] = np.log1p(df['time_limit'])
df['log_mem_req'] = np.log1p(df['mem_req'])
df['hour'] = df['submit_time'].dt.hour
df['day_of_week'] = df['submit_time'].dt.dayofweek
df['month'] = df['submit_time'].dt.month
df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
df['is_night'] = ((df['hour'] >= 22) | (df['hour'] <= 6)).astype(int)

SAMPLE = 300_000
df = df.sample(n=SAMPLE, random_state=RANDOM_STATE)

# ============================================================
# EXPERIMENT 1: TEMPORAL SPLIT
# ============================================================
print("\n" + "=" * 60)
print("EXPERIMENTO 1: TEMPORAL SPLIT")
print("=" * 60)

cutoff = pd.Timestamp('2022-01-01')
train_temp = df[df['submit_time'] < cutoff].copy()
test_temp = df[df['submit_time'] >= cutoff].copy()
print(f"  Train (<2022): {len(train_temp):,} jobs")
print(f"  Test (>=2022): {len(test_temp):,} jobs")

# User history (from temporal train only)
user_stats_t = train_temp.groupby('user').agg(
    user_median_runtime=('runtime_real', 'median'),
    user_mean_runtime=('runtime_real', 'mean'),
    user_std_runtime=('runtime_real', 'std'),
    user_median_utilization=('runtime_real', lambda x: (x / train_temp.loc[x.index, 'time_limit']).median()),
    user_n_jobs=('runtime_real', 'count')
).reset_index()
user_stats_t['user_std_runtime'] = user_stats_t['user_std_runtime'].fillna(0)
user_stats_t['log_user_median_runtime'] = np.log1p(user_stats_t['user_median_runtime'])

train_temp = train_temp.merge(user_stats_t, on='user', how='left')
test_temp = test_temp.merge(user_stats_t, on='user', how='left')

gm = train_temp['runtime_real'].median()
gu = (train_temp['runtime_real'] / train_temp['time_limit']).median()
for col, fv in [('user_median_runtime', gm), ('user_mean_runtime', train_temp['runtime_real'].mean()),
                ('user_std_runtime', 0), ('user_median_utilization', gu),
                ('user_n_jobs', 1), ('log_user_median_runtime', np.log1p(gm))]:
    train_temp[col] = train_temp[col].fillna(fv)
    test_temp[col] = test_temp[col].fillna(fv)

num_features = ['ntasks', 'nodes', 'gpus', 'mem_req', 'time_limit',
                'procs_per_node', 'has_gpu', 'has_mem_req',
                'log_ntasks', 'log_nodes', 'log_time_limit', 'log_mem_req',
                'hour', 'day_of_week', 'month', 'is_weekend', 'is_night',
                'user_median_runtime', 'user_mean_runtime', 'user_std_runtime',
                'user_median_utilization', 'user_n_jobs', 'log_user_median_runtime']
num_features = [f for f in num_features if f in train_temp.columns]

# Partition + QoS encoding
top_p = train_temp['partition'].value_counts().head(10).index.tolist()
for d in [train_temp, test_temp]:
    d['partition_clean'] = d['partition'].apply(lambda x: x if x in top_p else 'other')
pt_train = pd.get_dummies(train_temp['partition_clean'], prefix='part')
pt_test = pd.get_dummies(test_temp['partition_clean'], prefix='part')
for c in pt_train.columns:
    if c not in pt_test.columns: pt_test[c] = 0
for c in pt_test.columns:
    if c not in pt_train.columns: pt_train[c] = 0
pt_test = pt_test[pt_train.columns]

if 'qos' in train_temp.columns:
    top_q = train_temp['qos'].value_counts().head(5).index.tolist()
    for d in [train_temp, test_temp]:
        d['qos_clean'] = d['qos'].apply(lambda x: x if x in top_q else 'other')
    qt_train = pd.get_dummies(train_temp['qos_clean'], prefix='qos')
    qt_test = pd.get_dummies(test_temp['qos_clean'], prefix='qos')
    for c in qt_train.columns:
        if c not in qt_test.columns: qt_test[c] = 0
    for c in qt_test.columns:
        if c not in qt_train.columns: qt_train[c] = 0
    qt_test = qt_test[qt_train.columns]
else:
    qt_train = pd.DataFrame(index=train_temp.index)
    qt_test = pd.DataFrame(index=test_temp.index)

scaler_t = MinMaxScaler()
Xt_train = pd.DataFrame(scaler_t.fit_transform(train_temp[num_features]),
                          columns=num_features, index=train_temp.index)
Xt_test = pd.DataFrame(scaler_t.transform(test_temp[num_features]),
                         columns=num_features, index=test_temp.index)
Xt_train = pd.concat([Xt_train, pt_train.set_index(train_temp.index),
                        qt_train.set_index(train_temp.index)], axis=1)
Xt_test = pd.concat([Xt_test, pt_test.set_index(test_temp.index),
                       qt_test.set_index(test_temp.index)], axis=1)
yt_train = train_temp['runtime_real'].values
yt_test = test_temp['runtime_real'].values

# Also prepare random split for comparison
train_rand, test_rand = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE)
# (Reuse same feature engineering for random split - abbreviated)
# We'll just use the temporal data for the new models and compare

# ============================================================
# EXPERIMENT 2: ALL MODELS (including MLP and HistGB)
# ============================================================
print("\n" + "=" * 60)
print("EXPERIMENTO 2: MODELOS EXTENDIDOS")
print("=" * 60)

def eval_model(name, model, X_tr, y_tr, X_te, y_te):
    t0 = time.time()
    model.fit(X_tr, y_tr)
    elapsed = time.time() - t0
    preds = model.predict(X_te)
    preds = np.maximum(preds, 0)
    mae = mean_absolute_error(y_te, preds)
    rmse = np.sqrt(mean_squared_error(y_te, preds))
    r2 = r2_score(y_te, preds)
    print(f"  {name:30s}: MAE={mae:.2f}h, RMSE={rmse:.2f}h, R²={r2:.3f} ({elapsed:.1f}s)")
    return {'Model': name, 'MAE': mae, 'RMSE': rmse, 'R2': r2, 'Time': elapsed, 'preds': preds}

models = {}

# Baselines
y_mean = np.full_like(yt_test, yt_train.mean())
models['Mean Predictor'] = {'Model': 'Mean Predictor', 'MAE': mean_absolute_error(yt_test, y_mean),
    'RMSE': np.sqrt(mean_squared_error(yt_test, y_mean)), 'R2': r2_score(yt_test, y_mean), 'Time': 0}
print(f"  {'Mean Predictor':30s}: MAE={models['Mean Predictor']['MAE']:.2f}h, R²={models['Mean Predictor']['R2']:.3f}")

# RF
models['Random Forest'] = eval_model('Random Forest',
    RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_split=10,
                           min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=-1),
    Xt_train, yt_train, Xt_test, yt_test)

# GB
models['Gradient Boosting'] = eval_model('Gradient Boosting',
    GradientBoostingRegressor(n_estimators=200, max_depth=7, learning_rate=0.1,
                               subsample=0.8, min_samples_leaf=10, random_state=RANDOM_STATE),
    Xt_train, yt_train, Xt_test, yt_test)

# HistGradientBoosting (sklearn's XGBoost-equivalent)
models['HistGradientBoosting'] = eval_model('HistGradientBoosting',
    HistGradientBoostingRegressor(max_iter=300, max_depth=8, learning_rate=0.1,
                                   min_samples_leaf=10, random_state=RANDOM_STATE),
    Xt_train, yt_train, Xt_test, yt_test)

# MLP Neural Network
print("  Training MLP (this may take a few minutes)...")
models['MLP Neural Network'] = eval_model('MLP Neural Network',
    MLPRegressor(hidden_layer_sizes=(128, 64, 32), activation='relu',
                 solver='adam', max_iter=200, early_stopping=True,
                 validation_fraction=0.1, random_state=RANDOM_STATE,
                 learning_rate='adaptive', learning_rate_init=0.001),
    Xt_train, yt_train, Xt_test, yt_test)

# Save results
results_df = pd.DataFrame([{k: v for k, v in m.items() if k != 'preds'}
                            for m in models.values()])
results_df = results_df.sort_values('MAE')
print(f"\n  TABLA: TEMPORAL SPLIT RESULTS (train<2022, test>=2022)")
print(f"  {results_df[['Model','MAE','RMSE','R2','Time']].to_string(index=False)}")
results_df.to_csv(f"{RESULTS}/temporal_split_results.csv", index=False)

# ============================================================
# EXPERIMENT 3: BOOTSTRAP CONFIDENCE INTERVALS
# ============================================================
print("\n" + "=" * 60)
print("EXPERIMENTO 3: BOOTSTRAP CONFIDENCE INTERVALS")
print("=" * 60)

best_preds = models['Random Forest']['preds']
n_boot = 1000
n_test = len(yt_test)
boot_mae, boot_r2 = [], []

np.random.seed(RANDOM_STATE)
for i in range(n_boot):
    idx = np.random.choice(n_test, n_test, replace=True)
    boot_mae.append(mean_absolute_error(yt_test[idx], best_preds[idx]))
    boot_r2.append(r2_score(yt_test[idx], best_preds[idx]))

mae_ci = (np.percentile(boot_mae, 2.5), np.percentile(boot_mae, 97.5))
r2_ci = (np.percentile(boot_r2, 2.5), np.percentile(boot_r2, 97.5))

print(f"  Random Forest (temporal split, 1000 bootstrap iterations):")
print(f"    MAE = {np.mean(boot_mae):.2f} [95% CI: {mae_ci[0]:.2f} - {mae_ci[1]:.2f}]")
print(f"    R²  = {np.mean(boot_r2):.3f} [95% CI: {r2_ci[0]:.3f} - {r2_ci[1]:.3f}]")

# Also for HistGB
hgb_preds = models['HistGradientBoosting']['preds']
boot_mae_h, boot_r2_h = [], []
for i in range(n_boot):
    idx = np.random.choice(n_test, n_test, replace=True)
    boot_mae_h.append(mean_absolute_error(yt_test[idx], hgb_preds[idx]))
    boot_r2_h.append(r2_score(yt_test[idx], hgb_preds[idx]))

mae_ci_h = (np.percentile(boot_mae_h, 2.5), np.percentile(boot_mae_h, 97.5))
r2_ci_h = (np.percentile(boot_r2_h, 2.5), np.percentile(boot_r2_h, 97.5))
print(f"  HistGradientBoosting:")
print(f"    MAE = {np.mean(boot_mae_h):.2f} [95% CI: {mae_ci_h[0]:.2f} - {mae_ci_h[1]:.2f}]")
print(f"    R²  = {np.mean(boot_r2_h):.3f} [95% CI: {r2_ci_h[0]:.3f} - {r2_ci_h[1]:.3f}]")

# Paired bootstrap test: RF vs HistGB
diff_mae = np.array(boot_mae) - np.array(boot_mae_h)
pct_rf_better = (diff_mae < 0).mean() * 100
print(f"\n  Test pareado RF vs HistGB:")
print(f"    RF tiene menor MAE en {pct_rf_better:.1f}% de iteraciones bootstrap")
print(f"    Diferencia media: {np.mean(diff_mae):.3f}h")

with open(f"{RESULTS}/bootstrap_ci.txt", "w") as f:
    f.write(f"RF MAE: {np.mean(boot_mae):.2f} [{mae_ci[0]:.2f} - {mae_ci[1]:.2f}]\n")
    f.write(f"RF R2: {np.mean(boot_r2):.3f} [{r2_ci[0]:.3f} - {r2_ci[1]:.3f}]\n")
    f.write(f"HGB MAE: {np.mean(boot_mae_h):.2f} [{mae_ci_h[0]:.2f} - {mae_ci_h[1]:.2f}]\n")
    f.write(f"HGB R2: {np.mean(boot_r2_h):.3f} [{r2_ci_h[0]:.3f} - {r2_ci_h[1]:.3f}]\n")
    f.write(f"RF better pct: {pct_rf_better:.1f}%\n")

# ============================================================
# EXPERIMENT 4: RANDOM vs TEMPORAL SPLIT COMPARISON
# ============================================================
print("\n" + "=" * 60)
print("EXPERIMENTO 4: RANDOM vs TEMPORAL SPLIT")
print("=" * 60)

# Quick random split experiment
user_stats_r = train_rand.groupby('user').agg(
    user_median_runtime=('runtime_real', 'median'),
    user_mean_runtime=('runtime_real', 'mean'),
    user_std_runtime=('runtime_real', 'std'),
    user_median_utilization=('runtime_real', lambda x: (x / train_rand.loc[x.index, 'time_limit']).median()),
    user_n_jobs=('runtime_real', 'count')
).reset_index()
user_stats_r['user_std_runtime'] = user_stats_r['user_std_runtime'].fillna(0)
user_stats_r['log_user_median_runtime'] = np.log1p(user_stats_r['user_median_runtime'])

train_rand = train_rand.merge(user_stats_r, on='user', how='left')
test_rand = test_rand.merge(user_stats_r, on='user', how='left')
gm_r = train_rand['runtime_real'].median()
gu_r = (train_rand['runtime_real'] / train_rand['time_limit']).median()
for col, fv in [('user_median_runtime', gm_r), ('user_mean_runtime', train_rand['runtime_real'].mean()),
                ('user_std_runtime', 0), ('user_median_utilization', gu_r),
                ('user_n_jobs', 1), ('log_user_median_runtime', np.log1p(gm_r))]:
    train_rand[col] = train_rand[col].fillna(fv)
    test_rand[col] = test_rand[col].fillna(fv)

for d in [train_rand, test_rand]:
    d['partition_clean'] = d['partition'].apply(lambda x: x if x in top_p else 'other')
    if 'qos' in d.columns:
        d['qos_clean'] = d['qos'].apply(lambda x: x if x in top_q else 'other')

pr_train = pd.get_dummies(train_rand['partition_clean'], prefix='part')
pr_test = pd.get_dummies(test_rand['partition_clean'], prefix='part')
for c in pr_train.columns:
    if c not in pr_test.columns: pr_test[c] = 0
for c in pr_test.columns:
    if c not in pr_train.columns: pr_train[c] = 0
pr_test = pr_test[pr_train.columns]

qr_train = pd.get_dummies(train_rand['qos_clean'], prefix='qos') if 'qos' in train_rand.columns else pd.DataFrame(index=train_rand.index)
qr_test = pd.get_dummies(test_rand['qos_clean'], prefix='qos') if 'qos' in test_rand.columns else pd.DataFrame(index=test_rand.index)
for c in qr_train.columns:
    if c not in qr_test.columns: qr_test[c] = 0
for c in qr_test.columns:
    if c not in qr_train.columns: qr_train[c] = 0
qr_test = qr_test[qr_train.columns]

scaler_r = MinMaxScaler()
Xr_train = pd.DataFrame(scaler_r.fit_transform(train_rand[num_features]),
                          columns=num_features, index=train_rand.index)
Xr_test = pd.DataFrame(scaler_r.transform(test_rand[num_features]),
                         columns=num_features, index=test_rand.index)
Xr_train = pd.concat([Xr_train, pr_train.set_index(train_rand.index),
                        qr_train.set_index(train_rand.index)], axis=1)
Xr_test = pd.concat([Xr_test, pr_test.set_index(test_rand.index),
                       qr_test.set_index(test_rand.index)], axis=1)
yr_train = train_rand['runtime_real'].values
yr_test = test_rand['runtime_real'].values

rf_rand = RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_split=10,
                                 min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=-1)
rf_rand.fit(Xr_train, yr_train)
preds_rand = rf_rand.predict(Xr_test)
mae_rand = mean_absolute_error(yr_test, preds_rand)
r2_rand = r2_score(yr_test, preds_rand)

rf_mae_temp = models['Random Forest']['MAE']
rf_r2_temp = models['Random Forest']['R2']

print(f"  Random Split:   MAE={mae_rand:.2f}h, R²={r2_rand:.3f}")
print(f"  Temporal Split: MAE={rf_mae_temp:.2f}h, R²={rf_r2_temp:.3f}")
print(f"  Degradación:    ΔMAE={rf_mae_temp-mae_rand:+.2f}h, ΔR²={rf_r2_temp-r2_rand:+.3f}")

with open(f"{RESULTS}/split_comparison.txt", "w") as f:
    f.write(f"random_MAE = {mae_rand:.2f}\n")
    f.write(f"random_R2 = {r2_rand:.3f}\n")
    f.write(f"temporal_MAE = {rf_mae_temp:.2f}\n")
    f.write(f"temporal_R2 = {rf_r2_temp:.3f}\n")

# ============================================================
# FIGURE: Model comparison (temporal split)
# ============================================================
print("\n  Generando figuras...")

fig, ax = plt.subplots(figsize=(10, 5))
model_names = [m['Model'] for m in sorted(models.values(), key=lambda x: x['MAE'])]
mae_vals = [models[m]['MAE'] for m in model_names]
r2_vals = [models[m]['R2'] for m in model_names]
colors = ['#2166ac', '#4393c3', '#92c5de', '#d1e5f0', '#bdbdbd'][:len(model_names)]

x = np.arange(len(model_names))
width = 0.35
bars1 = ax.bar(x - width/2, mae_vals, width, label='MAE (hours)', color='#2166ac', alpha=0.85)
ax2 = ax.twinx()
bars2 = ax2.bar(x + width/2, r2_vals, width, label='R²', color='#e08214', alpha=0.85)

ax.set_xticks(x)
ax.set_xticklabels([m.replace(' ', '\n') for m in model_names], fontsize=9)
ax.set_ylabel('MAE (hours)', color='#2166ac', fontsize=11)
ax2.set_ylabel('R²', color='#e08214', fontsize=11)
ax.set_title('Model Comparison with Temporal Split\n(Train: <2022, Test: ≥2022)', fontsize=13, fontweight='bold')

for b, v in zip(bars1, mae_vals):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.03, f'{v:.2f}', ha='center', fontsize=9, fontweight='bold', color='#2166ac')
for b, v in zip(bars2, r2_vals):
    ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.01, f'{v:.3f}', ha='center', fontsize=9, fontweight='bold', color='#e08214')

lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1+lines2, labels1+labels2, loc='upper right', fontsize=10)
plt.tight_layout()
plt.savefig(f"{RESULTS}/fig_temporal_models.png", dpi=300, bbox_inches='tight')
plt.close()
print("  [OK] fig_temporal_models.png")

# Figure: Random vs Temporal comparison
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
split_names = ['Random\nSplit', 'Temporal\nSplit']
mae_compare = [mae_rand, rf_mae_temp]
r2_compare = [r2_rand, rf_r2_temp]

ax = axes[0]
bars = ax.bar(split_names, mae_compare, color=['#2166ac', '#b2182b'], alpha=0.85, width=0.5)
for b, v in zip(bars, mae_compare): ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.02, f'{v:.2f}h', ha='center', fontsize=11, fontweight='bold')
ax.set_ylabel('MAE (hours)', fontsize=11)
ax.set_title('MAE: Random vs Temporal Split', fontsize=12, fontweight='bold')

ax = axes[1]
bars = ax.bar(split_names, r2_compare, color=['#2166ac', '#b2182b'], alpha=0.85, width=0.5)
for b, v in zip(bars, r2_compare): ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.01, f'{v:.3f}', ha='center', fontsize=11, fontweight='bold')
ax.set_ylabel('R²', fontsize=11)
ax.set_title('R²: Random vs Temporal Split', fontsize=12, fontweight='bold')

plt.suptitle('Random Forest Performance: Split Strategy Comparison', fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f"{RESULTS}/fig_split_comparison.png", dpi=300, bbox_inches='tight')
plt.close()
print("  [OK] fig_split_comparison.png")

# ============================================================
print("\n" + "=" * 60)
print("[OK] TODOS LOS EXPERIMENTOS Q2 COMPLETOS")
print(f"  Resultados en '{RESULTS}/'")
print("=" * 60)
for f in sorted(os.listdir(RESULTS)):
    print(f"  {f}")
