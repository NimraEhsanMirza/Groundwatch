"""
GroundWatch — training script. Trains every model for two tasks and saves results to artifacts/.

  Task 1 · Next-month forecast : predict groundwater next month, knowing past groundwater
                                 (models learn the CHANGE from last month; judged against "persistence")
  Task 2 · Drivers only        : estimate groundwater from rainfall, population, season and location alone

  Machine learning : Linear Regression, SVM (SVR), Decision Tree, Random Forest, Gradient Boosting, Hybrid
  Deep learning    : LSTM and LSTM + location embeddings (PyTorch)
  Time series      : SARIMA on the regional series (one-step and long-horizon)

Run:  python train.py          (uses data/*.csv if present, otherwise practice data)
"""
import os, json, time, warnings
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX
from core.pipeline import (SEED, FEATURES, FC_FEATURES, SEQ_FEATURES, TARGET, TRAIN_END, TEST_START, GAP,
                           load_raw, process, add_gwsa_lags, TrendPlusRF)

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, 'artifacts'); os.makedirs(os.path.join(ART, 'models'), exist_ok=True)
np.random.seed(SEED); torch.manual_seed(SEED)
T0 = time.time()
log = lambda *a: print(f'[{time.time() - T0:6.1f}s]', *a, flush=True)


def scores(y, p):
    return {'R2': r2_score(y, p), 'RMSE': mean_squared_error(y, p) ** 0.5, 'MAE': mean_absolute_error(y, p)}


# ================================================================== 1. data
grace, rain, pop, demo = load_raw(os.path.join(HERE, 'data'))
log('Data:', 'PRACTICE (simulated)' if demo else 'REAL (data/ folder)')
g, inputs, cells, df, trend = process(grace, rain, pop)
TASKS = {
    'forecast': {'label': 'Next-month forecast', 'data': add_gwsa_lags(g, df), 'features': FC_FEATURES, 'delta': True},
    'drivers':  {'label': 'Drivers only',        'data': df,                    'features': FEATURES,    'delta': False},
}
for k, t in TASKS.items():
    t['train'] = t['data'][t['data'].date < TRAIN_END].reset_index(drop=True)
    t['test'] = t['data'][t['data'].date >= TEST_START].reset_index(drop=True)
    log(f"{t['label']:20s} train {len(t['train'])} rows | test {len(t['test'])} rows")


def target(d, task):          # what the model learns: the level, or the change since last month
    return d[TARGET] - d.gwsa_lag1 if task['delta'] else d[TARGET]

def back(d, p, task):         # turn a prediction back into a groundwater level
    return d.gwsa_lag1.values + p if task['delta'] else p


# ================================================================== 2. machine-learning models
def scaled(model):
    return TransformedTargetRegressor(make_pipeline(StandardScaler(), model), transformer=StandardScaler())

ML = {
    'Linear Regression': ('Baseline', lambda: scaled(LinearRegression())),
    'SVM (RBF kernel)':  ('Machine learning', lambda: scaled(SVR(kernel='rbf', C=3.0, epsilon=0.05, gamma='scale'))),
    'Decision Tree':     ('Machine learning', lambda: DecisionTreeRegressor(max_depth=10, min_samples_leaf=10, random_state=SEED)),
    'Random Forest':     ('Machine learning', lambda: RandomForestRegressor(n_estimators=60, min_samples_leaf=8, n_jobs=-1, random_state=SEED)),
    'Gradient Boosting': ('Machine learning', lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=SEED)),
    'Hybrid Trend + RF': ('Hybrid', lambda: TrendPlusRF()),
}
rows, preds = [], {}
for key, task in TASKS.items():
    tr, te, F = task['train'], task['test'], task['features']
    P = te[['cell_id', 'date', TARGET]].rename(columns={TARGET: 'observed'}).copy()
    if task['delta']:
        P['Persistence (last month)'] = te.gwsa_lag1.values
        rows.append({'Task': task['label'], 'Model': 'Persistence (last month)', 'Family': 'Baseline',
                     'Train R2': r2_score(tr[TARGET], tr.gwsa_lag1), **{f'Test {k}': v for k, v in scores(te[TARGET], te.gwsa_lag1).items()}})
    for name, (family, make) in ML.items():
        m = make().fit(tr[F], target(tr, task))
        p_tr, p_te = back(tr, m.predict(tr[F]), task), back(te, m.predict(te[F]), task)
        P[name] = p_te
        rows.append({'Task': task['label'], 'Model': name, 'Family': family, 'Train R2': r2_score(tr[TARGET], p_tr),
                     **{f'Test {k}': v for k, v in scores(te[TARGET], p_te).items()}})
        if key == 'drivers':     # driver models power the what-if tool and gap filling
            joblib.dump(make().fit(task['data'][F], task['data'][TARGET]),
                        os.path.join(ART, 'models', f'{name}.joblib'), compress=9)
        if name == 'Random Forest':
            imp = permutation_importance(m, te[F], target(te, task), n_repeats=3, random_state=SEED, n_jobs=-1)
            pd.DataFrame({'feature': F, 'importance': imp.importances_mean}).to_csv(f'{ART}/importance_{key}.csv', index=False)
        log(f"{task['label']:20s} {name:20s} test R2 = {rows[-1]['Test R2']:.3f}")
    preds[key] = P

# ================================================================== 3. deep learning (LSTM ± embeddings)
cell_ids = list(cells.index); cidx = {c: i for i, c in enumerate(cell_ids)}
months = pd.date_range(inputs.date.min(), inputs.date.max(), freq='MS'); midx = {d: i for i, d in enumerate(months)}
WIN = 12

def build_cube(task):
    feats = list(SEQ_FEATURES)
    frames = {f: inputs.pivot(index='cell_id', columns='date', values=f).reindex(index=cell_ids, columns=months)
              for f in feats}
    if task['delta']:     # past groundwater as an extra input channel (value of the previous month)
        prev = g.pivot(index='date', columns='cell_id', values=TARGET).reindex(months).ffill(limit=2).shift(1)
        frames['gwsa_prev'] = prev.T.reindex(index=cell_ids)
        frames['gwsa_known'] = frames['gwsa_prev'].notna().astype(float)
        feats += ['gwsa_prev', 'gwsa_known']
    train_cols = [d for d in months if d < pd.Timestamp(TRAIN_END)]
    cube = np.zeros((len(cell_ids), len(months), len(feats)), dtype=np.float32)
    for j, f in enumerate(feats):
        v = frames[f]
        mu, sd = (0.0, 1.0) if f == 'gwsa_known' else (np.nanmean(v[train_cols].values), np.nanstd(v[train_cols].values) or 1)
        cube[:, :, j] = ((v - mu) / sd).fillna(0).values
    return cube

class GroundwaterLSTM(nn.Module):
    """12-month input sequence -> 2-layer LSTM -> groundwater.
    With use_emb=True each grid cell also gets a learned 8-number embedding."""
    def __init__(self, n_feat, n_cells, emb_dim=8, hidden=64, use_emb=True):
        super().__init__()
        self.use_emb = use_emb
        self.emb = nn.Embedding(n_cells, emb_dim) if use_emb else None
        self.lstm = nn.LSTM(n_feat + (emb_dim if use_emb else 0), hidden, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x, cell):
        if self.use_emb:
            x = torch.cat([x, self.emb(cell).unsqueeze(1).expand(-1, x.size(1), -1)], dim=-1)
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)

def run_lstm(key, use_emb, epochs=60):
    task = TASKS[key]; cube = build_cube(task); torch.manual_seed(SEED)
    y_tr_all = target(task['train'], task); mu, sd = y_tr_all.mean(), y_tr_all.std()
    def tensors(d):
        c = d.cell_id.map(cidx).values; m = d.date.map(midx).values; keep = m >= WIN - 1
        X = np.stack([cube[ci, mi - WIN + 1: mi + 1] for ci, mi in zip(c[keep], m[keep])])
        y = ((target(d, task).values[keep] - mu) / sd).astype(np.float32)
        return torch.tensor(X), torch.tensor(c[keep]), torch.tensor(y), keep
    tr, te = task['train'], task['test']
    fit, va = tr[tr.date < '2015-07-01'], tr[tr.date >= '2015-07-01']
    Xf, Cf, Yf, _ = tensors(fit); Xv, Cv, Yv, _ = tensors(va)
    model = GroundwaterLSTM(cube.shape[2], len(cell_ids), use_emb=use_emb)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-5)
    best, state, hist, wait = 1e9, None, [], 0
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Yf)); tot = 0
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]; opt.zero_grad()
            loss = nn.functional.mse_loss(model(Xf[b], Cf[b]), Yf[b]); loss.backward(); opt.step(); tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            vl = nn.functional.mse_loss(model(Xv, Cv), Yv).item()
        hist.append({'epoch': ep + 1, 'train_loss': tot / len(Yf), 'val_loss': vl})
        if vl < best: best, state, wait = vl, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else: wait += 1
        if wait >= 12: break
    model.load_state_dict(state); model.eval()
    def predict(d):
        X, C, _, keep = tensors(d)
        with torch.no_grad():
            p = model(X, C).numpy() * sd + mu
        out = np.full(len(d), np.nan); out[keep] = back(d[keep].reset_index(drop=True), p, task); return out
    return model, pd.DataFrame(hist), predict(tr), predict(te)

histories = []
for key, task in TASKS.items():
    for name, use_emb in [('LSTM (no embeddings)', False), ('LSTM + embeddings', True)]:
        model, hist, p_tr, p_te = run_lstm(key, use_emb)
        tr, te = task['train'], task['test']; ok = ~np.isnan(p_tr); okt = ~np.isnan(p_te)
        preds[key][name] = p_te
        rows.append({'Task': task['label'], 'Model': name, 'Family': 'Deep learning',
                     'Train R2': r2_score(tr[TARGET][ok], p_tr[ok]),
                     **{f'Test {k}': v for k, v in scores(te[TARGET][okt], p_te[okt]).items()}})
        histories.append(hist.assign(model=name, task=task['label']))
        torch.save(model.state_dict(), os.path.join(ART, 'models', f'{name} - {key}.pt'))
        log(f"{task['label']:20s} {name:20s} test R2 = {rows[-1]['Test R2']:.3f} ({len(hist)} epochs)")
        if key == 'drivers' and use_emb:
            emb_model = model
pd.concat(histories).to_csv(f'{ART}/lstm_history.csv', index=False)

E = emb_model.emb.weight.detach().numpy()
emb = pd.DataFrame(E, columns=[f'e{i + 1}' for i in range(E.shape[1])], index=cell_ids)
emb[['pca1', 'pca2']] = PCA(2, random_state=SEED).fit_transform(E)
emb['zone'] = KMeans(4, n_init=10, random_state=SEED).fit_predict(E)
emb = emb.join(trend.set_index('cell_id')[['lat', 'lon', 'rate_cm_yr', 'pop_2020']])
order = emb.groupby('zone').rate_cm_yr.mean().sort_values().index
emb['zone'] = emb.zone.map({z: f'Zone {i + 1}' for i, z in enumerate(order)})
emb.rename_axis('cell_id').reset_index().to_csv(f'{ART}/embeddings.csv', index=False)

# ================================================================== 4. time series (SARIMA)
regional = g.groupby('date')[TARGET].mean().asfreq('MS')
def sarima(series):
    return SARIMAX(series, order=(1, 1, 1), seasonal_order=(1, 0, 1, 12), trend='t',
                   enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
fit_tr = sarima(regional[regional.index < TRAIN_END])
fc = fit_tr.get_forecast(steps=len(regional[regional.index >= TRAIN_END]))          # long horizon, no new data
sar_test = pd.DataFrame({'date': fc.predicted_mean.index, 'forecast': fc.predicted_mean.values,
                         'lower': fc.conf_int().iloc[:, 0].values, 'upper': fc.conf_int().iloc[:, 1].values})
sar_test['observed'] = regional.reindex(sar_test.date).values
sar_test.to_csv(f'{ART}/sarima_test.csv', index=False)
one_step = fit_tr.apply(regional).get_prediction(start=regional.index[regional.index >= TEST_START][0]).predicted_mean
fit_all = sarima(regional)
horizon = pd.date_range(regional.index[-1], '2027-12-01', freq='MS')[1:]
fc2 = fit_all.get_forecast(steps=len(horizon))
pd.DataFrame({'date': horizon, 'forecast': fc2.predicted_mean.values, 'lower': fc2.conf_int().iloc[:, 0].values,
              'upper': fc2.conf_int().iloc[:, 1].values}).to_csv(f'{ART}/sarima_future.csv', index=False)
log('SARIMA done')

# ================================================================== 5. regional comparison + save
reg_rows = []
for key, task in TASKS.items():
    P = preds[key]; obs = P.groupby('date')['observed'].mean()
    for name in [c for c in P.columns if c not in ('cell_id', 'date', 'observed')]:
        rp = P.groupby('date')[name].mean().reindex(obs.index); ok = rp.notna()
        reg_rows.append({'Task': task['label'], 'Model': name, **scores(obs[ok], rp[ok])})
    s = (one_step if task['delta'] else sar_test.set_index('date').forecast).reindex(obs.index)
    reg_rows.append({'Task': task['label'], 'Model': 'SARIMA (time series)' + (' · one-step' if task['delta'] else ' · 7-yr ahead'),
                     **scores(obs[s.notna()], s[s.notna()])})
    P.to_parquet(f'{ART}/test_predictions_{key}.parquet', index=False)
pd.DataFrame(reg_rows).to_csv(f'{ART}/metrics_regional.csv', index=False)

metrics = pd.DataFrame(rows)
pers = metrics[metrics.Model == 'Persistence (last month)'].set_index('Task')['Test RMSE']
metrics['Skill vs persistence (%)'] = metrics.apply(
    lambda r: 100 * (1 - r['Test RMSE'] / pers[r.Task]) if r.Task in pers.index else np.nan, axis=1)
metrics.to_csv(f'{ART}/metrics.csv', index=False)

drv = metrics[metrics.Task == 'Drivers only']
best_ml = drv[drv.Family != 'Deep learning'].sort_values('Test R2', ascending=False).Model.iloc[0]
gap = inputs[(inputs.date >= GAP[0]) & (inputs.date <= GAP[1])].dropna(subset=FEATURES).copy()
gap['gwsa_pred'] = joblib.load(os.path.join(ART, 'models', f'{best_ml}.joblib')).predict(gap[FEATURES])
gap[['cell_id', 'date', 'gwsa_pred']].to_csv(f'{ART}/gap_fill.csv', index=False)

g.to_parquet(f'{ART}/groundwater.parquet', index=False)
inputs[['cell_id', 'date', 'year', 'month', 'rain_mm', 'pop_density', 'lat', 'lon']].to_parquet(f'{ART}/inputs.parquet', index=False)
trend.to_csv(f'{ART}/trend.csv', index=False)
best = {t['label']: metrics[metrics.Task == t['label']].sort_values('Test R2', ascending=False).Model.iloc[0]
        for t in TASKS.values()}
json.dump({'demo': bool(demo), 'best_model': best, 'best_ml_model': best_ml, 'n_cells': len(cells),
           'start': str(g.date.min().date()), 'end': str(g.date.max().date()),
           'trained_at': time.strftime('%Y-%m-%d %H:%M'), 'train_end': TRAIN_END, 'test_start': TEST_START,
           'tasks': [t['label'] for t in TASKS.values()]}, open(f'{ART}/meta.json', 'w'), indent=2)
log('All done.', best)
print(metrics.round(3).to_string(index=False))
