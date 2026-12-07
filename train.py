"""
GroundWatch — training script.
Trains every model and writes the results to  artifacts/  for the app to show.

  Machine learning : Linear Regression, SVM (SVR), Decision Tree, Random Forest, Gradient Boosting, Hybrid
  Deep learning    : LSTM  and  LSTM + location embeddings  (PyTorch)
  Time series      : SARIMA forecast of the regional groundwater anomaly (statsmodels)

Run:  python train.py
Real data: put grace_monthly.csv, rain_monthly.csv, population.csv in  data/  first.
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
from core.pipeline import (SEED, FEATURES, SEQ_FEATURES, TARGET, TRAIN_END, TEST_START, GAP,
                           load_raw, process, TrendPlusRF)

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
train, test = df[df.date < TRAIN_END], df[df.date >= TEST_START]
log(f'{len(cells)} grid cells | train rows {len(train)} | test rows {len(test)}')

# ================================================================== 2. machine-learning models
def scaled(model):          # scale inputs AND target (needed by SVM)
    return TransformedTargetRegressor(make_pipeline(StandardScaler(), model), transformer=StandardScaler())

ML = {
    'Linear Regression': ('Baseline', lambda: scaled(LinearRegression())),
    'SVM (RBF kernel)':  ('Machine learning', lambda: scaled(SVR(kernel='rbf', C=3.0, epsilon=0.05, gamma='scale'))),
    'Decision Tree':     ('Machine learning', lambda: DecisionTreeRegressor(max_depth=10, min_samples_leaf=10, random_state=SEED)),
    'Random Forest':     ('Machine learning', lambda: RandomForestRegressor(n_estimators=60, min_samples_leaf=8, n_jobs=-1, random_state=SEED)),
    'Gradient Boosting': ('Machine learning', lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=SEED)),
    'Hybrid Trend + RF': ('Hybrid', lambda: TrendPlusRF()),
}
rows, preds = [], test[['cell_id', 'date', TARGET]].rename(columns={TARGET: 'observed'}).reset_index(drop=True)
for name, (family, make) in ML.items():
    t = time.time()
    m = make().fit(train[FEATURES], train[TARGET])
    p_tr, p_te = m.predict(train[FEATURES]), m.predict(test[FEATURES])
    preds[name] = p_te
    rows.append({'Model': name, 'Family': family, 'Train R2': r2_score(train[TARGET], p_tr),
                 **{f'Test {k}': v for k, v in scores(test[TARGET], p_te).items()}, 'Fit time (s)': time.time() - t})
    joblib.dump(make().fit(df[FEATURES], df[TARGET]), os.path.join(ART, 'models', f'{name}.joblib'), compress=9)
    log(f'{name:20s} test R2 = {rows[-1]["Test R2"]:.3f}')

imp = permutation_importance(joblib.load(os.path.join(ART, 'models', 'Random Forest.joblib')),
                             test[FEATURES], test[TARGET], n_repeats=3, random_state=SEED, n_jobs=-1)
pd.DataFrame({'feature': FEATURES, 'importance': imp.importances_mean}).to_csv(f'{ART}/importance.csv', index=False)

# ================================================================== 3. deep learning (LSTM + embeddings)
cell_ids = list(cells.index); cidx = {c: i for i, c in enumerate(cell_ids)}
months = pd.date_range(inputs.date.min(), inputs.date.max(), freq='MS'); midx = {d: i for i, d in enumerate(months)}
stats = inputs[inputs.date < TRAIN_END][SEQ_FEATURES].agg(['mean', 'std'])
cube = np.zeros((len(cell_ids), len(months), len(SEQ_FEATURES)), dtype=np.float32)
for j, f in enumerate(SEQ_FEATURES):
    piv = inputs.pivot(index='cell_id', columns='date', values=f).reindex(index=cell_ids, columns=months)
    cube[:, :, j] = ((piv - stats.loc['mean', f]) / stats.loc['std', f]).fillna(0).values
WIN = 12
y_mu, y_sd = train[TARGET].mean(), train[TARGET].std()

def tensors(d):
    c = d.cell_id.map(cidx).values; m = d.date.map(midx).values
    keep = m >= WIN - 1
    c, m = c[keep], m[keep]
    X = np.stack([cube[ci, mi - WIN + 1: mi + 1] for ci, mi in zip(c, m)])
    y = ((d[TARGET].values[keep] - y_mu) / y_sd).astype(np.float32)
    return torch.tensor(X), torch.tensor(c), torch.tensor(y), keep

class GroundwaterLSTM(nn.Module):
    """12-month input sequence -> 2-layer LSTM -> groundwater anomaly.
    With use_emb=True every grid cell also gets a learned 8-number 'embedding' vector
    that describes its local character (aquifer, irrigation, soil) the inputs don't show."""
    def __init__(self, n_feat, n_cells, emb_dim=8, hidden=64, use_emb=True):
        super().__init__()
        self.use_emb = use_emb
        self.emb = nn.Embedding(n_cells, emb_dim) if use_emb else None
        self.lstm = nn.LSTM(n_feat + (emb_dim if use_emb else 0), hidden, num_layers=2,
                            batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x, cell):
        if self.use_emb:
            x = torch.cat([x, self.emb(cell).unsqueeze(1).expand(-1, x.size(1), -1)], dim=-1)
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)

def train_lstm(use_emb, epochs=60):
    torch.manual_seed(SEED)
    tr, va = train[train.date < '2015-07-01'], train[train.date >= '2015-07-01']   # validation = last 2 years
    Xtr, Ctr, Ytr, _ = tensors(tr); Xva, Cva, Yva, _ = tensors(va)
    model = GroundwaterLSTM(len(SEQ_FEATURES), len(cell_ids), use_emb=use_emb)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-5)
    best, best_state, hist, patience = 1e9, None, [], 0
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Ytr)); tot = 0
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            opt.zero_grad(); loss = nn.functional.mse_loss(model(Xtr[b], Ctr[b]), Ytr[b])
            loss.backward(); opt.step(); tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            vl = nn.functional.mse_loss(model(Xva, Cva), Yva).item()
        hist.append({'epoch': ep + 1, 'train_loss': tot / len(Ytr), 'val_loss': vl})
        if vl < best: best, best_state, patience = vl, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else: patience += 1
        if patience >= 12: break
    model.load_state_dict(best_state); model.eval()
    return model, pd.DataFrame(hist)

def lstm_predict(model, d):
    X, C, _, keep = tensors(d)
    with torch.no_grad():
        p = model(X, C).numpy() * y_sd + y_mu
    out = np.full(len(d), np.nan); out[keep] = p
    return out

histories = {}
for name, use_emb in [('LSTM (no embeddings)', False), ('LSTM + embeddings', True)]:
    model, hist = train_lstm(use_emb)
    p_tr, p_te = lstm_predict(model, train), lstm_predict(model, test)
    ok = ~np.isnan(p_tr)
    preds[name] = p_te
    rows.append({'Model': name, 'Family': 'Deep learning', 'Train R2': r2_score(train[TARGET][ok], p_tr[ok]),
                 **{f'Test {k}': v for k, v in scores(test[TARGET], p_te).items()}, 'Fit time (s)': np.nan})
    hist['model'] = name; histories[name] = hist
    torch.save(model.state_dict(), os.path.join(ART, 'models', f'{name}.pt'))
    log(f'{name:20s} test R2 = {rows[-1]["Test R2"]:.3f}  ({len(hist)} epochs)')
    if use_emb: emb_model = model
pd.concat(histories.values()).to_csv(f'{ART}/lstm_history.csv', index=False)

# embeddings -> PCA (2-D picture) + K-means (groundwater zones)
E = emb_model.emb.weight.detach().numpy()
emb = pd.DataFrame(E, columns=[f'e{i + 1}' for i in range(E.shape[1])], index=cell_ids)
emb[['pca1', 'pca2']] = PCA(2, random_state=SEED).fit_transform(E)
emb['zone'] = KMeans(4, n_init=10, random_state=SEED).fit_predict(E)
emb = emb.join(trend.set_index('cell_id')[['lat', 'lon', 'rate_cm_yr', 'pop_2020']])
order = emb.groupby('zone').rate_cm_yr.mean().sort_values().index        # zone 1 = fastest decline
emb['zone'] = emb.zone.map({z: f'Zone {i + 1}' for i, z in enumerate(order)})
emb.rename_axis('cell_id').reset_index().to_csv(f'{ART}/embeddings.csv', index=False)

# ================================================================== 4. time series (SARIMA)
regional = g.groupby('date').gwsa_cm.mean().asfreq('MS')
def sarima(series):
    return SARIMAX(series, order=(1, 1, 1), seasonal_order=(1, 0, 1, 12), trend='t',
                   enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
fit_tr = sarima(regional[regional.index < TRAIN_END])
fc = fit_tr.get_forecast(steps=len(regional[regional.index >= TRAIN_END]))
sar_test = pd.DataFrame({'date': fc.predicted_mean.index, 'forecast': fc.predicted_mean.values,
                         'lower': fc.conf_int().iloc[:, 0].values, 'upper': fc.conf_int().iloc[:, 1].values})
sar_test['observed'] = regional.reindex(sar_test.date).values
sar_test.to_csv(f'{ART}/sarima_test.csv', index=False)
fit_all = sarima(regional)
horizon = pd.date_range(regional.index[-1], '2027-12-01', freq='MS')[1:]
fc2 = fit_all.get_forecast(steps=len(horizon))
pd.DataFrame({'date': horizon, 'forecast': fc2.predicted_mean.values, 'lower': fc2.conf_int().iloc[:, 0].values,
              'upper': fc2.conf_int().iloc[:, 1].values}).to_csv(f'{ART}/sarima_future.csv', index=False)
log('SARIMA done')

# ================================================================== 5. regional-scale comparison (all incl. SARIMA)
reg_obs = preds.groupby('date')['observed'].mean()
reg_rows = []
for name in [c for c in preds.columns if c not in ('cell_id', 'date', 'observed')]:
    rp = preds.groupby('date')[name].mean()
    reg_rows.append({'Model': name, **scores(reg_obs, rp.loc[reg_obs.index])})
st_ = sar_test.dropna(subset=['observed']).set_index('date')
st_ = st_.loc[st_.index.isin(reg_obs.index)]
reg_rows.append({'Model': 'SARIMA (time series)', **scores(st_.observed, st_.forecast)})
pd.DataFrame(reg_rows).to_csv(f'{ART}/metrics_regional.csv', index=False)

metrics = pd.DataFrame(rows)
metrics.to_csv(f'{ART}/metrics.csv', index=False)
preds.to_parquet(f'{ART}/test_predictions.parquet', index=False)

# ================================================================== 6. gap filling + save tables
best_ml = metrics[metrics.Family != 'Deep learning'].sort_values('Test R2', ascending=False).Model.iloc[0]
gap = inputs[(inputs.date >= GAP[0]) & (inputs.date <= GAP[1])].dropna(subset=FEATURES).copy()
gap['gwsa_pred'] = joblib.load(os.path.join(ART, 'models', f'{best_ml}.joblib')).predict(gap[FEATURES])
gap[['cell_id', 'date', 'gwsa_pred']].to_csv(f'{ART}/gap_fill.csv', index=False)

g.to_parquet(f'{ART}/groundwater.parquet', index=False)
inputs[['cell_id', 'date', 'year', 'month', 'rain_mm', 'pop_density', 'lat', 'lon']].to_parquet(
    f'{ART}/inputs.parquet', index=False)
trend.to_csv(f'{ART}/trend.csv', index=False)
best = metrics.sort_values('Test R2', ascending=False).Model.iloc[0]
json.dump({'demo': bool(demo), 'best_model': best, 'best_ml_model': best_ml, 'n_cells': len(cells),
           'start': str(g.date.min().date()), 'end': str(g.date.max().date()),
           'trained_at': time.strftime('%Y-%m-%d %H:%M'), 'train_end': TRAIN_END, 'test_start': TEST_START},
          open(f'{ART}/meta.json', 'w'), indent=2)
log('All done. Best model:', best)
print(metrics.round(3).to_string(index=False))
