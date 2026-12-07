"""
Shared data pipeline: practice data, GRACE groundwater extraction, feature engineering.
Used by both train.py (training) and the Streamlit app (what-if predictions).
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
FEATURES = ['rain_mm', 'rain_lag1', 'rain_lag2', 'rain_lag3', 'rain_sum3', 'rain_sum6',
            'rain_sum12', 'rain_sum24', 'rain_anom12', 'pop_density', 'log_pop',
            'month_sin', 'month_cos', 't_years', 'lat', 'lon']
SEQ_FEATURES = ['rain_mm', 'rain_sum3', 'rain_sum12', 'rain_anom12', 'log_pop',
                'month_sin', 'month_cos', 't_years']
LAG_FEATURES = ['gwsa_lag1', 'gwsa_lag2', 'gwsa_lag3', 'gwsa_lag12']
FC_FEATURES = FEATURES + LAG_FEATURES          # next-month forecast task
TARGET = 'gwsa_cm'
TRAIN_END = '2017-07-01'     # GRACE mission  -> training
TEST_START = '2018-06-01'    # GRACE-FO       -> testing
GAP = ('2017-07-01', '2018-05-01')


# ------------------------------------------------------------------ practice data
def make_demo_data():
    """Simulated data with exactly the columns of the Earth Engine exports."""
    rng = np.random.default_rng(SEED)
    cells = []
    for lon in np.arange(69.75, 75.5, 0.5):
        for lat in np.arange(28.25, 34.0, 0.5):
            if lat - 28 < 1.1 * (lon - 69.3) and lat < 31.7 + 0.75 * (lon - 70) and lat > 27.9 + 0.15 * (lon - 69.5):
                cells.append((f'c{len(cells):03d}', lon, lat))
    cells = pd.DataFrame(cells, columns=['cell_id', 'lon', 'lat'])
    n = len(cells)
    wet = (cells.lat - 28) / 6 * 0.6 + (cells.lon - 69.5) / 6 * 0.4
    cities = [(74.35, 31.55, 1), (73.08, 31.42, .6), (71.47, 30.2, .5), (73.05, 33.6, .5)]
    urban = sum(w * np.exp(-((cells.lon - x) ** 2 + (cells.lat - y) ** 2) / 0.5) for x, y, w in cities)
    pop0 = 150 + 900 * urban + 250 * wet + rng.normal(0, 30, n)
    clim = np.array([20, 25, 30, 18, 15, 35, 140, 130, 55, 8, 5, 12]) / 50
    rows = []
    for y in range(2001, 2025):
        yf = rng.lognormal(0, 0.3)
        if y in (2010, 2022): yf *= 1.9
        if y in (2002, 2018): yf *= 0.55
        for m in range(1, 13):
            r = clim[m - 1] * (20 + 80 * wet) * yf * rng.lognormal(0, 0.35, n)
            rows.append(pd.DataFrame({'cell_id': cells.cell_id, 'year': y, 'month': m, 'rain_mm': r.round(2)}))
    rain = pd.concat(rows, ignore_index=True)
    pop = pd.concat([pd.DataFrame({'cell_id': cells.cell_id, 'year': y,
                                   'pop_density': (pop0 * 1.022 ** (y - 2000)).round(2)}) for y in range(2000, 2021)])
    dates = pd.date_range('2002-04-01', '2024-09-01', freq='MS')
    dates = dates[~((dates >= GAP[0]) & (dates <= GAP[1]))]
    dates = dates[rng.random(len(dates)) > 0.07]
    rr = rain.copy(); rr['date'] = pd.to_datetime(rr[['year', 'month']].assign(day=1))
    rr = rr.pivot(index='date', columns='cell_id', values='rain_mm')[cells.cell_id]
    sum3 = rr.rolling(3).sum().shift(1).bfill()
    sum12 = rr.rolling(12).sum().bfill()
    anom12 = sum12 - sum12.mean()
    popn = (pop0 - pop0.min()) / (pop0.max() - pop0.min())
    # hidden local factor the inputs do not show: canal-irrigated areas get extra recharge
    canal = rng.random(n) < 0.35
    rate = -(0.5 + 1.8 * popn.values) + np.where(canal, 0.9, 0.0)
    out = []
    for d in dates:
        t = (d.year + (d.month - 1) / 12) - 2007
        accel = 1.25 if d.year > 2008 else 1.0
        gw = rate * t * accel + 0.012 * sum3.loc[d].values + 0.006 * anom12.loc[d].values \
             + 2.5 * np.sin(2 * np.pi * (d.month - 9) / 12) + rng.normal(0, 1.2, n)
        sm_mm = 450 + 0.25 * sum3.loc[d].values + rng.normal(0, 8, n)
        swe = np.clip(np.where(d.month in (12, 1, 2), 8 * (cells.lat.values - 32), 0), 0, None)
        out.append(pd.DataFrame({'cell_id': cells.cell_id, 'lon': cells.lon, 'lat': cells.lat,
                                 'year': d.year, 'month': d.month, 'gw': gw, 'sm_mm': sm_mm, 'SWE_inst': swe}))
    g = pd.concat(out, ignore_index=True)
    base = g[g.year.between(2004, 2009)].groupby('cell_id')[['sm_mm', 'SWE_inst', 'gw']].mean()
    g = g.join(base, on='cell_id', rsuffix='_b')
    g['lwe_thickness'] = (g.gw - g.gw_b) + (g.sm_mm - g.sm_mm_b) / 10 + (g.SWE_inst - g.SWE_inst_b) / 10
    for col in ['SoilMoi00_10cm_tavg', 'SoilMoi10_40cm_tavg', 'SoilMoi40_100cm_tavg', 'SoilMoi100_200cm_tavg']:
        g[col] = g.sm_mm / 2000
    g = g[['cell_id', 'lon', 'lat', 'year', 'month', 'lwe_thickness', 'SoilMoi00_10cm_tavg',
           'SoilMoi10_40cm_tavg', 'SoilMoi40_100cm_tavg', 'SoilMoi100_200cm_tavg', 'SWE_inst']]
    return g, rain, pop


def load_raw(data_dir):
    files = [os.path.join(data_dir, f) for f in ('grace_monthly.csv', 'rain_monthly.csv', 'population.csv')]
    if all(os.path.exists(f) for f in files):
        return (*[pd.read_csv(f) for f in files], False)
    return (*make_demo_data(), True)


# ------------------------------------------------------------------ features
def rain_features(r):
    r = r.sort_values(['cell_id', 'date']).copy()
    grp = r.groupby('cell_id').rain_mm
    for k in (1, 2, 3):
        r[f'rain_lag{k}'] = grp.shift(k)
    for w in (3, 6, 12, 24):
        r[f'rain_sum{w}'] = grp.transform(lambda s: s.rolling(w).sum())
    r['rain_anom12'] = r.rain_sum12 - r.groupby('cell_id').rain_sum12.transform('mean')
    return r


def calendar_features(d):
    d['log_pop'] = np.log1p(d.pop_density)
    d['month_sin'] = np.sin(2 * np.pi * d.month / 12)
    d['month_cos'] = np.cos(2 * np.pi * d.month / 12)
    d['t_years'] = (d.date - pd.Timestamp('2002-01-01')).dt.days / 365.25
    return d


def process(grace, rain, pop):
    """Returns g (groundwater per cell-month), inputs (all months, all features), cells, df (model table), trend."""
    # GWSA = TWSA - soil moisture anomaly - snow anomaly
    g = grace.groupby(['cell_id', 'year', 'month'], as_index=False).mean(numeric_only=True)
    g['date'] = pd.to_datetime(g[['year', 'month']].assign(day=1))
    layers = {'SoilMoi00_10cm_tavg': 100, 'SoilMoi10_40cm_tavg': 300,
              'SoilMoi40_100cm_tavg': 600, 'SoilMoi100_200cm_tavg': 1000}
    g['sm_cm'] = sum(g[c] * mm for c, mm in layers.items()) / 10
    g['swe_cm'] = g['SWE_inst'] / 10
    g['twsa_cm'] = g['lwe_thickness']
    base = g[g.year.between(2004, 2009)].groupby('cell_id')[['sm_cm', 'swe_cm']].mean()
    g = g.join(base, on='cell_id', rsuffix='_base')
    g['sma_cm'] = g.sm_cm - g.sm_cm_base
    g['gwsa_cm'] = g.twsa_cm - g.sma_cm - (g.swe_cm - g.swe_cm_base)
    g = g.dropna(subset=['gwsa_cm'])
    cells = g.groupby('cell_id')[['lon', 'lat']].first()
    g = g[['cell_id', 'date', 'year', 'month', 'twsa_cm', 'sma_cm', 'gwsa_cm']].join(cells, on='cell_id')

    # inputs for every month (rain + population + calendar)
    r = rain.copy()
    r['date'] = pd.to_datetime(r[['year', 'month']].assign(day=1))
    r = rain_features(r)
    p = pop.pivot(index='year', columns='cell_id', values='pop_density')
    growth = (p.loc[2020] / p.loc[2015]) ** (1 / 5)
    for y in range(int(p.index.max()) + 1, 2031):
        p.loc[y] = p.loc[y - 1] * growth
    p = p.stack().rename('pop_density').reset_index()
    inputs = r.merge(p, on=['cell_id', 'year'], how='left').join(cells, on='cell_id', how='inner')
    inputs = calendar_features(inputs)

    df = g[['cell_id', 'date', TARGET]].merge(inputs, on=['cell_id', 'date'], how='left')
    df = df.dropna(subset=FEATURES + [TARGET]).reset_index(drop=True)

    def slope(s):
        t = (s.index - s.index[0]).days / 365.25
        return np.polyfit(t, s.values, 1)[0]
    trend = g.set_index('date').groupby('cell_id').gwsa_cm.apply(slope).rename('rate_cm_yr').to_frame().join(cells)
    trend['area_km2'] = (0.5 * 111.32) ** 2 * np.cos(np.radians(trend.lat))
    trend['km3_yr'] = trend.rate_cm_yr * trend.area_km2 * 1e-5
    trend['pop_2020'] = p[p.year == 2020].set_index('cell_id').pop_density
    return g, inputs, cells, df, trend.reset_index()


def add_gwsa_lags(g, df):
    """Past groundwater for each cell: value 1, 2, 3 and 12 months earlier.
    Missing GRACE months are bridged by carrying the last value forward for at most 2 months."""
    piv = g.pivot(index='date', columns='cell_id', values=TARGET).asfreq('MS').ffill(limit=2)
    lags = pd.concat([piv.shift(k).stack().rename(f'gwsa_lag{k}') for k in (1, 2, 3, 12)], axis=1)
    out = df.merge(lags.reset_index(), on=['cell_id', 'date'], how='left')
    return out.dropna(subset=LAG_FEATURES).reset_index(drop=True)


# ------------------------------------------------------------------ custom model
class TrendPlusRF:
    """Hybrid: linear model for the long-term decline + Random Forest for rainfall/seasonal ups and downs."""
    trend_cols = ['t_years', 'log_pop', 'lat', 'lon', 't_x_pop']
    rf_cols = [c for c in FEATURES if c not in ('t_years', 'pop_density', 'log_pop')]

    def fit(self, X, y):
        X = X.assign(t_x_pop=X.t_years * X.log_pop)
        self.trend = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X[self.trend_cols], y)
        self.rf = RandomForestRegressor(n_estimators=60, min_samples_leaf=8, n_jobs=-1, random_state=SEED)
        self.rf.fit(X[self.rf_cols], y - self.trend.predict(X[self.trend_cols]))
        return self

    def predict(self, X):
        X = X.assign(t_x_pop=X.t_years * X.log_pop)
        return self.trend.predict(X[self.trend_cols]) + self.rf.predict(X[self.rf_cols])


# ------------------------------------------------------------------ what-if helper
def scenario_features(inputs, cell, date, rain_change=0, pop_change=0):
    """Feature row for one cell & month with rainfall (previous 24 months) and population changed by %."""
    rc = inputs[inputs.cell_id == cell][['cell_id', 'date', 'year', 'month', 'rain_mm', 'pop_density',
                                         'lat', 'lon']].copy()
    long_term = rain_features(rc[['cell_id', 'date', 'rain_mm']]).rain_sum12.mean()
    rc.loc[rc.date > date - pd.DateOffset(months=24), 'rain_mm'] *= (1 + rain_change / 100)
    rc = rain_features(rc)
    rc['rain_anom12'] = rc.rain_sum12 - long_term
    row = rc[rc.date == date].copy()
    row['pop_density'] = row.pop_density * (1 + pop_change / 100)
    return calendar_features(row)
