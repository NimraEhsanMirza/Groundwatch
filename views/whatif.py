import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from core.load import header, table, model, ml_model_names, meta
from core.pipeline import FEATURES, scenario_features

header('🔮 What-if predictor', 'Change rainfall or population and see the predicted groundwater anomaly')
inputs, trend, metrics = table('inputs.parquet'), table('trend.csv'), table('metrics.csv')
t = trend.set_index('cell_id')
names = ml_model_names()
default = meta()['best_ml_model']

c1, c2 = st.columns([1, 1.4])
with c1:
    mname = st.selectbox('Model', names, index=names.index(default) if default in names else 0,
                         help='Machine-learning models (trained on all data). '
                              'Deep-learning results are on the Deep learning page.')
    cells = list(t.sort_values('rate_cm_yr').index)
    cell = st.selectbox('Grid box', cells, format_func=lambda c: f"{c} — {t.loc[c, 'lat']:.2f}°N, {t.loc[c, 'lon']:.2f}°E")
    months = pd.date_range('2005-01-01', inputs.date.max(), freq='MS')
    date = st.select_slider('Month', options=list(months), value=months[-1], format_func=lambda d: d.strftime('%b %Y'))
    rain = st.slider('Rainfall change over the previous 2 years (%)', -60, 60, -20, 5)
    popc = st.slider('Population change (%)', -30, 100, 20, 5)

m = model(mname)
base = scenario_features(inputs, cell, date)
scen = scenario_features(inputs, cell, date, rain, popc)
y0, y1 = m.predict(base[FEATURES])[0], m.predict(scen[FEATURES])[0]
with c2:
    a, b = st.columns(2)
    a.metric('Normal conditions', f'{y0:.1f} cm')
    b.metric('Your scenario', f'{y1:.1f} cm', f'{y1 - y0:+.1f} cm' if abs(y1 - y0) >= 0.05 else None)
    f = go.Figure(go.Bar(x=['Normal', 'Scenario'], y=[y0, y1], text=[f'{y0:.1f}', f'{y1:.1f}'], textposition='outside',
                         marker_color=['#60a5fa', '#fb7185' if y1 < y0 else '#34d399']))
    f.update_layout(yaxis_title='Groundwater anomaly (cm)', height=320, margin=dict(t=20))
    st.plotly_chart(f, width='stretch')

st.subheader('Sensitivity: how much does each driver matter at this place?')
rows = []
for r in range(-60, 61, 10):
    rows.append({'change': r, 'driver': 'Rainfall', 'gwsa': m.predict(scenario_features(inputs, cell, date, r, 0)[FEATURES])[0]})
for p in range(-30, 101, 10):
    rows.append({'change': p, 'driver': 'Population', 'gwsa': m.predict(scenario_features(inputs, cell, date, 0, p)[FEATURES])[0]})
s = pd.DataFrame(rows)
f = go.Figure()
for drv, col in [('Rainfall', '#22d3ee'), ('Population', '#f472b6')]:
    d = s[s.driver == drv]
    f.add_scatter(x=d.change, y=d.gwsa, name=drv, mode='lines+markers', line=dict(color=col, width=2.5))
f.update_layout(xaxis_title='Change (%)', yaxis_title='Predicted groundwater anomaly (cm)', height=360,
                legend=dict(orientation='h', y=-0.25))
st.plotly_chart(f, width='stretch')
st.caption('Tree models (Decision Tree, Random Forest, Boosting) give step-shaped lines and cannot go beyond values '
           'seen in training; Linear and SVM give smooth lines. Comparing them here is a good discussion point.')
