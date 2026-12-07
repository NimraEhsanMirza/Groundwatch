import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from core.ui import OBS, MAP_BG, ZONE_COLORS, graph
from core.load import header, table, task_picker

header('📍 Explore a location', 'Pick a grid box to see its groundwater history and how each model predicted it')
g, trend, preds, inputs, emb = (table('groundwater.parquet'), table('trend.csv'), None,
                                table('inputs.parquet'), table('embeddings.csv'))
t = trend.set_index('cell_id').join(emb.set_index('cell_id')[['zone']])
cells = list(t.sort_values('rate_cm_yr').index)
cell = st.selectbox('Grid box (sorted: fastest decline first)', cells,
                    format_func=lambda c: f"{c} — {t.loc[c, 'lat']:.2f}°N, {t.loc[c, 'lon']:.2f}°E "
                                          f"({t.loc[c, 'rate_cm_yr']:+.2f} cm/yr)")
gc = g[g.cell_id == cell].set_index('date')[['gwsa_cm']].asfreq('MS').interpolate(limit=2, limit_area='inside')
k = st.columns(4)
k[0].metric('Trend', f"{t.loc[cell, 'rate_cm_yr']:.2f} cm/yr")
k[1].metric('Latest anomaly', f'{gc.gwsa_cm.dropna().iloc[-1]:.1f} cm')
k[2].metric('People per km² (2020)', f"{t.loc[cell, 'pop_2020']:,.0f}")
k[3].metric('Zone (embeddings)', t.loc[cell, 'zone'])

label, key = task_picker()
preds = table(f'test_predictions_{key}.parquet')
models = [c for c in preds.columns if c not in ('cell_id', 'date', 'observed')]
show = st.multiselect('Overlay model predictions for the test years', models,
                      default=[m for m in (['Hybrid Trend + RF', 'Persistence (last month)'] if key == 'forecast' else ['Gradient Boosting', 'Linear Regression']) if m in models])
fig = go.Figure()
fig.add_scatter(x=gc.index, y=gc.gwsa_cm, name='Observed (GRACE)', line=dict(color=OBS, width=2))
s = gc.gwsa_cm.dropna(); x = (s.index - s.index[0]).days / 365.25
fig.add_scatter(x=s.index, y=np.polyval(np.polyfit(x, s.values, 1), x), name='Trend line',
                line=dict(color='grey', dash='dash'))
pc = preds[preds.cell_id == cell].set_index('date').sort_index()
for mname in show:
    fig.add_scatter(x=pc.index, y=pc[mname], name=mname, line=dict(width=2))
fig.add_vline(x='2018-06-01', line_dash='dot', line_color='grey')
fig.update_layout(height=420, yaxis_title='Groundwater anomaly (cm)', legend=dict(orientation='h', y=-0.2),
                  margin=dict(t=20))
st.plotly_chart(fig, width='stretch')

rc = inputs[inputs.cell_id == cell].groupby('year').rain_mm.sum()
st.plotly_chart(px.bar(x=rc.index, y=rc.values, labels={'x': '', 'y': 'mm'}, title='Yearly rainfall (CHIRPS)',
                       height=280).update_layout(margin=dict(t=40)), width='stretch')
