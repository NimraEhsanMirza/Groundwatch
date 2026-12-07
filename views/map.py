import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from core.ui import OBS, MAP_BG, ZONE_COLORS, graph
from core.load import header, table

header('🗺️ Groundwater decline map', 'Linear trend of groundwater anomaly in each 0.5° grid box (red = falling)')
trend, emb = table('trend.csv'), table('embeddings.csv')
TOWNS = pd.DataFrame({'name': ['Lahore', 'Faisalabad', 'Multan', 'Rawalpindi', 'Bahawalpur', 'Sargodha'],
                      'lon': [74.35, 73.08, 71.47, 73.05, 71.68, 72.67],
                      'lat': [31.55, 31.42, 30.20, 33.60, 29.40, 32.08]})

layer = st.radio('Show', ['Decline rate (cm/yr)', 'Population density (2020)', 'Groundwater zones (from embeddings)'],
                 horizontal=True)
d = trend.merge(emb[['cell_id', 'zone']], on='cell_id')
hover = {'cell_id': True, 'rate_cm_yr': ':.2f', 'km3_yr': ':.3f', 'pop_2020': ':.0f', 'zone': True}
labels = {'rate_cm_yr': 'cm/yr', 'km3_yr': 'km³/yr', 'pop_2020': 'people/km²', 'lon': 'Longitude (°E)',
          'lat': 'Latitude (°N)'}
if layer.startswith('Decline'):
    lim = float(d.rate_cm_yr.abs().max())
    fig = px.scatter(d, x='lon', y='lat', color='rate_cm_yr', color_continuous_scale='RdBu', range_color=(-lim, lim),
                     hover_data=hover, labels=labels)
elif layer.startswith('Population'):
    fig = px.scatter(d, x='lon', y='lat', color='pop_2020', color_continuous_scale='Viridis', hover_data=hover,
                     labels=labels)
else:
    fig = px.scatter(d.sort_values('zone'), x='lon', y='lat', color='zone', hover_data=hover, labels=labels,
                     color_discrete_sequence=ZONE_COLORS)
fig.update_traces(marker=dict(symbol='square', size=30, line=dict(width=1.5, color='#0a1020')))
fig.add_scatter(x=TOWNS.lon, y=TOWNS.lat, text=TOWNS.name, mode='markers+text', textposition='top center',
                marker=dict(size=7, color=OBS), textfont=dict(color='#f8fafc', size=12), showlegend=False, hoverinfo='text')
fig.update_xaxes(range=[d.lon.min() - 0.8, d.lon.max() + 0.8])
fig.update_yaxes(range=[d.lat.min() - 0.6, d.lat.max() + 0.6])
fig.update_layout(height=620, plot_bgcolor=MAP_BG, margin=dict(l=10, r=10, t=10, b=50))
st.plotly_chart(fig, width='stretch')

c1, c2 = st.columns(2)
with c1:
    st.markdown('**Fastest-declining grid boxes**')
    st.dataframe(d.nsmallest(8, 'rate_cm_yr')[['cell_id', 'lat', 'lon', 'rate_cm_yr', 'pop_2020', 'zone']]
                 .rename(columns={'rate_cm_yr': 'cm/yr', 'pop_2020': 'people/km²'}).round(2), hide_index=True)
with c2:
    st.markdown('**Does population explain decline?**')
    f2 = px.scatter(d, x='pop_2020', y='rate_cm_yr', color='zone',
                    labels={'pop_2020': 'People per km² (2020)', 'rate_cm_yr': 'Trend (cm/yr)'}, height=330,
                    color_discrete_sequence=ZONE_COLORS,
                    category_orders={'zone': sorted(d.zone.unique())})
    st.plotly_chart(f2, width='stretch')
    st.caption(f'Correlation between population and trend: **{d.pop_2020.corr(d.rate_cm_yr):.2f}** '
               '(negative = more people, faster decline).')
