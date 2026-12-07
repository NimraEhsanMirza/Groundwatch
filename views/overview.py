import plotly.graph_objects as go
import streamlit as st
from core.load import meta, table
from core.ui import hero, cards, graph, OBS

m, g, trend, metrics, gap = meta(), table('groundwater.parquet'), table('trend.csv'), table('metrics.csv'), table('gap_fill.csv')
yrs = (g.date.max() - g.date.min()).days / 365.25
fm = metrics[metrics.Task == 'Next-month forecast'].dropna(subset=['Skill vs persistence (%)'])
best = fm.sort_values('Skill vs persistence (%)', ascending=False).iloc[0]

hero('Satellite gravity × Machine learning' + (' · practice data' if m['demo'] else ''),
     'Watching Punjab\'s groundwater<br>disappear — from space.',
     'GroundWatch turns tiny changes in Earth\'s gravity, measured by NASA\'s GRACE satellites, into a map of '
     'groundwater loss, then uses machine learning, deep learning and time-series models to explain and predict it.')

c = st.columns(4)
c[0].metric('Avg decline · cm/yr', f'{trend.rate_cm_yr.mean():.2f}')
c[1].metric('Water lost per year', f'{-trend.km3_yr.sum():.2f} km³', help='1 km³ = 1 trillion litres')
c[2].metric(f'Total lost since {g.date.min().year}', f'{-trend.km3_yr.sum() * yrs:.0f} km³')
c[3].metric('Best forecast · skill', f'{best["Skill vs persistence (%)"]:+.0f}%', best.Model, delta_color='off',
            help='How much smaller its error is than simply repeating last month (persistence).')

st.write('')
b = st.columns(4)
b[0].page_link('views/map.py', label='Open the decline map', icon='🗺️', width='stretch')
b[1].page_link('views/models.py', label='Compare 9 models', icon='🏆', width='stretch')
b[2].page_link('views/deep.py', label='Deep learning & embeddings', icon='🧠', width='stretch')
b[3].page_link('views/whatif.py', label='Try the what-if tool', icon='🔮', width='stretch')

st.markdown('### Groundwater over two decades')
reg = g.groupby('date')[['twsa_cm', 'sma_cm', 'gwsa_cm']].mean().asfreq('MS').interpolate(limit=2, limit_area='inside')
gp = gap.groupby('date').gwsa_pred.mean()
fig = go.Figure()
fig.add_scatter(x=reg.index, y=reg.twsa_cm, name='Total water (GRACE)', line=dict(width=1, color='#60a5fa'))
fig.add_scatter(x=reg.index, y=reg.sma_cm, name='Soil moisture (FLDAS)', line=dict(width=1, color='#fbbf24'))
fig.add_scatter(x=reg.index, y=reg.gwsa_cm, name='Groundwater', line=dict(width=3, color='#22d3ee'),
                fill='tozeroy', fillcolor='rgba(34,211,238,0.08)')
fig.add_scatter(x=gp.index, y=gp.values, name=f'AI gap-fill ({m["best_ml_model"]})',
                line=dict(width=3, color='#f472b6', dash='dot'))
fig.add_vrect(x0='2017-07-01', x1='2018-05-31', fillcolor='#a78bfa', opacity=0.12, line_width=0,
              annotation_text='satellite gap', annotation_position='top left', annotation_font_color='#c4b5fd')
fig.update_layout(yaxis_title='cm of water (vs 2004–09 average)', height=430,
                  legend=dict(orientation='h', y=-0.15), margin=dict(t=20))
st.plotly_chart(fig, width='stretch')

st.markdown('### How it works')
cards([
    {'n': 'STEP 01', 'title': 'Measure from space', 'text': 'GRACE twin satellites sense gravity changes caused by water gained or lost underground.', 'tags': ['GRACE/GRACE-FO']},
    {'n': 'STEP 02', 'title': 'Isolate groundwater', 'text': 'Subtract soil moisture and snow: GWSA = TWSA − SM − SWE.', 'tags': ['FLDAS']},
    {'n': 'STEP 03', 'title': 'Learn the drivers', 'text': 'Rainfall history and population feed 9 models, from SVM to LSTM with embeddings.', 'tags': ['CHIRPS', 'WorldPop']},
    {'n': 'STEP 04', 'title': 'Predict & explain', 'text': 'Decline maps, groundwater zones, gap filling, forecasts to 2027 and what-if scenarios.', 'tags': ['Outputs']},
], cols=4)

st.markdown('### The model line-up')
cards([
    {'title': '📏 Baselines', 'text': 'Persistence (same as last month) and Linear Regression: what every model must beat.'},
    {'title': '🌲 Machine learning', 'text': 'SVM (RBF kernel), Decision Tree, Random Forest, Gradient Boosting.'},
    {'title': '🧩 Hybrid', 'text': 'Linear trend + Random Forest on what is left over.'},
    {'title': '🧠 Deep learning', 'text': 'LSTM over 12-month sequences, with learned location embeddings.'},
    {'title': '📈 Time series', 'text': 'SARIMA with seasonality and drift, forecasting to 2027.'},
], cols=5)

st.markdown('### System architecture')
graph('''
  grace [label="GRACE / GRACE-FO\\nsatellite gravity", color="#60a5fa"];
  fldas [label="FLDAS\\nsoil moisture + snow", color="#60a5fa"];
  rain  [label="CHIRPS\\nrainfall", color="#60a5fa"];
  pop   [label="WorldPop\\npopulation", color="#60a5fa"];
  gwsa  [label="Groundwater anomaly\\nGWSA = TWSA − SM − SWE", color="#22d3ee", fillcolor="#0e2a3a"];
  feat  [label="Feature engineering\\nlags · sums · drought index\\npopulation · season · trend", color="#fbbf24"];
  ml    [label="Machine learning\\nLinear · SVM · Tree · RF · GB · Hybrid", color="#a78bfa", fillcolor="#1e1838"];
  dl    [label="Deep learning\\nLSTM + embeddings", color="#f472b6", fillcolor="#2a1630"];
  ts    [label="Time series\\nSARIMA", color="#34d399", fillcolor="#0f2a24"];
  out   [label="Maps · zones · forecasts\\ngap filling · what-if"];
  grace -> gwsa; fldas -> gwsa; rain -> feat; pop -> feat;
  gwsa -> ml [label=" target"]; feat -> ml; gwsa -> dl; feat -> dl; gwsa -> ts; ml -> out; dl -> out; ts -> out;
''')
