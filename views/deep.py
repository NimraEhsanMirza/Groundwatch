import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from core.ui import OBS, MAP_BG, ZONE_COLORS, graph
from core.load import header, table, task_picker
import pandas as pd

header('🧠 Deep learning & embeddings', 'An LSTM network that reads 12 months of inputs, with a learned embedding for every location')
metrics, hist, emb, g = table('metrics.csv'), table('lstm_history.csv'), table('embeddings.csv'), table('groundwater.parquet')

st.subheader('1 · Architecture')
graph('''
  seq  [label="Last 12 months of inputs\\n(rain, rain sums, drought index,\\npopulation, season, time\\n+ last month's groundwater*)", color="#22d3ee"];
  cell [label="Grid-box ID\\n(e.g. c050)", color="#fbbf24"];
  emb  [label="Embedding layer\\nID → 8 learned numbers", color="#f472b6", fillcolor="#2a1630"];
  cat  [label="Join\\n12 × 16"];
  lstm [label="LSTM\\n2 layers × 64 units", color="#a78bfa", fillcolor="#1e1838"];
  head [label="Dense 32 → ReLU → 1", color="#a78bfa"];
  out  [label="Groundwater\\nanomaly (cm)", color="#34d399", fillcolor="#0f2a24"];
  seq -> cat; cell -> emb -> cat; cat -> lstm -> head -> out;
''')
st.markdown('''
- **LSTM** (Long Short-Term Memory) is a neural network for sequences. Groundwater responds to rain with a delay,
  so the model reads a whole year of inputs, not one month.
- An **embedding** turns each grid box's ID into 8 numbers that the network *learns during training*.
  They capture local character that isn't in the inputs: aquifer type, canal irrigation, soil, pumping habits.
- Trained with Adam (learning rate 0.002), MSE loss, batch size 256, with early stopping on the last 2 training years.
- \*In the **next-month forecast** task the LSTM also reads past groundwater and predicts the *change* from last month.
''')

st.subheader('2 · Do embeddings help? (ablation test)')
st.caption('Same LSTM trained twice: once without and once with the embedding layer. Everything else is identical.')
dl = metrics[metrics.Family == 'Deep learning']
rows = []
for task in dl.Task.unique():
    d = dl[dl.Task == task].set_index('Model')
    if {'LSTM (no embeddings)', 'LSTM + embeddings'} <= set(d.index):
        a, b = d.loc['LSTM (no embeddings)'], d.loc['LSTM + embeddings']
        rows.append({'Task': task, 'R² without': a['Test R2'], 'R² with': b['Test R2'],
                     'RMSE without (cm)': a['Test RMSE'], 'RMSE with (cm)': b['Test RMSE'],
                     'Embeddings helped?': '✅ yes' if b['Test RMSE'] < a['Test RMSE'] else '❌ no'})
abl = pd.DataFrame(rows)
st.dataframe(abl.set_index('Task').style.format({c: '{:.3f}' for c in abl.columns if 'R²' in c} |
                                                 {c: '{:.2f}' for c in abl.columns if 'RMSE' in c}), width='stretch')
if (abl['Embeddings helped?'] == '❌ no').all():
    st.warning('**On the real data, embeddings did not improve the LSTM.** Likely reasons: GRACE measures gravity in '
               '~300 km blocks, so neighbouring 0.5° grid boxes share almost the same signal and there is little '
               'box-specific information to learn; the extra parameters then mostly add overfitting (see the bigger gap '
               'between train and validation loss). Embeddings would be more useful with finer local data, e.g. '
               'observation-well levels or canal-irrigation maps.', icon='🔬')

st.subheader('3 · Training curves')
hist = hist[hist.task == st.radio('Curves for task', list(hist.task.unique()), horizontal=True)]
f = px.line(hist.melt(id_vars=['epoch', 'model'], value_vars=['train_loss', 'val_loss'], var_name='set'),
            x='epoch', y='value', color='model', line_dash='set', height=360,
            labels={'value': 'MSE loss (scaled)', 'epoch': 'Epoch'})
f.update_layout(legend=dict(orientation='h', y=-0.25))
st.plotly_chart(f, width='stretch')
st.caption('Training stops when the validation loss (dashed) has not improved for 12 epochs; the best epoch is kept.')

st.subheader('4 · What the embeddings learned')
st.markdown('Embeddings from the drivers-only LSTM. Each grid box\'s 8 embedding numbers are squeezed to 2 with **PCA** so we can plot them. '
            'Boxes that sit close together *behave* alike. **K-means** then groups them into 4 **groundwater zones** '
            '(Zone 1 = fastest decline).')
colors = ZONE_COLORS
order = {'zone': sorted(emb.zone.unique())}
c1, c2 = st.columns(2)
with c1:
    f = px.scatter(emb, x='pca1', y='pca2', color='zone', hover_data=['cell_id', 'rate_cm_yr'], height=420,
                   color_discrete_sequence=colors, category_orders=order, title='Embedding space (PCA)',
                   labels={'pca1': 'Component 1', 'pca2': 'Component 2'})
    f.update_traces(marker=dict(size=11, line=dict(width=1.5, color='#0a1020')))
    st.plotly_chart(f, width='stretch')
with c2:
    f = px.scatter(emb, x='lon', y='lat', color='zone', hover_data=['cell_id', 'rate_cm_yr'], height=420,
                   color_discrete_sequence=colors, category_orders=order, title='The same zones on the map',
                   labels={'lon': 'Longitude', 'lat': 'Latitude'})
    f.update_traces(marker=dict(symbol='square', size=22, line=dict(width=1.5, color='#0a1020')))
    f.update_layout(plot_bgcolor=MAP_BG)
    st.plotly_chart(f, width='stretch')

zs = g.merge(emb[['cell_id', 'zone']], on='cell_id').groupby(['zone', 'date']).gwsa_cm.mean().reset_index()
zs = zs.set_index('date').groupby('zone').gwsa_cm.apply(lambda s: s.asfreq('MS').interpolate(limit=2, limit_area='inside')).reset_index()
f = px.line(zs, x='date', y='gwsa_cm', color='zone', color_discrete_sequence=colors, category_orders=order,
            height=360, title='Average groundwater in each zone', labels={'gwsa_cm': 'cm', 'date': ''})
st.plotly_chart(f, width='stretch')
st.dataframe(emb.groupby('zone').agg(grid_boxes=('cell_id', 'count'), trend_cm_yr=('rate_cm_yr', 'mean'),
                                     people_per_km2=('pop_2020', 'mean')).round(2), width='stretch')
