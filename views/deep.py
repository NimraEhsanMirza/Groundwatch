import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from core.ui import OBS, MAP_BG, ZONE_COLORS, graph
from core.load import header, table

header('🧠 Deep learning & embeddings', 'An LSTM network that reads 12 months of inputs, with a learned embedding for every location')
metrics, hist, emb, g = table('metrics.csv'), table('lstm_history.csv'), table('embeddings.csv'), table('groundwater.parquet')
dl = metrics[metrics.Family == 'Deep learning'].set_index('Model')

st.subheader('1 · Architecture')
graph('''
  seq  [label="Last 12 months of inputs\\n(rain, rain sums, drought index,\\npopulation, season, time)\\n12 × 8", color="#22d3ee"];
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
''')

st.subheader('2 · Do embeddings help? (ablation test)')
st.caption('Same LSTM trained twice: once without and once with the embedding layer. Everything else is identical.')
c = st.columns(3)
if {'LSTM (no embeddings)', 'LSTM + embeddings'} <= set(dl.index):
    a, b = dl.loc['LSTM (no embeddings)'], dl.loc['LSTM + embeddings']
    c[0].metric('Test R² without embeddings', f"{a['Test R2']:.3f}")
    c[1].metric('Test R² with embeddings', f"{b['Test R2']:.3f}", f"{b['Test R2'] - a['Test R2']:+.3f}")
    c[2].metric('Error (RMSE) change', f"{b['Test RMSE']:.2f} cm", f"{b['Test RMSE'] - a['Test RMSE']:+.2f} cm",
                delta_color='inverse')

st.subheader('3 · Training curves')
f = px.line(hist.melt(id_vars=['epoch', 'model'], value_vars=['train_loss', 'val_loss'], var_name='set'),
            x='epoch', y='value', color='model', line_dash='set', height=360,
            labels={'value': 'MSE loss (scaled)', 'epoch': 'Epoch'})
f.update_layout(legend=dict(orientation='h', y=-0.25))
st.plotly_chart(f, width='stretch')
st.caption('Training stops when the validation loss (dashed) has not improved for 12 epochs; the best epoch is kept.')

st.subheader('4 · What the embeddings learned')
st.markdown('Each grid box\'s 8 embedding numbers are squeezed to 2 with **PCA** so we can plot them. '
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
