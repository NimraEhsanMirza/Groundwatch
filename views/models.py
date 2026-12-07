import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from core.ui import OBS, MAP_BG, ZONE_COLORS, graph
from core.load import header, table, FAMILY_COLORS

header('🏆 Model comparison', 'Trained on GRACE (2002–2017) · tested on GRACE-FO (2018–2024), years the models never saw')
metrics, reg, preds, imp = (table('metrics.csv'), table('metrics_regional.csv'), table('test_predictions.parquet'),
                            table('importance.csv'))
metrics = metrics.sort_values('Test R2', ascending=False)

st.subheader('Scores for every grid box and month')
st.dataframe(metrics.drop(columns=['Fit time (s)']).set_index('Model').style.format({'Train R2': '{:.3f}', 'Test R2': '{:.3f}', 'Test RMSE': '{:.2f}',
                                                      'Test MAE': '{:.2f}'})
             .background_gradient(subset=['Test R2'], cmap='Greens'), width='stretch')
st.caption('**R²**: 1 = perfect, 0 = no better than the average. **RMSE / MAE**: typical error in cm of water.')

c1, c2 = st.columns(2)
with c1:
    f = px.bar(metrics, x='Test R2', y='Model', color='Family', orientation='h', color_discrete_map=FAMILY_COLORS,
               title='Test R² (higher is better)', height=380, text_auto='.2f')
    f.update_layout(yaxis=dict(categoryorder='total ascending'), legend=dict(orientation='h', y=-0.2))
    st.plotly_chart(f, width='stretch')
with c2:
    f = go.Figure()
    f.add_bar(y=metrics.Model, x=metrics['Train R2'], name='Train R²', orientation='h', marker_color='#c7c7c7')
    f.add_bar(y=metrics.Model, x=metrics['Test R2'], name='Test R²', orientation='h', marker_color='#4C78A8')
    f.update_layout(barmode='group', title='Overfitting check (big gap = overfitting)', height=380,
                    yaxis=dict(categoryorder='array', categoryarray=list(metrics.Model[::-1])),
                    legend=dict(orientation='h', y=-0.2))
    st.plotly_chart(f, width='stretch')

st.subheader('Regional average (includes the time-series model)')
st.caption('SARIMA predicts one regional series, so all models are also compared after averaging over Punjab.')
st.dataframe(reg.sort_values('R2', ascending=False).set_index('Model').style.format('{:.3f}')
             .background_gradient(subset=['R2'], cmap='Greens'), width='stretch')

models = [c for c in preds.columns if c not in ('cell_id', 'date', 'observed')]
pick = st.multiselect('Models to plot', models, default=[metrics.Model.iloc[0], 'Random Forest', 'Linear Regression'])
ts = preds.groupby('date')[['observed'] + models].mean().asfreq('MS').interpolate(limit=2, limit_area='inside')
f = go.Figure()
f.add_scatter(x=ts.index, y=ts.observed, name='Observed (GRACE-FO)', line=dict(color=OBS, width=3))
for mname in pick:
    f.add_scatter(x=ts.index, y=ts[mname], name=mname, line=dict(width=1.8))
f.update_layout(title='Regional average: predicted vs observed', yaxis_title='cm', height=420,
                legend=dict(orientation='h', y=-0.2))
st.plotly_chart(f, width='stretch')

c1, c2 = st.columns(2)
with c1:
    one = st.selectbox('Scatter for model', models, index=models.index(metrics.Model.iloc[0]))
    d = preds[['observed', one]].dropna()
    f = px.scatter(d, x='observed', y=one, opacity=0.25, height=380, labels={'observed': 'Observed (cm)', one: 'Predicted (cm)'})
    lo, hi = d.min().min(), d.max().max()
    f.add_scatter(x=[lo, hi], y=[lo, hi], mode='lines', line=dict(color=OBS, dash='dash'), showlegend=False)
    st.plotly_chart(f, width='stretch')
with c2:
    st.markdown('**Which inputs matter?** (Random Forest, permutation importance)')
    f = px.bar(imp.sort_values('importance'), x='importance', y='feature', orientation='h', height=420,
               labels={'importance': 'Drop in R² when shuffled', 'feature': ''}, color_discrete_sequence=['#54A24B'])
    st.plotly_chart(f, width='stretch')
