import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from core.ui import OBS
from core.load import header, table, task_picker, FAMILY_COLORS

header('🏆 Model comparison', 'Trained on GRACE (2002–2017) · tested on GRACE-FO (2018–2024), years the models never saw')
label, key = task_picker()
metrics = table('metrics.csv'); metrics = metrics[metrics.Task == label].sort_values('Test R2', ascending=False)
reg = table('metrics_regional.csv'); reg = reg[reg.Task == label]
preds, imp = table(f'test_predictions_{key}.parquet'), table(f'importance_{key}.csv')
forecast = key == 'forecast'

if forecast:
    sk = metrics.dropna(subset=['Skill vs persistence (%)']).sort_values('Skill vs persistence (%)', ascending=False)
    top = sk.iloc[0]
    c = st.columns(3)
    c[0].metric('Best model', top.Model)
    c[1].metric('Better than persistence by', f"{top['Skill vs persistence (%)']:.0f}%")
    c[2].metric('Typical error', f"{top['Test RMSE']:.1f} cm")
    st.info('Groundwater changes slowly, so "same as last month" is already very accurate (R² ≈ '
            f"{metrics.set_index('Model').loc['Persistence (last month)', 'Test R2']:.2f}). "
            'A model is only useful if it beats that: **skill > 0 %**.', icon='💡')
else:
    st.info('Without past groundwater, models must explain the level from rainfall and population alone. '
            'Groundwater dropped about 15 cm in 2017–18 and stayed low: that drop is **outside anything seen in training** '
            'and is not explained by these drivers, so scores are low. This is a finding, not a bug.', icon='💡')

st.subheader('Scores for every grid box and month')
cols = ['Model', 'Family', 'Train R2', 'Test R2', 'Test RMSE', 'Test MAE'] + (['Skill vs persistence (%)'] if forecast else [])
fmt = {'Train R2': '{:.3f}', 'Test R2': '{:.3f}', 'Test RMSE': '{:.2f}', 'Test MAE': '{:.2f}', 'Skill vs persistence (%)': '{:+.1f}'}
sty = metrics[cols].set_index('Model').style.format({k: v for k, v in fmt.items() if k in cols}, na_rep='—')
sty = sty.background_gradient(subset=['Skill vs persistence (%)' if forecast else 'Test R2'], cmap='Greens')
st.dataframe(sty, width='stretch')
st.caption('**R²**: 1 = perfect, 0 = no better than the average. **RMSE / MAE**: typical error in cm of water.'
           + (' **Skill**: how much smaller the error is than persistence.' if forecast else ''))

c1, c2 = st.columns(2)
with c1:
    xcol = 'Skill vs persistence (%)' if forecast else 'Test R2'
    d = metrics.dropna(subset=[xcol])
    f = px.bar(d, x=xcol, y='Model', color='Family', orientation='h', color_discrete_map=FAMILY_COLORS, height=400,
               title='Skill vs persistence (%) — right of 0 = useful' if forecast else 'Test R² (higher is better)',
               text_auto='.1f' if forecast else '.2f')
    f.update_layout(yaxis=dict(categoryorder='total ascending'), legend=dict(orientation='h', y=-0.2))
    f.add_vline(x=0, line_color='#94a3b8')
    st.plotly_chart(f, width='stretch')
with c2:
    f = go.Figure()
    f.add_bar(y=metrics.Model, x=metrics['Train R2'], name='Train R²', orientation='h', marker_color='#64748b')
    f.add_bar(y=metrics.Model, x=metrics['Test R2'], name='Test R²', orientation='h', marker_color='#22d3ee')
    f.update_layout(barmode='group', title='Overfitting check (big gap = overfitting)', height=400,
                    yaxis=dict(categoryorder='array', categoryarray=list(metrics.Model[::-1])),
                    legend=dict(orientation='h', y=-0.2))
    st.plotly_chart(f, width='stretch')

st.subheader('Regional average (includes the time-series model)')
st.caption('SARIMA predicts one regional series, so every model is also compared after averaging over Punjab. '
           + ('Here SARIMA predicts one month ahead each month, like the other models.' if forecast
              else 'Here SARIMA forecasts all 7 test years from 2017 with no new data.'))
st.dataframe(reg.drop(columns='Task').sort_values('R2', ascending=False).set_index('Model').style.format('{:.3f}')
             .background_gradient(subset=['R2'], cmap='Greens'), width='stretch')

models = [c for c in preds.columns if c not in ('cell_id', 'date', 'observed')]
default = [m for m in [metrics.Model.iloc[0], 'Persistence (last month)' if forecast else 'Random Forest', 'Linear Regression']
           if m in models]
pick = st.multiselect('Models to plot', models, default=list(dict.fromkeys(default)))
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
    st.markdown('**Which inputs matter?** (Random Forest, permutation importance on test years)')
    f = px.bar(imp.sort_values('importance'), x='importance', y='feature', orientation='h', height=420,
               labels={'importance': 'Increase in error when shuffled', 'feature': ''}, color_discrete_sequence=['#34d399'])
    st.plotly_chart(f, width='stretch')
