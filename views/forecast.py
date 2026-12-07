import plotly.graph_objects as go
import streamlit as st
from core.ui import OBS, MAP_BG, ZONE_COLORS, graph
from core.load import header, table

header('📈 Time-series forecast (SARIMA)', 'Forecasting the regional groundwater anomaly from its own past')
g, test, fut, reg = table('groundwater.parquet'), table('sarima_test.csv'), table('sarima_future.csv'), table('metrics_regional.csv')
obs = g.groupby('date').gwsa_cm.mean().asfreq('MS')

st.markdown('''
**SARIMA(1,1,1)(1,0,1)₁₂ with drift** — a classical time-series model:
- **AR** (auto-regressive): this month depends on last month · **I** (integrated): models the *change*, which removes the trend
- **MA** (moving average): learns from recent errors · **Seasonal (12)**: repeats the yearly monsoon cycle · **Drift**: steady long-term decline
''')

def band(fig, d, name, color):
    fig.add_scatter(x=list(d.date) + list(d.date[::-1]), y=list(d.upper) + list(d.lower[::-1]), fill='toself',
                    fillcolor=color.replace('rgb', 'rgba').replace(')', ',0.15)'), line=dict(width=0),
                    name=f'{name} 95% range', hoverinfo='skip')
    fig.add_scatter(x=d.date, y=d.forecast, name=name, line=dict(color=color, width=2.5))

t1, t2 = st.tabs(['Test: forecast 2017 → 2024', 'Future: forecast to 2027'])
with t1:
    fig = go.Figure()
    fig.add_scatter(x=obs.index, y=obs.values, name='Observed', line=dict(color=OBS, width=1.5))
    band(fig, test, 'SARIMA forecast', 'rgb(84,162,75)')
    fig.add_vline(x='2017-07-01', line_dash='dot')
    fig.update_layout(height=430, yaxis_title='cm', legend=dict(orientation='h', y=-0.2))
    st.plotly_chart(fig, width='stretch')
    s = reg[(reg.Task == 'Drivers only') & reg.Model.str.startswith('SARIMA')].iloc[0]
    c = st.columns(3)
    c[0].metric('R² on test years', f'{s.R2:.3f}'); c[1].metric('RMSE', f'{s.RMSE:.2f} cm'); c[2].metric('MAE', f'{s.MAE:.2f} cm')
    st.caption('The model only saw data up to June 2017, then forecast 7 years ahead with no new information.')
with t2:
    fig = go.Figure()
    fig.add_scatter(x=obs.index, y=obs.values, name='Observed', line=dict(color=OBS, width=1.5))
    band(fig, fut, 'Forecast', 'rgb(228,87,86)')
    fig.update_layout(height=430, yaxis_title='cm', legend=dict(orientation='h', y=-0.2))
    st.plotly_chart(fig, width='stretch')
    last = fut.iloc[-1]
    st.info(f"If the current pattern continues, the regional groundwater anomaly reaches about **{last.forecast:.1f} cm** "
            f"by {last.date:%B %Y} (95% range {last.lower:.1f} to {last.upper:.1f} cm). The shaded band widens "
            "because uncertainty grows the further ahead we look.")
