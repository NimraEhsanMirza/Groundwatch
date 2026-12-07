"""
GroundWatch Punjab — groundwater decline from GRACE satellites + ML, deep learning and time series.
Run:  streamlit run app.py
"""
import streamlit as st
from core.load import exists, meta
from core.ui import apply_theme, footer

st.set_page_config(page_title='GroundWatch Punjab', page_icon='assets/icon.svg', layout='wide',
                   initial_sidebar_state='expanded')
apply_theme()
st.logo('assets/logo.svg', icon_image='assets/icon.svg', size='large')

if not exists():
    st.error('No results found. Run `python train.py` first — it creates the `artifacts/` folder.')
    st.stop()

pages = {
    'Results': [
        st.Page('views/overview.py', title='Home', icon='🏠', default=True),
        st.Page('views/map.py', title='Decline map', icon='🗺️'),
        st.Page('views/explorer.py', title='Explore a location', icon='📍'),
    ],
    'Models': [
        st.Page('views/models.py', title='Model comparison', icon='🏆'),
        st.Page('views/deep.py', title='Deep learning & embeddings', icon='🧠'),
        st.Page('views/forecast.py', title='Time-series forecast', icon='📈'),
    ],
    'Tools': [
        st.Page('views/whatif.py', title='What-if predictor', icon='🔮'),
        st.Page('views/about.py', title='Method & data', icon='ℹ️'),
    ],
}
nav = st.navigation(pages)
with st.sidebar:
    m = meta()
    st.markdown(f"""<div style="margin-top:8px;padding:14px;border-radius:14px;border:1px solid #1e293b;
        background:rgba(15,23,42,.6);font-size:.82rem;color:#94a3b8;line-height:1.6">
        <b style="color:#e2e8f0">Study area</b><br>Punjab, Pakistan · {m['n_cells']} grid boxes<br>
        <b style="color:#e2e8f0">Period</b><br>{m['start'][:7]} → {m['end'][:7]}<br>
        <b style="color:#e2e8f0">Data</b><br>{'<span style="color:#fbbf24">Practice (simulated)</span>' if m['demo']
        else '<span style="color:#34d399">Real Earth Engine data</span>'}<br>
        <b style="color:#e2e8f0">Models trained</b><br>{m['trained_at']}</div>""", unsafe_allow_html=True)
nav.run()
footer()
