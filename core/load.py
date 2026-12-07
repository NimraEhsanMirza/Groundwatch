"""Cached loaders for the results that train.py saved in artifacts/."""
import os, json
import joblib
import pandas as pd
import streamlit as st

ART = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'artifacts')
FAMILY_COLORS = {'Baseline': '#94a3b8', 'Machine learning': '#60a5fa', 'Hybrid': '#fbbf24',
                 'Deep learning': '#f472b6', 'Time series': '#34d399'}


def exists():
    return os.path.exists(os.path.join(ART, 'meta.json'))


def _stamp(path):
    """File modification time: cached results refresh automatically when train.py writes new ones."""
    return os.path.getmtime(path) if os.path.exists(path) else 0


@st.cache_data
def _meta(stamp):
    return json.load(open(os.path.join(ART, 'meta.json')))


def meta():
    return _meta(_stamp(os.path.join(ART, 'meta.json')))


@st.cache_data
def _table(name, stamp):
    path = os.path.join(ART, name)
    df = pd.read_parquet(path) if name.endswith('.parquet') else pd.read_csv(path)
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
    return df


def table(name):
    return _table(name, _stamp(os.path.join(ART, name)))


@st.cache_resource
def _model(name, stamp):
    return joblib.load(os.path.join(ART, 'models', f'{name}.joblib'))


def model(name):
    return _model(name, _stamp(os.path.join(ART, 'models', f'{name}.joblib')))


def ml_model_names():
    return [f[:-7] for f in sorted(os.listdir(os.path.join(ART, 'models'))) if f.endswith('.joblib')]


TASK_KEYS = {'Next-month forecast': 'forecast', 'Drivers only': 'drivers'}
TASK_HELP = {
    'Next-month forecast': 'Predict next month\'s groundwater, knowing past groundwater. Judged against '
                           '"persistence" (simply repeating last month).',
    'Drivers only': 'Estimate groundwater from rainfall, population, season and location only, without '
                    'past groundwater. Much harder: shows how much the drivers can explain.',
}


def task_picker():
    """Switch between the two tasks; the choice is shared across pages."""
    label = st.segmented_control('Task', list(TASK_KEYS), default=st.session_state.get('task', 'Next-month forecast'),
                                 key='task_widget', label_visibility='collapsed') or 'Next-month forecast'
    st.session_state['task'] = label
    st.caption(TASK_HELP[label])
    return label, TASK_KEYS[label]


def header(title, subtitle=None):
    from core.ui import page_header
    icon, text = title.split(' ', 1)
    page_header(icon, text, subtitle, demo=meta()['demo'])
