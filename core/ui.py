"""Look & feel: dark theme CSS, chart template, page header, landing-page blocks."""
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ACCENT, ACCENT2, OBS = '#22d3ee', '#a78bfa', '#f1f5f9'     # cyan, violet, colour for "observed" lines
GRID, MAP_BG = '#1e293b', '#0f1a2e'
ZONE_COLORS = ['#fb7185', '#fbbf24', '#34d399', '#60a5fa']

# ---------------------------------------------------------------- chart template
pio.templates['groundwatch'] = go.layout.Template(layout=dict(
    font=dict(family='Inter, system-ui, sans-serif', color='#cbd5e1', size=13),
    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
    colorway=['#22d3ee', '#f472b6', '#a78bfa', '#fbbf24', '#34d399', '#fb7185', '#60a5fa', '#f97316'],
    title=dict(font=dict(size=15, color='#f1f5f9')),
    xaxis=dict(gridcolor=GRID, zerolinecolor='#334155', linecolor='#334155'),
    yaxis=dict(gridcolor=GRID, zerolinecolor='#334155', linecolor='#334155'),
    legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#cbd5e1')),
    hoverlabel=dict(bgcolor='#0f172a', bordercolor=ACCENT, font=dict(color='#f1f5f9')),
))
pio.templates.default = 'plotly_dark+groundwatch'

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, select, textarea { font-family: 'Inter', system-ui, sans-serif; }
.stApp { background: radial-gradient(1200px 600px at 85% -10%, rgba(34,211,238,.10), transparent 60%),
                     radial-gradient(900px 500px at -10% 10%, rgba(167,139,250,.10), transparent 60%), #0a1020; }
.block-container { padding-top: 2.2rem; max-width: 1250px; animation: fadeUp .45s ease-out; }
@keyframes fadeUp { from { opacity: 0; transform: translateY(10px);} to { opacity: 1; transform: none; } }
.stAppDeployButton, footer { display: none !important; }
header[data-testid="stHeader"] { background: transparent; }

/* sidebar */
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #0d1628 0%, #0a1020 100%);
  border-right: 1px solid #1e293b; }
[data-testid="stSidebarNav"] a { border-radius: 10px; margin: 1px 0; transition: background .2s; }
[data-testid="stSidebarNav"] a:hover { background: rgba(34,211,238,.08); }
[data-testid="stSidebarNav"] a[aria-current="page"] { background: rgba(34,211,238,.14); }

/* headings */
h1, h2, h3 { letter-spacing: -0.02em; }
h2, h3 { color: #f1f5f9 !important; }

/* metric cards */
[data-testid="stMetric"] { background: linear-gradient(145deg, rgba(30,41,59,.75), rgba(15,23,42,.75));
  border: 1px solid #1e293b; border-radius: 16px; padding: 16px 18px; transition: transform .2s, border-color .2s;
  box-shadow: 0 8px 24px rgba(0,0,0,.25); }
[data-testid="stMetric"]:hover { transform: translateY(-3px); border-color: rgba(34,211,238,.5); }
[data-testid="stMetricLabel"] p { color: #94a3b8 !important; font-size: .74rem !important; text-transform: uppercase;
  letter-spacing: .04em; font-weight: 600; white-space: normal !important; overflow: visible !important; line-height: 1.3; }
[data-testid="stMetricLabel"] > div { overflow: visible !important; }
[data-testid="stMetricValue"] { color: #f8fafc; font-weight: 700; font-size: clamp(1.4rem, 2.3vw, 2.2rem) !important; }
[data-testid="stMetricValue"] > div { overflow: visible !important; text-overflow: clip !important; white-space: nowrap; }

/* charts, tables, inputs */
[data-testid="stPlotlyChart"], [data-testid="stGraphVizChart"] { background: rgba(15,23,42,.55); border: 1px solid #1e293b;
  border-radius: 16px; padding: 8px; }
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; border: 1px solid #1e293b; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { background: rgba(30,41,59,.6); border-radius: 10px; padding: 6px 16px; }
.stTabs [aria-selected="true"] { background: rgba(34,211,238,.16) !important; color: #22d3ee !important; }
[data-testid="stAlert"] { border-radius: 12px; }

/* page links as buttons */
[data-testid="stPageLink"] a { background: linear-gradient(135deg, rgba(34,211,238,.16), rgba(167,139,250,.16));
  border: 1px solid rgba(34,211,238,.35); border-radius: 12px; padding: 10px 14px; transition: all .2s; }
[data-testid="stPageLink"] a:hover { transform: translateY(-2px); border-color: #22d3ee; box-shadow: 0 6px 20px rgba(34,211,238,.25); }

/* custom blocks */
.gw-hero { position: relative; overflow: hidden; border-radius: 24px; padding: 44px 44px 70px; margin-bottom: 22px;
  background: linear-gradient(135deg, #0e2a47 0%, #13254a 45%, #2a1f5c 100%); border: 1px solid #1f3b63; }
.gw-hero h1 { padding-right: 190px; font-size: 2.9rem; font-weight: 800; margin: 6px 0 10px; line-height: 1.1;
  background: linear-gradient(90deg, #e0f2fe, #22d3ee 55%, #a78bfa); -webkit-background-clip: text; color: transparent; }
.gw-hero p { padding-right: 190px; color: #cbd5e1; font-size: 1.08rem; max-width: 720px; margin: 0; }
.gw-eyebrow { display: inline-block; font-size: .75rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase;
  color: #22d3ee; background: rgba(34,211,238,.12); border: 1px solid rgba(34,211,238,.3); padding: 4px 10px; border-radius: 999px; }
.gw-waves { position: absolute; left: 0; bottom: 0; width: 200%; height: 70px; animation: wave 14s linear infinite; opacity: .55; }
.gw-waves.two { animation-duration: 22s; opacity: .3; bottom: -6px; }
@keyframes wave { from { transform: translateX(0);} to { transform: translateX(-50%);} }
.gw-orbit { position: absolute; right: 40px; top: 30px; width: 170px; height: 170px; opacity: .9; }
.gw-orbit .sat { transform-origin: 85px 85px; animation: spin 9s linear infinite; }
@keyframes spin { to { transform: rotate(360deg);} }
.gw-pagehead { display: flex; align-items: center; gap: 14px; margin-bottom: 4px; }
.gw-pagehead .icon { font-size: 1.7rem; width: 52px; height: 52px; display: grid; place-items: center; border-radius: 14px;
  background: linear-gradient(135deg, rgba(34,211,238,.2), rgba(167,139,250,.2)); border: 1px solid #1f3b63; }
.gw-pagehead h1 { font-size: 2rem; font-weight: 800; margin: 0; color: #f8fafc; padding: 0; }
.gw-sub { color: #94a3b8; margin: 2px 0 18px 66px; }
.gw-pill { display: inline-block; margin-left: 10px; font-size: .72rem; font-weight: 700; color: #fbbf24; vertical-align: middle;
  background: rgba(251,191,36,.12); border: 1px solid rgba(251,191,36,.35); padding: 3px 9px; border-radius: 999px; }
.gw-grid { display: grid; gap: 14px; margin: 8px 0 18px; }
.gw-card { background: linear-gradient(145deg, rgba(30,41,59,.7), rgba(15,23,42,.7)); border: 1px solid #1e293b;
  border-radius: 16px; padding: 18px; transition: transform .2s, border-color .2s; }
.gw-card:hover { transform: translateY(-3px); border-color: rgba(167,139,250,.55); }
.gw-card .n { font-size: .75rem; font-weight: 800; color: #22d3ee; letter-spacing: .1em; }
.gw-card h4 { margin: 6px 0 6px; color: #f1f5f9; font-size: 1.02rem; }
.gw-card p { color: #94a3b8; font-size: .88rem; margin: 0; line-height: 1.45; }
.gw-card .tag { display: inline-block; margin: 8px 4px 0 0; font-size: .72rem; padding: 2px 8px; border-radius: 999px;
  background: rgba(148,163,184,.12); color: #cbd5e1; }
.gw-footer { color: #64748b; font-size: .8rem; text-align: center; margin-top: 40px; padding-top: 16px; border-top: 1px solid #1e293b; }
@media (max-width: 900px) { .gw-orbit { display: none; } .gw-hero h1, .gw-hero p { padding-right: 0; } }
</style>
"""

WAVE = ('<svg class="gw-waves {cls}" viewBox="0 0 1440 70" preserveAspectRatio="none">'
        '<path fill="{c}" d="M0 35 C 120 5 240 5 360 35 S 600 65 720 35 S 960 5 1080 35 S 1320 65 1440 35 '
        'L1440 70 L0 70 Z"/></svg>')
ORBIT = '''<svg class="gw-orbit" viewBox="0 0 170 170">
  <circle cx="85" cy="85" r="34" fill="url(#gE)"/><circle cx="85" cy="85" r="66" fill="none" stroke="#22d3ee"
  stroke-opacity=".35" stroke-dasharray="3 6"/>
  <defs><radialGradient id="gE" cx="40%" cy="35%"><stop offset="0" stop-color="#67e8f9"/><stop offset="1" stop-color="#1e3a8a"/></radialGradient></defs>
  <g class="sat"><rect x="144" y="80" width="12" height="10" rx="2" fill="#e2e8f0"/><rect x="132" y="82" width="10" height="6" fill="#a78bfa"/>
  <rect x="158" y="82" width="10" height="6" fill="#a78bfa"/></g></svg>'''


def apply_theme():
    st.markdown(CSS, unsafe_allow_html=True)
    # use our chart template instead of Streamlit's default chart theme
    if not getattr(st.plotly_chart, '_gw', False):
        orig = st.plotly_chart
        def plotly_chart(fig, *a, **k):
            k.setdefault('theme', None)
            k.setdefault('config', {'displaylogo': False})
            return orig(fig, *a, **k)
        plotly_chart._gw = True
        st.plotly_chart = plotly_chart


def page_header(icon, title, subtitle=None, demo=False):
    pill = '<span class="gw-pill">PRACTICE DATA</span>' if demo else ''
    st.markdown(f'<div class="gw-pagehead"><div class="icon">{icon}</div><h1>{title}{pill}</h1></div>'
                + (f'<div class="gw-sub">{subtitle}</div>' if subtitle else '<div style="height:14px"></div>'),
                unsafe_allow_html=True)


def hero(eyebrow, title, text):
    st.markdown(f'''<div class="gw-hero">{ORBIT}<span class="gw-eyebrow">{eyebrow}</span><h1>{title}</h1><p>{text}</p>
        {WAVE.format(cls="", c="#22d3ee")}{WAVE.format(cls="two", c="#a78bfa")}</div>''', unsafe_allow_html=True)


def cards(items, cols=4):
    """items: list of dicts with n, title, text, tags(optional)"""
    html = ''.join(f'''<div class="gw-card"><div class="n">{i.get("n", "")}</div><h4>{i["title"]}</h4><p>{i["text"]}</p>
        {''.join(f'<span class="tag">{t}</span>' for t in i.get("tags", []))}</div>''' for i in items)
    st.markdown(f'<div class="gw-grid" style="grid-template-columns: repeat({cols}, minmax(0,1fr));">{html}</div>',
                unsafe_allow_html=True)


def graph(dot_body):
    """Dark-styled Graphviz diagram."""
    st.graphviz_chart('digraph { bgcolor="transparent"; rankdir=LR; pad=0.3; '
                      'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, fontcolor="#e2e8f0", '
                      'color="#334155", fillcolor="#13233d", penwidth=1.2]; '
                      'edge [color="#64748b", fontcolor="#94a3b8", fontname="Helvetica", fontsize=10, arrowsize=0.7]; '
                      + dot_body + '}')


def footer():
    st.markdown('<div class="gw-footer">GroundWatch Punjab · GRACE/GRACE-FO (NASA JPL) · FLDAS · CHIRPS · WorldPop · '
                'built with Python, scikit-learn, PyTorch, statsmodels & Streamlit</div>', unsafe_allow_html=True)
