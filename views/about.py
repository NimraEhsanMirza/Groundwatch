import streamlit as st
from core.load import header, meta

header('ℹ️ Method & data')
m = meta()
st.markdown(f'''
**Study area:** Punjab, Pakistan · {m["n_cells"]} grid boxes of 0.5° · **Period:** {m["start"]} → {m["end"]}
· **Models trained:** {m["trained_at"]}

### Steps
1. **Data** from Google Earth Engine: GRACE/GRACE-FO (total water), FLDAS (soil moisture, snow), CHIRPS (rain), WorldPop (people).
2. **Groundwater extraction:** `GWSA = TWSA − soil-moisture anomaly − snow anomaly` (cm of water, relative to 2004–2009).
3. **Features:** rain this month and 1–3 months ago, 3/6/12/24-month totals, 12-month drought index, population density,
   season (sine/cosine of month), time, latitude/longitude.
4. **Two tasks:**
   - **Next-month forecast**: predict groundwater one month ahead using past groundwater (lags 1, 2, 3, 12 months) plus all
     drivers. Models learn the *change* from last month and are judged against **persistence** (repeating last month).
   - **Drivers only**: estimate groundwater from rainfall, population, season and location alone.
5. **Split by time:** train = GRACE (2002 – Jun 2017), test = GRACE-FO (Jun 2018 – 2024). No random shuffling, so no leakage.
6. **Models**

| Family | Models |
|---|---|
| Baselines | Persistence (same as last month), Linear Regression |
| Machine learning | SVM (RBF kernel), Decision Tree, Random Forest, Gradient Boosting |
| Hybrid | Linear trend + Random Forest on the residual |
| Deep learning | LSTM, and LSTM + learned location embeddings |
| Time series | SARIMA(1,1,1)(1,0,1)₁₂ with drift |

7. **Metrics:** R² (Nash–Sutcliffe efficiency), RMSE, MAE and skill vs persistence, at grid-box and regional level.
8. **Outputs:** decline map (cm/yr, km³/yr), groundwater zones from embeddings, 2017–18 gap filling, forecast to 2027, what-if scenarios.

### Limitations
- GRACE resolution is ~300 km; grid-box values are regional estimates, not single-well water levels.
- Soil moisture comes from a model (FLDAS); surface water (rivers, canals, reservoirs) is ignored.
- Population is a stand-in for pumping. Validation against observation wells would strengthen the results.
- Groundwater dropped ~15 cm across 2017–18 (the GRACE → GRACE-FO gap) and stayed low; rainfall and population do not explain it,
  so drivers-only models cannot extrapolate to it. Part of the step may also reflect differences between the two missions.
- WorldPop values were converted from people per ~93 m pixel to people per km² using each grid box's latitude.

### Data sources
- Wiese et al. (2023) JPL GRACE/GRACE-FO Mascon CRI RL06.3Mv04, doi:10.5067/TEMSC-3JC634
- McNally et al. (2017) FLDAS, *Scientific Data* 4:170012
- Funk et al. (2015) CHIRPS, *Scientific Data* 2:150066
- WorldPop (2018) Global High Resolution Population, doi:10.5258/SOTON/WP00645
''')
