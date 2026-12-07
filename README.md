# 💧 GroundWatch Punjab

A web app that measures and predicts **groundwater decline in Punjab, Pakistan** using GRACE/GRACE-FO
satellite gravity, CHIRPS rainfall and WorldPop population. It compares machine learning, deep learning
and time-series models.

| Family | Models |
|---|---|
| Baseline | Linear Regression |
| Machine learning | SVM (RBF), Decision Tree, Random Forest, Gradient Boosting |
| Hybrid | Linear trend + Random Forest |
| Deep learning | LSTM, LSTM + learned location **embeddings** |
| Time series | SARIMA(1,1,1)(1,0,1)12 with drift |

## Project structure
```
app.py                   ← the web app (start here)
views/                   ← one file per page (8 pages)
core/pipeline.py         ← data processing, GWSA formula, features, practice data
core/load.py             ← loads saved results for the app
train.py                 ← trains ALL models, saves results to artifacts/
artifacts/               ← saved models, scores, predictions, embeddings, forecasts
data/                    ← put the real Earth Engine CSV files here
train_in_colab.ipynb     ← run train.py in Google Colab (no installation needed)
requirements.txt         ← libraries for the app
requirements-train.txt   ← extra libraries for training (PyTorch, statsmodels)
```

## How it works
1. `train.py` builds the groundwater anomaly: **GWSA = TWSA − soil-moisture anomaly − snow anomaly**.
2. It trains on GRACE years (2002–2017) and tests on GRACE-FO years (2018–2024).
3. The LSTM gets a learned 8-number **embedding** for every grid box; an ablation test (with vs. without) measures its value,
   and K-means on the embeddings gives **groundwater zones**.
4. The app (`app.py`) reads `artifacts/` and shows maps, comparisons, forecasts and a what-if tool.

## Run
- Online: deploy on share.streamlit.io with main file `app.py`.
- Retrain: open `train_in_colab.ipynb` in Colab, or run `pip install -r requirements-train.txt` then `python train.py`.
