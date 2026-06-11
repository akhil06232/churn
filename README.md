# Customer Churn Prediction

End-to-end ML pipeline + real-time Streamlit dashboard for telco customer churn.

## Stack
- **Models:** XGBoost + Random Forest (RandomizedSearchCV, 5-fold CV, F1 scoring)
- **Preprocessing:** `ColumnTransformer` (StandardScaler + OneHotEncoder)
- **UI:** Streamlit + Plotly gauges/charts
- **Data:** Synthetic Telco-style generator (or drop real CSV into `data/churn.csv`)

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Train
```powershell
python train.py
```
Outputs:
- `models/best_model.joblib` — best pipeline (preprocessing + classifier)
- `models/metrics.json` — CV F1, test F1, precision, recall, ROC-AUC, confusion matrices, best params

## Run dashboard
```powershell
streamlit run app.py
```
Open http://localhost:8501

## Pages
1. **Predict (single)** — fill customer form, get instant churn probability + risk gauge + risk factor breakdown
2. **Batch Predict** — upload CSV, download scored predictions
3. **Explore Data** — churn rates by segment, numeric distributions
4. **Model Metrics** — CV/test scores, confusion matrices, hyperparameters

## Use real dataset
Download IBM Telco Customer Churn CSV → save as `data/churn.csv` → re-run `train.py`. Schema must match the columns in `data.py`.

## Project layout
```
data.py          # synth data + loader
train.py         # XGBoost + RF tuning, saves best model
app.py           # Streamlit dashboard
data/churn.csv   # dataset (generated on first run)
models/          # trained model + metrics
```
