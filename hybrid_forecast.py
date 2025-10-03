"""
Hybrid Sales Forecast:
- Decompose series (STL) -> trend, seasonal, resid
- Model:
    Trend -> Ridge (regularized linear)
    Seasonality -> Fourier features + Ridge
    Exogenous/Residual -> GBM (LightGBM/XGBoost) or RandomForest fallback
- Combine via a meta-learner (non-negative linear regression on component preds)
- Evaluate using TimeSeriesSplit (RMSE, MAE)
- Save models and plots
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
from sklearn.linear_model import RidgeCV, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib

# Optional GBM import
GBM = None
try:
    import lightgbm as lgb
    GBM = "lightgbm"
except Exception:
    try:
        import xgboost as xgb
        GBM = "xgboost"
    except Exception:
        GBM = None

print("Using GBM backend:", GBM if GBM else "None → will use RandomForest fallback")

# ----------------------------
# Configuration
# ----------------------------
DATA_PATH = os.path.join("data", "train.csv")
MODEL_DIR = "models"
OUTPUT_DIR = "outputs"
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# ----------------------------
# Utility functions
# ----------------------------
def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def ensure_date_index(df, date_col="date"):
    df = df.copy()
    if date_col not in df.columns:
        raise ValueError(f"Date column '{date_col}' not found in data.")
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)
    df = df.set_index(date_col)
    return df

def fourier_features(dates, period, order):
    t = np.arange(len(dates))
    X = []
    for k in range(1, order + 1):
        X.append(np.sin(2 * np.pi * k * t / period))
        X.append(np.cos(2 * np.pi * k * t / period))
    return np.vstack(X).T

# ----------------------------
# Load data
# ----------------------------
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Data not found at {DATA_PATH}. Place your train.csv there (columns: date,sales).")

raw = pd.read_csv(DATA_PATH)
if "sales" not in raw.columns:
    raise ValueError("Input CSV must contain a 'sales' column.")

# Aggregate to daily if multiple entries
df = raw.copy()
df = df.rename(columns={c: c.strip() for c in df.columns})
df = df[['date', 'sales'] + [c for c in df.columns if c not in ['date','sales']]]
df_agg = df.groupby('date', as_index=False)['sales'].sum()
df = df_agg.copy()

# Make date index
ts = ensure_date_index(df, "date")
ts['sales'] = ts['sales'].asfreq('D').ffill()
ts['time_index'] = np.arange(len(ts))

# ----------------------------
# STL Decomposition
# ----------------------------
stl_period = 365 if len(ts) > 400 else 7
stl = STL(ts['sales'], period=stl_period, robust=True)
res = stl.fit()
trend = res.trend
seasonal = res.seasonal
residual = res.resid

plt.figure(figsize=(12,8))
plt.subplot(4,1,1); plt.plot(ts.index, ts['sales'], label='Original'); plt.legend()
plt.subplot(4,1,2); plt.plot(ts.index, trend, label='Trend', color='C1'); plt.legend()
plt.subplot(4,1,3); plt.plot(ts.index, seasonal, label='Seasonal', color='C2'); plt.legend()
plt.subplot(4,1,4); plt.plot(ts.index, residual, label='Residual', color='C3'); plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "decomposition.png"), dpi=200)
plt.close()

ts['trend'], ts['seasonal'], ts['residual'] = trend, seasonal, residual

# ----------------------------
# Prepare features
# ----------------------------
# Trend
X_trend = ts[['time_index']].copy()
y_trend = ts['trend'].values

# Seasonality (Fourier)
periods = []
if len(ts) >= 365: periods.append(365)
periods.append(7)
fourier_list = [fourier_features(ts.index, p, order=3 if p==365 else 2) for p in periods]
X_season = np.hstack(fourier_list)
y_season = ts['seasonal'].values

# Exogenous / residual
exog_cols = [c for c in raw.columns if c not in ['date','sales']]
if exog_cols:
    extra = raw[['date'] + exog_cols].copy()
    numeric_cols = extra.select_dtypes(include='number').columns.tolist()
    if not numeric_cols:
        X_exog = np.vstack([
            ts['sales'].rolling(7).mean().fillna(method='bfill').values,
            ts['sales'].rolling(30).mean().fillna(method='bfill').values
        ]).T
    else:
        extra_agg = extra.groupby('date')[numeric_cols].mean().reset_index()
        extra_agg['date'] = pd.to_datetime(extra_agg['date'])
        extra_agg = extra_agg.set_index('date').reindex(ts.index).ffill().bfill()
        X_exog = extra_agg.values
else:
    X_exog = np.vstack([
        ts['sales'].rolling(7).mean().fillna(method='bfill').values,
        ts['sales'].rolling(30).mean().fillna(method='bfill').values
    ]).T
y_resid = ts['residual'].values

# ----------------------------
# Train component models
# ----------------------------
print("Training component models...")
tscv = TimeSeriesSplit(n_splits=5)
alphas = np.logspace(-3,3,7)

# Trend
trend_model = RidgeCV(alphas=alphas, cv=tscv)
trend_model.fit(X_trend, y_trend)
joblib.dump(trend_model, os.path.join(MODEL_DIR, "trend_model.joblib"))

# Season
season_model = RidgeCV(alphas=alphas, cv=tscv)
season_model.fit(X_season, y_season)
joblib.dump(season_model, os.path.join(MODEL_DIR, "season_model.joblib"))

# Exogenous / residual
if GBM == "lightgbm":
    exog_model = lgb.LGBMRegressor(random_state=RANDOM_SEED, n_estimators=200)
elif GBM == "xgboost":
    exog_model = xgb.XGBRegressor(random_state=RANDOM_SEED, n_estimators=200, verbosity=0)
else:
    exog_model = RandomForestRegressor(random_state=RANDOM_SEED, n_estimators=200)
exog_model.fit(X_exog, y_resid)
joblib.dump(exog_model, os.path.join(MODEL_DIR, "exog_model.joblib"))

# Residual model for robustness
resid_model = RandomForestRegressor(random_state=RANDOM_SEED, n_estimators=150)
resid_model.fit(X_exog, y_resid)
joblib.dump(resid_model, os.path.join(MODEL_DIR, "resid_model.joblib"))

# ----------------------------
# Meta-learner (combine components)
# ----------------------------
print("Training meta-learner...")
component_preds = pd.DataFrame({
    'trend_pred': trend_model.predict(X_trend),
    'season_pred': season_model.predict(X_season),
    'exog_pred': exog_model.predict(X_exog),
    'resid_pred': resid_model.predict(X_exog)
}, index=ts.index)

train_size = int(len(ts)*0.8)
X_meta = component_preds.values[:train_size]
y_meta = ts['sales'].values[:train_size]

meta = LinearRegression(positive=False)
meta.fit(X_meta, y_meta)
weights = np.clip(meta.coef_,0,None)
weights = weights / weights.sum() if weights.sum()>0 else np.ones_like(weights)/len(weights)
meta_model = {"weights": weights, "intercept": float(meta.intercept_)}
joblib.dump(meta_model, os.path.join(MODEL_DIR, "meta_model.joblib"))
print("Meta weights (trend, season, exog, resid):", weights)

# ----------------------------
# Forecasting & evaluation
# ----------------------------
test_start = train_size
y_test = ts['sales'].values[test_start:]
combined_pred = (component_preds.values[test_start:] * weights).sum(axis=1) + meta_model['intercept']

m_rmse = rmse(y_test, combined_pred)
m_mae = mean_absolute_error(y_test, combined_pred)
print(f"Holdout RMSE: {m_rmse:.2f}, MAE: {m_mae:.2f}")

with open(os.path.join(OUTPUT_DIR,"metrics.txt"),"w") as f:
    f.write(f"Combined RMSE: {m_rmse:.4f}\n")
    f.write(f"Combined MAE: {m_mae:.4f}\n")
    f.write(f"Weights: {weights.tolist()}\n")

# ----------------------------
# Plot predictions
# ----------------------------
dates_test = ts.index[test_start:]
plt.figure(figsize=(12,6))
plt.plot(dates_test, y_test, label='Actual', color='C0')
plt.plot(dates_test, combined_pred, label='Hybrid Forecast', color='C1', alpha=0.9)
plt.legend(); plt.title("Hybrid Forecast vs Actual (Holdout)")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR,"preds_vs_actuals.png"),dpi=200)
plt.close()

# Component contributions
N = min(120,len(ts))
recent_idx = -N
comp_vals = component_preds.iloc[recent_idx:]
trend_c = comp_vals['trend_pred'].values*weights[0]
season_c = comp_vals['season_pred'].values*weights[1]
exog_c = comp_vals['exog_pred'].values*weights[2]
resid_c = comp_vals['resid_pred'].values*weights[3]
dates_plot = comp_vals.index

plt.figure(figsize=(12,6))
plt.plot(dates_plot, trend_c+season_c+exog_c+resid_c, label='Combined', color='C3')
plt.plot(dates_plot, ts['sales'].iloc[recent_idx:], label='Actual', color='C0', alpha=0.7)
plt.fill_between(dates_plot, trend_c, label='Trend', alpha=0.3)
plt.title("Component Contributions (Weighted)")
plt.legend()
plt.savefig(os.path.join(PLOTS_DIR,"component_predictions.png"),dpi=200)
plt.close()

print("Done. Models saved in 'models/', plots in 'outputs/plots/'.")
