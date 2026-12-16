import json
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import LinearRegression

from app.features import RAW_COLUMNS
from app.pipeline import build_pipeline

DATA, MODEL_PATH, METRICS_PATH = "data/deliveries_train.csv", "model/model.joblib", "model/metrics.json"
TARGET = "delivery_minutes"

df = pd.read_csv(DATA)
df["order_placed_at"] = pd.to_datetime(df["order_placed_at"])
X, y = df[RAW_COLUMNS], df[TARGET]

# 1) Honest evaluation: time-based split (train on the past, test on the future)
cutoff = df["order_placed_at"].max().replace(day=1, hour=0, minute=0, second=0)
train_mask = df["order_placed_at"] < cutoff
Xtr, Xte, ytr, yte = X[train_mask], X[~train_mask], y[train_mask], y[~train_mask]

pipe = build_pipeline().fit(Xtr, ytr)
pred = pipe.predict(Xte)
base = DummyRegressor(strategy="mean").fit(Xtr, ytr).predict(Xte)

# 2) Cross-validated MAE on all data (more stable than a single split)
cv = KFold(5, shuffle=True, random_state=42)
cv_mae = -cross_val_score(build_pipeline(), X, y, cv=cv, scoring="neg_mean_absolute_error")

metrics = {
    "time_split": {
        "train_rows": int(train_mask.sum()), "test_rows": int((~train_mask).sum()),
        "test_period_starts": str(cutoff.date()),
        "mae": round(mean_absolute_error(yte, pred), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(yte, pred))), 3),
        "r2": round(r2_score(yte, pred), 3),
        "baseline_mae": round(mean_absolute_error(yte, base), 3),
        "p90_abs_error": round(float(np.percentile(np.abs(yte - pred), 90)), 3),
    },
    "cv_5fold_mae_mean": round(cv_mae.mean(), 3),
    "cv_5fold_mae_std": round(cv_mae.std(), 3),
}
metrics["time_split"]["improvement_vs_baseline_pct"] = round(
    100 * (1 - metrics["time_split"]["mae"] / metrics["time_split"]["baseline_mae"]), 1)
print(json.dumps(metrics, indent=2))

# 3) Final model: refit on ALL data and save
final = build_pipeline().fit(X, y)
joblib.dump(final, MODEL_PATH)
metrics["trained_on_rows"] = len(df)
json.dump(metrics, open(METRICS_PATH, "w"), indent=2)
print(f"\nSaved {MODEL_PATH}")
