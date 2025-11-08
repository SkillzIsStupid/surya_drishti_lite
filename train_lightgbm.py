# train_lightgbm.py — FINAL VERSION (chronological split, no leakage, scaler, save)
import pandas as pd
import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
from pathlib import Path

DATA_CSV = Path("data/dataset_combined.csv")
MODEL_PATH = Path("models/lightgbm_model.joblib")
SCALER_PATH = Path("models/scaler.joblib")
FEATS_PATH = Path("models/feature_cols.joblib")

print("📥 Loading dataset...")
if not DATA_CSV.exists():
    raise SystemExit(f"Missing dataset file: {DATA_CSV}")
df = pd.read_csv(DATA_CSV)

# Ensure time_local exists & sort
if "time_local" in df.columns:
    df["time_local"] = pd.to_datetime(df["time_local"], errors="coerce")
    df = df.sort_values("time_local").reset_index(drop=True)
    print("🕓 Sorted dataset by time_local")

# Basic check target
if "ghi" not in df.columns:
    raise SystemExit("❌ 'ghi' column missing in dataset")

# Drop leak columns that encode target or near-perfect transforms
leak_cols = []
for c in ["shortwave_radiation", "clearsky_index"]:
    if c in df.columns:
        leak_cols.append(c)
if leak_cols:
    print("🔥 Dropping leakage columns:", leak_cols)
    df = df.drop(columns=leak_cols, errors="ignore")

# Drop time columns for modeling
df_model = df.drop(columns=["time", "time_local"], errors="ignore").copy()

# Remove any column exactly identical to target
identical = []
for c in df_model.columns:
    if c == "ghi":
        continue
    try:
        if np.allclose(df_model[c].fillna(0.0).values, df_model["ghi"].fillna(0.0).values, atol=1e-9):
            identical.append(c)
    except Exception:
        continue
if identical:
    print("🔥 Dropping exact-target duplicates:", identical)
    df_model = df_model.drop(columns=identical, errors="ignore")

# Final feature set (all numeric columns except ghi are allowed — radiation columns are present but shifted by 1h)
X_all = df_model.select_dtypes(include=[np.number]).copy()
if "ghi" not in X_all.columns:
    raise SystemExit("❌ After processing, 'ghi' missing from numeric dataset")
y = X_all["ghi"].astype(float)
X = X_all.drop(columns=["ghi"])

print("📊 Total features used:", X.shape[1])
print("📊 Feature names sample:", list(X.columns)[:50])

# Chronological split to avoid leakage: last 20% as test (no shuffle)
split_idx = int(len(X) * 0.8)
Xtr, Xte = X.iloc[:split_idx], X.iloc[split_idx:]
ytr, yte = y.iloc[:split_idx], y.iloc[split_idx:]
print(f"🧭 Chronological split: Train {Xtr.shape}, Test {Xte.shape}")

# Scale
scaler = StandardScaler()
Xtr_s = scaler.fit_transform(Xtr)
Xte_s = scaler.transform(Xte)

# LightGBM params (conservative)
params = dict(
    n_estimators=1000,
    learning_rate=0.03,
    num_leaves=64,
    subsample=0.9,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    objective="regression"
)

print("🚀 Training LightGBM (chronological)...")
model = lgb.LGBMRegressor(**params)
# avoid 'verbose' compatibility issues with some LightGBM versions
model.fit(Xtr_s, ytr, eval_set=[(Xte_s, yte)], eval_metric="l1")

# Evaluate
y_pred = model.predict(Xte_s)
mae = mean_absolute_error(yte, y_pred)
rmse = np.sqrt(mean_squared_error(yte, y_pred))
print(f"✅ FINAL METRICS: MAE={mae:.2f} W/m², RMSE={rmse:.2f} W/m²")

# Save artifacts
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)
joblib.dump(list(X.columns), FEATS_PATH)
print("💾 Model, scaler, and feature list saved to models/")