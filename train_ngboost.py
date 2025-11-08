import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from ngboost import NGBRegressor
from ngboost.distns import Normal
from ngboost.scores import MLE
from joblib import dump
from math import sqrt
import os

# --- Load preprocessed dataset
df = pd.read_csv('data/dataset_combined.csv', parse_dates=['time']).sort_values('time')

# --- Detect target column automatically (e.g., 'target_24h' or 'target_1h')
target_col = [c for c in df.columns if c.startswith('target_')]
if not target_col:
    raise SystemExit("❌ No target column found in dataset_combined.csv. Run data_preprocess.py first.")
target_col = target_col[0]

# --- Separate features and target
X = df.drop(columns=['time', target_col])
y = df[target_col]

# --- Split into train/test sets (80/20 split, no shuffling since it’s time-series)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
print(f"Training on {X_train.shape} testing on {X_test.shape}")

# --- Initialize NGBoost Regressor
# Note: use Score=MLE (class), not Score=MLE() (object)
ngb = NGBRegressor(Dist=Normal, Score=MLE, verbose=True, n_estimators=500)
ngb.fit(X_train, y_train)

# --- Generate predictions
pred = ngb.pred_dist(X_test)
y_pred = pred.loc

# --- Compute metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = sqrt(mse)

print(f"MAE: {mae:.3f}")
print(f"RMSE: {rmse:.3f}")

# --- Save model
os.makedirs('models', exist_ok=True)
model_path = 'models/ngboost_24h.joblib'
dump(ngb, model_path)

# --- Save feature column names for the web app
dump(list(X.columns), 'models/feature_cols.joblib')

print(f"✅ Model saved successfully → {model_path}")
print("✅ Feature columns saved to models/feature_cols.joblib")
