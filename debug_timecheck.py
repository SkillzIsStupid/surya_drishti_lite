# debug_timecheck.py — quick sanity check that aligns time, shows samples and ranges
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

DATA = Path("data/dataset_combined.csv")
MODEL = Path("models/lightgbm_model.joblib")
FEATS = Path("models/feature_cols.joblib")

def load_model():
    if MODEL.exists() and FEATS.exists():
        m = joblib.load(MODEL)
        feats = joblib.load(FEATS)
        return m, feats
    return None, None

def show_df(df, name, model=None, feats=None):
    print("\n---", name, "---")
    df = df.copy()
    # prefer time_local
    time_col = "time_local" if "time_local" in df.columns else ("time" if "time" in df.columns else None)
    if time_col:
        df["time"] = pd.to_datetime(df[time_col], errors="coerce", utc=True)
        df["time_ist"] = df["time"].dt.tz_convert("Asia/Kolkata")
        df["hour_ist"] = df["time_ist"].dt.hour
    else:
        df["time"] = pd.NaT
        df["time_ist"] = pd.NaT
        df["hour_ist"] = np.nan

    # compute solar elevation if pvlib available
    try:
        import pvlib
        pos = pvlib.solarposition.get_solarposition(df["time_ist"], 28.7041, 77.1025)
        df["solar_elev"] = pos["elevation"].clip(lower=0)
    except Exception:
        df["solar_elev"] = np.nan

    if "shortwave_radiation" in df.columns:
        sr = pd.to_numeric(df["shortwave_radiation"], errors="coerce").fillna(0.0)
        # note: sr here is already shifted in preprocessing (last known obs)
        if sr.max() > 2000:
            df["ghi_true"] = sr / 3600.0
        else:
            df["ghi_true"] = sr
    elif "ghi" in df.columns:
        df["ghi_true"] = df["ghi"]
    else:
        df["ghi_true"] = np.nan

    if model is not None and feats is not None:
        X = df.reindex(columns=feats, fill_value=0.0)
        try:
            preds = model.predict(X)
        except Exception:
            # if scaler was used, try to scale first
            scaler_path = Path("models/scaler.joblib")
            if scaler_path.exists():
                from sklearn.preprocessing import StandardScaler
                scaler = joblib.load(scaler_path)
                Xs = scaler.transform(X)
                preds = model.predict(Xs)
            else:
                preds = np.full(len(X), np.nan)
        df["pred"] = preds
    else:
        df["pred"] = np.nan

    print("rows:", len(df))
    if df["ghi_true"].notna().any():
        print("ghi_true range:", df["ghi_true"].min(), df["ghi_true"].max())
    if df["pred"].notna().any():
        print("pred range:", df["pred"].min(), df["pred"].max())

    # Show sample around daylight hours
    subset = df[df["hour_ist"].between(8, 18)]
    if subset.empty:
        print("No daylight-hour rows in this subset")
    else:
        print("\nSample rows (hour_ist, time_ist, solar_elev, ghi_true, pred):")
        cols = ["hour_ist", "time_ist", "solar_elev", "ghi_true", "pred"]
        print(subset[cols].head(30).to_string(index=False))

def main():
    model, feats = load_model()
    if DATA.exists():
        df = pd.read_csv(DATA)
        show_df(df.tail(200), "TRAIN (last 200 rows)", model, feats)
    fc = Path("data/forecast_open_meteo.csv")
    if fc.exists():
        fc_df = pd.read_csv(fc)
        show_df(fc_df.head(48), "FORECAST CSV (first 48 rows, raw)", model, feats)

if __name__ == "__main__":
    main()
