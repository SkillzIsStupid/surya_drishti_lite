# data_preprocess.py — FINAL VERSION (robust, timezone-safe, 1-hour radiation shift)
import pandas as pd
import numpy as np
from pathlib import Path
import pvlib
from dateutil import parser as dateutil_parser
import pytz

DATA_DIR = Path("data")
OUT_CSV = DATA_DIR / "dataset_combined.csv"
LAT, LON = 28.7041, 77.1025

def parse_time_series(s):
    """Parse timestamps robustly, return UTC tz-aware datetimes."""
    # attempt fast vectorized parse
    times = pd.to_datetime(s, errors="coerce", utc=True)
    if times.isna().any():
        # fallback elementwise
        def try_parse(x):
            if pd.isna(x):
                return pd.NaT
            try:
                return pd.to_datetime(x, utc=True)
            except Exception:
                try:
                    dt = dateutil_parser.parse(str(x))
                    if dt.tzinfo is None:
                        tz = pytz.timezone("Asia/Kolkata")
                        dt = tz.localize(dt)
                    return dt.astimezone(pytz.UTC)
                except Exception:
                    return pd.NaT
        times = s.apply(try_parse)
        times = pd.to_datetime(times, utc=True, errors="coerce")
    return times

def build_dataset():
    hist_file = DATA_DIR / "historical_open_meteo.csv"
    fc_file = DATA_DIR / "forecast_open_meteo.csv"

    if not hist_file.exists():
        raise SystemExit(f"Missing required file: {hist_file}")

    df_hist = pd.read_csv(hist_file)
    print(f"📏 Historical shape: {df_hist.shape}")

    if fc_file.exists():
        df_fc = pd.read_csv(fc_file)
        print(f"📏 Forecast shape: {df_fc.shape}")
        df = pd.concat([df_hist, df_fc], ignore_index=True)
    else:
        df = df_hist

    # Drop duplicate time-like columns if present
    dup_time_cols = [c for c in df.columns if c.lower().startswith("time") and c not in ("time",)]
    if dup_time_cols:
        print("🧹 Dropping duplicate time-like columns:", dup_time_cols)
        df = df.drop(columns=dup_time_cols)

    # Robust time parsing -> UTC-aware
    if "time" not in df.columns:
        raise SystemExit("CSV missing 'time' column")
    print("🕓 Parsing 'time' column (robust)...")
    df["time"] = parse_time_series(df["time"])
    df = df.dropna(subset=["time"]).copy()
    df = df.loc[:, ~df.columns.duplicated()].copy()
    df = df.sort_values("time").reset_index(drop=True)

    # time_local in IST
    IST = pytz.timezone("Asia/Kolkata")
    df["time_local"] = df["time"].dt.tz_convert(IST)

    # Keep the common columns we expect (add others if available)
    candidate_keep = [
        "shortwave_radiation", "direct_radiation", "diffuse_radiation",
        "cloud_cover", "temperature_2m"
    ]
    avail = [c for c in candidate_keep if c in df.columns]
    df = df[["time", "time_local"] + avail].copy()

    # Normalize / units: shortwave_radiation may be in J/m^2 (hourly) or W/m^2
    if "shortwave_radiation" in df.columns:
        max_sr = pd.to_numeric(df["shortwave_radiation"], errors="coerce").max()
        if pd.notna(max_sr) and max_sr > 2000:  # very likely J/m2 -> convert
            print("⚙️ Converting 'shortwave_radiation' J/m² → W/m² by dividing by 3600")
            df["shortwave_radiation"] = pd.to_numeric(df["shortwave_radiation"], errors="coerce") / 3600.0
        else:
            df["shortwave_radiation"] = pd.to_numeric(df["shortwave_radiation"], errors="coerce").fillna(0.0)
    else:
        df["shortwave_radiation"] = 0.0

    print(f"📈 shortwave_radiation range: {df['shortwave_radiation'].min():.2f}–{df['shortwave_radiation'].max():.2f}")

    # Create GHI target column (use shortwave_radiation as GHI)
    df["ghi"] = df["shortwave_radiation"].fillna(0.0).astype(float)

    # Time features
    df["hour"] = df["time_local"].dt.hour
    df["dayofyear"] = df["time_local"].dt.dayofyear
    df["month"] = df["time_local"].dt.month
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)

    # Solar geometry (pvlib); supply timezone-aware times for position
    print("☀️ Computing solar geometry (pvlib)...")
    solpos = pvlib.solarposition.get_solarposition(df["time_local"], LAT, LON)
    df["solar_elevation"] = solpos["elevation"].fillna(0).clip(lower=0)
    df["solar_zenith"] = solpos["zenith"].fillna(90)
    df["solar_azimuth"] = solpos["azimuth"].fillna(0)


    # Clear-sky GHI: pvlib expects DatetimeIndex of naive UTC times for some internals
    print("🌤️ Computing clear-sky GHI (pvlib ineichen)...")
    time_utc_naive = df["time_local"].dt.tz_convert("UTC").dt.tz_localize(None)
    time_index = pd.DatetimeIndex(time_utc_naive)
    site = pvlib.location.Location(LAT, LON, tz="UTC")
    cs = site.get_clearsky(time_index, model="ineichen")
    # cs is aligned to time_index; convert to series and align back
    df["ghi_clear"] = pd.Series(cs["ghi"].values, index=time_index).reindex(time_index).values
    # compute clearsky index (safe)
    df["clearsky_index"] = (df["ghi"] / (df["ghi_clear"] + 1e-9)).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Derived trend features
    if "temperature_2m" in df.columns:
        df["temp_diff"] = df["temperature_2m"].diff().fillna(0.0)
    else:
        df["temp_diff"] = 0.0
    if "cloud_cover" in df.columns:
        df["cloud_trend"] = df["cloud_cover"].diff().fillna(0.0)
    else:
        df["cloud_trend"] = 0.0

    # Lag features (past known GHI)
    for lag in range(1, 7):
        df[f"ghi_lag_{lag}"] = df["ghi"].shift(lag).ffill().bfill().fillna(0.0)

   # Shift by 1 hour (simulate last-known value)
    radiation_cols = ["shortwave_radiation", "direct_radiation", "diffuse_radiation"]
    for col in radiation_cols:
        if col in df.columns:
            df[col] = df[col].shift(1)

    # Drop only rows where *all* shifted radiation values are NaN (start of dataset)
    mask = df[radiation_cols].isna().all(axis=1)
    df = df[~mask].reset_index(drop=True)

    # Fill remaining missing values only from the past (never forward-fill!)
    df = df.bfill().fillna(0)

    # Final numeric cleanup
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0)
    df[num_cols] = df[num_cols].clip(lower=-1e6, upper=1e6)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"✅ Built dataset with {len(df)} rows → {OUT_CSV}")

if __name__ == "__main__":
    build_dataset()