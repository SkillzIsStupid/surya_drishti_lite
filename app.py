# app.py — SuryaDrishti Lite Supercharged ⚡
from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import pandas as pd, numpy as np, joblib, requests, io, plotly.graph_objects as go
from datetime import datetime, timedelta
from pathlib import Path
from lightgbm import LGBMRegressor

app = FastAPI(title="SuryaDrishti Lite Supercharged")
Path("static").mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

MODEL_PATH = Path("models/lightgbm_model.joblib")
FEATURES_PATH = Path("models/feature_cols.joblib")

model = joblib.load(MODEL_PATH)
feat_cols = joblib.load(FEATURES_PATH)

# 🌤️ Fetch data from Open-Meteo (historic + forecast)
def fetch_openmeteo(lat, lon, past_days=365):
    end_date = datetime.utcnow().date()
    start_date = end_date - timedelta(days=past_days)
    url = (
        f"https://archive-api.open-meteo.com/v1/era5?"
        f"latitude={lat}&longitude={lon}&start_date={start_date}&end_date={end_date}"
        "&hourly=shortwave_radiation,direct_radiation,diffuse_radiation,cloud_cover,temperature_2m"
        "&timezone=Asia%2FKolkata"
    )
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    data = r.json()["hourly"]
    df = pd.DataFrame(data)
    df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_convert("Asia/Kolkata")
    return df

# 🧠 Feature Engineering
def feature_engineering(df):
    df["hour"] = df["time"].dt.hour
    df["dayofyear"] = df["time"].dt.dayofyear
    df["month"] = df["time"].dt.month
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["solar_elevation"] = np.clip(90 - abs(df["hour"] - 12) * 10, 0, 90)
    df["solar_zenith"] = 90 - df["solar_elevation"]
    df["solar_azimuth"] = (df["hour"] * 15) % 360
    for lag in range(1, 7):
        df[f"ghi_lag_{lag}"] = df["shortwave_radiation"].shift(lag).bfill()
    df["ghi"] = df["shortwave_radiation"]
    df = df.fillna(0)
    return df

# ⚙️ Retrain Model On The Fly
def retrain_model(df):
    print("🚀 Retraining model on fresh data...")
    df = feature_engineering(df)
    X = df.drop(columns=["time", "shortwave_radiation", "ghi"], errors="ignore")
    y = df["ghi"]
    model = LGBMRegressor(
        n_estimators=600,
        learning_rate=0.05,
        num_leaves=45,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X, y)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(list(X.columns), FEATURES_PATH)
    print("✅ Model retrained & saved.")
    return model, list(X.columns)

# 🌍 Home Page
@app.get("/", response_class=HTMLResponse)
async def index():
    return """
    <html>
    <head><title>☀️ SuryaDrishti Supercharged</title>
    <style>
        body { font-family:'Segoe UI'; text-align:center; background:#f8fafc; padding:40px; }
        input,button,select { padding:10px; margin:5px; border-radius:6px; border:1px solid #ccc; }
        button { background:#2563eb; color:white; cursor:pointer; }
        button:hover { background:#1d4ed8; }
    </style></head>
    <body>
        <h1>⚡ SuryaDrishti Lite — Supercharged</h1>
        <form action="/predict" method="post">
            <label>Latitude:</label>
            <input type="text" name="lat" value="28.7041" required>
            <label>Longitude:</label>
            <input type="text" name="lon" value="77.1025" required><br>
            <label>Mode:</label>
            <select name="mode">
                <option value="predict">Fast (Use trained model)</option>
                <option value="supercharge">Supercharge (Retrain for location)</option>
            </select><br>
            <button type="submit">Run ☀️</button>
        </form>
    </body></html>
    """

# 🔮 Prediction Endpoint
@app.post("/predict", response_class=HTMLResponse)
async def predict(lat: float = Form(...), lon: float = Form(...), mode: str = Form(...)):
    try:
        df = fetch_openmeteo(lat, lon)
    except Exception as e:
        return f"<h2>❌ Error fetching Open-Meteo data: {e}</h2>"

    global model, feat_cols
    if mode == "supercharge":
        model, feat_cols = retrain_model(df)

    # Build forecast features (only the latest 24 hours)
    df_forecast = df.tail(24).copy()   # << this is the fix
    df_forecast = feature_engineering(df_forecast)

    for c in feat_cols:
        if c not in df_forecast.columns:
            df_forecast[c] = 0

    X = df_forecast[feat_cols]
    preds = model.predict(X)
    df_forecast["predicted_ghi"] = preds
    df_forecast = df_forecast[df_forecast["predicted_ghi"] > 0]

    # 🌤️ Clean 24h Plot
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_forecast["time"], y=df_forecast["predicted_ghi"],
        mode="lines+markers", name="Predicted GHI",
        line=dict(color="orange", width=3)
    ))
    fig.update_layout(
        title=f"☀️ Solar Forecast (Next 24 H) — {lat:.2f}, {lon:.2f}",
        xaxis_title="Time (IST)",
        yaxis_title="Global Horizontal Irradiance (W/m²)",
        template="plotly_white",
        width=900, height=500
    )

    chart_html = fig.to_html(full_html=False, include_plotlyjs="cdn")
    return f"""
    <html><body style='font-family:Segoe UI;text-align:center;'>
    <h2>{'⚡ Supercharged' if mode=='supercharge' else '🌤️ Standard'} Forecast</h2>
    <h3>Location: {lat:.2f}, {lon:.2f}</h3>
    {chart_html}
    <br><a href="/">🔙 Back</a>
    </body></html>
    """

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)