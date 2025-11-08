import requests
import pandas as pd
from datetime import datetime, timedelta
import argparse
import os

def fetch_history(lat, lon, start_date, end_date):
    url = "https://archive-api.open-meteo.com/v1/era5"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "shortwave_radiation,cloud_cover,temperature_2m,relative_humidity_2m,dew_point_2m,pressure_msl,wind_speed_10m",
        "timezone": "Asia/Kolkata"
    }
    r = requests.get(url, params=params)
    r.raise_for_status()
    data = r.json()["hourly"]
    df = pd.DataFrame(data)
    df["time"] = pd.to_datetime(df["time"])
    return df

def fetch_forecast(lat, lon, hours=24):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "shortwave_radiation,cloud_cover,temperature_2m,relative_humidity_2m,dew_point_2m,pressure_msl,wind_speed_10m",
        "timezone": "Asia/Kolkata"
    }
    r = requests.get(url, params=params)
    r.raise_for_status()
    data = r.json()["hourly"]
    df = pd.DataFrame(data)
    df["time"] = pd.to_datetime(df["time"])
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    df = df[df["time"] >= now].head(hours).reset_index(drop=True)
    return df

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lat", type=float, required=True)
    parser.add_argument("--lon", type=float, required=True)
    parser.add_argument("--days", type=int, default=180)
    args = parser.parse_args()

    end = datetime.now()
    start = end - timedelta(days=args.days)
    print(f"Fetching history {start.date()} to {end.date()} for {args.lat},{args.lon}")

    hist = fetch_history(args.lat, args.lon, start.date().isoformat(), end.date().isoformat())
    os.makedirs("data", exist_ok=True)
    hist.to_csv("data/historical_open_meteo.csv", index=False)
    print("✅ Saved historical data → data/historical_open_meteo.csv")

    print("Fetching forecast (next 24h)...")
    fc = fetch_forecast(args.lat, args.lon, hours=24)
    fc.to_csv("data/forecast_open_meteo.csv", index=False)
    print("✅ Saved forecast data → data/forecast_open_meteo.csv")
