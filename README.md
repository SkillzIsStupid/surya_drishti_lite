# SuryaDrishti-Lite

This package is a lightweight local prototype of SuryaDrishti that uses Open-Meteo as the data source and trains an NGBoost probabilistic model to forecast solar global horizontal irradiance (GHI) 24 hours ahead.

## Quick start
1. Create a Python 3.9+ virtualenv and install requirements:

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

2. Edit `config.yaml.example` if needed (lat/lon defaults are set).

3. Run the full pipeline (this will fetch data, train model, and start the web app):

```bash
bash run_all.sh
```

4. Open `http://localhost:8000` in your browser, enter a latitude and longitude, and press **Predict 24h**. The app will fetch data for that location, train a model, and show 24 hour forecast table.

## Notes
- This prototype uses Open-Meteo historical archive and forecast endpoints. It will fetch ~1 year of historical hourly data; depending on your connection this may take a few minutes.
- Accuracy depends on the availability of high-quality historical data. When you obtain MOSDAC access, add the MOSDAC downloader and merge MOSDAC cloud features into `data_preprocess.py` to improve performance.
- The app retrains the model on each request for simplicity. In production you would train periodically and serve predictions using a preloaded model.
