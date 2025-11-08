#!/bin/bash
# run_all.sh -> fetch historical & forecast, preprocess, train, and start app
set -e
python fetch_open_meteo.py --lat 28.7041 --lon 77.1025 --days 365
python data_preprocess.py
mkdir -p models
python train_ngboost.py
uvicorn app:app --host 0.0.0.0 --port 8000
