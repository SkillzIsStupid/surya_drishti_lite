# utils.py
import yaml, os

def load_config(path='config.yaml.example'):
    with open(path,'r') as f:
        return yaml.safe_load(f)

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
