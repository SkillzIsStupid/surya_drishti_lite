# diag_leakage.py
import pandas as pd, numpy as np
from pathlib import Path

p = Path("data/dataset_combined.csv")
if not p.exists():
    raise SystemExit("data/dataset_combined.csv not found")

df = pd.read_csv(p)
print("Columns:", df.columns.tolist())
# numeric columns only
num = df.select_dtypes(include=[np.number]).copy()
print("Numeric cols:", num.columns.tolist())

# check if any column equals target exactly or very highly correlated
if "ghi" not in num.columns:
    print("❌ 'ghi' column missing")
else:
    tgt = num["ghi"]
    corr = num.corrwith(tgt).abs().sort_values(ascending=False)
    print("\nTop correlations with target (abs):")
    print(corr.head(20).to_string())

    # Exact equality check
    eq_cols = []
    for c in num.columns:
        if c == "ghi": continue
        if np.allclose(num[c].fillna(0).values, tgt.fillna(0).values):
            eq_cols.append(c)
    if eq_cols:
        print("\n🔥 Columns identical to target (perfect leak):", eq_cols)
    else:
        print("\nNo column exactly identical to target.")

    # Very-high-corr columns
    very_high = corr[corr > 0.995].index.tolist()
    very_high = [c for c in very_high if c != "ghi"]
    if very_high:
        print("\n⚠️ Very-highly correlated columns (>0.995):", very_high)
    else:
        print("\nNo columns with corr > 0.995")

# also check for time-like columns left among numerics
time_like = [c for c in num.columns if "time" in c.lower() or "index" in c.lower()]
print("\nTime-like numeric columns (if any):", time_like)
