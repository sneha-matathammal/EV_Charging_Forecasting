
"""
Timestamp audit for EV Charging Forecasting - Option B.

Checks:
1. Raw timestamp format
2. Dataset timezone information
3. Timestamp ranges
4. Hour distribution
5. Whether timestamps contain timezone information
"""

import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "ev_charging.csv"

print("Loading original dataset...")
df = pd.read_csv(DATA_PATH)

print("\n" + "=" * 60)
print("1. RAW TIMESTAMP EXAMPLES")
print("=" * 60)

print(df["connectionTime"].head(10).to_string(index=False))

print("\n" + "=" * 60)
print("2. DATASET TIMEZONE VALUES")
print("=" * 60)

print(df["timezone"].value_counts(dropna=False))

print("\n" + "=" * 60)
print("3. RAW TIMESTAMP DATA TYPES")
print("=" * 60)

print("Connection time dtype:", df["connectionTime"].dtype)
print("Disconnect time dtype:", df["disconnectTime"].dtype)

print("\n" + "=" * 60)
print("4. TIMESTAMP RANGE")
print("=" * 60)

connection = pd.to_datetime(df["connectionTime"], errors="coerce")
disconnect = pd.to_datetime(df["disconnectTime"], errors="coerce")

print("Earliest connection:", connection.min())
print("Latest connection:", connection.max())

print("Earliest disconnect:", disconnect.min())
print("Latest disconnect:", disconnect.max())

print("\n" + "=" * 60)
print("5. CONNECTION HOUR DISTRIBUTION")
print("=" * 60)

hour_counts = connection.dt.hour.value_counts().sort_index()

print(hour_counts.to_string())

print("\n" + "=" * 60)
print("6. SAMPLE CONNECTION AND DISCONNECTION TIMES")
print("=" * 60)

sample = df[["connectionTime", "disconnectTime", "timezone"]].head(15)

print(sample.to_string(index=False))

print("\n" + "=" * 60)
print("Timestamp audit completed.")
