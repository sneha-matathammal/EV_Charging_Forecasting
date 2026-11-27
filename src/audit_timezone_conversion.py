
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "ev_charging.csv"

df = pd.read_csv(DATA_PATH)

# Parse original timestamps without applying a timezone conversion
raw_times = pd.to_datetime(df["connectionTime"])

# Current approach used in our feature engineering:
# Assume timestamps are UTC, then convert to Los Angeles.
utc_times = pd.to_datetime(df["connectionTime"], utc=True)

converted_times = utc_times.dt.tz_convert("America/Los_Angeles")

print("=" * 60)
print("TIMEZONE CONVERSION AUDIT")
print("=" * 60)

print("\nOriginal timestamps:")
print(df["connectionTime"].head(5).to_string(index=False))

print("\nOriginal hour distribution:")
print(raw_times.dt.hour.value_counts().sort_index().to_string())

print("\nCurrent UTC -> Los Angeles hour distribution:")
print(converted_times.dt.hour.value_counts().sort_index().to_string())

print("\nComparison of sample hours:")
comparison = pd.DataFrame({
    "Original_Time": raw_times.head(15),
    "Original_Hour": raw_times.head(15).dt.hour,
    "Converted_Time": converted_times.head(15),
    "Converted_Hour": converted_times.head(15).dt.hour
})

print(comparison.to_string(index=False))

print("\nTimezone stored in dataset:")
print(df["timezone"].value_counts())

print("\nAudit complete.")
