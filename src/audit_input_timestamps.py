
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "ev_charging.csv"

df = pd.read_csv(DATA_PATH)

print("=" * 75)
print("USER INPUT TIMESTAMP AUDIT")
print("=" * 75)

print("\nRaw connectionTime examples:")
print(df["connectionTime"].head(5).to_string(index=False))

# Convert timestamps to UTC for comparison.
# This assumes connectionTime represents UTC or has an explicit timezone.
connection_time = pd.to_datetime(
    df["connectionTime"],
    errors="coerce",
    utc=True
)

for input_number in [0, 1]:

    timestamp_col = f"userInputs/{input_number}/modifiedAt"

    if timestamp_col not in df.columns:
        continue

    print("\n" + "=" * 75)
    print(f"INPUT VERSION {input_number}")
    print("=" * 75)

    input_time = pd.to_datetime(
        df[timestamp_col],
        errors="coerce",
        utc=True
    )

    difference_minutes = (
        input_time - connection_time
    ).dt.total_seconds() / 60

    valid = difference_minutes.dropna()

    print("Sessions with timestamps:", len(valid))

    if len(valid) == 0:
        print("No valid timestamps found.")
        continue

    print("\nMinutes between connection and input modification:")
    print(valid.describe())

    print("\nTiming categories:")

    print("Before connection:",
          (valid < 0).sum())

    print("At connection:",
          (valid == 0).sum())

    print("Within 0-10 minutes after connection:",
          ((valid > 0) & (valid <= 10)).sum())

    print("More than 10 minutes after connection:",
          (valid > 10).sum())

    print("\nSample records:")

    sample = pd.DataFrame({
        "connectionTime": df["connectionTime"],
        "input_modifiedAt": df[timestamp_col],
        "difference_minutes": difference_minutes
    })

    sample = sample.dropna(
        subset=["difference_minutes"]
    ).head(10)

    print(sample.to_string(index=False))

print("\n" + "=" * 75)
print("TIMESTAMP AUDIT COMPLETED")
print("=" * 75)
