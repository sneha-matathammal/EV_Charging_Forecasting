
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "ev_charging.csv"

df = pd.read_csv(DATA_PATH)

print("=" * 70)
print("RAW DATA COLUMN AUDIT")
print("=" * 70)

print("\nAll column names:\n")

for i, column in enumerate(df.columns, start=1):
    print(f"{i:02d}. {column}")

print("\n" + "=" * 70)
print("POSSIBLE USER INPUT COLUMNS")
print("=" * 70)

for column in df.columns:

    if any(word in column.lower() for word in
           ["input", "request", "mile", "available", "user"]):

        print(f"\nColumn: {column}")
        print("Data type:", df[column].dtype)
        print("Non-null values:", df[column].notna().sum())

        print("\nSample values:")

        for value in df[column].dropna().head(3):
            print(value)

print("\n" + "=" * 70)
print("AUDIT COMPLETED")
print("=" * 70)
