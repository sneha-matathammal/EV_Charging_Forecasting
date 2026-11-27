"""
File Name: data_loader.py

Purpose:
--------
Load the EV charging dataset for Option B.

Responsibilities:
1. Read the CSV dataset.
2. Remove unnecessary saved index columns.
3. Convert timestamps into datetime format.
4. Check required columns.
5. Display basic information about the dataset.
"""

import pandas as pd
from pathlib import Path


# --------------------------------------------------
# Locate the dataset
# --------------------------------------------------

# This file is inside option_b/src.
# We go one folder up to option_b and then into data.
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "ev_charging.csv"


# --------------------------------------------------
# Load dataset
# --------------------------------------------------

def load_data():

    print("Loading EV charging dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    # Remove saved index columns if present
    unwanted_columns = [
        col for col in df.columns
        if col.startswith("Unnamed:")
    ]

    if unwanted_columns:
        df = df.drop(columns=unwanted_columns)

    # Check whether important columns exist
    required_columns = [
        "connectionTime",
        "disconnectTime",
        "kWhDelivered"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Required column '{column}' is missing!"
            )

    # Convert timestamp columns to datetime
    date_columns = [
        "connectionTime",
        "disconnectTime",
        "doneChargingTime"
    ]

    for column in date_columns:
        if column in df.columns:
            df[column] = pd.to_datetime(
                df[column],
                errors="coerce"
            )

    # Sort charging sessions chronologically
    df = df.sort_values(
    ["connectionTime", "sessionID"]
).reset_index(drop=True)

    print("\nDataset loaded successfully!")

    return df


# --------------------------------------------------
# Display dataset information
# --------------------------------------------------

def inspect_data(df):

    print("\n" + "=" * 50)
    print("EV CHARGING DATASET INFORMATION")
    print("=" * 50)

    print("\nDataset shape:")
    print(df.shape)

    print("\nNumber of rows:", len(df))
    print("Number of columns:", len(df.columns))

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

    print("\nTarget column statistics (kWhDelivered):")
    print(df["kWhDelivered"].describe())


# --------------------------------------------------
# Run directly for testing
# --------------------------------------------------

if __name__ == "__main__":

    data = load_data()

    inspect_data(data)