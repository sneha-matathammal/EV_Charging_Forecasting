
"""
File Name: data_analysis.py

Purpose:
--------
Analyze the EV charging dataset before feature engineering.

This file helps us understand:
1. Timezone information
2. Charging energy distribution
3. User information availability
4. Plug-in input availability
5. Weather distribution
6. Dataset quality

This file does not modify the original dataset.
"""

import pandas as pd

from data_loader import load_data


def analyze_dataset(df):

    print("\n" + "=" * 60)
    print("OPTION B - DATA ANALYSIS")
    print("=" * 60)

    # --------------------------------------------------
    # 1. Timezone information
    # --------------------------------------------------

    print("\n[1] TIMEZONE INFORMATION")

    print("\nTimezone values:")
    print(df["timezone"].value_counts(dropna=False).head(10))

    print("\nSample connection timestamps:")
    print(df["connectionTime"].head(5).to_string(index=False))

    print("\nSample disconnect timestamps:")
    print(df["disconnectTime"].head(5).to_string(index=False))

    # --------------------------------------------------
    # 2. Energy distribution
    # --------------------------------------------------

    print("\n[2] ENERGY CONSUMPTION")

    energy = df["kWhDelivered"]

    print("\nEnergy statistics:")
    print(energy.describe().round(3))

    print("\nEnergy percentiles:")
    print(
        energy.quantile(
            [0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
        ).round(3)
    )

    print("\nSessions consuming more than 20 kWh:",
          (energy > 20).sum())

    print("Sessions consuming more than 30 kWh:",
          (energy > 30).sum())

    # --------------------------------------------------
    # 3. User information
    # --------------------------------------------------

    print("\n[3] USER INFORMATION")

    print("Unique users:",
          df["userID"].nunique())

    print("Sessions without user ID:",
          df["userID"].isna().sum())

    print("Sessions with user ID:",
          df["userID"].notna().sum())

    # --------------------------------------------------
    # 4. First plug-in inputs
    # --------------------------------------------------

    print("\n[4] PLUG-IN INPUT INFORMATION")

    input_columns = [
        "userInputs/0/kWhRequested",
        "userInputs/0/minutesAvailable",
        "userInputs/0/WhPerMile",
        "userInputs/0/modifiedAt"
    ]

    for column in input_columns:

        if column in df.columns:

            available = df[column].notna().sum()

            print(
                f"{column}: "
                f"{available} available "
                f"({available / len(df) * 100:.2f}%)"
            )

    # --------------------------------------------------
    # 5. Check when user inputs were modified
    # --------------------------------------------------

    print("\n[5] INPUT TIMING CHECK")

    modified_column = "userInputs/0/modifiedAt"

    if modified_column in df.columns:

        modified = pd.to_datetime(
            df[modified_column],
            errors="coerce",
            utc=True
        )

        connection = pd.to_datetime(
            df["connectionTime"],
            errors="coerce",
            utc=True
        )

        difference_minutes = (
            modified - connection
        ).dt.total_seconds() / 60

        valid = difference_minutes.notna()

        print("Valid modification timestamps:", valid.sum())

        print("\nMinutes between plug-in and input modification:")
        print(
            difference_minutes[valid]
            .describe()
            .round(2)
        )

        print("\nInputs modified within 10 minutes:",
              (valid & (difference_minutes <= 10) &
               (difference_minutes >= 0)).sum())

        print("Inputs modified more than 10 minutes after plug-in:",
              (difference_minutes > 10).sum())

        print("Inputs modified before plug-in:",
              (difference_minutes < 0).sum())

    # --------------------------------------------------
    # 6. Weather information
    # --------------------------------------------------

    print("\n[6] WEATHER INFORMATION")

    print("\nWeather distribution:")
    print(
        df["weather_conditions"]
        .value_counts(dropna=False)
        .head(15)
    )

    # --------------------------------------------------
    # 7. Charging stations
    # --------------------------------------------------

    print("\n[7] CHARGING INFRASTRUCTURE")

    print("Unique sites:", df["siteID"].nunique())
    print("Unique stations:", df["stationID"].nunique())
    print("Unique spaces:", df["spaceID"].nunique())

    # --------------------------------------------------
    # 8. Missing data summary
    # --------------------------------------------------

    print("\n[8] MISSING DATA")

    missing = df.isnull().sum()

    missing = missing[missing > 0].sort_values(
        ascending=False
    )

    print(missing.to_string())

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETED")
    print("=" * 60)


if __name__ == "__main__":

    data = load_data()

    analyze_dataset(data)
