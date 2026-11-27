
"""
File Name: feature_engineering.py

Purpose:
--------
Create leakage-free features for EV energy prediction at plug-in time.

Features:
1. Time of plug-in
2. Day of week
3. Weekend information
4. User charging history (completed sessions only)
5. Site charging history (completed sessions only)
6. Plug-in user inputs (when available)

Target:
-------
kWhDelivered
"""

import numpy as np
import pandas as pd
from pathlib import Path

from data_loader import load_data


# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Feature engineering
# --------------------------------------------------

def create_features(df):

    print("\nCreating Option B features...")

    df = df.copy()

    # Sort sessions by plug-in time
    df = df.sort_values(
    ["connectionTime", "sessionID"]
).reset_index(drop=True)
    n = len(df)

    # --------------------------------------------------
    # 1. Convert timestamps
    # --------------------------------------------------

    connection = pd.to_datetime(
        df["connectionTime"],
        errors="coerce"
    )

    disconnect = pd.to_datetime(
        df["disconnectTime"],
        errors="coerce"
    )

    # Dataset timestamps are stored in UTC
    connection_utc = connection.dt.tz_localize(
        "UTC",
        ambiguous="NaT",
        nonexistent="NaT"
    )

    # Convert to local time for time-based features
    local_time = connection_utc.dt.tz_convert(
        "America/Los_Angeles"
    )

    # --------------------------------------------------
    # 2. Time features
    # --------------------------------------------------

    features = pd.DataFrame(index=df.index)

    hour = (
        local_time.dt.hour
        + local_time.dt.minute / 60
    )

    weekday = local_time.dt.dayofweek

    features["hour_sin"] = np.sin(
        2 * np.pi * hour / 24
    )

    features["hour_cos"] = np.cos(
        2 * np.pi * hour / 24
    )

    features["weekday_sin"] = np.sin(
        2 * np.pi * weekday / 7
    )

    features["weekday_cos"] = np.cos(
        2 * np.pi * weekday / 7
    )

    features["is_weekend"] = (
        weekday >= 5
    ).astype(int)

    features["month"] = local_time.dt.month

    # --------------------------------------------------
    # 3. Site history
    # --------------------------------------------------

    site_history_mean = np.full(n, np.nan)
    site_history_median = np.full(n, np.nan)
    site_history_count = np.zeros(n)
    active_sessions = np.zeros(n)

    target = df["kWhDelivered"].to_numpy(dtype=float)

    disconnect_values = disconnect.to_numpy()

    for i in range(n):

        current_time = connection.iloc[i]

        # Only sessions plugged in before the current session
        previous = np.arange(i)

        # Keep only sessions that had disconnected
        completed_mask = (
            disconnect.iloc[:i].values <= current_time
        )

        completed_indices = previous[completed_mask]

        if len(completed_indices) > 0:

            # Sort completed sessions by actual completion time
            completion_order = np.argsort(
                disconnect_values[completed_indices]
            )

            completed_indices = completed_indices[
                completion_order
            ]

            # Select the 20 most recently completed sessions
            recent = completed_indices[-20:]

            recent_energy = target[recent]

            site_history_mean[i] = np.mean(
                recent_energy
            )

            site_history_median[i] = np.median(
                recent_energy
            )

            # Total number of previously completed sessions
            site_history_count[i] = len(
                completed_indices
            )

        # Count earlier sessions still charging
        active_sessions[i] = (
            disconnect.iloc[:i] > current_time
        ).sum()

    features["site_previous_mean20"] = site_history_mean

    features["site_previous_median20"] = site_history_median

    features["site_completed_count"] = site_history_count

    features["active_sessions_at_plugin"] = active_sessions

    # --------------------------------------------------
    # 4. User history
    # --------------------------------------------------

    user_ids = df["userID"].to_numpy()

    user_count = np.zeros(n)
    user_mean = np.full(n, np.nan)
    user_median = np.full(n, np.nan)
    user_last_energy = np.full(n, np.nan)

    for i in range(n):

        current_user = user_ids[i]

        # Unknown user: no personal history
        if pd.isna(current_user):
            continue

        # Find previous sessions belonging to this user
        previous_user_mask = (
            user_ids[:i] == current_user
        )

        # Only sessions completed before current plug-in
        completed_mask = (
            disconnect.iloc[:i].values
            <= connection.iloc[i]
        )

        valid_mask = (
            previous_user_mask
            & completed_mask
        )

        user_indices = np.where(valid_mask)[0]

        user_count[i] = len(user_indices)

        if len(user_indices) > 0:

            # Sort by completion time, not plug-in time
            completion_order = np.argsort(
                disconnect_values[user_indices]
            )

            user_indices = user_indices[
                completion_order
            ]

            # Last 20 completed sessions for this user
            recent_user_indices = user_indices[-20:]

            recent_energy = target[
                recent_user_indices
            ]

            user_mean[i] = np.mean(
                recent_energy
            )

            user_median[i] = np.median(
                recent_energy
            )

            # Energy from the latest completed user session
            user_last_energy[i] = target[
                user_indices[-1]
            ]

    features["user_completed_count"] = user_count

    features["user_previous_mean20"] = user_mean

    features["user_previous_median20"] = user_median

    features["user_previous_session_energy"] = user_last_energy

    # --------------------------------------------------
    # 5. Plug-in user inputs
    # --------------------------------------------------

    input_columns = {
        "requested_kwh": "userInputs/0/kWhRequested",
        "minutes_available": "userInputs/0/minutesAvailable",
        "wh_per_mile": "userInputs/0/WhPerMile"
    }

    modified_column = "userInputs/0/modifiedAt"

    if modified_column in df.columns:

        modified_time = pd.to_datetime(
            df[modified_column],
            format="%a, %d %b %Y %H:%M:%S GMT",
            errors="coerce",
            utc=True
        )

        connection_time_utc = pd.to_datetime(
            connection,
            utc=True,
            errors="coerce"
        )

        time_difference_minutes = (
            modified_time - connection_time_utc
        ).dt.total_seconds() / 60

        # Only allow inputs recorded before or at plug-in time.
# Inputs recorded after the session starts are excluded.
        input_available = (
            time_difference_minutes <= 0
        )

    else:

        input_available = pd.Series(
            False,
            index=df.index
        )

    for feature_name, raw_column in input_columns.items():

        if raw_column in df.columns:

            values = pd.to_numeric(
                df[raw_column],
                errors="coerce"
            )

            features[feature_name] = values.where(
                input_available,
                np.nan
            )

        else:

            features[feature_name] = np.nan

    features["has_plugin_input"] = (
        features["requested_kwh"]
        .notna()
        .astype(int)
    )

    # --------------------------------------------------
    # 6. Target
    # --------------------------------------------------

    features["kWhDelivered"] = target

    # --------------------------------------------------
    # 7. Save
    # --------------------------------------------------

    output_path = (
        RESULTS_DIR / "option_b_features.csv"
    )

    features.to_csv(
        output_path,
        index=False
    )

    print("\nFeature engineering completed!")

    print("\nFeature dataset shape:")
    print(features.shape)

    print("\nFeatures created:")
    print(features.columns.tolist())

    print("\nMissing values in features:")
    print(features.isnull().sum())

    print("\nSaved to:")
    print(output_path)

    return features


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    data = load_data()

    feature_data = create_features(data)
