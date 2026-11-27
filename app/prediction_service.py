
"""
File Name: prediction_service.py

Purpose:
--------
Prepare real historical charging features for a selected user
and generate an EV charging energy prediction.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd


# ==========================================================
# PATHS
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_loader import load_data
from predictor import predict_energy


# ==========================================================
# TIME FEATURES
# ==========================================================

def get_time_features(prediction_time):

    # Dataset timestamps are treated as UTC
    timestamp = pd.Timestamp(prediction_time)

    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")

    local_time = timestamp.tz_convert(
        "America/Los_Angeles"
    )

    hour = (
        local_time.hour
        + local_time.minute / 60
    )

    weekday = local_time.dayofweek

    return {
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "weekday_sin": np.sin(2 * np.pi * weekday / 7),
        "weekday_cos": np.cos(2 * np.pi * weekday / 7),
        "is_weekend": int(weekday >= 5),
        "month": local_time.month,
    }


# ==========================================================
# PREDICTION SERVICE
# ==========================================================

def generate_prediction(user_id, prediction_time):

    df = load_data()

    connection = pd.to_datetime(
        df["connectionTime"],
        errors="coerce"
    )

    disconnect = pd.to_datetime(
        df["disconnectTime"],
        errors="coerce"
    )

    prediction_time = pd.Timestamp(
        prediction_time
    )

    if prediction_time.tzinfo is None:
        prediction_time = prediction_time.tz_localize("UTC")
    else:
        prediction_time = prediction_time.tz_convert("UTC")

    # Convert dataset timestamps to UTC-aware timestamps
    connection_utc = connection.dt.tz_localize(
        "UTC",
        ambiguous="NaT",
        nonexistent="NaT"
    )

    disconnect_utc = disconnect.dt.tz_localize(
        "UTC",
        ambiguous="NaT",
        nonexistent="NaT"
    )

    # Only records from the selected user
    user_mask = (
        df["userID"].astype(str) == str(user_id)
    )

    # Only sessions connected before the prediction time
    previous_mask = (
        connection_utc < prediction_time
    )

    # Only sessions completed before the prediction time
    completed_mask = (
        disconnect_utc <= prediction_time
    )

    user_history = df[
        user_mask & previous_mask & completed_mask
    ].copy()

    # Sort by completed time
    user_history = user_history.sort_values(
        "disconnectTime"
    )

    if len(user_history) == 0:

        raise ValueError(
            "This user has no completed charging history "
            "before the selected prediction time."
        )

    # Keep most recent 20 completed sessions
    recent20 = user_history.tail(20)

    # Keep most recent 5 completed sessions
    recent5 = user_history.tail(5)

    # ------------------------------------------------------
    # SEQUENCE FEATURES
    # ------------------------------------------------------

    sequence = []

    for _, row in recent5.iterrows():

        time_features = get_time_features(
            row["connectionTime"]
        )

        sequence.append([
            float(row["kWhDelivered"]),
            time_features["hour_sin"],
            time_features["hour_cos"],
            time_features["weekday_sin"],
            time_features["weekday_cos"],
        ])

    # Pad to five sessions if needed
    while len(sequence) < 5:

        sequence.insert(
            0,
            [0.0, 0.0, 0.0, 0.0, 0.0]
        )

    sequence = np.asarray(
        sequence,
        dtype=np.float32
    )

    # ------------------------------------------------------
    # CURRENT SESSION FEATURES
    # ------------------------------------------------------

    time_features = get_time_features(
        prediction_time
    )

    # Site history
    site_history = df[
        (connection_utc < prediction_time)
        & (disconnect_utc <= prediction_time)
    ].copy()

    site_history = site_history.sort_values(
        "disconnectTime"
    ).tail(20)

    site_energy = site_history[
        "kWhDelivered"
    ].astype(float)

    site_mean = (
        site_energy.mean()
        if len(site_energy) > 0
        else np.nan
    )

    site_median = (
        site_energy.median()
        if len(site_energy) > 0
        else np.nan
    )

    site_completed_count = len(
        df[
            (connection_utc < prediction_time)
            & (disconnect_utc <= prediction_time)
        ]
    )

    active_sessions = int(
        (
            (connection_utc < prediction_time)
            & (disconnect_utc > prediction_time)
        ).sum()
    )

    user_energy = recent20[
        "kWhDelivered"
    ].astype(float)

    user_last_energy = float(
        recent20.iloc[-1]["kWhDelivered"]
    )

    current_features = [

        time_features["hour_sin"],
        time_features["hour_cos"],
        time_features["weekday_sin"],
        time_features["weekday_cos"],
        time_features["is_weekend"],
        time_features["month"],

        site_mean,
        site_median,
        site_completed_count,
        active_sessions,

        len(user_history),
        user_energy.mean(),
        user_energy.median(),
        user_last_energy,
    ]

    current_features = np.asarray(
        current_features,
        dtype=np.float32
    )

    # ------------------------------------------------------
    # MODEL PREDICTION
    # ------------------------------------------------------

    predicted_energy = predict_energy(
        sequence,
        current_features
    )

    return {
        "prediction": predicted_energy,
        "history_count": len(user_history),
        "user_mean": float(user_energy.mean()),
        "user_median": float(user_energy.median()),
        "last_session_energy": user_last_energy,
        "site_mean": float(site_mean),
        "site_median": float(site_median),
        "prediction_time": prediction_time,
        "recent_sessions": recent20,
    }
