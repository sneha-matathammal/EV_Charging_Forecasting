
"""
File Name: prepare_lstm_data.py

Purpose:
--------
Prepare leakage-aware sequential data for EV charging
energy prediction at plug-in time.

Inputs:
--------
1. Previous completed charging sessions for the same user
2. Current time/calendar features
3. Historical user charging statistics
4. Historical site charging statistics

Target:
--------
kWhDelivered

Current-session user inputs are excluded.
"""

import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler

from data_loader import load_data


# ==================================================
# PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"

RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


# ==================================================
# SETTINGS
# ==================================================

SEQUENCE_LENGTH = 5

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15


TARGET = "kWhDelivered"


# Features taken from the user's previous sessions
SEQUENCE_FEATURES = [
    "kWhDelivered",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos"
]


# Features available at the current plug-in time
CURRENT_FEATURES = [
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "is_weekend",
    "month",
    "site_previous_mean20",
    "site_previous_median20",
    "site_completed_count",
    "active_sessions_at_plugin",
    "user_completed_count",
    "user_previous_mean20",
    "user_previous_median20",
    "user_previous_session_energy"
]


# ==================================================
# LOAD DATA
# ==================================================

def load_datasets():

    print("Loading original dataset...")

    original_df = load_data()

    feature_path = RESULTS_DIR / "option_b_features.csv"

    print("Loading engineered features...")

    feature_df = pd.read_csv(feature_path)

    if len(original_df) != len(feature_df):
        raise ValueError(
            "Original and feature dataset row counts do not match."
        )

    if not np.allclose(
        original_df[TARGET].to_numpy(dtype=float),
        feature_df[TARGET].to_numpy(dtype=float),
        equal_nan=True
    ):
        raise ValueError(
            "Target alignment check failed."
        )

    print("Datasets loaded and alignment verified.")

    return original_df, feature_df


# ==================================================
# CREATE SEQUENCES
# ==================================================

def create_sequences(original_df, feature_df):

    print("\nPreparing user charging sequences...")

    original_df = original_df.reset_index(drop=True)
    feature_df = feature_df.reset_index(drop=True)

    connection = pd.to_datetime(
        original_df["connectionTime"],
        errors="coerce"
    )

    disconnect = pd.to_datetime(
        original_df["disconnectTime"],
        errors="coerce"
    )

    user_ids = original_df["userID"].to_numpy()

    session_ids = original_df["sessionID"].astype(str).to_numpy()

    sequence_values = feature_df[
        SEQUENCE_FEATURES
    ].to_numpy(dtype=float)

    current_values = feature_df[
        CURRENT_FEATURES
    ].to_numpy(dtype=float)

    targets = feature_df[TARGET].to_numpy(dtype=float)

    X_sequences = []
    X_current = []
    y_values = []

    sample_indices = []
    sample_session_ids = []
    sample_timestamps = []

    n = len(original_df)

    for i in range(n):

        current_user = user_ids[i]

        # Unknown users cannot have personal history
        if pd.isna(current_user):
            continue

        current_time = connection.iloc[i]

        # Only earlier sessions from this same user
        same_user_mask = (
            user_ids[:i] == current_user
        )

        # Previous sessions must be completed
        completed_mask = (
            disconnect.iloc[:i] <= current_time
        ).to_numpy()

        valid_mask = (
            same_user_mask
            & completed_mask
        )

        previous_indices = np.where(valid_mask)[0]

        if len(previous_indices) == 0:
            continue

        # Sort previous sessions by actual completion time
        completion_times = disconnect.iloc[
            previous_indices
        ].to_numpy()

        order = np.argsort(completion_times)

        previous_indices = previous_indices[order]

        # Keep the most recent 5 completed sessions
        recent_indices = previous_indices[
            -SEQUENCE_LENGTH:
        ]

        history = sequence_values[
            recent_indices
        ]

        # Pad missing sequence positions at the beginning
        if len(history) < SEQUENCE_LENGTH:

            padding = np.zeros(
                (
                    SEQUENCE_LENGTH - len(history),
                    len(SEQUENCE_FEATURES)
                )
            )

            history = np.vstack(
                [padding, history]
            )

        X_sequences.append(history)

        X_current.append(
            current_values[i]
        )

        y_values.append(
            targets[i]
        )

        sample_indices.append(i)

        sample_session_ids.append(
            session_ids[i]
        )

        sample_timestamps.append(
            current_time
        )

    X_sequences = np.asarray(
        X_sequences,
        dtype=np.float32
    )

    X_current = np.asarray(
        X_current,
        dtype=np.float32
    )

    y_values = np.asarray(
        y_values,
        dtype=np.float32
    )

    sample_indices = np.asarray(
        sample_indices
    )

    sample_session_ids = np.asarray(
        sample_session_ids
    )

    sample_timestamps = np.asarray(
        sample_timestamps,
        dtype="datetime64[ns]"
    )

    print("Sequence preparation completed.")

    print("Sequence shape:", X_sequences.shape)

    print("Current input shape:", X_current.shape)

    print("Target shape:", y_values.shape)

    return (
        X_sequences,
        X_current,
        y_values,
        sample_indices,
        sample_session_ids,
        sample_timestamps
    )


# ==================================================
# CHRONOLOGICAL SPLIT
# ==================================================

def chronological_split(
    X_seq,
    X_current,
    y,
    sample_indices,
    sample_session_ids,
    timestamps
):

    print("\nPerforming chronological split...")

    order = np.argsort(timestamps)

    X_seq = X_seq[order]
    X_current = X_current[order]
    y = y[order]

    sample_indices = sample_indices[order]
    sample_session_ids = sample_session_ids[order]
    timestamps = timestamps[order]

    n = len(y)

    train_end = int(n * TRAIN_RATIO)

    val_end = int(
        n * (TRAIN_RATIO + VAL_RATIO)
    )

    split_data = {

        "X_seq_train": X_seq[:train_end],
        "X_seq_val": X_seq[train_end:val_end],
        "X_seq_test": X_seq[val_end:],

        "X_current_train": X_current[:train_end],
        "X_current_val": X_current[train_end:val_end],
        "X_current_test": X_current[val_end:],

        "y_train": y[:train_end],
        "y_val": y[train_end:val_end],
        "y_test": y[val_end:],

        "indices_train": sample_indices[:train_end],
        "indices_val": sample_indices[train_end:val_end],
        "indices_test": sample_indices[val_end:],

        "session_ids_train": sample_session_ids[:train_end],
        "session_ids_val": sample_session_ids[train_end:val_end],
        "session_ids_test": sample_session_ids[val_end:],

        "timestamps_train": timestamps[:train_end],
        "timestamps_val": timestamps[train_end:val_end],
        "timestamps_test": timestamps[val_end:]
    }

    print("Training:", len(split_data["y_train"]))
    print("Validation:", len(split_data["y_val"]))
    print("Testing:", len(split_data["y_test"]))

    return split_data


# ==================================================
# SCALE DATA
# ==================================================

def scale_data(split_data):

    print("\nScaling data...")

    from sklearn.impute import SimpleImputer

    sequence_scaler = StandardScaler()
    current_imputer = SimpleImputer(strategy="median")
    current_scaler = StandardScaler()
    target_scaler = StandardScaler()

    # Fit sequence scaler using training data only
    train_seq = split_data["X_seq_train"]

    sequence_scaler.fit(
        train_seq.reshape(
            -1,
            train_seq.shape[-1]
        )
    )

    # Handle missing current features using training medians
    current_imputer.fit(
        split_data["X_current_train"]
    )

    train_current_imputed = current_imputer.transform(
        split_data["X_current_train"]
    )

    current_scaler.fit(
        train_current_imputed
    )

    target_scaler.fit(
        split_data["y_train"].reshape(-1, 1)
    )

    for split in ["train", "val", "test"]:

        X_seq = split_data[f"X_seq_{split}"]

        X_current = split_data[f"X_current_{split}"]

        y = split_data[f"y_{split}"]

        # Scale sequence features
        X_seq_scaled = sequence_scaler.transform(
            X_seq.reshape(
                -1,
                X_seq.shape[-1]
            )
        ).reshape(X_seq.shape)

        # Impute current features
        X_current_imputed = current_imputer.transform(
            X_current
        )

        # Scale current features
        X_current_scaled = current_scaler.transform(
            X_current_imputed
        )

        # Scale target
        y_scaled = target_scaler.transform(
            y.reshape(-1, 1)
        ).flatten()

        split_data[f"X_seq_{split}"] = (
            X_seq_scaled.astype(np.float32)
        )

        split_data[f"X_current_{split}"] = (
            X_current_scaled.astype(np.float32)
        )

        split_data[f"y_{split}"] = (
            y_scaled.astype(np.float32)
        )

    # Save all preprocessing objects
    joblib.dump(
        sequence_scaler,
        MODELS_DIR / "lstm_sequence_scaler.pkl"
    )

    joblib.dump(
        current_imputer,
        MODELS_DIR / "lstm_current_imputer.pkl"
    )

    joblib.dump(
        current_scaler,
        MODELS_DIR / "lstm_current_scaler.pkl"
    )

    joblib.dump(
        target_scaler,
        MODELS_DIR / "lstm_target_scaler.pkl"
    )

    print("Scalers and imputer saved successfully.")

    return split_data


# ==================================================
# SAVE PREPARED DATA
# ==================================================

def save_prepared_data(split_data):

    output_path = (
        RESULTS_DIR / "lstm_prepared_data.npz"
    )

    np.savez_compressed(
        output_path,
        **split_data
    )

    print("\nPrepared data saved successfully.")

    print("Path:", output_path)


# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":

    original_df, feature_df = load_datasets()

    (
        X_sequences,
        X_current,
        y_values,
        sample_indices,
        sample_session_ids,
        sample_timestamps
    ) = create_sequences(
        original_df,
        feature_df
    )

    split_data = chronological_split(
        X_sequences,
        X_current,
        y_values,
        sample_indices,
        sample_session_ids,
        sample_timestamps
    )

    split_data = scale_data(
        split_data
    )

    save_prepared_data(
        split_data
    )

    print("\n" + "=" * 60)
    print("LSTM DATA PREPARATION COMPLETED")
    print("=" * 60)
