
"""
File Name: predictor.py

Purpose:
--------
Load the trained Random Forest model and predict energy consumption
for a new EV charging session.

Input:
------
1. Previous 5 completed charging sessions (5 features each)
2. Current session contextual features (14 features)

Output:
-------
Predicted energy consumption in kWh
"""

from pathlib import Path

import joblib
import numpy as np


# ==========================================================
# PATHS
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

MODEL_PATH = MODELS_DIR / "ev_charging_random_forest.pkl"

SEQUENCE_SCALER_PATH = (
    MODELS_DIR / "lstm_sequence_scaler.pkl"
)

CURRENT_IMPUTER_PATH = (
    MODELS_DIR / "lstm_current_imputer.pkl"
)

CURRENT_SCALER_PATH = (
    MODELS_DIR / "lstm_current_scaler.pkl"
)


# ==========================================================
# FEATURE INFORMATION
# ==========================================================

SEQUENCE_FEATURES = [
    "kWhDelivered",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
]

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
    "user_previous_session_energy",
]


# ==========================================================
# LOAD MODEL AND PREPROCESSING OBJECTS
# ==========================================================

def load_predictor_assets():

    required_files = [
        MODEL_PATH,
        SEQUENCE_SCALER_PATH,
        CURRENT_IMPUTER_PATH,
        CURRENT_SCALER_PATH,
    ]

    # Check that all required files exist
    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required model file not found: {file_path}"
            )

    model = joblib.load(MODEL_PATH)

    sequence_scaler = joblib.load(
        SEQUENCE_SCALER_PATH
    )

    current_imputer = joblib.load(
        CURRENT_IMPUTER_PATH
    )

    current_scaler = joblib.load(
        CURRENT_SCALER_PATH
    )

    return (
        model,
        sequence_scaler,
        current_imputer,
        current_scaler,
    )


# ==========================================================
# PREDICT ENERGY CONSUMPTION
# ==========================================================

def predict_energy(
    previous_sessions,
    current_features,
):

    """
    Predict the energy delivered for an EV charging session.

    Parameters
    ----------
    previous_sessions : array-like
        Shape (5, 5).

        Five previous sessions, each containing:
        kWhDelivered, hour_sin, hour_cos,
        weekday_sin, weekday_cos.

    current_features : array-like
        Shape (14,).

        Current session contextual features.

    Returns
    -------
    float
        Predicted energy consumption in kWh.
    """

    # Convert inputs into NumPy arrays
    previous_sessions = np.asarray(
        previous_sessions,
        dtype=np.float32
    )

    current_features = np.asarray(
        current_features,
        dtype=np.float32
    )

    # ------------------------------------------------------
    # VALIDATE INPUT SHAPES
    # ------------------------------------------------------

    if previous_sessions.shape != (5, 5):

        raise ValueError(
            "Previous sessions must have shape (5, 5). "
            f"Received {previous_sessions.shape}."
        )

    if current_features.shape != (14,):

        raise ValueError(
            "Current features must have shape (14,). "
            f"Received {current_features.shape}."
        )

    # ------------------------------------------------------
    # LOAD MODEL AND PREPROCESSORS
    # ------------------------------------------------------

    (
        model,
        sequence_scaler,
        current_imputer,
        current_scaler,
    ) = load_predictor_assets()

    # ------------------------------------------------------
    # SCALE PREVIOUS SESSION FEATURES
    # ------------------------------------------------------

    # Flatten from (5, 5) to (5, 5) for scaling each feature
    sequence_scaled = sequence_scaler.transform(
        previous_sessions
    )

    # Maintain the original 5-session structure
    sequence_scaled = sequence_scaled.reshape(
        1, 5, 5
    )

    # Flatten to 25 features for Random Forest
    sequence_flat = sequence_scaled.reshape(
        1, -1
    )

    # ------------------------------------------------------
    # PREPROCESS CURRENT SESSION FEATURES
    # ------------------------------------------------------

    current_features = current_features.reshape(
        1, -1
    )

    # Replace missing values using training-set medians
    current_imputed = current_imputer.transform(
        current_features
    )

    # Apply the same StandardScaler used during training
    current_scaled = current_scaler.transform(
        current_imputed
    )

    # ------------------------------------------------------
    # COMBINE ALL 39 FEATURES
    # ------------------------------------------------------

    model_input = np.concatenate(
        [
            sequence_flat,
            current_scaled,
        ],
        axis=1,
    )

    if model_input.shape != (1, 39):

        raise ValueError(
            "Unexpected Random Forest input shape: "
            f"{model_input.shape}"
        )

    # ------------------------------------------------------
    # PREDICT
    # ------------------------------------------------------

    prediction = model.predict(
        model_input
    )[0]

    # Energy consumption cannot be negative
    prediction = max(
        0.0,
        float(prediction)
    )

    return prediction
