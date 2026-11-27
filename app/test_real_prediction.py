
"""
Verify the predictor against the original Random Forest
validation prediction using correctly restored inputs.
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from predictor import predict_energy


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "results" / "lstm_prepared_data.npz"

PREDICTIONS_PATH = (
    BASE_DIR
    / "results"
    / "random_forest_validation_predictions.csv"
)

MODELS_DIR = BASE_DIR / "models"


def main():

    print("=" * 60)
    print("REAL DATA PREDICTION VERIFICATION")
    print("=" * 60)

    # Load validation data (already scaled)
    data = np.load(DATA_PATH)

    previous_sessions_scaled = data["X_seq_val"][0]
    current_features_scaled = data["X_current_val"][0]

    actual_energy_scaled = data["y_val"][0]

    # Load original preprocessing objects
    sequence_scaler = joblib.load(
        MODELS_DIR / "lstm_sequence_scaler.pkl"
    )

    current_scaler = joblib.load(
        MODELS_DIR / "lstm_current_scaler.pkl"
    )

    target_scaler = joblib.load(
        MODELS_DIR / "lstm_target_scaler.pkl"
    )

    # Restore sequence features to their original values
    previous_sessions_raw = sequence_scaler.inverse_transform(
        previous_sessions_scaled
    )

    # Restore current features to original scaled-data units.
    # These were already imputed before scaling.
    current_features_raw = current_scaler.inverse_transform(
        current_features_scaled.reshape(1, -1)
    )[0]

    # Restore target to kWh
    actual_energy = target_scaler.inverse_transform(
        np.array([[actual_energy_scaled]])
    )[0][0]

    # Run prediction using our inference pipeline
    our_prediction = predict_energy(
        previous_sessions_raw,
        current_features_raw
    )

    # Load the original model validation prediction
    validation_df = pd.read_csv(
        PREDICTIONS_PATH
    )

    original_prediction = validation_df.iloc[0][
        "predicted_kWh"
    ]

    difference = abs(
        our_prediction - original_prediction
    )

    # ------------------------------------------------------
    # DISPLAY RESULTS
    # ------------------------------------------------------

    print("\nSample Results")
    print("-" * 40)

    print(
        f"Actual energy      : {actual_energy:.4f} kWh"
    )

    print(
        f"Our prediction     : {our_prediction:.4f} kWh"
    )

    print(
        f"Original RF output : {original_prediction:.4f} kWh"
    )

    print(
        f"Difference         : {difference:.10f} kWh"
    )

    print("\nVerification")
    print("-" * 40)

    if difference < 0.0001:

        print(
            "SUCCESS: Our predictor matches "
            "the original Random Forest."
        )

    else:

        print(
            "WARNING: Prediction mismatch remains."
        )

    print("=" * 60)


if __name__ == "__main__":
    main()
