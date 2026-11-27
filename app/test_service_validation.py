
"""
Compare the prediction service against an original Random Forest
validation prediction for the same charging session.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_loader import load_data
from prediction_service import generate_prediction


def main():

    print("=" * 65)
    print("VALIDATION PREDICTION SERVICE CHECK")
    print("=" * 65)

    # Load original dataset
    original_df = load_data()

    # Load prepared validation data
    data = np.load(
        BASE_DIR / "results" / "lstm_prepared_data.npz"
    )

    # Load Random Forest validation predictions
    validation_predictions = pd.read_csv(
        BASE_DIR
        / "results"
        / "random_forest_validation_predictions.csv"
    )

    validation_indices = data["indices_val"]
    validation_timestamps = data["timestamps_val"]

    connection_times = pd.to_datetime(
        original_df["connectionTime"],
        errors="coerce"
    )

    selected_index = None

    # Find a validation session with a unique plug-in timestamp
    # and a valid user ID.
    for j, row_index in enumerate(validation_indices):

        row_index = int(row_index)

        if row_index < 0 or row_index >= len(original_df):
            continue

        timestamp = connection_times.iloc[row_index]
        user_id = original_df.iloc[row_index]["userID"]

        if pd.isna(timestamp) or pd.isna(user_id):
            continue

        same_time_count = (
            connection_times == timestamp
        ).sum()

        if same_time_count == 1:
            selected_index = j
            break

    if selected_index is None:
        print("No suitable validation record was found.")
        return

    # Get the actual original dataset row
    original_row_index = int(
        validation_indices[selected_index]
    )

    selected_row = original_df.iloc[original_row_index]

    # IMPORTANT: Get the actual userID, not the sessionID.
    selected_user = selected_row["userID"]

    # Use the original session's plug-in timestamp.
    prediction_time = pd.Timestamp(
        selected_row["connectionTime"]
    )

    original_prediction = float(
        validation_predictions.iloc[selected_index][
            "predicted_kWh"
        ]
    )

    print("\nSelected validation record")
    print("-" * 45)
    print("Dataset row:", original_row_index)
    print("Actual user ID:", selected_user)
    print("Session ID:", selected_row["sessionID"])
    print("Prediction time:", prediction_time)

    # Run prediction service
    print("\nRunning prediction service...")

    result = generate_prediction(
        selected_user,
        prediction_time
    )

    service_prediction = float(
        result["prediction"]
    )

    difference = abs(
        original_prediction - service_prediction
    )

    print("\nPrediction comparison")
    print("-" * 45)

    print(
        f"Original RF prediction: {original_prediction:.6f} kWh"
    )

    print(
        f"Service prediction:     {service_prediction:.6f} kWh"
    )

    print(
        f"Difference:             {difference:.10f} kWh"
    )

    print("\nVerification")
    print("-" * 45)

    if difference < 0.0001:
        print("SUCCESS: Predictions match.")
    else:
        print("WARNING: Prediction mismatch detected.")
        print(
            "The prediction service and training pipeline "
            "may be using different historical features."
        )

    print("=" * 65)


if __name__ == "__main__":
    main()
