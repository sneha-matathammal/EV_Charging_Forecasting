
"""
==========================================================
File Name : compare_models.py

Purpose:
--------
Compare LSTM and Random Forest validation predictions
using identical validation sessions.

Includes:
1. Session alignment verification
2. MAE, RMSE, R2
3. Median baseline
4. Percentage predictions within 3 kWh
5. Per-session error comparison

==========================================================
"""

import os
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ----------------------------------------------------------
# PATHS
# ----------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LSTM_PATH = os.path.join(
    BASE_DIR, "results", "lstm_validation_predictions.csv"
)

RF_PATH = os.path.join(
    BASE_DIR, "results", "random_forest_validation_predictions.csv"
)

DATA_PATH = os.path.join(
    BASE_DIR, "results", "lstm_prepared_data.npz"
)

SCALER_PATH = os.path.join(
    BASE_DIR, "models", "lstm_target_scaler.pkl"
)

COMPARISON_PATH = os.path.join(
    BASE_DIR, "results", "model_comparison_validation.csv"
)

DETAIL_PATH = os.path.join(
    BASE_DIR, "results", "model_comparison_validation_details.csv"
)


# ----------------------------------------------------------
# METRICS
# ----------------------------------------------------------

def evaluate_model(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(mean_squared_error(actual, predicted))

    r2 = r2_score(actual, predicted)

    within_3_kwh = np.mean(
        np.abs(actual - predicted) <= 3
    ) * 100

    return {
        "MAE_kWh": mae,
        "RMSE_kWh": rmse,
        "R2": r2,
        "Within_3kWh_Percent": within_3_kwh
    }


# ----------------------------------------------------------
# LOAD AND ALIGN PREDICTIONS
# ----------------------------------------------------------

def load_predictions():

    print("Loading validation predictions...")

    lstm_df = pd.read_csv(LSTM_PATH)

    rf_df = pd.read_csv(RF_PATH)

    required_columns = [
        "sessionID",
        "actual_kWh",
        "predicted_kWh"
    ]

    for column in required_columns:

        if column not in lstm_df.columns:
            raise ValueError(
                f"Missing column in LSTM predictions: {column}"
            )

        if column not in rf_df.columns:
            raise ValueError(
                f"Missing column in Random Forest predictions: {column}"
            )

    # Ensure session IDs are consistently represented
    lstm_df["sessionID"] = lstm_df["sessionID"].astype(str)

    rf_df["sessionID"] = rf_df["sessionID"].astype(str)

    # Each validation session should appear only once
    if lstm_df["sessionID"].duplicated().any():
        raise ValueError("Duplicate session IDs found in LSTM predictions.")

    if rf_df["sessionID"].duplicated().any():
        raise ValueError("Duplicate session IDs found in RF predictions.")

    # Check validation sample counts
    if len(lstm_df) != len(rf_df):
        raise ValueError(
            "LSTM and RF prediction counts do not match."
        )

    # Merge by session ID, not row position
    merged = lstm_df.merge(
        rf_df,
        on="sessionID",
        how="inner",
        suffixes=("_lstm", "_rf"),
        validate="one_to_one"
    )

    if len(merged) != len(lstm_df):
        raise ValueError(
            "Some validation session IDs do not match between models."
        )

    # Verify that actual targets are identical
    actual_lstm = merged["actual_kWh_lstm"].values

    actual_rf = merged["actual_kWh_rf"].values

    if not np.allclose(
        actual_lstm,
        actual_rf,
        atol=1e-5
    ):
        raise ValueError(
            "Actual target values differ between models."
        )

    # Check timestamps if both prediction files contain them
    if "timestamp_lstm" in merged.columns and "timestamp_rf" in merged.columns:

        if not (
            merged["timestamp_lstm"].astype(str).values
            == merged["timestamp_rf"].astype(str).values
        ).all():

            raise ValueError(
                "Validation timestamps do not match between models."
            )

    print("Validation alignment verified successfully.")

    print("Matched validation sessions:", len(merged))

    return merged


# ----------------------------------------------------------
# MEDIAN BASELINE
# ----------------------------------------------------------

def calculate_median_baseline():

    print("\nCalculating median baseline...")

    data = np.load(DATA_PATH)

    target_scaler = joblib.load(SCALER_PATH)

    y_train_scaled = data["y_train"]

    y_train = target_scaler.inverse_transform(
        y_train_scaled.reshape(-1, 1)
    ).ravel()

    y_val_scaled = data["y_val"]

    y_val = target_scaler.inverse_transform(
        y_val_scaled.reshape(-1, 1)
    ).ravel()

    # Median baseline is calculated from training data only
    training_median = np.median(y_train)

    predictions = np.full(
        len(y_val),
        training_median
    )

    return y_val, predictions


# ----------------------------------------------------------
# COMPARE MODELS
# ----------------------------------------------------------

def compare_models():

    print("=" * 65)
    print("EV CHARGING MODEL COMPARISON")
    print("=" * 65)

    merged = load_predictions()

    actual = merged["actual_kWh_lstm"].values

    lstm_predictions = merged["predicted_kWh_lstm"].values

    rf_predictions = merged["predicted_kWh_rf"].values

    # ------------------------------------------------------
    # EVALUATION
    # ------------------------------------------------------

    lstm_metrics = evaluate_model(
        actual,
        lstm_predictions
    )

    rf_metrics = evaluate_model(
        actual,
        rf_predictions
    )

    baseline_actual, baseline_predictions = calculate_median_baseline()

    # Ensure baseline target order is same as merged validation
    if not np.allclose(
        actual,
        baseline_actual,
        atol=1e-5
    ):

        raise ValueError(
            "Validation targets are not aligned with baseline."
        )

    baseline_metrics = evaluate_model(
        baseline_actual,
        baseline_predictions
    )

    # ------------------------------------------------------
    # CREATE COMPARISON TABLE
    # ------------------------------------------------------

    comparison = pd.DataFrame([
        {
            "Model": "Median Baseline",
            **baseline_metrics
        },
        {
            "Model": "LSTM",
            **lstm_metrics
        },
        {
            "Model": "Random Forest",
            **rf_metrics
        }
    ])

    comparison.to_csv(
        COMPARISON_PATH,
        index=False
    )

    # ------------------------------------------------------
    # PER-SESSION COMPARISON
    # ------------------------------------------------------

    details = pd.DataFrame({

        "sessionID": merged["sessionID"],

        "actual_kWh": actual,

        "lstm_predicted_kWh": lstm_predictions,

        "random_forest_predicted_kWh": rf_predictions,

        "lstm_absolute_error": np.abs(
            actual - lstm_predictions
        ),

        "random_forest_absolute_error": np.abs(
            actual - rf_predictions
        ),

        "RF_better": (
            np.abs(actual - rf_predictions)
            < np.abs(actual - lstm_predictions)
        )
    })

    details.to_csv(
        DETAIL_PATH,
        index=False
    )

    # ------------------------------------------------------
    # DISPLAY RESULTS
    # ------------------------------------------------------

    print("\n" + "=" * 65)

    print("VALIDATION RESULTS")

    print("=" * 65)

    print(
        comparison.round(4).to_string(index=False)
    )

    # ------------------------------------------------------
    # MODEL WIN RATE
    # ------------------------------------------------------

        # ------------------------------------------------------
    # MODEL WIN RATE - CORRECTED
    # ------------------------------------------------------

    rf_errors = details["random_forest_absolute_error"].values

    lstm_errors = details["lstm_absolute_error"].values

    # Random Forest wins when its error is smaller
    rf_wins = np.sum(rf_errors < lstm_errors)

    # LSTM wins when its error is smaller
    lstm_wins = np.sum(lstm_errors < rf_errors)

    # Tie when errors are practically equal
    ties = np.sum(np.isclose(
        rf_errors,
        lstm_errors,
        atol=1e-8
    ))

    print("\n" + "=" * 65)

    print("PER-SESSION ERROR COMPARISON")

    print("=" * 65)

    print(f"Random Forest wins : {rf_wins}")
    print(f"LSTM wins         : {lstm_wins}")
    print(f"Ties              : {ties}")

    print(
        f"Random Forest wins : "
        f"{(rf_wins / len(details)) * 100:.2f}%"
    )

    print(
        f"LSTM wins         : "
        f"{(lstm_wins / len(details)) * 100:.2f}%"
    )

    print(
        f"Ties              : "
        f"{(ties / len(details)) * 100:.2f}%"
    )

# ----------------------------------------------------------
# MAIN
# ----------------------------------------------------------

if __name__ == "__main__":

    compare_models()
