
"""
Final evaluation of LSTM and Random Forest on the reserved test dataset.

This script:
1. Loads the saved test data and trained models.
2. Generates test predictions for both models.
3. Verifies session and target alignment.
4. Evaluates a training-median baseline.
5. Saves final metrics and predictions.
"""

import os
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "results", "lstm_prepared_data.npz")
FEATURE_PATH = os.path.join(BASE_DIR, "data","ev_charging.csv")

LSTM_MODEL_PATH = os.path.join(BASE_DIR, "models", "ev_charging_lstm.keras")
RF_MODEL_PATH = os.path.join(BASE_DIR, "models", "ev_charging_random_forest.pkl")
TARGET_SCALER_PATH = os.path.join(BASE_DIR, "models", "lstm_target_scaler.pkl")

OUTPUT_PATH = os.path.join(BASE_DIR, "results", "final_test_predictions.csv")
METRICS_PATH = os.path.join(BASE_DIR, "results", "final_test_metrics.csv")


def calculate_metrics(actual, predicted):
    return {
        "MAE_kWh": mean_absolute_error(actual, predicted),
        "RMSE_kWh": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
        "Within_3kWh_Percent": np.mean(
            np.abs(actual - predicted) <= 3
        ) * 100,
    }


def main():

    print("=" * 65)
    print("FINAL EV CHARGING MODEL TEST EVALUATION")
    print("=" * 65)

    print("\nLoading prepared data...")

    data = np.load(DATA_PATH, allow_pickle=True)

    X_seq_test = data["X_seq_test"]
    X_current_test = data["X_current_test"]

    X_seq_train = data["X_seq_train"]
    X_current_train = data["X_current_train"]

    y_train_scaled = data["y_train"]

    test_ids = data["session_ids_test"].astype(str)

    print("Test samples:", len(test_ids))

    print("\nLoading actual target values...")

    feature_df = pd.read_csv(FEATURE_PATH)

    feature_df["sessionID"] = feature_df["sessionID"].astype(str)

    test_df = feature_df[
        feature_df["sessionID"].isin(test_ids)
    ].copy()

    test_df = test_df.set_index("sessionID").loc[test_ids].reset_index()

    actual = test_df["kWhDelivered"].values.astype(float)

    if len(actual) != len(test_ids):
        raise ValueError("Test session alignment failed.")

    print("Test session alignment verified.")

    print("\nLoading trained models...")

    lstm_model = tf.keras.models.load_model(LSTM_MODEL_PATH)

    rf_model = joblib.load(RF_MODEL_PATH)

    target_scaler = joblib.load(TARGET_SCALER_PATH)

    print("Models loaded successfully.")

    print("\nGenerating LSTM test predictions...")

    lstm_scaled_predictions = lstm_model.predict(
        [X_seq_test, X_current_test],
        verbose=0
    ).reshape(-1)

    lstm_predictions = target_scaler.inverse_transform(
        lstm_scaled_predictions.reshape(-1, 1)
    ).reshape(-1)

    print("LSTM predictions completed.")

    print("\nGenerating Random Forest test predictions...")

    X_rf_test = np.concatenate(
        [
            X_seq_test.reshape(len(X_seq_test), -1),
            X_current_test,
        ],
        axis=1
    )

    rf_predictions = rf_model.predict(X_rf_test)

    print("Random Forest predictions completed.")

    # Training median baseline
    y_train_actual = target_scaler.inverse_transform(
        y_train_scaled.reshape(-1, 1)
    ).reshape(-1)

    median_prediction = np.median(y_train_actual)

    baseline_predictions = np.full(
        len(actual),
        median_prediction
    )

    results = {
        "Median Baseline": baseline_predictions,
        "LSTM": lstm_predictions,
        "Random Forest": rf_predictions,
    }

    print("\nCalculating final metrics...")

    metrics = []

    for model_name, predictions in results.items():

        model_metrics = calculate_metrics(actual, predictions)

        model_metrics["Model"] = model_name

        metrics.append(model_metrics)

    metrics_df = pd.DataFrame(metrics)

    metrics_df = metrics_df[
        [
            "Model",
            "MAE_kWh",
            "RMSE_kWh",
            "R2",
            "Within_3kWh_Percent",
        ]
    ]

    prediction_df = pd.DataFrame({
        "sessionID": test_ids,
        "actual_kWh": actual,
        "median_baseline_kWh": baseline_predictions,
        "lstm_prediction_kWh": lstm_predictions,
        "random_forest_prediction_kWh": rf_predictions,
    })

    # Save final test results
    metrics_df.to_csv(METRICS_PATH, index=False)
    prediction_df.to_csv(OUTPUT_PATH, index=False)

    print("\n" + "=" * 65)
    print("FINAL TEST RESULTS")
    print("=" * 65)

    print(metrics_df.round(4).to_string(index=False))

    print("\nResults saved:")
    print(METRICS_PATH)
    print(OUTPUT_PATH)

    print("\nTest evaluation completed successfully.")


if __name__ == "__main__":
    main()
