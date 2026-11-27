
"""
==========================================================
File Name : train_random_forest.py

Purpose:
--------
Train a Random Forest model for EV charging energy prediction.

The model uses:
1. Previous 5 charging sessions
2. Current session contextual features

The Random Forest uses exactly the same train/validation/test
samples as the LSTM, allowing a fair comparison.

Target:
--------
kWhDelivered

==========================================================
"""

import os
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ----------------------------------------------------------
# PATHS
# ----------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "results", "lstm_prepared_data.npz")

TARGET_SCALER_PATH = os.path.join(
    BASE_DIR, "models", "lstm_target_scaler.pkl"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "ev_charging_random_forest.pkl"
)

PREDICTIONS_PATH = os.path.join(
    BASE_DIR, "results", "random_forest_validation_predictions.csv"
)

METRICS_PATH = os.path.join(
    BASE_DIR, "results", "random_forest_validation_metrics.csv"
)

IMPORTANCE_PATH = os.path.join(
    BASE_DIR, "results", "random_forest_feature_importance.csv"
)


# ----------------------------------------------------------
# METRICS
# ----------------------------------------------------------

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(mean_squared_error(actual, predicted))

    r2 = r2_score(actual, predicted)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


# ----------------------------------------------------------
# LOAD DATA
# ----------------------------------------------------------

def load_prepared_data():

    print("Loading prepared LSTM data...")

    data = np.load(DATA_PATH)

    # Previous 5 sessions
    X_seq_train = data["X_seq_train"]
    X_seq_val = data["X_seq_val"]

    # Current-session contextual features
    X_current_train = data["X_current_train"]
    X_current_val = data["X_current_val"]

    # Targets
    y_train_scaled = data["y_train"]
    y_val_scaled = data["y_val"]

    # Session information
    session_ids_val = data["session_ids_val"]
    timestamps_val = data["timestamps_val"]

    # Flatten 3D historical sequence into 2D
    X_seq_train_flat = X_seq_train.reshape(
        X_seq_train.shape[0], -1
    )

    X_seq_val_flat = X_seq_val.reshape(
        X_seq_val.shape[0], -1
    )

    # Combine historical and current features
    X_train = np.concatenate(
        [X_seq_train_flat, X_current_train],
        axis=1
    )

    X_val = np.concatenate(
        [X_seq_val_flat, X_current_val],
        axis=1
    )

    # Convert scaled target values back to original kWh
    target_scaler = joblib.load(TARGET_SCALER_PATH)

    y_train = target_scaler.inverse_transform(
        y_train_scaled.reshape(-1, 1)
    ).ravel()

    y_val = target_scaler.inverse_transform(
        y_val_scaled.reshape(-1, 1)
    ).ravel()

    print("\nData loaded successfully.")

    print("Training features:", X_train.shape)
    print("Validation features:", X_val.shape)

    print("Training target:", y_train.shape)
    print("Validation target:", y_val.shape)

    print("Number of features:", X_train.shape[1])

    return (
        X_train,
        X_val,
        y_train,
        y_val,
        session_ids_val,
        timestamps_val
    )


# ----------------------------------------------------------
# TRAIN RANDOM FOREST
# ----------------------------------------------------------

def train_model():

    print("=" * 60)
    print("EV CHARGING RANDOM FOREST TRAINING")
    print("=" * 60)

    (
        X_train,
        X_val,
        y_train,
        y_val,
        session_ids_val,
        timestamps_val
    ) = load_prepared_data()

    print("\nBuilding Random Forest model...")

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=2,
        max_features=1.0,
        random_state=42,
        n_jobs=-1
    )

    print("\nStarting training...")

    model.fit(X_train, y_train)

    print("\nRandom Forest training completed.")

    # ------------------------------------------------------
    # SAVE MODEL
    # ------------------------------------------------------

    joblib.dump(model, MODEL_PATH)

    print("\nModel saved:")
    print(MODEL_PATH)

    # ------------------------------------------------------
    # VALIDATION PREDICTIONS
    # ------------------------------------------------------

    print("\nEvaluating validation data...")

    predictions = model.predict(X_val)

    # Energy consumption cannot be negative
    predictions = np.maximum(predictions, 0)

    metrics = calculate_metrics(y_val, predictions)

    print("\n" + "=" * 60)
    print("RANDOM FOREST VALIDATION RESULTS")
    print("=" * 60)

    print(f"MAE  : {metrics['MAE']:.4f} kWh")
    print(f"RMSE : {metrics['RMSE']:.4f} kWh")
    print(f"R2   : {metrics['R2']:.4f}")

    # ------------------------------------------------------
    # SAVE VALIDATION PREDICTIONS
    # ------------------------------------------------------

    prediction_df = pd.DataFrame({
        "sessionID": session_ids_val,
        "timestamp": timestamps_val,
        "actual_kWh": y_val,
        "predicted_kWh": predictions,
        "absolute_error": np.abs(y_val - predictions)
    })

    prediction_df.to_csv(PREDICTIONS_PATH, index=False)

    print("\nValidation predictions saved:")
    print(PREDICTIONS_PATH)

    # ------------------------------------------------------
    # SAVE METRICS
    # ------------------------------------------------------

    metrics_df = pd.DataFrame([{
        "Model": "Random Forest",
        "MAE": metrics["MAE"],
        "RMSE": metrics["RMSE"],
        "R2": metrics["R2"],
        "Training_Samples": len(y_train),
        "Validation_Samples": len(y_val)
    }])

    metrics_df.to_csv(METRICS_PATH, index=False)

    print("\nMetrics saved:")
    print(METRICS_PATH)

    # ------------------------------------------------------
    # FEATURE IMPORTANCE
    # ------------------------------------------------------

    sequence_feature_names = [
        "kWhDelivered",
        "hour_sin",
        "hour_cos",
        "weekday_sin",
        "weekday_cos"
    ]

    current_feature_names = [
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

    feature_names = [
        f"history_{name}_session{i}"
        for i in range(1, 6)
        for name in sequence_feature_names
    ] + current_feature_names

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        "importance",
        ascending=False
    )

    importance_df.to_csv(IMPORTANCE_PATH, index=False)

    print("\nTop 10 important features:")

    print(
        importance_df.head(10).to_string(index=False)
    )

    print("\nFeature importance saved:")
    print(IMPORTANCE_PATH)

    print("\n" + "=" * 60)
    print("RANDOM FOREST TRAINING COMPLETED")
    print("=" * 60)


# ----------------------------------------------------------
# MAIN
# ----------------------------------------------------------

if __name__ == "__main__":

    train_model()
