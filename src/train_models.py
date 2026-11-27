
"""
File Name: train_models.py

Purpose:
--------
Train and compare machine learning models for Option B.

Prediction:
-----------
Predict EV charging energy (kWhDelivered)
at plug-in time.

Models:
--------
1. Median baseline
2. Linear Regression
3. Random Forest
4. Gradient Boosting
5. HistGradientBoosting

Important:
---------
Chronological split is used.
The test set is NOT used in this experiment.
"""

import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# --------------------------------------------------
# Paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results"

FEATURE_PATH = RESULTS_DIR / "option_b_features.csv"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Metrics
# --------------------------------------------------

def calculate_metrics(y_true, y_pred):

    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    r2 = r2_score(
        y_true,
        y_pred
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


# --------------------------------------------------
# Load feature data
# --------------------------------------------------

def load_feature_data():

    print("Loading feature dataset...")

    if not FEATURE_PATH.exists():

        raise FileNotFoundError(
            "Feature file not found. "
            "Run feature_engineering.py first."
        )

    df = pd.read_csv(FEATURE_PATH)

    print("Feature dataset loaded.")
    print("Shape:", df.shape)

    return df


# --------------------------------------------------
# Chronological splitting
# --------------------------------------------------

def split_data(df):

    print("\nSplitting dataset chronologically...")

    n = len(df)

    train_end = int(n * 0.70)

    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end].copy()

    val_df = df.iloc[train_end:val_end].copy()

    # Test set is reserved for final evaluation.
    test_df = df.iloc[val_end:].copy()

    print("\nSplit sizes:")

    print("Training:", len(train_df))

    print("Validation:", len(val_df))

    print("Test (reserved):", len(test_df))

    return train_df, val_df, test_df


# --------------------------------------------------
# Prepare X and y
# --------------------------------------------------

def prepare_xy(train_df, val_df):

    target_column = "kWhDelivered"

    feature_columns = [
        column
        for column in train_df.columns
        if column != target_column
    ]

    X_train = train_df[feature_columns]

    y_train = train_df[target_column]

    X_val = val_df[feature_columns]

    y_val = val_df[target_column]

    return (
        X_train,
        y_train,
        X_val,
        y_val,
        feature_columns
    )


# --------------------------------------------------
# Model definitions
# --------------------------------------------------

def build_models():

    models = {}

    # --------------------------------------------------
    # 1. Linear Regression
    # --------------------------------------------------

    models["Linear Regression"] = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True
            )
        ),

        (
            "scaler",
            StandardScaler()
        ),

        (
            "model",
            LinearRegression()
        )
    ])

    # --------------------------------------------------
    # 2. Random Forest
    # --------------------------------------------------

    models["Random Forest"] = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True
            )
        ),

        (
            "model",
            RandomForestRegressor(
                n_estimators=300,
                max_depth=12,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1
            )
        )
    ])

    # --------------------------------------------------
    # 3. Gradient Boosting
    # --------------------------------------------------

    models["Gradient Boosting"] = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True
            )
        ),

        (
            "model",
            GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                min_samples_leaf=10,
                loss="absolute_error",
                random_state=42
            )
        )
    ])

    # --------------------------------------------------
    # 4. Histogram Gradient Boosting
    # --------------------------------------------------

    models["HistGradientBoosting"] = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True
            )
        ),

        (
            "model",
            HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=200,
                learning_rate=0.05,
                max_leaf_nodes=15,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=42
            )
        )
    ])

    return models


# --------------------------------------------------
# Training and validation
# --------------------------------------------------

def train_and_compare():

    df = load_feature_data()

    train_df, val_df, test_df = split_data(df)

    (
        X_train,
        y_train,
        X_val,
        y_val,
        feature_columns
    ) = prepare_xy(
        train_df,
        val_df
    )

    print("\nNumber of features:", len(feature_columns))

    print("\nTraining models...")

    results = []

    # --------------------------------------------------
    # Median baseline
    # --------------------------------------------------

    baseline_value = y_train.median()

    baseline_predictions = np.full(
        len(y_val),
        baseline_value
    )

    baseline_metrics = calculate_metrics(
        y_val,
        baseline_predictions
    )

    results.append({
        "Model": "Median Baseline",
        **baseline_metrics
    })

    print("\nMedian baseline completed.")

    # --------------------------------------------------
    # Train machine learning models
    # --------------------------------------------------

    models = build_models()

    for model_name, model in models.items():

        print(
            f"\nTraining {model_name}..."
        )

        model.fit(
            X_train,
            y_train
        )

        predictions = model.predict(
            X_val
        )

        metrics = calculate_metrics(
            y_val,
            predictions
        )

        results.append({
            "Model": model_name,
            **metrics
        })

        print(
            f"{model_name} completed."
        )

        print(
            f"Validation MAE: {metrics['MAE']:.4f}"
        )

    # --------------------------------------------------
    # Results table
    # --------------------------------------------------

    results_df = pd.DataFrame(
        results
    )

    results_df = results_df.sort_values(
        by="MAE",
        ascending=True
    ).reset_index(drop=True)

    results_df = results_df.round(4)

    print("\n" + "=" * 65)

    print("OPTION B - VALIDATION MODEL COMPARISON")

    print("=" * 65)

    print(
        results_df.to_string(
            index=False
        )
    )

    # --------------------------------------------------
    # Save results
    # --------------------------------------------------

    output_path = (
        RESULTS_DIR
        / "option_b_model_comparison.csv"
    )

    results_df.to_csv(
        output_path,
        index=False
    )

    print("\nResults saved to:")

    print(output_path)

    print("\nTest data remains untouched.")

    return results_df


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    train_and_compare()
