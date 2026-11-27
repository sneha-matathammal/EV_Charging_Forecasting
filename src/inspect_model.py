
"""
Inspect the saved Random Forest model.

This script displays the number of input features,
their reconstructed names, and feature importance scores.
"""

import os
import joblib
import pandas as pd


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "ev_charging_random_forest.pkl"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR, "results", "random_forest_feature_inspection.csv"
)


def main():

    print("=" * 65)
    print("RANDOM FOREST MODEL INPUT INSPECTION")
    print("=" * 65)

    model = joblib.load(MODEL_PATH)

    # History features: 5 previous sessions × 5 features
    history_features = [
        "kWhDelivered",
        "hour_sin",
        "hour_cos",
        "weekday_sin",
        "weekday_cos",
    ]

    sequence_length = 5

    sequence_feature_names = []

    for session_number in range(sequence_length):

        for feature in history_features:

            sequence_feature_names.append(
                f"history_{feature}_session{session_number + 1}"
            )

    # Current contextual features
    current_features = [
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

    feature_names = sequence_feature_names + current_features

    # Verify feature count
    if len(feature_names) != model.n_features_in_:

        raise ValueError(
            f"Feature mismatch! Model expects {model.n_features_in_} "
            f"features, but {len(feature_names)} names were generated."
        )

    print("\nNumber of input features:", model.n_features_in_)

    print("\nFeature names:")

    for index, name in enumerate(feature_names, start=1):

        print(f"{index:02d}. {name}")

    print("\nGenerating feature importance report...")

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_,
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    print("\nTOP 15 FEATURES")
    print("-" * 65)

    print(
        importance_df.head(15).round(5).to_string(index=False)
    )

    importance_df.to_csv(OUTPUT_PATH, index=False)

    print("\nFeature inspection saved to:")
    print(OUTPUT_PATH)

    print("\nInspection completed successfully.")


if __name__ == "__main__":
    main()
