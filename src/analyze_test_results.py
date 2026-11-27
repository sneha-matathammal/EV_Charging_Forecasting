
"""
Analyze the differences between training, validation and test datasets
and investigate Random Forest and LSTM test errors.
"""

import os
import numpy as np
import pandas as pd
import joblib


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "results", "lstm_prepared_data.npz")
SCALER_PATH = os.path.join(BASE_DIR, "models", "lstm_target_scaler.pkl")
TEST_RESULTS_PATH = os.path.join(BASE_DIR, "results", "final_test_predictions.csv")


def main():

    print("=" * 70)
    print("EV CHARGING TEST RESULT DIAGNOSTICS")
    print("=" * 70)

    # Load prepared datasets
    data = np.load(DATA_PATH, allow_pickle=True)

    # Load target scaler
    target_scaler = joblib.load(SCALER_PATH)

    # Convert scaled targets back to original kWh
    train_actual = target_scaler.inverse_transform(
        data["y_train"].reshape(-1, 1)
    ).flatten()

    val_actual = target_scaler.inverse_transform(
        data["y_val"].reshape(-1, 1)
    ).flatten()

    test_actual = target_scaler.inverse_transform(
        data["y_test"].reshape(-1, 1)
    ).flatten()

    # --------------------------------------------------
    # 1. Dataset distribution
    # --------------------------------------------------

    print("\n1. ENERGY DISTRIBUTION")
    print("-" * 70)

    datasets = {
        "Training": train_actual,
        "Validation": val_actual,
        "Test": test_actual,
    }

    distribution_results = []

    for name, values in datasets.items():

        print(f"\n{name} dataset")

        print("Samples:", len(values))
        print("Mean kWh:", round(np.mean(values), 4))
        print("Median kWh:", round(np.median(values), 4))
        print("Std kWh:", round(np.std(values), 4))
        print("Minimum:", round(np.min(values), 4))
        print("Maximum:", round(np.max(values), 4))

        print("90th percentile:", round(np.percentile(values, 90), 4))
        print("95th percentile:", round(np.percentile(values, 95), 4))

        distribution_results.append({
            "Dataset": name,
            "Samples": len(values),
            "Mean_kWh": np.mean(values),
            "Median_kWh": np.median(values),
            "Std_kWh": np.std(values),
            "Min_kWh": np.min(values),
            "Max_kWh": np.max(values),
            "90th_Percentile": np.percentile(values, 90),
            "95th_Percentile": np.percentile(values, 95),
        })

    # --------------------------------------------------
    # 2. High-energy session comparison
    # --------------------------------------------------

    print("\n\n2. HIGH-ENERGY SESSION COMPARISON")
    print("-" * 70)

    for name, values in datasets.items():

        high_energy_count = np.sum(values > 20)

        percentage = (high_energy_count / len(values)) * 100

        print(
            f"{name}: sessions above 20 kWh = "
            f"{high_energy_count} ({percentage:.2f}%)"
        )

    # --------------------------------------------------
    # 3. Test prediction errors
    # --------------------------------------------------

    print("\n\n3. TEST PREDICTION ERROR ANALYSIS")
    print("-" * 70)

    predictions = pd.read_csv(TEST_RESULTS_PATH)

    predictions["RF_Error"] = (
        predictions["random_forest_prediction_kWh"]
        - predictions["actual_kWh"]
    )

    predictions["RF_Absolute_Error"] = (
        predictions["RF_Error"].abs()
    )

    predictions["LSTM_Error"] = (
        predictions["lstm_prediction_kWh"]
        - predictions["actual_kWh"]
    )

    predictions["LSTM_Absolute_Error"] = (
        predictions["LSTM_Error"].abs()
    )

    print("\nRandom Forest error statistics:")
    print(predictions["RF_Absolute_Error"].describe().round(4))

    print("\nLSTM error statistics:")
    print(predictions["LSTM_Absolute_Error"].describe().round(4))

    # --------------------------------------------------
    # 4. Error by energy consumption group
    # --------------------------------------------------

    print("\n\n4. RANDOM FOREST ERROR BY ACTUAL ENERGY")
    print("-" * 70)

    predictions["Energy_Group"] = pd.cut(
        predictions["actual_kWh"],
        bins=[0, 5, 10, 20, 40, float("inf")],
        labels=[
            "0-5 kWh",
            "5-10 kWh",
            "10-20 kWh",
            "20-40 kWh",
            "40+ kWh",
        ],
        include_lowest=True
    )

    group_results = predictions.groupby(
        "Energy_Group", observed=False
    ).agg(
        Session_Count=("actual_kWh", "count"),
        Mean_Actual=("actual_kWh", "mean"),
        RF_MAE=("RF_Absolute_Error", "mean"),
        LSTM_MAE=("LSTM_Absolute_Error", "mean"),
    )

    print(group_results.round(4).to_string())

    # --------------------------------------------------
    # 5. Worst Random Forest predictions
    # --------------------------------------------------

    print("\n\n5. TEN LARGEST RANDOM FOREST ERRORS")
    print("-" * 70)

    worst = predictions.nlargest(
        10, "RF_Absolute_Error"
    )[
        [
            "sessionID",
            "actual_kWh",
            "random_forest_prediction_kWh",
            "RF_Absolute_Error",
            "lstm_prediction_kWh",
            "LSTM_Absolute_Error",
        ]
    ]

    print(worst.round(4).to_string(index=False))

    # --------------------------------------------------
    # 6. Save diagnostic reports
    # --------------------------------------------------

    distribution_df = pd.DataFrame(distribution_results)

    distribution_path = os.path.join(
        BASE_DIR,
        "results",
        "dataset_distribution_analysis.csv"
    )

    error_path = os.path.join(
        BASE_DIR,
        "results",
        "test_error_analysis.csv"
    )

    distribution_df.to_csv(distribution_path, index=False)

    predictions.to_csv(error_path, index=False)

    print("\n\nDiagnostic files saved:")
    print(distribution_path)
    print(error_path)

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    main()
