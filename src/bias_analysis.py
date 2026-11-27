
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

PREDICTION_PATH = BASE_DIR / "results" / "validation_predictions.csv"
FEATURE_PATH = BASE_DIR / "results" / "option_b_features.csv"

print("Loading validation predictions...")
predictions = pd.read_csv(PREDICTION_PATH)
features = pd.read_csv(FEATURE_PATH)

# Recreate the training split to calculate the baseline
train_end = int(len(features) * 0.70)

training_data = features.iloc[:train_end]
baseline_prediction = training_data["kWhDelivered"].median()

# Calculate signed prediction error
# Positive = overprediction
# Negative = underprediction

predictions["Signed_Error"] = (
    predictions["Predicted_kWh"] - predictions["kWhDelivered"]
)

predictions["Baseline_Prediction"] = baseline_prediction
predictions["Baseline_Error"] = (
    predictions["kWhDelivered"] - baseline_prediction
).abs()

predictions["Model_Error"] = (
    predictions["Predicted_kWh"] - predictions["kWhDelivered"]
).abs()

print("\n" + "=" * 65)
print("MODEL BIAS ANALYSIS")
print("=" * 65)

print(f"\nTraining median baseline: {baseline_prediction:.3f} kWh")

# ------------------------------------------------
# 1. Model overprediction and underprediction
# ------------------------------------------------

print("\n--- Overall Prediction Bias ---")

overprediction = (predictions["Signed_Error"] > 0).sum()
underprediction = (predictions["Signed_Error"] < 0).sum()
exact = (predictions["Signed_Error"] == 0).sum()

print(f"Overpredictions: {overprediction}")
print(f"Underpredictions: {underprediction}")
print(f"Exact predictions: {exact}")

print(
    f"Average signed error: "
    f"{predictions['Signed_Error'].mean():.3f} kWh"
)

# ------------------------------------------------
# 2. Model vs baseline by energy category
# ------------------------------------------------

print("\n--- Model vs Baseline by Energy Category ---")

predictions["Energy_Category"] = pd.cut(
    predictions["kWhDelivered"],
    bins=[0, 3, 7, 15, float("inf")],
    labels=["Small", "Medium", "Large", "Very Large"]
)

category_comparison = predictions.groupby(
    "Energy_Category", observed=False
).agg(
    Sessions=("kWhDelivered", "count"),
    Actual_Mean=("kWhDelivered", "mean"),
    Predicted_Mean=("Predicted_kWh", "mean"),
    Model_MAE=("Model_Error", "mean"),
    Baseline_MAE=("Baseline_Error", "mean"),
    Signed_Error=("Signed_Error", "mean")
)

print(category_comparison.round(3))

# ------------------------------------------------
# 3. Model performance with and without user history
# ------------------------------------------------

print("\n--- User History Comparison ---")

predictions["User_History"] = (
    predictions["user_completed_count"] > 0
)

history_comparison = predictions.groupby(
    "User_History"
).agg(
    Sessions=("kWhDelivered", "count"),
    Model_MAE=("Model_Error", "mean"),
    Baseline_MAE=("Baseline_Error", "mean"),
    Average_Actual=("kWhDelivered", "mean"),
    Average_Predicted=("Predicted_kWh", "mean")
)

print(history_comparison.round(3))

# ------------------------------------------------
# 4. Top 10 worst predictions with error direction
# ------------------------------------------------

print("\n--- Top 10 Worst Predictions ---")

worst = predictions.sort_values(
    "Model_Error", ascending=False
).head(10)

columns = [
    "kWhDelivered",
    "Predicted_kWh",
    "Model_Error",
    "Signed_Error",
    "requested_kwh",
    "minutes_available",
    "user_previous_mean20",
    "user_completed_count"
]

print(worst[columns].round(3).to_string())

print("\nBias analysis completed.")
