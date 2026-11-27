
"""
Analyze Random Forest prediction errors on the validation set.
The test dataset is still kept untouched.
"""

import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "results" / "option_b_features.csv"


print("Loading feature dataset...")
df = pd.read_csv(DATA_PATH)

# Chronological split
n = len(df)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_df = df.iloc[:train_end].copy()
val_df = df.iloc[train_end:val_end].copy()

# Separate features and target
X_train = train_df.drop(columns=["kWhDelivered"])
y_train = train_df["kWhDelivered"]

X_val = val_df.drop(columns=["kWhDelivered"])
y_val = val_df["kWhDelivered"]

# Handle missing values
imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_val = imputer.transform(X_val)

# Train the best model found so far
print("Training Random Forest...")

model = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Generate validation predictions
predictions = model.predict(X_val)

# Create error analysis dataframe
analysis = val_df.copy()

analysis["Predicted_kWh"] = predictions
analysis["Absolute_Error"] = np.abs(
    analysis["kWhDelivered"] - analysis["Predicted_kWh"]
)

analysis["Error_Percentage"] = (
    analysis["Absolute_Error"]
    / analysis["kWhDelivered"].clip(lower=0.1)
) * 100

# Categorize sessions by energy consumption
analysis["Energy_Category"] = pd.cut(
    analysis["kWhDelivered"],
    bins=[0, 3, 7, 15, float("inf")],
    labels=["Small", "Medium", "Large", "Very Large"]
)

# --------------------------------------------------
# 1. Overall performance
# --------------------------------------------------

print("\n" + "=" * 60)
print("OVERALL VALIDATION ERROR ANALYSIS")
print("=" * 60)

print(f"Validation sessions: {len(analysis)}")
print(f"MAE: {analysis['Absolute_Error'].mean():.4f} kWh")
print(f"Median absolute error: {analysis['Absolute_Error'].median():.4f} kWh")
print(f"Maximum absolute error: {analysis['Absolute_Error'].max():.4f} kWh")

# --------------------------------------------------
# 2. Error by energy category
# --------------------------------------------------

print("\n" + "=" * 60)
print("ERROR BY CHARGING ENERGY CATEGORY")
print("=" * 60)

category_results = analysis.groupby(
    "Energy_Category", observed=False
).agg(
    Sessions=("kWhDelivered", "count"),
    Actual_Mean=("kWhDelivered", "mean"),
    Predicted_Mean=("Predicted_kWh", "mean"),
    MAE=("Absolute_Error", "mean")
)

print(category_results.round(3))

# --------------------------------------------------
# 3. Error based on user history
# --------------------------------------------------

print("\n" + "=" * 60)
print("ERROR BASED ON USER HISTORY")
print("=" * 60)

analysis["Has_User_History"] = (
    analysis["user_completed_count"] > 0
)

history_results = analysis.groupby(
    "Has_User_History"
).agg(
    Sessions=("kWhDelivered", "count"),
    MAE=("Absolute_Error", "mean"),
    Actual_Mean=("kWhDelivered", "mean"),
    Predicted_Mean=("Predicted_kWh", "mean")
)

print(history_results.round(3))

# --------------------------------------------------
# 4. Error based on plug-in input availability
# --------------------------------------------------

print("\n" + "=" * 60)
print("ERROR BASED ON PLUG-IN INPUTS")
print("=" * 60)

input_results = analysis.groupby(
    "has_plugin_input"
).agg(
    Sessions=("kWhDelivered", "count"),
    MAE=("Absolute_Error", "mean"),
    Actual_Mean=("kWhDelivered", "mean"),
    Predicted_Mean=("Predicted_kWh", "mean")
)

print(input_results.round(3))

# --------------------------------------------------
# 5. Show worst predictions
# --------------------------------------------------

print("\n" + "=" * 60)
print("TOP 10 LARGEST PREDICTION ERRORS")
print("=" * 60)

worst_predictions = analysis.sort_values(
    by="Absolute_Error",
    ascending=False
)

columns_to_show = [
    "kWhDelivered",
    "Predicted_kWh",
    "Absolute_Error",
    "Energy_Category",
    "requested_kwh",
    "minutes_available",
    "user_previous_mean20",
    "user_completed_count",
    "has_plugin_input"
]

print(worst_predictions[columns_to_show].head(10).round(3))

# --------------------------------------------------
# 6. Save validation predictions
# --------------------------------------------------

output_path = BASE_DIR / "results" / "validation_predictions.csv"

analysis.to_csv(output_path, index=False)

print("\nValidation predictions saved to:")
print(output_path)

print("\nError analysis completed.")
print("Test dataset has NOT been used.")
