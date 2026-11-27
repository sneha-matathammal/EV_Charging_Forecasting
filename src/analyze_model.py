
"""
Analyze which features are important to the Random Forest model.
"""

import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


# --------------------------------------------------
# 1. Load the prepared feature dataset
# --------------------------------------------------

DATA_PATH = "results/option_b_features.csv"

print("Loading feature dataset...")

df = pd.read_csv(DATA_PATH)

target = "kWhDelivered"

X = df.drop(columns=[target])
y = df[target]


# --------------------------------------------------
# 2. Chronological train-validation split
# --------------------------------------------------

split1 = int(len(df) * 0.70)
split2 = int(len(df) * 0.85)

X_train = X.iloc[:split1]
X_val = X.iloc[split1:split2]

y_train = y.iloc[:split1]
y_val = y.iloc[split1:split2]


# --------------------------------------------------
# 3. Handle missing feature values
# --------------------------------------------------

imputer = SimpleImputer(strategy="median")

X_train_imputed = imputer.fit_transform(X_train)
X_val_imputed = imputer.transform(X_val)


# --------------------------------------------------
# 4. Train the best model from our comparison
# --------------------------------------------------

print("Training Random Forest...")

model = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_imputed, y_train)


# --------------------------------------------------
# 5. Evaluate the model
# --------------------------------------------------

predictions = model.predict(X_val_imputed)

mae = mean_absolute_error(y_val, predictions)

print("\nValidation MAE:", round(mae, 4))


# --------------------------------------------------
# 6. Calculate feature importance
# --------------------------------------------------

feature_names = imputer.get_feature_names_out()

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n======================================")
print("RANDOM FOREST FEATURE IMPORTANCE")
print("======================================")

print(importance_df.to_string(index=False))


# --------------------------------------------------
# 7. Save feature importance results
# --------------------------------------------------

output_path = "results/feature_importance.csv"

importance_df.to_csv(output_path, index=False)

print("\nFeature importance saved to:", output_path)
