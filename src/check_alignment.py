
import numpy as np
import pandas as pd
from pathlib import Path

from data_loader import load_data

BASE_DIR = Path(__file__).resolve().parent.parent

original = load_data()

features = pd.read_csv(
    BASE_DIR / "results" / "option_b_features.csv"
)

print("=" * 60)
print("DETAILED DATA ALIGNMENT CHECK")
print("=" * 60)

original_target = original["kWhDelivered"].to_numpy()
feature_target = features["kWhDelivered"].to_numpy()

# Check using floating-point tolerance
matches = np.isclose(
    original_target,
    feature_target,
    rtol=1e-5,
    atol=1e-8,
    equal_nan=True
)

print("\nMatching rows:", matches.sum())
print("Mismatching rows:", (~matches).sum())

# Display only mismatched rows
mismatch_indices = np.where(~matches)[0]

if len(mismatch_indices) > 0:

    print("\nMismatch details:")

    for idx in mismatch_indices:

        print(f"\nRow index: {idx}")

        print(
            "Original target:",
            original_target[idx]
        )

        print(
            "Feature target:",
            feature_target[idx]
        )

        print(
            "Difference:",
            original_target[idx] - feature_target[idx]
        )

        print(
            "Original session ID:",
            original.iloc[idx]["sessionID"]
        )

        print(
            "Original connection time:",
            original.iloc[idx]["connectionTime"]
        )

else:

    print("\nAll target values match within tolerance.")

print("\n" + "=" * 60)
