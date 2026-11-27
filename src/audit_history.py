
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_PATH = BASE_DIR / "data" / "ev_charging.csv"
FEATURE_PATH = BASE_DIR / "results" / "option_b_features.csv"

raw = pd.read_csv(RAW_PATH)
features = pd.read_csv(FEATURE_PATH)

# Parse timestamps as UTC, according to ACN-Data documentation
raw["connectionTime"] = pd.to_datetime(
    raw["connectionTime"], utc=True
)

raw["disconnectTime"] = pd.to_datetime(
    raw["disconnectTime"], utc=True
)

raw = raw.sort_values("connectionTime").reset_index(drop=True)

print("=" * 65)
print("USER AND SITE HISTORY AUDIT")
print("=" * 65)

# -------------------------------------------------------
# 1. Check completed sessions available before each session
# -------------------------------------------------------

site_count_errors = []
user_count_errors = []

for i, current in raw.iterrows():

    current_time = current["connectionTime"]

    # Only sessions disconnected before current plug-in
    completed_before = raw[
        raw["disconnectTime"] <= current_time
    ]

    # Site history count
    correct_site_count = len(completed_before)

    saved_site_count = features.iloc[i]["site_completed_count"]

    if correct_site_count != saved_site_count:
        site_count_errors.append(i)

    # User history count
    if pd.notna(current["userID"]):

        user_history = completed_before[
            completed_before["userID"] == current["userID"]
        ]

        correct_user_count = len(user_history)

        saved_user_count = features.iloc[i]["user_completed_count"]

        if correct_user_count != saved_user_count:
            user_count_errors.append(i)

print("\n1. HISTORY COUNT VALIDATION")
print("-" * 65)

print("Site count mismatches:", len(site_count_errors))
print("User count mismatches:", len(user_count_errors))

print("Site count mismatch examples:", site_count_errors[:10])
print("User count mismatch examples:", user_count_errors[:10])

# -------------------------------------------------------
# 2. Check user history averages
# -------------------------------------------------------

print("\n2. USER HISTORICAL AVERAGE VALIDATION")
print("-" * 65)

average_errors = []

for i, current in raw.iterrows():

    if pd.isna(current["userID"]):
        continue

    current_time = current["connectionTime"]

    user_history = raw[
        (raw["userID"] == current["userID"]) &
        (raw["disconnectTime"] <= current_time)
    ]

    # Last 20 completed sessions
    user_history = user_history.sort_values(
        "disconnectTime"
    ).tail(20)

    if len(user_history) == 0:
        continue

    correct_mean = user_history["kWhDelivered"].mean()

    saved_mean = features.iloc[i]["user_previous_mean20"]

    if pd.notna(saved_mean):

        difference = abs(correct_mean - saved_mean)

        if difference > 0.001:
            average_errors.append(
                (i, correct_mean, saved_mean, difference)
            )

print("User average mismatches:", len(average_errors))

print("\nExamples of average mismatches:")
for item in average_errors[:10]:
    print(item)

# -------------------------------------------------------
# 3. Check site historical averages
# -------------------------------------------------------

print("\n3. SITE HISTORICAL AVERAGE VALIDATION")
print("-" * 65)

site_average_errors = []

for i, current in raw.iterrows():

    current_time = current["connectionTime"]

    site_history = raw[
        raw["disconnectTime"] <= current_time
    ].sort_values("disconnectTime").tail(20)

    if len(site_history) == 0:
        continue

    correct_mean = site_history["kWhDelivered"].mean()

    saved_mean = features.iloc[i]["site_previous_mean20"]

    if pd.notna(saved_mean):

        difference = abs(correct_mean - saved_mean)

        if difference > 0.001:
            site_average_errors.append(
                (i, correct_mean, saved_mean, difference)
            )

print("Site average mismatches:", len(site_average_errors))

print("\nExamples of site average mismatches:")
for item in site_average_errors[:10]:
    print(item)

# -------------------------------------------------------
# 4. Final summary
# -------------------------------------------------------

print("\n" + "=" * 65)
print("AUDIT SUMMARY")
print("=" * 65)

print("Site history count mismatches:", len(site_count_errors))
print("User history count mismatches:", len(user_count_errors))
print("User historical average mismatches:", len(average_errors))
print("Site historical average mismatches:", len(site_average_errors))

print("\nHistory audit completed.")
