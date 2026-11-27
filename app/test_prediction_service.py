
"""
Test the prediction service using real dataset history.
"""

import pandas as pd

from prediction_service import generate_prediction
from data_loader import load_data


def main():

    print("=" * 60)
    print("PREDICTION SERVICE TEST")
    print("=" * 60)

    df = load_data()

    # Find a user with the most completed sessions
    df["disconnectTime"] = pd.to_datetime(
        df["disconnectTime"],
        errors="coerce"
    )

    user_history_counts = (
        df.dropna(subset=["userID", "disconnectTime"])
        .groupby("userID")
        .size()
        .sort_values(ascending=False)
    )

    if user_history_counts.empty:
        print("No user with completed sessions was found.")
        return

    selected_user = user_history_counts.index[0]

    # Simulate a prediction one day after the dataset's last plug-in
    latest_time = pd.to_datetime(
        df["connectionTime"],
        errors="coerce"
    ).max()

    prediction_time = latest_time + pd.Timedelta(days=1)
    prediction_time = prediction_time.replace(
        hour=10,
        minute=0,
        second=0
    )

    print("\nTest details")
    print("-" * 40)
    print("Selected user:", selected_user)
    print("Prediction time:", prediction_time)

    # Run the prediction service
    result = generate_prediction(
        user_id=selected_user,
        prediction_time=prediction_time
    )

    print("\nPrediction results")
    print("-" * 40)

    print(
        f"Predicted energy: "
        f"{result['prediction']:.2f} kWh"
    )

    print(
        f"Completed user sessions: "
        f"{result['history_count']}"
    )

    print(
        f"User historical mean: "
        f"{result['user_mean']:.2f} kWh"
    )

    print(
        f"User historical median: "
        f"{result['user_median']:.2f} kWh"
    )

    print(
        f"Last session energy: "
        f"{result['last_session_energy']:.2f} kWh"
    )

    print(
        f"Site historical mean: "
        f"{result['site_mean']:.2f} kWh"
    )

    print(
        f"Site historical median: "
        f"{result['site_median']:.2f} kWh"
    )

    print(
        f"Recent sessions loaded: "
        f"{len(result['recent_sessions'])}"
    )

    print("\nTEST COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
