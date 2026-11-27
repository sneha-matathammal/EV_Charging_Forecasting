
import numpy as np

from predictor import predict_energy


# Five previous sessions, five features per session
previous_sessions = np.zeros((5, 5))

# Fourteen current-session contextual features
current_features = np.zeros(14)


try:

    prediction = predict_energy(
        previous_sessions,
        current_features
    )

    print("\n================================")
    print("PREDICTION TEST SUCCESSFUL")
    print("================================")

    print(
        f"Predicted Energy: {prediction:.2f} kWh"
    )

except Exception as error:

    print("\nPREDICTION TEST FAILED")

    print("Error:", error)
