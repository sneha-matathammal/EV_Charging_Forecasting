
"""
File Name: train_lstm.py

Purpose:
--------
Train an LSTM model for EV charging energy prediction.

Prediction:
-----------
Predict kWhDelivered using previous completed user sessions
and current plug-in time/history features.
"""

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

from pathlib import Path

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    LSTM,
    Dense,
    Dropout,
    Concatenate
)
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)
from tensorflow.keras.optimizers import Adam

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==================================================
# PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"

DATA_PATH = RESULTS_DIR / "lstm_prepared_data.npz"

MODEL_PATH = MODELS_DIR / "ev_charging_lstm.keras"

TARGET_SCALER_PATH = (
    MODELS_DIR / "lstm_target_scaler.pkl"
)

HISTORY_PATH = (
    RESULTS_DIR / "lstm_training_history.csv"
)

PREDICTIONS_PATH = (
    RESULTS_DIR / "lstm_validation_predictions.csv"
)


# ==================================================
# SETTINGS
# ==================================================

EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001


# ==================================================
# LOAD PREPARED DATA
# ==================================================

def load_prepared_data():

    print("Loading prepared LSTM data...")

    data = np.load(
        DATA_PATH,
        allow_pickle=True
    )

    X_seq_train = data["X_seq_train"]
    X_seq_val = data["X_seq_val"]

    X_current_train = data["X_current_train"]
    X_current_val = data["X_current_val"]

    y_train = data["y_train"]
    y_val = data["y_val"]

    print("Training sequence:", X_seq_train.shape)
    print("Validation sequence:", X_seq_val.shape)

    print("Training current input:", X_current_train.shape)
    print("Validation current input:", X_current_val.shape)

    print("Training target:", y_train.shape)
    print("Validation target:", y_val.shape)

    return data


# ==================================================
# BUILD MODEL
# ==================================================

def build_model(sequence_shape, current_shape):

    print("\nBuilding LSTM model...")

    # Historical session input
    history_input = Input(
        shape=sequence_shape,
        name="session_history"
    )

    history_output = LSTM(
        32,
        name="history_lstm"
    )(history_input)

    history_output = Dropout(
        0.2
    )(history_output)

    history_output = Dense(
        16,
        activation="relu"
    )(history_output)

    # Current time and historical summary features
    current_input = Input(
        shape=current_shape,
        name="current_session"
    )

    current_output = Dense(
        16,
        activation="relu"
    )(current_input)

    # Combine both branches
    combined = Concatenate()([
        history_output,
        current_output
    ])

    combined = Dense(
        32,
        activation="relu"
    )(combined)

    combined = Dropout(
        0.2
    )(combined)

    combined = Dense(
        16,
        activation="relu"
    )(combined)

    output = Dense(
        1,
        activation="linear",
        name="energy_prediction"
    )(combined)

    model = Model(
        inputs=[
            history_input,
            current_input
        ],
        outputs=output
    )

    model.compile(
        optimizer=Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="mse",
        metrics=["mae"]
    )

    model.summary()

    return model


# ==================================================
# TRAIN
# ==================================================

def train_model(model, data):

    print("\nStarting LSTM training...")

    callbacks = [

        EarlyStopping(
            monitor="val_loss",
            patience=12,
            restore_best_weights=True,
            verbose=1
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=0.00001,
            verbose=1
        ),

        ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        )
    ]

    history = model.fit(

        [
            data["X_seq_train"],
            data["X_current_train"]
        ],

        data["y_train"],

        validation_data=(

            [
                data["X_seq_val"],
                data["X_current_val"]
            ],

            data["y_val"]
        ),

        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        callbacks=callbacks,
        verbose=1
    )

    history_df = pd.DataFrame(
        history.history
    )

    history_df.to_csv(
        HISTORY_PATH,
        index=False
    )

    print("\nTraining history saved.")

    return history


# ==================================================
# EVALUATE VALIDATION DATA
# ==================================================

def evaluate_validation(model, data):

    print("\nEvaluating validation data...")

    predictions_scaled = model.predict(
        [
            data["X_seq_val"],
            data["X_current_val"]
        ],
        verbose=0
    )

    # Convert predictions and actual values
    # back to original kWh units
    target_scaler = joblib.load(
        TARGET_SCALER_PATH
    )

    predictions = target_scaler.inverse_transform(
        predictions_scaled
    ).flatten()

    actual = target_scaler.inverse_transform(
        data["y_val"].reshape(-1, 1)
    ).flatten()

    # Energy cannot be negative
    predictions = np.maximum(
        predictions,
        0
    )

    mae = mean_absolute_error(
        actual,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predictions
        )
    )

    r2 = r2_score(
        actual,
        predictions
    )

    print("\n" + "=" * 60)
    print("LSTM VALIDATION RESULTS")
    print("=" * 60)

    print(f"MAE  : {mae:.4f} kWh")
    print(f"RMSE : {rmse:.4f} kWh")
    print(f"R²   : {r2:.4f}")

    # Save validation predictions with session identifiers
    prediction_df = pd.DataFrame({

        "sessionID": data["session_ids_val"],

        "timestamp": data["timestamps_val"],

        "actual_kWh": actual,

        "predicted_kWh": predictions,

        "absolute_error": np.abs(
            actual - predictions
        )
    })

    prediction_df.to_csv(
        PREDICTIONS_PATH,
        index=False
    )

    print("\nValidation predictions saved:")
    print(PREDICTIONS_PATH)

    return mae, rmse, r2


# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":

    print("=" * 60)
    print("EV CHARGING LSTM TRAINING")
    print("=" * 60)

    data = load_prepared_data()

    sequence_shape = (
        data["X_seq_train"].shape[1],
        data["X_seq_train"].shape[2]
    )

    current_shape = (
        data["X_current_train"].shape[1],
    )

    model = build_model(
        sequence_shape,
        current_shape
    )

    train_model(
        model,
        data
    )

    # Load best saved model
    best_model = tf.keras.models.load_model(
        MODEL_PATH
    )

    evaluate_validation(
        best_model,
        data
    )

    print("\n" + "=" * 60)
    print("LSTM TRAINING COMPLETED")
    print("=" * 60)

    print("\nBest model saved to:")
    print(MODEL_PATH)
