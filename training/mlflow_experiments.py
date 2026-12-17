import os
import json
import random
import numpy as np
import tensorflow as tf
import mlflow
import mlflow.tensorflow

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

SEED = 42
X_PATH = "training/X_train.npy"
Y_PATH = "training/y_train.npy"

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "Drowsiness-LSTM-Experiments"
REGISTERED_MODEL_NAME = "DrowsinessLSTM"

EPOCHS = 50

EXPERIMENTS = [
    {"name": "baseline", "learning_rate": 0.001, "batch_size": 32, "dropout": 0.3},
    {"name": "low_learning_rate", "learning_rate": 0.0005, "batch_size": 32, "dropout": 0.3},
    {"name": "large_batch", "learning_rate": 0.001, "batch_size": 64, "dropout": 0.3},
    {"name": "higher_dropout", "learning_rate": 0.001, "batch_size": 32, "dropout": 0.4},
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()


# --------------------------------------------------
# 2. LOAD AND SPLIT DATA
# --------------------------------------------------

set_seed(SEED)

X = np.load(X_PATH)
y = np.load(Y_PATH)

print("Dataset:", X.shape, y.shape)

if X.shape[1:] != (30, 4):
    raise ValueError("Expected input shape (samples, 30, 4).")

if len(X) != len(y):
    raise ValueError("X and y have different sample counts.")

# 70% training, 15% validation, 15% testing
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=SEED, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
)

# Fit scaler ONLY on training data
scaler = StandardScaler()

X_train = scaler.fit_transform(
    X_train.reshape(-1, 4)
).reshape(-1, 30, 4)

X_val = scaler.transform(
    X_val.reshape(-1, 4)
).reshape(-1, 30, 4)

X_test = scaler.transform(
    X_test.reshape(-1, 4)
).reshape(-1, 30, 4)

y_train_cat = to_categorical(y_train, num_classes=3)
y_val_cat = to_categorical(y_val, num_classes=3)

print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)


# --------------------------------------------------
# 3. MODEL ARCHITECTURE
# --------------------------------------------------

def build_model(learning_rate, dropout_rate):

    model = Sequential([
        tf.keras.Input(shape=(30, 4)),
        LSTM(64, return_sequences=True),
        BatchNormalization(),
        Dropout(dropout_rate),

        LSTM(32),
        BatchNormalization(),
        Dropout(dropout_rate),

        Dense(16, activation="relu"),
        Dropout(0.2),

        Dense(3, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# --------------------------------------------------
# 4. MLFLOW SETUP
# --------------------------------------------------

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

run_results = []


# --------------------------------------------------
# 5. RUN FOUR EXPERIMENTS
# --------------------------------------------------

for config in EXPERIMENTS:

    print("\nStarting experiment:", config["name"])

    set_seed(SEED)

    model = build_model(
        config["learning_rate"],
        config["dropout"]
    )

    with mlflow.start_run(run_name=config["name"]):

        mlflow.log_params({
            "learning_rate": config["learning_rate"],
            "batch_size": config["batch_size"],
            "dropout": config["dropout"],
            "epochs": EPOCHS,
            "random_state": SEED,
            "lstm_units_1": 64,
            "lstm_units_2": 32,
            "dense_units": 16,
            "train_samples": len(X_train),
            "validation_samples": len(X_val),
            "test_samples": len(X_test)
        })

        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True
        )

        history = model.fit(
            X_train,
            y_train_cat,
            validation_data=(X_val, y_val_cat),
            epochs=EPOCHS,
            batch_size=config["batch_size"],
            callbacks=[early_stopping],
            verbose=1
        )

        # Validation metrics
        val_loss, val_accuracy = model.evaluate(
            X_val, y_val_cat, verbose=0
        )

        # Test metrics
        predictions = model.predict(X_test, verbose=0)
        predicted_labels = np.argmax(predictions, axis=1)

        test_accuracy = accuracy_score(y_test, predicted_labels)
        test_loss = model.evaluate(
            X_test, to_categorical(y_test, 3), verbose=0
        )[0]

        report = classification_report(
            y_test,
            predicted_labels,
            target_names=["Alert", "Mild Fatigue", "Severe Fatigue"],
            output_dict=True,
            zero_division=0
        )

        matrix = confusion_matrix(y_test, predicted_labels)

        mlflow.log_metrics({
            "val_loss": float(val_loss),
            "val_accuracy": float(val_accuracy),
            "test_loss": float(test_loss),
            "test_accuracy": float(test_accuracy),
            "best_val_loss": float(min(history.history["val_loss"])),
            "epochs_completed": len(history.history["loss"])
        })

        mlflow.log_dict(report, "classification_report.json")
        mlflow.log_dict(
            {"confusion_matrix": matrix.tolist()},
            "confusion_matrix.json"
        )

        # Save the trained model in MLflow
        mlflow.tensorflow.log_model(
            model,
            name="model"
        )

        run_id = mlflow.active_run().info.run_id

        run_results.append({
            "name": config["name"],
            "run_id": run_id,
            "val_accuracy": float(val_accuracy),
            "test_accuracy": float(test_accuracy)
        })

        print("Validation accuracy:", val_accuracy)
        print("Test accuracy:", test_accuracy)


# --------------------------------------------------
# 6. COMPARE EXPERIMENTS
# --------------------------------------------------

print("\nEXPERIMENT COMPARISON")
print("=" * 65)

for result in run_results:
    print(
        result["name"],
        "| Validation:", round(result["val_accuracy"], 4),
        "| Test:", round(result["test_accuracy"], 4)
    )

# Select using validation accuracy, not test accuracy
best_run = max(run_results, key=lambda item: item["val_accuracy"])

print("\nSelected run:", best_run["name"])
print("Run ID:", best_run["run_id"])


# --------------------------------------------------
# 7. REGISTER SELECTED MODEL
# --------------------------------------------------

model_uri = f"runs:/{best_run['run_id']}/model"

registered_model = mlflow.register_model(
    model_uri=model_uri,
    name=REGISTERED_MODEL_NAME
)

print("\nMODEL REGISTERED SUCCESSFULLY")
print("Model name:", REGISTERED_MODEL_NAME)
print("Model version:", registered_model.version)