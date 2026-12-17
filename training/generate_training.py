"""Train the 30x4 LSTM fatigue classifier with MLflow tracking and registration."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

os.environ["PYTHONHASHSEED"] = "42"
os.environ["TF_DETERMINISTIC_OPS"] = "1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.tensorflow
import numpy as np
import tensorflow as tf
import yaml
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import LSTM, BatchNormalization, Dense, Dropout, Input
from tensorflow.keras.models import Sequential

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from mlops.mlflow_utils import (  # noqa: E402
    KerasMlflowCallback,
    get_git_commit_hash,
    log_params_from_yaml,
    register_model,
    setup,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI overrides for LSTM training."""
    parser = argparse.ArgumentParser(description="Train LSTM fatigue classifier")
    parser.add_argument("--lstm-units", type=int, default=None, help="First LSTM layer units")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate override")
    parser.add_argument("--epochs", type=int, default=None, help="Max epochs override")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size override")
    parser.add_argument("--run-name", type=str, default=None, help="MLflow run name")
    return parser.parse_args()


def main() -> int:
    """Run reproducible LSTM training, evaluation, and MLflow logging."""
    args = parse_args()
    params_path = BASE_DIR / "params.yaml"
    with params_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    seed = int(config["random_state"])
    lstm_units_1 = args.lstm_units if args.lstm_units is not None else int(config["model"]["lstm_units_1"])
    lstm_units_2 = (
        max(8, lstm_units_1 // 2)
        if args.lstm_units is not None
        else int(config["model"]["lstm_units_2"])
    )
    lr = args.lr if args.lr is not None else float(config["training"]["learning_rate"])
    epochs = args.epochs if args.epochs is not None else int(config["training"]["epochs"])
    batch_size = args.batch_size if args.batch_size is not None else int(config["training"]["batch_size"])
    run_name = args.run_name or f"lstm-u{lstm_units_1}-lr{lr}"

    x_data = np.load(BASE_DIR / config["data"]["x_train_path"])
    y_data = np.load(BASE_DIR / config["data"]["y_train_path"])

    model_path = BASE_DIR / config["outputs"]["model_path"]
    scaler_mean_path = BASE_DIR / config["outputs"]["scaler_mean_path"]
    scaler_scale_path = BASE_DIR / config["outputs"]["scaler_scale_path"]
    results_path = BASE_DIR / config["outputs"]["results_path"]

    model_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.parent.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception as error:
        print("Determinism setting:", error)

    if x_data.ndim != 3 or y_data.ndim != 1 or len(x_data) != len(y_data):
        raise ValueError("Invalid dataset dimensions")
    if not np.isfinite(x_data).all():
        raise ValueError("Dataset contains NaN or infinity")
    if not np.isin(y_data, [0, 1, 2]).all():
        raise ValueError("Unexpected labels")

    test_size = float(config["data"]["test_size"])
    validation_size = float(config["data"]["validation_size"])

    x_train_val, x_test, y_train_val, y_test = train_test_split(
        x_data, y_data, test_size=test_size, random_state=seed, stratify=y_data
    )
    relative_val_size = validation_size / (1 - test_size)
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val,
        y_train_val,
        test_size=relative_val_size,
        random_state=seed,
        stratify=y_train_val,
    )

    n_features = x_data.shape[2]
    scaler = StandardScaler()
    scaler.fit(x_train.reshape(-1, n_features))

    def scale_sequences(data: np.ndarray) -> np.ndarray:
        shape = data.shape
        return scaler.transform(data.reshape(-1, n_features)).reshape(shape)

    x_train = scale_sequences(x_train)
    x_val = scale_sequences(x_val)
    x_test = scale_sequences(x_test)

    np.save(scaler_mean_path, scaler.mean_)
    np.save(scaler_scale_path, scaler.scale_)

    num_classes = int(config["model"]["num_classes"])
    y_train_cat = tf.keras.utils.to_categorical(y_train, num_classes)
    y_val_cat = tf.keras.utils.to_categorical(y_val, num_classes)
    y_test_cat = tf.keras.utils.to_categorical(y_test, num_classes)

    model = Sequential([
        Input(shape=(x_data.shape[1], n_features)),
        LSTM(lstm_units_1, return_sequences=True),
        BatchNormalization(),
        Dropout(float(config["model"]["dropout_1"])),
        LSTM(lstm_units_2),
        BatchNormalization(),
        Dropout(float(config["model"]["dropout_2"])),
        Dense(int(config["model"]["dense_units"]), activation="relu"),
        Dropout(float(config["model"]["dropout_3"])),
        Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    setup("drowsiness-detection")
    with mlflow.start_run(run_name=run_name) as run:
        log_params_from_yaml(params_path)
        mlflow.log_params({
            "effective.lstm_units_1": lstm_units_1,
            "effective.lstm_units_2": lstm_units_2,
            "effective.learning_rate": lr,
            "effective.epochs": epochs,
            "effective.batch_size": batch_size,
        })
        mlflow.set_tags({
            "git_commit": get_git_commit_hash(),
            "random_state": str(seed),
            "model_type": "lstm",
        })

        callbacks = [
            EarlyStopping(
                monitor="val_accuracy",
                patience=int(config["training"]["early_stopping_patience"]),
                restore_best_weights=True,
            ),
            ModelCheckpoint(
                filepath=str(model_path),
                monitor="val_accuracy",
                save_best_only=True,
                verbose=1,
            ),
            KerasMlflowCallback(),
        ]

        history = model.fit(
            x_train,
            y_train_cat,
            validation_data=(x_val, y_val_cat),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1,
        )

        val_loss, val_accuracy = model.evaluate(x_val, y_val_cat, verbose=0)
        probabilities = model.predict(x_test, verbose=0)
        predictions = np.argmax(probabilities, axis=1)
        test_loss, test_accuracy = model.evaluate(x_test, y_test_cat, verbose=0)

        report = classification_report(
            y_test,
            predictions,
            labels=[0, 1, 2],
            target_names=["Alert", "Mild Fatigue", "Severe Fatigue"],
            zero_division=0,
        )
        matrix = confusion_matrix(y_test, predictions, labels=[0, 1, 2])

        model.save(model_path)

        results = {
            "random_seed": seed,
            "train_samples": len(y_train),
            "validation_samples": len(y_val),
            "test_samples": len(y_test),
            "test_loss": float(test_loss),
            "test_accuracy": float(test_accuracy),
            "classification_report": report,
            "confusion_matrix": matrix.tolist(),
        }
        test_results_path = BASE_DIR / "docs" / "lstm_test_results.json"
        test_results_path.parent.mkdir(parents=True, exist_ok=True)
        with test_results_path.open("w", encoding="utf-8") as file:
            json.dump(results, file, indent=4)

        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(history.history["accuracy"], label="Training")
        plt.plot(history.history["val_accuracy"], label="Validation")
        plt.title("LSTM Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(history.history["loss"], label="Training")
        plt.plot(history.history["val_loss"], label="Validation")
        plt.title("LSTM Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()

        plt.tight_layout()
        plt.savefig(results_path)
        plt.close()

        mlflow.log_metrics({
            "val_loss": float(val_loss),
            "val_accuracy": float(val_accuracy),
            "test_loss": float(test_loss),
            "test_accuracy": float(test_accuracy),
        })
        mlflow.log_text(report, "classification_report.txt")
        mlflow.log_dict({"confusion_matrix": matrix.tolist()}, "confusion_matrix.json")
        mlflow.log_artifact(str(results_path))
        mlflow.log_artifact(str(params_path))
        mlflow.log_artifact(str(scaler_mean_path))
        mlflow.log_artifact(str(scaler_scale_path))

        mlflow.tensorflow.log_model(model, name="model")
        version = register_model(
            run_id=run.info.run_id,
            artifact_path="model",
            model_name="drowsiness-lstm",
            metric_key="val_accuracy",
        )
        print(
            f"Run '{run_name}' complete | val_acc={val_accuracy:.4f} | "
            f"test_acc={test_accuracy:.4f} | champion=v{version}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
