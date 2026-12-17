"""Train the 64x64 eye-state CNN with MLflow tracking and registration."""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

os.environ["PYTHONHASHSEED"] = "42"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.tensorflow
import numpy as np
import tensorflow as tf
import yaml
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    Input,
    MaxPooling2D,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from mlops.mlflow_utils import (  # noqa: E402
    KerasMlflowCallback,
    get_git_commit_hash,
    log_params_from_yaml,
    register_model,
    setup,
)

DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
DOCS_DIR = BASE_DIR / "docs"
IMG_SIZE = (64, 64)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for CNN training."""
    parser = argparse.ArgumentParser(description="Train 64x64 eye-state CNN")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=50, help="Max epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--run-name", type=str, default=None, help="MLflow run name")
    parser.add_argument(
        "--steps-per-epoch",
        type=int,
        default=None,
        help="Optional cap on training steps per epoch",
    )
    parser.add_argument(
        "--val-steps",
        type=int,
        default=None,
        help="Optional cap on validation steps",
    )
    return parser.parse_args()


def build_cnn(learning_rate: float) -> Sequential:
    """Build and compile the 64x64 eye-state CNN."""
    model = Sequential([
        Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 1)),
        Conv2D(32, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        Conv2D(32, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),
        Conv2D(64, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),
        Conv2D(128, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),
        GlobalAveragePooling2D(),
        Dense(256, activation="relu"),
        BatchNormalization(),
        Dropout(0.5),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> int:
    """Run CNN training, evaluation, and MLflow tracking."""
    args = parse_args()
    if not (DATASET_DIR / "train").exists():
        raise SystemExit(f"ERROR: {DATASET_DIR / 'train'} folder not found!")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    params_path = BASE_DIR / "params.yaml"
    seed = 42
    if params_path.exists():
        with params_path.open("r", encoding="utf-8") as handle:
            seed = int((yaml.safe_load(handle) or {}).get("random_state", 42))

    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)

    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
    )
    val_gen = ImageDataGenerator(rescale=1.0 / 255)

    train_data = train_gen.flow_from_directory(
        str(DATASET_DIR / "train"),
        target_size=IMG_SIZE,
        color_mode="grayscale",
        batch_size=args.batch_size,
        class_mode="binary",
        shuffle=True,
        seed=seed,
    )
    val_data = val_gen.flow_from_directory(
        str(DATASET_DIR / "val"),
        target_size=IMG_SIZE,
        color_mode="grayscale",
        batch_size=args.batch_size,
        class_mode="binary",
        shuffle=False,
    )

    model = build_cnn(args.lr)
    run_name = args.run_name or f"cnn-lr{args.lr}-ep{args.epochs}"

    setup("drowsiness-detection")
    with mlflow.start_run(run_name=run_name) as run:
        if params_path.exists():
            log_params_from_yaml(params_path)
        mlflow.log_params({
            "cnn.img_size": f"{IMG_SIZE[0]}x{IMG_SIZE[1]}",
            "cnn.learning_rate": args.lr,
            "cnn.epochs": args.epochs,
            "cnn.batch_size": args.batch_size,
            "cnn.steps_per_epoch": args.steps_per_epoch or len(train_data),
            "cnn.val_steps": args.val_steps or len(val_data),
        })
        mlflow.set_tags({
            "git_commit": get_git_commit_hash(),
            "random_state": str(seed),
            "model_type": "cnn",
        })

        checkpoint_path = (
            MODELS_DIR / "best_eye_model.h5"
            if args.steps_per_epoch is None
            else BASE_DIR / "mlruns" / f"{run_name}_checkpoint.h5"
        )
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        callbacks = [
            EarlyStopping(
                monitor="val_accuracy",
                patience=10,
                restore_best_weights=True,
                verbose=1,
            ),
            ModelCheckpoint(
                str(checkpoint_path),
                monitor="val_accuracy",
                save_best_only=True,
                verbose=1,
            ),
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1,
            ),
            KerasMlflowCallback(),
        ]

        history = model.fit(
            train_data,
            validation_data=val_data,
            epochs=args.epochs,
            steps_per_epoch=args.steps_per_epoch,
            validation_steps=args.val_steps,
            callbacks=callbacks,
        )

        val_loss, val_accuracy = model.evaluate(val_data, steps=args.val_steps, verbose=0)

        eval_steps = args.val_steps or len(val_data)
        val_data.reset()
        y_true_parts: list[np.ndarray] = []
        y_pred_parts: list[np.ndarray] = []
        for idx in range(eval_steps):
            if idx >= len(val_data):
                break
            batch_x, batch_y = val_data[idx]
            probs = model.predict(batch_x, verbose=0).ravel()
            y_true_parts.append(batch_y.astype(int))
            y_pred_parts.append((probs >= 0.5).astype(int))

        y_true = np.concatenate(y_true_parts)
        y_pred = np.concatenate(y_pred_parts)
        report = classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["closed", "open"],
            zero_division=0,
        )
        matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])

        plot_path = DOCS_DIR / "cnn_v2_results.png"
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(history.history["accuracy"], label="Train", color="green")
        axes[0].plot(history.history["val_accuracy"], label="Val", color="red")
        axes[0].set_title("CNN Accuracy")
        axes[0].set_xlabel("Epoch")
        axes[0].legend()
        axes[0].grid(True)

        axes[1].plot(history.history["loss"], label="Train", color="green")
        axes[1].plot(history.history["val_loss"], label="Val", color="red")
        axes[1].set_title("CNN Loss")
        axes[1].set_xlabel("Epoch")
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()
        plt.savefig(str(plot_path), dpi=150)
        plt.close(fig)

        mlflow.log_metrics({
            "val_loss": float(val_loss),
            "val_accuracy": float(val_accuracy),
            "test_loss": float(val_loss),
            "test_accuracy": float(val_accuracy),
        })
        mlflow.log_text(report, "classification_report.txt")
        mlflow.log_dict({"confusion_matrix": matrix.tolist()}, "confusion_matrix.json")
        mlflow.log_artifact(str(plot_path))
        if params_path.exists():
            mlflow.log_artifact(str(params_path))

        mlflow.tensorflow.log_model(model, name="model")
        version = register_model(
            run_id=run.info.run_id,
            artifact_path="model",
            model_name="drowsiness-eye-cnn",
            metric_key="val_accuracy",
        )
        print(
            f"Run '{run_name}' complete | val_acc={val_accuracy:.4f} | champion=v{version}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
