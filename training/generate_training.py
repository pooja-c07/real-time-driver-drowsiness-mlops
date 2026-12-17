
import os
import random
import json
from pathlib import Path

os.environ["PYTHONHASHSEED"] = "42"
os.environ["TF_DETERMINISTIC_OPS"] = "1"

import yaml
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, LSTM, Dense, Dropout, BatchNormalization
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint


# 1. Load configuration
BASE_DIR = Path(__file__).resolve().parent.parent

with open(BASE_DIR / "params.yaml", "r") as file:
    config = yaml.safe_load(file)

SEED = config["random_state"]

X = np.load(BASE_DIR / config["data"]["x_train_path"])
y = np.load(BASE_DIR / config["data"]["y_train_path"])

MODEL_PATH = BASE_DIR / config["outputs"]["model_path"]
SCALER_MEAN_PATH = BASE_DIR / config["outputs"]["scaler_mean_path"]
SCALER_SCALE_PATH = BASE_DIR / config["outputs"]["scaler_scale_path"]
RESULTS_PATH = BASE_DIR / config["outputs"]["results_path"]

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

# 2. Reproducibility
random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

try:
    tf.config.experimental.enable_op_determinism()
except Exception as error:
    print("Determinism setting:", error)

print("Random seed:", SEED)

# 3. Validate data
print("Dataset shape:", X.shape)
print("Labels shape:", y.shape)

if X.ndim != 3 or y.ndim != 1 or len(X) != len(y):
    raise ValueError("Invalid dataset dimensions")

if not np.isfinite(X).all():
    raise ValueError("Dataset contains NaN or infinity")

if not np.isin(y, [0, 1, 2]).all():
    raise ValueError("Unexpected labels")

# 4. Split into train, validation and test
test_size = config["data"]["test_size"]
validation_size = config["data"]["validation_size"]

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y,
    test_size=test_size,
    random_state=SEED,
    stratify=y
)

relative_val_size = validation_size / (1 - test_size)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=relative_val_size,
    random_state=SEED,
    stratify=y_train_val
)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Test samples:", len(X_test))

# 5. Fit scaler ONLY on training data
n_features = X.shape[2]
scaler = StandardScaler()

scaler.fit(X_train.reshape(-1, n_features))

def scale_sequences(data):
    shape = data.shape
    flat = data.reshape(-1, n_features)
    return scaler.transform(flat).reshape(shape)

X_train = scale_sequences(X_train)
X_val = scale_sequences(X_val)
X_test = scale_sequences(X_test)

np.save(SCALER_MEAN_PATH, scaler.mean_)
np.save(SCALER_SCALE_PATH, scaler.scale_)

# 6. Prepare labels
num_classes = config["model"]["num_classes"]

y_train_cat = tf.keras.utils.to_categorical(y_train, num_classes)
y_val_cat = tf.keras.utils.to_categorical(y_val, num_classes)
y_test_cat = tf.keras.utils.to_categorical(y_test, num_classes)

# 7. Build LSTM model
model = Sequential([
    Input(shape=(X.shape[1], n_features)),
    LSTM(config["model"]["lstm_units_1"], return_sequences=True),
    BatchNormalization(),
    Dropout(config["model"]["dropout_1"]),

    LSTM(config["model"]["lstm_units_2"]),
    BatchNormalization(),
    Dropout(config["model"]["dropout_2"]),

    Dense(config["model"]["dense_units"], activation="relu"),
    Dropout(config["model"]["dropout_3"]),

    Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=config["training"]["learning_rate"]
    ),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# 8. Training callbacks
callbacks = [
    EarlyStopping(
        monitor="val_accuracy",
        patience=config["training"]["early_stopping_patience"],
        restore_best_weights=True
    ),
    ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    )
]

# 9. Train model
history = model.fit(
    X_train,
    y_train_cat,
    validation_data=(X_val, y_val_cat),
    epochs=config["training"]["epochs"],
    batch_size=config["training"]["batch_size"],
    callbacks=callbacks
)

# 10. Evaluate on untouched test set
probabilities = model.predict(X_test)
predictions = np.argmax(probabilities, axis=1)

test_loss, test_accuracy = model.evaluate(
    X_test, y_test_cat, verbose=0
)

print("\nTest loss:", test_loss)
print("Test accuracy:", test_accuracy)

report = classification_report(
    y_test,
    predictions,
    labels=[0, 1, 2],
    target_names=["Alert", "Mild Fatigue", "Severe Fatigue"],
    zero_division=0
)

matrix = confusion_matrix(y_test, predictions, labels=[0, 1, 2])

print("\nClassification report:\n", report)
print("\nConfusion matrix:\n", matrix)

# 11. Save final model
model.save(MODEL_PATH)

# 12. Save test results
results = {
    "random_seed": int(SEED),
    "train_samples": len(y_train),
    "validation_samples": len(y_val),
    "test_samples": len(y_test),
    "test_loss": float(test_loss),
    "test_accuracy": float(test_accuracy),
    "classification_report": report,
    "confusion_matrix": matrix.tolist()
}

results_path = BASE_DIR / "docs" / "lstm_test_results.json"
results_path.parent.mkdir(parents=True, exist_ok=True)

with open(results_path, "w") as file:
    json.dump(results, file, indent=4)

# 13. Save training graphs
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
plt.savefig(RESULTS_PATH)
plt.close()

print("\nModel saved:", MODEL_PATH)
print("Scaler saved:", SCALER_MEAN_PATH, SCALER_SCALE_PATH)
print("Results saved:", results_path)
print("Training graph saved:", RESULTS_PATH)
print("\nTraining pipeline completed successfully!")
