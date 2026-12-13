import os
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    MaxPooling2D,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.image import ImageDataGenerator

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
DOCS_DIR = BASE_DIR / "docs"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)

print("="*50)
print("CNN Eye State Classification Training")
print("="*50)

# ── Check dataset exists ──────────────────────────────────────────────────────
if not (DATASET_DIR / "train").exists():
    print(f"ERROR: {DATASET_DIR / 'train'} folder not found!")
    print("Please set up your dataset folder first.")
    raise SystemExit(1)

IMG_SIZE   = (24, 24)
BATCH_SIZE = 32

# ── Data generators ───────────────────────────────────────────────────────────
print("\n[1/4] Loading dataset...")
train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)
val_gen = ImageDataGenerator(rescale=1./255)

train_data = train_gen.flow_from_directory(
    str(DATASET_DIR / 'train'),
    target_size=IMG_SIZE,
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='binary'
)
val_data = val_gen.flow_from_directory(
    str(DATASET_DIR / 'val'),
    target_size=IMG_SIZE,
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

print(f"      Classes : {train_data.class_indices}")
print(f"      Train   : {train_data.samples} images")
print(f"      Val     : {val_data.samples} images")

# ── Build CNN ─────────────────────────────────────────────────────────────────
print("\n[2/4] Building CNN model...")
model = Sequential([
    # Block 1
    Conv2D(32, (3,3), activation='relu',
           padding='same', input_shape=(24, 24, 1)),
    BatchNormalization(),
    MaxPooling2D(2, 2),
    Dropout(0.25),

    # Block 2
    Conv2D(64, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D(2, 2),
    Dropout(0.25),

    # Block 3
    Conv2D(128, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    Dropout(0.25),

    # Classifier
    Flatten(),
    Dense(128, activation='relu'),
    BatchNormalization(),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)
model.summary()

# ── Train ─────────────────────────────────────────────────────────────────────
print("\n[3/4] Training CNN...")
callbacks = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    ModelCheckpoint(
        str(MODELS_DIR / "eye_cnn_model.h5"),
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=20,
    callbacks=callbacks,
    verbose=1
)

# ── Evaluate ──────────────────────────────────────────────────────────────────
print("\n[4/4] Evaluating...")
loss, acc = model.evaluate(val_data, verbose=0)
print(f"\n{'='*50}")
print(f"CNN Test Accuracy : {acc*100:.2f}%")
print(f"CNN Test Loss     : {loss:.4f}")
print(f"Model saved to    : eye_cnn_model.h5")
print(f"{'='*50}")

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("CNN Training Results", fontsize=14)

axes[0].plot(history.history['accuracy'],     label='Train', color='green')
axes[0].plot(history.history['val_accuracy'], label='Val',   color='red')
axes[0].set_title('Accuracy')
axes[0].set_xlabel('Epoch')
axes[0].legend()
axes[0].grid(True)

axes[1].plot(history.history['loss'],     label='Train', color='green')
axes[1].plot(history.history['val_loss'], label='Val',   color='red')
axes[1].set_title('Loss')
axes[1].set_xlabel('Epoch')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig(str(DOCS_DIR / "cnn_training_results.png"), dpi=150)
plt.show()
print("Training graph saved as docs/cnn_training_results.png")