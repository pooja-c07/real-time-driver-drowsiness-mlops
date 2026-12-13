from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import LSTM, BatchNormalization, Dense, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical

BASE_DIR = Path(__file__).resolve().parents[1]
TRAINING_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DOCS_DIR = BASE_DIR / "docs"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)

print("="*50)
print("LSTM Fatigue Detection Model Training")
print("="*50)

# ── Load data ─────────────────────────────────────────────────────────────────
print("\n[1/5] Loading data...")
X = np.load(TRAINING_DIR / "X_train.npy")
y = np.load(TRAINING_DIR / "y_train.npy")
print(f"      X: {X.shape}, y: {y.shape}")

# ── Normalize ─────────────────────────────────────────────────────────────────
print("[2/5] Normalizing features...")
n_samples, seq_len, n_features = X.shape
X_flat  = X.reshape(-1, n_features)
scaler  = StandardScaler()
X_scaled = scaler.fit_transform(X_flat).reshape(n_samples, seq_len, n_features)

np.save(MODELS_DIR / "scaler_mean.npy",  scaler.mean_)
np.save(MODELS_DIR / "scaler_scale.npy", scaler.scale_)
print("      Scaler saved to models/!")

# ── Split ─────────────────────────────────────────────────────────────────────
print("[3/5] Splitting train/test...")
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
y_train_cat = to_categorical(y_train, num_classes=3)
y_test_cat  = to_categorical(y_test,  num_classes=3)
print(f"      Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# ── Build model ───────────────────────────────────────────────────────────────
print("[4/5] Building LSTM model...")
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(seq_len, n_features)),
    BatchNormalization(),
    Dropout(0.3),

    LSTM(32, return_sequences=False),
    BatchNormalization(),
    Dropout(0.3),

    Dense(16, activation='relu'),
    Dropout(0.2),

    Dense(3, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

# ── Train ─────────────────────────────────────────────────────────────────────
print("\n[5/5] Training... (this takes 2-3 minutes)")
callbacks = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),
    ModelCheckpoint(
        str(MODELS_DIR / "fatigue_lstm_model.h5"),
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

history = model.fit(
    X_train, y_train_cat,
    validation_data=(X_test, y_test_cat),
    epochs=50,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

# ── Evaluate ──────────────────────────────────────────────────────────────────
loss, acc = model.evaluate(X_test, y_test_cat, verbose=0)
print(f"\n{'='*50}")
print(f"Final Test Accuracy : {acc*100:.2f}%")
print(f"Final Test Loss     : {loss:.4f}")
print(f"Model saved to      : fatigue_lstm_model.h5")
print(f"{'='*50}")

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("LSTM Training Results", fontsize=14)

axes[0].plot(history.history['accuracy'],     label='Train', color='blue')
axes[0].plot(history.history['val_accuracy'], label='Val',   color='orange')
axes[0].set_title('Accuracy')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True)

axes[1].plot(history.history['loss'],     label='Train', color='blue')
axes[1].plot(history.history['val_loss'], label='Val',   color='orange')
axes[1].set_title('Loss')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig(str(DOCS_DIR / "lstm_training_results.png"), dpi=150)
plt.show()
print("Training graph saved as docs/lstm_training_results.png")