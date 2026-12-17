# Model Card

## 1. Eye State CNN (`best_eye_model.h5` / `eye_cnn_model.h5`)

- **Task**: Binary classification of eye state (`closed` vs. `open`).
- **Active Model**: `models/best_eye_model.h5` (trained by `training/train_cnn_v2.py`).
- **Legacy Model**: `models/eye_cnn_model.h5` (trained by `training/train_cnn.py`, kept for reference).

### `best_eye_model.h5` Specifications
- **Input Shape**: `(None, 64, 64, 1)` — 64×64 grayscale eye ROI normalized to `[0, 1]`.
- **Output Shape**: `(None, 1)` — sigmoid probability.
- **Parameters**: `174,433`.
- **Architecture**: 3 Conv2D/BatchNorm/MaxPooling2D/Dropout blocks (32, 64, 128 filters) -> `GlobalAveragePooling2D` -> `Dense(256, relu)` -> `BatchNormalization` -> `Dropout(0.5)` -> `Dense(1, sigmoid)`.
- **Training Data**: MRL Eye dataset split via `training/fix_dataset.py` into `dataset/train/{open,closed}` and `dataset/val/{open,closed}` (balanced classes; 80/20 train/val split).
- **Training Parameters** (from `training/train_cnn_v2.py`):
  - Optimizer: `Adam(learning_rate=0.001)`
  - Loss: `binary_crossentropy`
  - Batch size: `32`, Max epochs: `50`
  - Callbacks: `EarlyStopping(patience=10, monitor='val_accuracy')`, `ModelCheckpoint(save_best_only=True)`, `ReduceLROnPlateau(factor=0.5, patience=5)`
  - Augmentation: rotation (±10°), width/height shift (0.1), zoom (0.1), horizontal flip, brightness `[0.8, 1.2]`.

---

## 2. Fatigue Sequence LSTM (`fatigue_lstm_model.keras`)

- **Task**: 3-class temporal fatigue classification (`0: Alert`, `1: Mild Fatigue`, `2: Severe Fatigue`).
- **Training Script**: `training/generate_training.py` (configured via `params.yaml`).
- **Input Shape**: `(None, 30, 4)` — 30-frame sequence of `[EAR, MAR, pitch, score]`, standardized with `models/scaler_mean.npy` and `models/scaler_scale.npy` (shape `(4,)`).
- **Output Shape**: `(None, 3)` — softmax probabilities over 3 fatigue classes.
- **Parameters**: `31,043`.
- **Architecture**: `LSTM(64, return_sequences=True)` -> `BatchNormalization` -> `Dropout(0.3)` -> `LSTM(32)` -> `BatchNormalization` -> `Dropout(0.3)` -> `Dense(16, relu)` -> `Dropout(0.2)` -> `Dense(3, softmax)`.
- **Training Data**: `training/X_train.npy` (`(5000, 30, 4)`) and `training/y_train.npy` (`(5000,)`), split 70/15/15 stratified (`random_state=42`).
- **Test Results** (`docs/lstm_test_results.json`): `test_accuracy = 1.0`, `test_loss = 0.1852` (750 test samples).

---

## 3. Feature Statistical Analysis (ANOVA)

One-way ANOVA was performed on the mean value of each feature across the 30 frames in each sequence, grouped by the three fatigue classes.

| Feature | F-statistic | Eta-squared | Result |
|---|---:|---:|---|
| EAR | 208831.9248 | 0.9882 | Significant |
| MAR | 242231.2408 | 0.9898 | Significant |
| Pitch | 135772.0421 | 0.9819 | Significant |
| Score | 446078.6502 | 0.9944 | Significant |

All four features showed statistically significant differences across the fatigue classes. Score had the highest eta-squared value (0.9944), followed by MAR, EAR and Pitch.

- **Artifact**: `docs/anova_results.csv`
- **Analysis Script**: `training/feature_anova.py`

---

## 4. MLflow Experiment Tracking and Model Registration

Experiments are tracked in SQLite (`mlflow.db`) using MLflow 3.18.2. Both LSTM and CNN runs log hyperparameters, per-epoch metrics, test metrics, classification reports, confusion matrices, and registered model versions (`drowsiness-lstm`, `drowsiness-eye-cnn`) with the `champion` alias.

---

## 5. Known Limitations & Ethical Considerations

- **Synthetic / overlapping LSTM sequences**: The LSTM dataset (`training/X_train.npy`) consists of synthetic or overlapping 30-frame sequences, so `100%` test accuracy is **not** a real-world generalization estimate. Similarly, ANOVA assumes independent observations, which may not hold for overlapping sequences.
- **Domain & environment gap**: The CNN was trained on MRL near-infrared eye images and is evaluated on RGB-to-grayscale webcam crops. Low lighting, shadows, or reflective glasses can degrade predictions.
- **Assistive prototype**: This system is an assistive academic prototype and must not be relied upon as a safety-critical automotive system.
