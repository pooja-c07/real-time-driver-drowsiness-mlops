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
- **Validation Accuracy / Loss**: Not recorded in repository logs.

### `eye_cnn_model.h5` Specifications
- **Input Shape**: `(None, 24, 24, 1)`, **Output Shape**: `(None, 1)`, **Parameters**: `684,161`.
- **Training Parameters** (from `training/train_cnn.py`): `Adam`, `binary_crossentropy`, batch size `32`, max epochs `20`.
- **Validation Accuracy / Loss**: Not recorded in repository logs.

---

## 2. Fatigue Sequence LSTM (`fatigue_lstm_model.h5`)

- **Task**: 3-class temporal fatigue classification (`0: Alert`, `1: Mild Fatigue`, `2: Severe Fatigue`).
- **Training Script**: `training/generate_training.py`.
- **Input Shape**: `(None, 30, 4)` — 30-frame sequence of `[EAR, MAR, pitch, score]`, standardized with `models/scaler_mean.npy` and `models/scaler_scale.npy` (shape `(4,)`).
- **Output Shape**: `(None, 3)` — softmax probabilities over 3 fatigue classes.
- **Parameters**: `31,043`.
- **Architecture**: `LSTM(64, return_sequences=True)` -> `BatchNormalization` -> `Dropout(0.3)` -> `LSTM(32)` -> `BatchNormalization` -> `Dropout(0.3)` -> `Dense(16, relu)` -> `Dropout(0.2)` -> `Dense(3, softmax)`.
- **Training Data**: `training/X_train.npy` (`(5000, 30, 4)`) and `training/y_train.npy` (`(5000,)`), split 80/20 stratified (`random_state=42`). Note: the original script used to generate `X_train.npy`/`y_train.npy` is not present in the repository.
- **Training Parameters** (from `training/generate_training.py`):
  - Optimizer: `adam`, Loss: `categorical_crossentropy`
  - Batch size: `32`, Max epochs: `50`, `EarlyStopping(patience=10, monitor='val_accuracy')`
- **Test Accuracy / Loss**: Not recorded in repository logs.

---

## Limitations & Ethical Considerations

- Models are trained on limited / domain-specific datasets (MRL near-infrared eye images and pre-saved 30-frame sequences). Performance on unseen drivers, extreme lighting, or eyewear is not guaranteed.
- This system is an assistive prototype and should not be relied upon as a safety-critical automotive system.
