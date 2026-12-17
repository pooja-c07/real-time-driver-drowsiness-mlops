# Cognitive-Aware Real-Time Driver Drowsiness Detection System

A real-time webcam-based driver drowsiness monitoring application combining **MediaPipe FaceLandmarker** geometric features (EAR, MAR, head pitch, blink rate), a **CNN** eye-state classifier trained on the Kaggle MRL Eye dataset, and an **LSTM** temporal fatigue classifier, wrapped in a **Tkinter** multi-screen dashboard with driver profiles, audio/voice alerts, and per-session CSV logging.

## Features:

- **Real-time facial landmark tracking** via MediaPipe `FaceLandmarker` (478 landmarks).
- **Geometric & behavioural cues**:
  - Eye Aspect Ratio (EAR) & blink rate (blinks/min)
  - Mouth Aspect Ratio (MAR) & yawn counter
  - Head pitch estimation (`cv2.solvePnP`) for head-nodding detection
- **Deep learning models**:
  - **CNN (`best_eye_model.h5`)**: Classifies eye state (open vs. closed) from 64×64 grayscale eye-region crops.
  - **LSTM (`fatigue_lstm_model.keras`)**: Classifies 30-frame sequences of 4 features (`EAR`, `MAR`, `pitch`, `score`) into `Alert`, `Mild Fatigue`, or `Severe Fatigue` using a saved `StandardScaler`.
- **Multi-level alert system**: Rule-based composite drowsiness score (0–100) + LSTM state mapped to Caution / Warning / Critical levels, with frequency-scaled `pygame` beeps and optional Windows `System.Speech` voice alerts.
- **Tkinter Dashboard & Profiles**: Login screen, returning driver profile stats (`drivers.json`), live monitoring view, mute toggle, and per-session CSV logs (`session_<driver>_<timestamp>.csv`).

## Architecture

```mermaid
flowchart LR
    CAM["Webcam Frame"] --> MP["MediaPipe FaceLandmarker"]
    MP --> GEO["EAR, MAR, Head Pitch, Blink Rate"]
    MP --> ROI["Eye ROI (64x64 Gray)"]
    ROI --> CNN["CNN Eye Classifier"]
    GEO --> SCORE["Composite Score (0-100)"]
    CNN --> SCORE
    GEO --> SEQ["30-Frame Sequence + StandardScaler"]
    SCORE --> SEQ
    SEQ --> LSTM["LSTM Fatigue Classifier"]
    SCORE --> ALERT["Alert Level (0-3)"]
    LSTM --> ALERT
    ALERT --> AUDIO["Beeps + Voice Alerts"]
    ALERT --> UI["Tkinter Dashboard & Session CSV"]
```

## Requirements

- **Python**: Tested on **Python 3.13.7** (recommended: Python 3.10–3.13).
- **OS**: Windows 10/11 (full voice + beep support) or Linux/macOS (voice alerts automatically fall back to beeps only).
- **Hardware**: Webcam for live monitoring.

Pinned dependencies are listed in `requirements.txt`.

## Setup

### Windows (PowerShell)

```powershell
git clone https://github.com/pooja-c07/cognitive-aware-driver-drowsiness-system.git
cd cognitive-aware-driver-drowsiness-system
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Linux / macOS

```bash
git clone https://github.com/pooja-c07/cognitive-aware-driver-drowsiness-system.git
cd cognitive-aware-driver-drowsiness-system
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional: copy `.env.example` to `.env` if you want to override model paths, camera index, or disable voice alerts.

## Usage

### Run the application

```bash
python main.py
# or
PYTHONPATH=src python -m drowsiness
```

### Verify models & environment (`--check`)

Loads the CNN, LSTM, scaler arrays, and MediaPipe task file, runs one dummy inference through both models, and prints `OK`:

```bash
python main.py --check
```

### Run unit tests & linter

```bash
pytest
ruff check src tests
```

## Dataset & Retraining

The raw MRL Eye dataset is **not** included in this repository.

1. Download the MRL Eye dataset from Kaggle:
   - [MRL Eye Dataset on Kaggle](https://www.kaggle.com/datasets/imadeddinedjerarda/mrl-eye-dataset) (original source: [mrl.cs.vsb.cz/eyedataset](http://mrl.cs.vsb.cz/eyedataset))
2. Extract the raw images into `data/` at the repo root, then prepare the balanced `dataset/train/{open,closed}` and `dataset/val/{open,closed}` split:
   ```bash
   python training/fix_dataset.py
   ```
3. Retrain the CNN (saves `models/best_eye_model.h5` and `docs/cnn_v2_results.png`):
   ```bash
   python training/train_cnn_v2.py
   ```
4. Retrain the LSTM (uses `training/X_train.npy` and `training/y_train.npy`; saves `models/fatigue_lstm_model.keras`, `models/scaler_mean.npy`, `models/scaler_scale.npy`, and `docs/lstm_training_results.png`):
   ```bash
   python training/generate_training.py
   ```

## Model Details & Known Limitations

See [models/MODEL_CARD.md](models/MODEL_CARD.md) for architecture, input shapes, and training parameters.

- **Behavioural vs. physiological**: The system relies purely on camera-derived behavioural cues (eye closure, yawning, head pitch) rather than physiological signals (EEG/ECG).
- **Domain gap**: The CNN was trained on the MRL Eye dataset (which includes near-infrared eye images) and is evaluated at runtime on RGB-to-grayscale webcam crops.
- **Environmental sensitivity**: Low lighting, heavy shadows, occlusions, or reflective glasses can degrade landmark tracking and eye-state predictions.
- **Synthetic/overlapping LSTM sequences**: The LSTM dataset (`training/X_train.npy`) consists of synthetic or overlapping 30-frame sequences, so the reported 100% test accuracy is not a real-world generalization estimate.

## Project Structure

```text
├── main.py                     # Root entry point (supports --check)
├── pyproject.toml              # Package, pytest, and ruff configuration
├── requirements.txt            # Pinned dependencies
├── .env.example                # Optional environment variable overrides
├── drivers.example.json        # Example driver profile schema
├── src/drowsiness/
│   ├── __init__.py
│   ├── __main__.py             # CLI entry point (`python -m drowsiness`)
│   ├── app.py                  # Tkinter UI & real-time webcam loop
│   ├── audio.py                # Safe pygame beep player
│   ├── config.py               # Paths, thresholds, and model constants
│   ├── features.py             # EAR, MAR, head pose, ROI crop, scoring
│   ├── models.py               # Lazy model loading, inference, --check
│   └── voice_alert.py          # Cross-platform voice alert manager
├── models/
│   ├── best_eye_model.h5       # Active 64x64 CNN eye-state model
│   ├── eye_cnn_model.h5        # Earlier 24x24 CNN eye-state model
│   ├── fatigue_lstm_model.keras # 30x4 LSTM fatigue classifier
│   ├── scaler_mean.npy         # StandardScaler mean (4 features)
│   ├── scaler_scale.npy        # StandardScaler scale (4 features)
│   ├── face_landmarker.task    # MediaPipe FaceLandmarker model
│   └── MODEL_CARD.md
├── training/
│   ├── train_cnn_v2.py         # Active 64x64 CNN training script
│   ├── train_cnn.py            # Earlier 24x24 CNN training script
│   ├── generate_training.py    # LSTM + StandardScaler training script
│   ├── setup_dataset.py        # Initial MRL dataset split helper
│   ├── fix_dataset.py          # Balanced MRL dataset split helper
│   ├── verify.py               # Label verification plot script
│   ├── X_train.npy             # LSTM training sequences (5000, 30, 4)
│   └── y_train.npy             # LSTM training labels (5000,)
├── docs/                       # Training plots & UI screenshots
└── tests/
    └── test_drowsiness.py      # Unit tests (no webcam/GPU/MediaPipe needed)
```
