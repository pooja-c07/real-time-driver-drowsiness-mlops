# MLflow Experiment Tracking & Registry Demo

This guide reproduces the MLflow tracking, model comparison, and Model Registry `champion` workflow for both the LSTM (`drowsiness-lstm`) and CNN (`drowsiness-eye-cnn`) models.

## 1. Run Training Experiments

All runs log to the local SQLite backend (`sqlite:///mlflow.db`) under the `drowsiness-detection` experiment:

```bash
# Run all 3 LSTM + 3 CNN comparison runs
make train-all
```

Or run individual experiments with CLI overrides:

```bash
python training/generate_training.py --lstm-units 32 --lr 0.001 --epochs 10 --run-name lstm-u32-lr0.001
python training/generate_training.py --lstm-units 128 --lr 0.0005 --epochs 10 --run-name lstm-u128-lr0.0005
python training/generate_training.py --lstm-units 64 --lr 0.001 --epochs 10 --run-name lstm-u64-lr0.001

python training/train_cnn_v2.py --lr 0.001 --epochs 3 --steps-per-epoch 40 --val-steps 20 --run-name cnn-lr0.001-ep3
python training/train_cnn_v2.py --lr 0.0005 --epochs 3 --steps-per-epoch 40 --val-steps 20 --run-name cnn-lr0.0005-ep3
python training/train_cnn_v2.py --lr 0.0002 --epochs 3 --steps-per-epoch 40 --val-steps 20 --run-name cnn-lr0.0002-ep3
```

## 2. Load & Predict with the Champion Model

```bash
python mlops/mlflow_demo.py
```

This resolves `models:/drowsiness-lstm@champion`, runs a `(1, 30, 4)` dummy inference, and prints the version, run ID, and logged metrics.

## 3. Launch the MLflow UI

```bash
make mlflow-ui
# Opens at http://127.0.0.1:5000
```

In the UI, verify:
- **Experiment**: `drowsiness-detection` (6+ runs across LSTM and CNN)
- **Metrics**: per-epoch `loss`, `accuracy`, `val_loss`, `val_accuracy`, plus final `test_loss`, `test_accuracy`
- **Artifacts**: `classification_report.txt`, `confusion_matrix.json`, training curves PNG, `params.yaml`, scaler `.npy` files
- **Models**: `drowsiness-lstm` and `drowsiness-eye-cnn` with the `champion` alias assigned to the highest `val_accuracy` version

## 4. Exported Run Summary

A snapshot of all runs exported via `mlflow.search_runs()` is committed at [`docs/mlflow_results.csv`](mlflow_results.csv).
