PYTHON ?= python

.PHONY: mlflow-ui train-all check test lint

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

train-all:
	$(PYTHON) training/generate_training.py --lstm-units 32 --lr 0.001 --epochs 10 --run-name lstm-u32-lr0.001
	$(PYTHON) training/generate_training.py --lstm-units 128 --lr 0.0005 --epochs 10 --run-name lstm-u128-lr0.0005
	$(PYTHON) training/generate_training.py --lstm-units 64 --lr 0.001 --epochs 10 --run-name lstm-u64-lr0.001
	$(PYTHON) training/train_cnn_v2.py --lr 0.001 --epochs 3 --steps-per-epoch 40 --val-steps 20 --run-name cnn-lr0.001-ep3
	$(PYTHON) training/train_cnn_v2.py --lr 0.0005 --epochs 3 --steps-per-epoch 40 --val-steps 20 --run-name cnn-lr0.0005-ep3
	$(PYTHON) training/train_cnn_v2.py --lr 0.0002 --epochs 3 --steps-per-epoch 40 --val-steps 20 --run-name cnn-lr0.0002-ep3

check:
	$(PYTHON) main.py --check

test:
	pytest -q

lint:
	ruff check src tests mlops scripts
