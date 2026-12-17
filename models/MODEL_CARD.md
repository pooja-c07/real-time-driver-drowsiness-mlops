### Feature Statistical Analysis (ANOVA)

One-way ANOVA was performed on the mean value of each feature across the 30 frames in each sequence, grouped by the three fatigue classes.

| Feature | F-statistic | Eta-squared | Result |
|---|---:|---:|---|
| EAR | 208831.9248 | 0.9882 | Significant |
| MAR | 242231.2408 | 0.9898 | Significant |
| Pitch | 135772.0421 | 0.9819 | Significant |
| Score | 446078.6502 | 0.9944 | Significant |

All four features showed statistically significant differences across the fatigue classes. Score had the highest eta-squared value (0.9944), followed by MAR, EAR and Pitch.

**Interpretation limitation:** These results indicate associations within the available dataset. They do not independently establish feature importance or predictive generalization. The analysis also assumes independent observations, which may not hold if sequences overlap or are related.

**Artifact:** `docs/anova_results.csv`  
**Analysis Script:** `training/feature_anova.py`

### MLflow Experiment Tracking and Model Registration

Four LSTM experiments were tracked using MLflow:

1. `baseline` — learning rate 0.001, batch size 32, dropout 0.3.
2. `low_learning_rate` — learning rate 0.0005, batch size 32, dropout 0.3.
3. `large_batch` — learning rate 0.001, batch size 64, dropout 0.3.
4. `higher_dropout` — learning rate 0.001, batch size 32, dropout 0.4.

- **Experiment Name:** `Drowsiness-LSTM-Experiments`
- **Tracking Backend:** SQLite (`mlflow.db`)
- **Tracking Tool:** MLflow 3.18.2
- **Registered Model:** `DrowsinessLSTM`
- **Registered Version:** `1`
- **Registration Status:** `READY`

The experiments recorded model parameters and evaluation metrics. The selected model was registered in the MLflow Model Registry for version tracking and reproducibility.