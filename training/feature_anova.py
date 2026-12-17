
from pathlib import Path
import csv
import numpy as np
from scipy.stats import f_oneway

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
X_PATH = BASE_DIR / "training" / "X_train.npy"
Y_PATH = BASE_DIR / "training" / "y_train.npy"
OUTPUT_PATH = BASE_DIR / "docs" / "anova_results.csv"

# Load data
X = np.load(X_PATH)
y = np.load(Y_PATH)

features = ["EAR", "MAR", "Pitch", "Score"]
classes = {
    0: "Alert",
    1: "Mild Fatigue",
    2: "Severe Fatigue"
}

# Average each feature across its 30-frame sequence
X_mean = X.mean(axis=1)

results = []

print("\nANOVA FEATURE ANALYSIS")
print("=" * 65)

for i, feature in enumerate(features):

    groups = [
        X_mean[y == class_id, i]
        for class_id in classes
    ]

    # One-way ANOVA
    f_stat, p_value = f_oneway(*groups)

    # Calculate eta-squared effect size
    overall_mean = X_mean[:, i].mean()

    ss_between = sum(
        len(group) * (group.mean() - overall_mean) ** 2
        for group in groups
    )

    ss_total = np.sum(
        (X_mean[:, i] - overall_mean) ** 2
    )

    eta_squared = (
        ss_between / ss_total if ss_total > 0 else 0
    )

    significance = (
        "Significant" if p_value < 0.05
        else "Not Significant"
    )

    print(f"\nFeature: {feature}")
    print(f"F-statistic: {f_stat:.4f}")
    print(f"P-value: {p_value:.8f}")
    print(f"Eta-squared: {eta_squared:.4f}")
    print(f"Result: {significance}")

    results.append({
        "Feature": feature,
        "F_statistic": f_stat,
        "P_value": p_value,
        "Eta_squared": eta_squared,
        "Significance": significance,
        "Alert_mean": groups[0].mean(),
        "Mild_Fatigue_mean": groups[1].mean(),
        "Severe_Fatigue_mean": groups[2].mean()
    })

# Save results
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_PATH, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

print("\n" + "=" * 65)
print(f"ANOVA results saved to: {OUTPUT_PATH}")
