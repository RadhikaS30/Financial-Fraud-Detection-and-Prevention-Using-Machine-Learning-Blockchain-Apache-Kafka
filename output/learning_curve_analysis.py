import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import (
    train_test_split,
    learning_curve
)

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv(
    r"database\creditcard.csv"
)

# SAME FEATURE ENGINEERING USED IN TRAINING

df["Amount_log"] = np.log1p(
    df["Amount"]
)

df["Hour"] = (
    df["Time"] // 3600
)

X = df.drop(
    "Class",
    axis=1
)

y = df["Class"]

# ==========================================
# LOAD OPTIMIZED MODEL
# ==========================================

model = joblib.load(
    "optimized_xgboost.pkl"
)

# ==========================================
# LEARNING CURVE
# ==========================================

train_sizes, train_scores, test_scores = learning_curve(

    model,

    X,
    y,

    cv=5,

    scoring="roc_auc",

    n_jobs=-1,

    train_sizes=np.linspace(
        0.1,
        1.0,
        10
    )
)

# ==========================================
# AVERAGES
# ==========================================

train_mean = np.mean(
    train_scores,
    axis=1
)

train_std = np.std(
    train_scores,
    axis=1
)

test_mean = np.mean(
    test_scores,
    axis=1
)

test_std = np.std(
    test_scores,
    axis=1
)

# ==========================================
# PLOT
# ==========================================

plt.figure(
    figsize=(10,6)
)

plt.plot(
    train_sizes,
    train_mean,
    marker="o",
    label="Training ROC-AUC"
)

plt.plot(
    train_sizes,
    test_mean,
    marker="o",
    label="Validation ROC-AUC"
)

plt.fill_between(
    train_sizes,
    train_mean - train_std,
    train_mean + train_std,
    alpha=0.2
)

plt.fill_between(
    train_sizes,
    test_mean - test_std,
    test_mean + test_std,
    alpha=0.2
)

plt.xlabel(
    "Training Samples"
)

plt.ylabel(
    "ROC-AUC"
)

plt.title(
    "Learning Curve Analysis"
)

plt.legend()

plt.grid(True)

plt.savefig(
    "learning_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ==========================================
# OVERFITTING CHECK
# ==========================================

final_train = train_mean[-1]
final_test = test_mean[-1]

gap = abs(
    final_train - final_test
)

print("\n======================")
print("MODEL ANALYSIS")
print("======================")

print(
    "Training ROC-AUC:",
    round(final_train, 4)
)

print(
    "Validation ROC-AUC:",
    round(final_test, 4)
)

print(
    "Gap:",
    round(gap, 4)
)

if gap > 0.05:

    print(
        "\nPotential OVERFITTING detected."
    )

elif final_train < 0.85 and final_test < 0.85:

    print(
        "\nPotential UNDERFITTING detected."
    )

else:

    print(
        "\nModel is well generalized."
    )

print(
    "\nlearning_curve.png saved successfully!"
)