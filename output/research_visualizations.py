import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    precision_recall_curve
)
from sklearn.model_selection import learning_curve
import numpy as np
import shap
import joblib

# -------------------------------------------------
# EDIT THESE PATHS IF NEEDED
# -------------------------------------------------
MODEL_PATH = "D:\\Fraud_Detection_Project\\models\\fraud_detection_model.pkl"
RESULTS_PATH = "D:\\Fraud_Detection_Project\\results\\multi_dataset_results.csv"
DATASET_PATH = "D:\\Fraud_Detection_Project\\database\\creditcard.csv"   # dataset used for SHAP/learning curve

# -------------------------------------------------
# LOAD MODEL + DATA
# -------------------------------------------------
model = joblib.load(MODEL_PATH)

df = pd.read_csv(DATASET_PATH)

# SAME FEATURE ENGINEERING USED DURING TRAINING

df["Amount_log"] = np.log1p(df["Amount"])

df["Hour"] = df["Time"] // 3600

X = df.drop("Class", axis=1)

y = df["Class"]

# -------------------------------------------------
# TRAIN TEST SPLIT
# -------------------------------------------------
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# -------------------------------------------------
# CONFUSION MATRIX
# -------------------------------------------------
ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred
)

plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.close()

# -------------------------------------------------
# ROC CURVE
# -------------------------------------------------
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8,6))
plt.plot(fpr, tpr, label=f"AUC={roc_auc:.4f}")
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig("roc_curve.png")
plt.close()

# -------------------------------------------------
# PRECISION RECALL CURVE
# -------------------------------------------------
precision, recall, _ = precision_recall_curve(
    y_test,
    y_prob
)

plt.figure(figsize=(8,6))
plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision Recall Curve")
plt.savefig("precision_recall_curve.png")
plt.close()

# -------------------------------------------------
# FEATURE IMPORTANCE
# -------------------------------------------------
if hasattr(model, "feature_importances_"):
    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_
    }).sort_values(
        by="Importance",
        ascending=False
    )

    plt.figure(figsize=(10,6))
    plt.barh(
        importance["Feature"][:15],
        importance["Importance"][:15]
    )
    plt.title("Feature Importance")
    plt.tight_layout()
    plt.savefig("feature_importance.png")
    plt.close()

# -------------------------------------------------
# SHAP
# -------------------------------------------------
sample = X_test.sample(
    min(1000, len(X_test)),
    random_state=42
)

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(sample)

shap.summary_plot(
    shap_values,
    sample,
    show=False
)
plt.savefig("shap_summary.png", bbox_inches="tight")
plt.close()

shap.summary_plot(
    shap_values,
    sample,
    plot_type="bar",
    show=False
)
plt.savefig("shap_bar.png", bbox_inches="tight")
plt.close()

# -------------------------------------------------
# DATASET COMPARISON
# -------------------------------------------------
try:
    results = pd.read_csv(RESULTS_PATH)

    best = results.groupby(
        "Dataset"
    )["ROC_AUC"].max()

    plt.figure(figsize=(8,5))
    best.plot(kind="bar")
    plt.ylabel("ROC-AUC")
    plt.title("Dataset Comparison")
    plt.tight_layout()
    plt.savefig("dataset_comparison.png")
    plt.close()
except Exception:
    pass

# -------------------------------------------------
# LEARNING CURVE
# -------------------------------------------------
train_sizes, train_scores, test_scores = learning_curve(
    model,
    X,
    y,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1
)

train_mean = np.mean(train_scores, axis=1)
test_mean = np.mean(test_scores, axis=1)

plt.figure(figsize=(8,6))
plt.plot(train_sizes, train_mean, label="Training")
plt.plot(train_sizes, test_mean, label="Validation")
plt.xlabel("Training Samples")
plt.ylabel("ROC-AUC")
plt.title("Learning Curve")
plt.legend()
plt.savefig("learning_curve.png")
plt.close()

print("All visualizations generated successfully.")
