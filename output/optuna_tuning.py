import pandas as pd
import numpy as np
import optuna
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

from imblearn.over_sampling import SMOTE

from xgboost import XGBClassifier

# =====================================================
# LOAD DATASET
# =====================================================

df = pd.read_csv(r"database\creditcard.csv")

# SAME FEATURE ENGINEERING USED IN YOUR MODEL

df["Amount_log"] = np.log1p(df["Amount"])
df["Hour"] = df["Time"] // 3600

X = df.drop("Class", axis=1)
y = df["Class"]

# =====================================================
# TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =====================================================
# SMOTE
# =====================================================

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train,
    y_train
)

print("\nAfter SMOTE:")
print(pd.Series(y_train_smote).value_counts())

# =====================================================
# OPTUNA OBJECTIVE
# =====================================================

def objective(trial):

    params = {

        "n_estimators":
            trial.suggest_int(
                "n_estimators",
                100,
                500
            ),

        "max_depth":
            trial.suggest_int(
                "max_depth",
                3,
                10
            ),

        "learning_rate":
            trial.suggest_float(
                "learning_rate",
                0.01,
                0.30
            ),

        "subsample":
            trial.suggest_float(
                "subsample",
                0.6,
                1.0
            ),

        "colsample_bytree":
            trial.suggest_float(
                "colsample_bytree",
                0.6,
                1.0
            ),

        "gamma":
            trial.suggest_float(
                "gamma",
                0,
                5
            ),

        "min_child_weight":
            trial.suggest_int(
                "min_child_weight",
                1,
                10
            )
    }

    model = XGBClassifier(
        **params,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train_smote,
        y_train_smote
    )

    probs = model.predict_proba(
        X_test
    )[:,1]

    score = roc_auc_score(
        y_test,
        probs
    )

    return score


# =====================================================
# RUN OPTUNA
# =====================================================

study = optuna.create_study(
    direction="maximize"
)

study.optimize(
    objective,
    n_trials=30
)

# =====================================================
# RESULTS
# =====================================================

print("\nBest ROC-AUC:")
print(study.best_value)

print("\nBest Parameters:")
print(study.best_params)

# Save parameters

with open(
    "best_params.txt",
    "w"
) as f:

    f.write(
        str(study.best_params)
    )

# =====================================================
# TRAIN FINAL OPTIMIZED MODEL
# =====================================================

best_model = XGBClassifier(
    **study.best_params,
    eval_metric="logloss",
    random_state=42
)

best_model.fit(
    X_train_smote,
    y_train_smote
)

joblib.dump(
    best_model,
    "optimized_xgboost.pkl"
)

print("\nOptimized model saved!")

# =====================================================
# OPTIMIZATION HISTORY
# =====================================================

trials = study.trials_dataframe()

plt.figure(figsize=(10,6))

plt.plot(
    trials["number"],
    trials["value"]
)

plt.xlabel("Trial")
plt.ylabel("ROC-AUC")
plt.title("Optuna Optimization History")

plt.savefig(
    "optuna_history.png"
)

plt.close()

# =====================================================
# PARAMETER IMPORTANCE
# =====================================================

importance = optuna.importance.get_param_importances(
    study
)

plt.figure(figsize=(10,6))

plt.bar(
    importance.keys(),
    importance.values()
)

plt.xticks(
    rotation=45
)

plt.title(
    "Optuna Parameter Importance"
)

plt.tight_layout()

plt.savefig(
    "optuna_param_importance.png"
)

plt.close()

print("\nGraphs generated successfully!")

print("\nFiles Generated:")
print("best_params.txt")
print("optimized_xgboost.pkl")
print("optuna_history.png")
print("optuna_param_importance.png")