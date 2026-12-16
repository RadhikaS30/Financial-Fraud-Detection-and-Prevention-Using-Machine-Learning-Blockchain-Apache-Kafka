import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE

from xgboost import XGBClassifier
from catboost import CatBoostClassifier


def train_dataset(dataset_name, file_path, target_column):

    print("\n" + "=" * 60)
    print(f"Training {dataset_name}")
    print("=" * 60)

    df = pd.read_csv(file_path)

    print("Original Shape:", df.shape)

    if len(df) > 300000:
        df = df.sample(
            n=300000,
            random_state=42
        )
        print("Sampled Shape:", df.shape)

    df = df.dropna()

    if dataset_name in ["PaySim", "PS_20174392719"]:

        cols_to_drop = []

        if "nameOrig" in df.columns:
            cols_to_drop.append("nameOrig")

        if "nameDest" in df.columns:
            cols_to_drop.append("nameDest")

        if len(cols_to_drop) > 0:
            df = df.drop(columns=cols_to_drop)

    for col in df.columns:

        if col == target_column:
            continue

        if df[col].dtype == object:

            encoder = LabelEncoder()

            df[col] = encoder.fit_transform(
                df[col].astype(str)
            )

    X = df.drop(columns=[target_column])
    y = df[target_column]

    for col in X.columns:
        X[col] = pd.to_numeric(
            X[col],
            errors="coerce"
        )

    X = X.fillna(0)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    smote = SMOTE(random_state=42)

    X_train_smote, y_train_smote = smote.fit_resample(
        X_train,
        y_train
    )

    models = {
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            eval_metric="logloss",
            random_state=42
        ),

        "CatBoost": CatBoostClassifier(
            iterations=300,
            learning_rate=0.05,
            depth=6,
            verbose=0,
            random_state=42
        )
    }

    results = []

    for model_name, model in models.items():

        print(f"\nTraining {model_name}...")

        model.fit(
            X_train_smote,
            y_train_smote
        )

        y_pred = model.predict(X_test)

        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            y_prob = y_pred

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob)

        print(f"{model_name} ROC-AUC: {roc_auc:.4f}")

        results.append({
            "Dataset": dataset_name,
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "ROC_AUC": roc_auc
        })

    return pd.DataFrame(results)


creditcard_results = train_dataset(
    "CreditCard",
    r"database\creditcard.csv",
    "Class"
)

paysim_results = train_dataset(
    "PaySim",
    r"database\paysim dataset.csv",
    "isFraud"
)

ps_results = train_dataset(
    "PS_20174392719",
    r"database\PS_20174392719_1491204439457_log.csv",
    "isFraud"
)

banksim_results = train_dataset(
    "BankSim",
    r"database\bs140513_032310.csv",
    "fraud"
)
elliptic_results = pd.read_csv(
    r"D:\Fraud_Detection_Project\database\elliptic_results.csv"
)
final_df = pd.concat([
    creditcard_results,
    paysim_results,
    ps_results,
    banksim_results,
    elliptic_results
])

print("\nFinal Results")
print(final_df)

final_df.to_csv(
    "multi_dataset_results.csv",
    index=False
)

print("\nmulti_dataset_results.csv saved successfully")