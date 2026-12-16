import pandas as pd

classes = pd.read_csv(
    "database/elliptic_txs_classes.csv"
)

features = pd.read_csv(
    "database/elliptic_txs_features.csv",
    header=None
)

features.rename(
    columns={0: "txId"},
    inplace=True
)

df = pd.merge(
    features,
    classes,
    on="txId"
)

print(df.shape)

# Remove unknown labels
df = df[df["class"] != "unknown"]

# Convert to string first
df["class"] = df["class"].astype(str)

# Map labels
df["class"] = df["class"].replace({
    "1": 1,
    "2": 0
})

# Force numeric
df["class"] = pd.to_numeric(
    df["class"],
    errors="coerce"
)

# Remove any invalid rows
df = df.dropna(subset=["class"])

df["class"] = df["class"].astype(int)

print(df["class"].value_counts())
print("Label dtype:", df["class"].dtype)

print(df["class"].value_counts())
X = df.drop(
    ["txId", "class"],
    axis=1
)

y = df["class"]
print("Unique labels:", y.unique())
print("Label dtype:", y.dtype)
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from imblearn.over_sampling import SMOTE

from xgboost import XGBClassifier
from catboost import CatBoostClassifier

X = df.drop(
    ["txId", "class"],
    axis=1
)

y = df["class"]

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

print("\nAfter SMOTE:")
print(pd.Series(y_train_smote).value_counts())
xgb = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    eval_metric="logloss",
    random_state=42
)

xgb.fit(
    X_train_smote,
    y_train_smote
)

xgb_prob = xgb.predict_proba(
    X_test
)[:,1]

xgb_auc = roc_auc_score(
    y_test,
    xgb_prob
)

print(
    "\nXGBoost ROC-AUC:",
    xgb_auc
)
cat = CatBoostClassifier(
    iterations=300,
    learning_rate=0.05,
    verbose=0,
    random_state=42
)

cat.fit(
    X_train_smote,
    y_train_smote
)

cat_prob = cat.predict_proba(
    X_test
)[:,1]

cat_auc = roc_auc_score(
    y_test,
    cat_prob
)

print(
    "\nCatBoost ROC-AUC:",
    cat_auc
)
result = pd.DataFrame({

    "Dataset": ["Elliptic", "Elliptic"],

    "Model": [
        "XGBoost",
        "CatBoost"
    ],

    "ROC_AUC": [
        xgb_auc,
        cat_auc
    ]
})

result.to_csv(
    "elliptic_results.csv",
    index=False
)

print(
    "\nelliptic_results.csv saved!"
)