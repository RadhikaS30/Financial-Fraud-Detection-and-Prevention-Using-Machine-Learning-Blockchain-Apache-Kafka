import pandas as pd
import numpy as np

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

# ==========================
# Classical Models
# ==========================

from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    AdaBoostClassifier
)

from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import HistGradientBoostingClassifier

# ==========================
# Gradient Boosting Models
# ==========================

from xgboost import XGBClassifier

from catboost import CatBoostClassifier

from lightgbm import LGBMClassifier

# ==========================
# Deep Learning Models
# ==========================

from pytorch_tabnet.tab_model import TabNetClassifier

# ==========================
# Foundation Model
# ==========================

from tabpfn import TabPFNClassifier
