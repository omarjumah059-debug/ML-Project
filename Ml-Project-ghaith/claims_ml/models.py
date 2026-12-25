import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import RANDOM_STATE
from .preprocessing import make_preprocessor

MODEL_NAMES = ["Naive Bayes", "Decision Tree", "Random Forest", "XGBoost", "SVM"]


def make_model(name):
    if name == "Naive Bayes":
        return GaussianNB()
    if name == "Decision Tree":
        return DecisionTreeClassifier(random_state=RANDOM_STATE)
    if name == "Random Forest":
        return RandomForestClassifier(random_state=RANDOM_STATE)
    if name == "XGBoost":
        return XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=1)
    if name == "SVM":
        return CalibratedClassifierCV(SVC(random_state=RANDOM_STATE), ensemble=False)


def build_pipeline(name):
    return make_pipeline(make_preprocessor(), make_model(name))


PARAM_GRIDS = {
    "Naive Bayes": {"gaussiannb__var_smoothing": np.logspace(-9, 0.5, 39).tolist()},
    "Decision Tree": {
        "decisiontreeclassifier__criterion": ["gini", "entropy"],
        "decisiontreeclassifier__max_depth": [3, 4, 5, 6, 7, 8, 10, None],
        "decisiontreeclassifier__min_samples_leaf": [1, 5, 10, 20, 40, 80],
        "decisiontreeclassifier__ccp_alpha": [0.0, 0.0005, 0.001],
    },
    "SVM": [
        {"calibratedclassifiercv__estimator__kernel": ["linear"],
         "calibratedclassifiercv__estimator__C": [0.01, 0.1, 1, 10]},
        {"calibratedclassifiercv__estimator__kernel": ["rbf"],
         "calibratedclassifiercv__estimator__C": [0.1, 1, 10, 100],
         "calibratedclassifiercv__estimator__gamma": [0.001, 0.01, 0.1, "scale"]},
    ],
}

PARAM_DISTRIBUTIONS = {
    "Random Forest": {
        "randomforestclassifier__n_estimators": [200, 300, 400],
        "randomforestclassifier__max_depth": [6, 8, 10, 12, 16, None],
        "randomforestclassifier__min_samples_leaf": randint(1, 16),
        "randomforestclassifier__max_features": ["sqrt", 0.3, 0.5, 0.7],
        "randomforestclassifier__criterion": ["gini", "entropy"],
    },
    "XGBoost": {
        "xgbclassifier__n_estimators": randint(100, 700),
        "xgbclassifier__learning_rate": loguniform(0.01, 0.2),
        "xgbclassifier__max_depth": randint(2, 7),
        "xgbclassifier__min_child_weight": randint(1, 12),
        "xgbclassifier__subsample": uniform(0.6, 0.4),
        "xgbclassifier__colsample_bytree": uniform(0.5, 0.5),
        "xgbclassifier__reg_lambda": loguniform(0.5, 10),
    },
}
N_ITER = {"Random Forest": 40, "XGBoost": 80}
