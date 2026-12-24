import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from .config import RANDOM_STATE
from .preprocessing import make_preprocessor

MODEL_NAMES = ["Naive Bayes", "Decision Tree"]


def make_model(name):
    if name == "Naive Bayes":
        return GaussianNB()
    if name == "Decision Tree":
        return DecisionTreeClassifier(random_state=RANDOM_STATE)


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
}
