import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_validate

from .config import N_FOLDS, RANDOM_STATE
from .data import make_xy, split
from .evaluation import evaluate_on_test
from .models import N_ITER, PARAM_DISTRIBUTIONS, PARAM_GRIDS, build_pipeline

SCORING = ["accuracy", "f1"]


def make_cv():
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def cross_validation(pipeline, X_train, y_train):
    scores = cross_validate(pipeline, X_train, y_train, cv=make_cv(), scoring=SCORING, n_jobs=-1)
    result = {}
    for metric in SCORING:
        result[metric + "_mean"] = float(scores["test_" + metric].mean())
        result[metric + "_std"] = float(scores["test_" + metric].std())
    return result


def tune(name, X_train, y_train):
    pipeline = build_pipeline(name)
    if name in PARAM_GRIDS:
        search = GridSearchCV(pipeline, PARAM_GRIDS[name], scoring=SCORING, refit="f1",
                              cv=make_cv(), n_jobs=-1)
    else:
        search = RandomizedSearchCV(pipeline, PARAM_DISTRIBUTIONS[name], n_iter=N_ITER[name],
                                    scoring=SCORING, refit="f1", cv=make_cv(),
                                    random_state=RANDOM_STATE, n_jobs=-1)
    search.fit(X_train, y_train)
    i = search.best_index_
    cv = {}
    for metric in SCORING:
        cv[metric + "_mean"] = float(search.cv_results_["mean_test_" + metric][i])
        cv[metric + "_std"] = float(search.cv_results_["std_test_" + metric][i])
    best_params = {key.split("__")[-1]: value for key, value in search.best_params_.items()}
    return search.best_estimator_, best_params, cv


def train_model(name, df):
    X_train, X_test, y_train, y_test = split(*make_xy(df))
    cv_default = cross_validation(build_pipeline(name), X_train, y_train)
    pipeline, best_params, cv_tuned = tune(name, X_train, y_train)
    test = evaluate_on_test(pipeline, X_test, y_test)
    return {"name": name, "pipeline": pipeline, "best_params": best_params,
            "cv_default": cv_default, "cv_tuned": cv_tuned, "test": test}


def feature_importance(pipeline):
    names = pipeline[0].get_feature_names_out()
    values = pipeline[-1].feature_importances_
    return pd.Series(values, index=names).sort_values(ascending=False)
