import copy

from joblib import dump, load
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .config import MODELS_DIR


def file_path(name):
    return MODELS_DIR / (name.lower().replace(" ", "_") + ".joblib")


def save_model(bundle):
    model = bundle["pipeline"][-1]
    if isinstance(model, XGBClassifier):
        light = copy.copy(model)
        del light._Booster
        steps = bundle["pipeline"].steps[:-1] + [(bundle["pipeline"].steps[-1][0], light)]
        bundle = {**bundle, "pipeline": Pipeline(steps), "xgboost_json": model.get_booster().save_raw("json")}
    dump(bundle, file_path(bundle["name"]), compress=3)


def load_model(path):
    bundle = load(path)
    if "xgboost_json" in bundle:
        bundle["pipeline"][-1].load_model(bundle["xgboost_json"])
    return bundle


def list_models():
    return sorted(MODELS_DIR.glob("*.joblib"))
