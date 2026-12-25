import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)


def evaluate_on_test(pipeline, X_test, y_test):
    pred = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "auc": roc_auc_score(y_test, proba),
        "confusion": confusion_matrix(y_test, pred),
        "fpr": fpr,
        "tpr": tpr,
    }


def comparison_table(models):
    rows = []
    for name, m in models.items():
        rows.append({
            "Model": name,
            "CV Accuracy": f"{m['cv_tuned']['accuracy_mean']:.3f} ± {m['cv_tuned']['accuracy_std']:.3f}",
            "CV F1": f"{m['cv_tuned']['f1_mean']:.3f} ± {m['cv_tuned']['f1_std']:.3f}",
            "Test Accuracy": round(m["test"]["accuracy"], 3),
            "Test Precision": round(m["test"]["precision"], 3),
            "Test Recall": round(m["test"]["recall"], 3),
            "Test F1": round(m["test"]["f1"], 3),
            "Test AUC": round(m["test"]["auc"], 3),
        })
    return pd.DataFrame(rows)


def best_model(models):
    return max(models, key=lambda name: models[name]["cv_tuned"]["f1_mean"])
