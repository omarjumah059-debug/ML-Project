import pandas as pd
import streamlit as st

from ui import charts


def show(model):
    st.subheader("Cross-validation (5 folds, training set)")
    rows = []
    for settings, cv in [("Default", model["cv_default"]), ("Tuned", model["cv_tuned"])]:
        rows.append({"Settings": settings,
                     "Accuracy": f"{cv['accuracy_mean']:.3f} ± {cv['accuracy_std']:.3f}",
                     "F1": f"{cv['f1_mean']:.3f} ± {cv['f1_std']:.3f}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    st.subheader("Best parameters")
    st.dataframe(pd.DataFrame({"Parameter": list(model["best_params"]),
                               "Value": [str(round(v, 4)) if isinstance(v, float) else str(v) for v in model["best_params"].values()]}), hide_index=True)

    st.subheader("Test set")
    test = model["test"]
    cols = st.columns(5)
    for col, key in zip(cols, ["accuracy", "precision", "recall", "f1", "auc"]):
        col.metric(key.capitalize() if key != "auc" else "ROC-AUC", f"{test[key]:.3f}")
    left, right = st.columns(2)
    left.pyplot(charts.confusion(test["confusion"]), width="content")
    right.pyplot(charts.roc(test, model["name"]), width="content")
