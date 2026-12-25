import streamlit as st

from claims_ml.evaluation import best_model, comparison_table
from ui import charts, state

st.title("Model Comparison")

models = state.saved_models()
best = best_model(models)
m = models[best]
st.success(f"Best model: {best}. It has the highest cross-validation F1 "
           f"({m['cv_tuned']['f1_mean']:.3f}) and a test ROC-AUC of {m['test']['auc']:.3f}.")

st.dataframe(comparison_table(models), hide_index=True)
st.pyplot(charts.cv_vs_test(models), width="content")
