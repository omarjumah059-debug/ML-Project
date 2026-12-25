import pandas as pd
import streamlit as st

from claims_ml.config import BIN_FEATURES, CAT_FEATURES, NUM_FEATURES
from claims_ml.data import make_x
from claims_ml.evaluation import best_model
from ui import state

st.title("Prediction")

models = {**state.saved_models(), **state.trained_models()}
name = st.selectbox("Model", list(models), index=list(models).index(best_model(state.saved_models())))
df = state.data()

values = {}
with st.form("driver"):
    cols = st.columns(3)
    for i, column in enumerate(NUM_FEATURES + BIN_FEATURES + CAT_FEATURES):
        col = cols[i % 3]
        if column in CAT_FEATURES:
            options = sorted(df[column].astype(str).unique())
            values[column] = col.selectbox(column, options)
        elif column in BIN_FEATURES:
            values[column] = col.selectbox(column, [0, 1])
        else:
            values[column] = col.number_input(column, value=float(df[column].median()))
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    row = make_x(pd.DataFrame([values]))
    probability = models[name]["pipeline"].predict_proba(row)[0, 1]
    st.metric("Probability of a claim", f"{probability:.1%}")
    st.write("Prediction:", "**Claim**" if probability >= 0.5 else "**No claim**")
