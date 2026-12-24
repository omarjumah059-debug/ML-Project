import streamlit as st

from claims_ml.models import MODEL_NAMES
from claims_ml.training import train_model
from ui import results, state

st.title("Model Training")
st.write("70 / 30 split, 5-fold cross-validation, hyperparameter tuning, then one test on the 30%.")

name = st.selectbox("Model", MODEL_NAMES)
if st.button("Train", type="primary"):
    with st.spinner(f"Training {name}..."):
        state.trained_models()[name] = train_model(name, state.data())

if name in state.trained_models():
    results.show(state.trained_models()[name])
