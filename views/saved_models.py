import streamlit as st

from claims_ml.persistence import list_models, load_model
from ui import results

st.title("Saved Models")
st.write("The trained models are saved with joblib in the models folder.")

path = st.selectbox("File", list_models(), format_func=lambda p: p.name)
if st.button("Load", type="primary"):
    st.session_state.loaded = load_model(path)

if "loaded" in st.session_state:
    st.success(f"{st.session_state.loaded['name']} loaded without retraining.")
    results.show(st.session_state.loaded)
