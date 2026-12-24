import streamlit as st

from claims_ml.data import load_data
from claims_ml.models import MODEL_NAMES
from claims_ml.persistence import file_path, load_model


@st.cache_data
def data():
    return load_data()


@st.cache_resource
def saved_models():
    return {name: load_model(file_path(name)) for name in MODEL_NAMES}


def trained_models():
    return st.session_state.setdefault("trained", {})
