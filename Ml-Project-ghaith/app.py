import streamlit as st

st.set_page_config(page_title="Car Insurance Claim Prediction", layout="wide")

pages = st.navigation([
    st.Page("views/explorer.py", title="Dataset Explorer", default=True),
    st.Page("views/training.py", title="Model Training"),
    st.Page("views/comparison.py", title="Model Comparison"),
    st.Page("views/importance.py", title="Feature Importance"),
    st.Page("views/saved_models.py", title="Saved Models"),
    st.Page("views/prediction.py", title="Prediction"),
])
pages.run()
