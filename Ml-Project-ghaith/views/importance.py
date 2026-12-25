import streamlit as st

from claims_ml.evaluation import best_model
from claims_ml.training import feature_importance
from ui import charts, state

models = state.saved_models()
best = best_model(models)
values = feature_importance(models[best]["pipeline"])

st.title("Feature Importance")
st.write(f"Feature importance of the best model ({best}).")
st.pyplot(charts.importance(values), width="content")

st.subheader("Explanation")
st.markdown("""
- **DRIVING_EXPERIENCE:** drivers with 0-9 years of experience claim in 63% of cases, drivers with 30+ years in 2%.
- **AGE:** drivers aged 16-25 claim in 72% of cases, drivers aged 65+ in 10%.
- **VEHICLE_YEAR:** cars from before 2015 have a claim rate of 40%, newer cars 11%.
- **POSTAL_CODE:** all 120 drivers in area 21217 filed a claim; the other areas are between 27% and 41%.
- **VEHICLE_OWNERSHIP:** drivers who do not own the car claim in 58% of cases, owners in 20%.
""")
