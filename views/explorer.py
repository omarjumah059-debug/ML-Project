import pandas as pd
import streamlit as st

from claims_ml.config import BIN_FEATURES, FEATURES, NUM_FEATURES, TARGET
from ui import charts, state

st.title("Dataset Explorer")
st.write("Car Insurance Data (Kaggle). Each row is one driver. OUTCOME = 1 if the driver filed a claim.")

df = state.data()
cols = st.columns(4)
cols[0].metric("Rows", f"{len(df):,}")
cols[1].metric("Columns", df.shape[1])
cols[2].metric("Features used", len(FEATURES))
cols[3].metric("Claim rate", f"{df[TARGET].mean():.1%}")

st.dataframe(df.head(20), hide_index=True)

st.subheader("Missing values")
st.dataframe(pd.DataFrame({"type": df.dtypes.astype(str), "missing": df.isna().sum()}))

st.subheader("Class balance")
st.pyplot(charts.class_balance(df[TARGET].astype(int)), width="content")

st.subheader("Features")
column = st.selectbox("Feature", FEATURES)
st.pyplot(charts.feature_chart(df, column, TARGET), width="content")

st.subheader("Correlation")
st.pyplot(charts.correlation(df[NUM_FEATURES + BIN_FEATURES + [TARGET]]), width="content")
