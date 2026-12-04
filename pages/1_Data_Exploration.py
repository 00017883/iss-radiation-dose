import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

st.set_page_config(page_title="Data Exploration", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv("data/app_sample.csv", parse_dates=["timestamp"])


df = load_data()
numeric = ["absorbed_dose_rate", "altitude", "b", "l", "latitude", "longitude"]

st.title("Data exploration")

detectors = st.multiselect("Detectors", ["DosTel1", "DosTel2"], default=["DosTel1", "DosTel2"])
data = df[df["instrument_id"].isin(detectors)]
st.write(f"{len(data):,} readings selected")

st.subheader("Summary statistics")
st.dataframe(data[numeric].agg(["mean", "median", "var", "std", "skew"]).T, width="stretch")

st.subheader("Distribution of a variable")
col = st.selectbox("Variable", numeric)
log_x = st.checkbox("Log scale (useful for absorbed_dose_rate)")
fig, ax = plt.subplots(figsize=(8, 3.5))
values = np.log10(data[col]) if log_x and (data[col] > 0).all() else data[col]
ax.hist(values, bins=60)
ax.set_xlabel(f"log10({col})" if log_x else col)
ax.set_ylabel("Frequency")
st.pyplot(fig)

st.subheader("Correlation matrix")
method = st.radio("Method", ["pearson", "spearman"], horizontal=True)
fig, ax = plt.subplots(figsize=(6, 4.5))
sns.heatmap(data[numeric].corr(method=method), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
st.pyplot(fig)

st.subheader("Dose against another variable")
x = st.selectbox("x-axis", [c for c in numeric if c != "absorbed_dose_rate"], index=1)
fig, ax = plt.subplots(figsize=(8, 3.5))
for det, part in data.groupby("instrument_id"):
    ax.scatter(part[x], part["absorbed_dose_rate"], s=2, alpha=0.3, label=det)
ax.set_yscale("log")
ax.set_xlabel(x)
ax.set_ylabel("Absorbed dose rate (μGy/h)")
ax.legend()
st.pyplot(fig)

st.subheader("Raw readings")
st.dataframe(data.head(200), width="stretch")
