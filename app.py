import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="ISS Radiation Dose", layout="wide")


@st.cache_data
def load_data():
    df = pd.read_csv("data/app_sample.csv", parse_dates=["timestamp"])
    results = pd.read_csv("data/results.csv", index_col=0)
    return df, results


df, results = load_data()

st.title("Predicting radiation dose on the ISS")
st.caption("NASA OSDR RadLab · DosTel1 and DosTel2 detectors, Columbus module · 24 Jan – 4 Nov 2024 · "
           "charts use a 50,000-reading sample of 484,962 readings")


c1, c2, c3, c4 = st.columns(4)
c1.metric("Readings in full dataset", "484,962")
c2.metric("Median dose", "4.42 μGy/h")          # full-dataset values from the notebook
c3.metric("Highest dose", "622.8 μGy/h")
c4.metric("Final model (LightGBM) test RMSE", f"{results.loc['LightGBM', 'RMSE']:.2f} μGy/h")

left, right = st.columns(2)

with left:
    st.subheader("Where the dose is high")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    sc = ax.scatter(df["longitude"], df["latitude"], c=np.log10(df["absorbed_dose_rate"]), s=1, cmap="viridis")
    fig.colorbar(sc, label="log10 dose (μGy/h)")
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    st.pyplot(fig)
    st.caption("The bright patch over South America and the South Atlantic is the South Atlantic Anomaly (SAA).")

with right:
    st.subheader("Daily mean dose by detector")
    daily = (df.set_index("timestamp").groupby("instrument_id")["absorbed_dose_rate"]
             .resample("D").mean().unstack(0))
    st.line_chart(daily, y_label="Daily mean dose (μGy/h)")
    st.caption("Breaks are periods without data, e.g. DosTel2's 23-day outage from 29 September.")

st.subheader("Model comparison on the test set (1 Aug – 4 Nov 2024)")
st.dataframe(results, width="stretch")
st.markdown("Use the pages in the sidebar to explore the data, see the preprocessing choices, "
            "train and use the model, and review the evaluation.")
