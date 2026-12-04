import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Preprocessing", layout="wide")

FEATURES = ["latitude", "abs_lat", "lon_sin", "lon_cos", "altitude", "b", "l", "is_dostel2"]
CUT = pd.Timestamp("2024-08-01", tz="UTC")


@st.cache_data
def load_data():
    return pd.read_csv("data/app_sample.csv", parse_dates=["timestamp"])


df = load_data()

st.title("Preprocessing choices")

steps = pd.DataFrame([
    ["Merge", "Stack DosTel1 and DosTel2 rows; keep instrument_id", "484,964 rows"],
    ["Drop empty / constant columns", "dose_equivalent_rate (100% empty), spacecraft (always ISS)", "11 → 9 columns"],
    ["Range checks", "latitude ±52°, altitude 400–450 km, dose, B, L > 0", "all passed"],
    ["Duplicate reading", "DosTel1, 22 Oct 2024 12:04:36 – two different doses; both removed", "484,962 rows"],
    ["Missing values", "none left; time gaps not interpolated", "0 empty cells"],
    ["Leakage", "flux dropped (correlation 0.96 with dose)", "8 features"],
    ["Feature engineering", "lon_sin, lon_cos, abs_lat, is_dostel2", "8 features"],
    ["Train/test split", "by time at 1 Aug 2024", "341,060 / 143,902"],
    ["Scaling", "StandardScaler fitted on training data (neural network only)", "mean 0, std 1"],
], columns=["Step", "Choice", "Result"])
st.dataframe(steps, hide_index=True, width="stretch")

st.subheader("Why longitude is encoded with sine and cosine")
fig, ax = plt.subplots(figsize=(8, 3))
lon = np.linspace(-180, 180, 361)
ax.plot(lon, np.sin(np.radians(lon)), label="lon_sin")
ax.plot(lon, np.cos(np.radians(lon)), label="lon_cos")
ax.set_xlabel("Longitude (°)")
ax.legend()
st.pyplot(fig)
st.caption("−180° and +180° are the same place: raw longitude puts them 360 apart, sine and cosine make them equal.")

st.subheader("Effect of scaling on a feature")
feature = st.selectbox("Feature", FEATURES, index=5)
train = df[df["timestamp"] < CUT]
scaled = StandardScaler().fit(train[FEATURES]).transform(train[FEATURES])
fig, axes = plt.subplots(1, 2, figsize=(10, 3))
axes[0].hist(train[feature], bins=50)
axes[0].set_title(f"{feature} – original")
axes[1].hist(scaled[:, FEATURES.index(feature)], bins=50, color="tab:orange")
axes[1].set_title(f"{feature} – standardised")
st.pyplot(fig)

st.subheader("Train/test split by time")
monthly = df.assign(month=df["timestamp"].dt.strftime("%Y-%m"),
                    set=np.where(df["timestamp"] < CUT, "train", "test"))
counts = monthly.groupby(["month", "set"]).size().unstack(fill_value=0)
st.bar_chart(counts, y_label="Readings in sample")
