import numpy as np
import pandas as pd
import lightgbm as lgb
import streamlit as st
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

st.set_page_config(page_title="Model", layout="wide")

FEATURES = ["latitude", "abs_lat", "lon_sin", "lon_cos", "altitude", "b", "l", "is_dostel2"]
TARGET = "absorbed_dose_rate"
CUT = pd.Timestamp("2024-08-01", tz="UTC")


@st.cache_data
def load_data():
    sample = pd.read_csv("data/app_sample.csv", parse_dates=["timestamp"])
    test = pd.read_csv("data/test_predictions.csv", parse_dates=["timestamp"])
    return sample, test


@st.cache_resource
def load_model():
    return lgb.Booster(model_file="models/lgbm.txt")


sample, test = load_data()
model = load_model()

st.title("Model training and inference")

# ---------- training ----------
st.header("Train a LightGBM model")
st.write("Trains on the sample's readings before 1 Aug 2024 and tests on the rest, "
         "so you can see how the hyperparameters change the result.")
c1, c2, c3 = st.columns(3)
n_estimators = c1.slider("n_estimators (trees)", 50, 1000, 300, step=50)
learning_rate = c2.select_slider("learning_rate", [0.01, 0.03, 0.05, 0.1, 0.2], value=0.03)
num_leaves = c3.select_slider("num_leaves", [15, 31, 63, 127], value=31)

if st.button("Train"):
    train_part = sample[sample["timestamp"] < CUT]
    test_part = sample[sample["timestamp"] >= CUT]
    m = LGBMRegressor(n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=num_leaves,
                      min_child_samples=100, random_state=42, verbose=-1)
    m.fit(train_part[FEATURES], train_part[TARGET])
    p = m.predict(test_part[FEATURES])
    k1, k2, k3 = st.columns(3)
    k1.metric("MAE", f"{mean_absolute_error(test_part[TARGET], p):.2f} μGy/h")
    k2.metric("RMSE", f"{root_mean_squared_error(test_part[TARGET], p):.2f} μGy/h")
    k3.metric("R²", f"{r2_score(test_part[TARGET], p):.3f}")
    st.caption(f"Trained on {len(train_part):,} and tested on {len(test_part):,} sampled readings.")

# ---------- inference ----------
st.header("Predict with the final model")
mode = st.radio("Input", ["A real reading from the test set", "Custom values"], horizontal=True)

if mode == "A real reading from the test set":
    i = st.slider("Reading number", 0, len(test) - 1, 0)
    row = test.iloc[[i]]
    st.dataframe(row[["timestamp", "instrument_id", "latitude", "longitude", "altitude", "b", "l"]],
                 hide_index=True, width="stretch")
    pred = model.predict(row[FEATURES])[0]
    a, b = st.columns(2)
    a.metric("Predicted dose", f"{pred:.2f} μGy/h")
    b.metric("Measured dose", f"{row[TARGET].iloc[0]:.2f} μGy/h")
else:
    st.warning("B and L depend on position, so unrealistic combinations give unreliable predictions.")
    c1, c2, c3 = st.columns(3)
    lat = c1.slider("Latitude (°)", -51.8, 51.8, -28.0)
    lon = c1.slider("Longitude (°)", -180.0, 180.0, -50.0)
    alt = c2.slider("Altitude (km)", 408.0, 447.0, 425.0)
    b_val = c2.slider("B (nT)", 18_800.0, 53_400.0, 19_500.0)
    l_val = c3.slider("L", 0.96, 5.95, 1.3)
    det = c3.selectbox("Detector", ["DosTel1", "DosTel2"])
    x = pd.DataFrame([{
        "latitude": lat, "abs_lat": abs(lat),
        "lon_sin": np.sin(np.radians(lon)), "lon_cos": np.cos(np.radians(lon)),
        "altitude": alt, "b": b_val, "l": l_val, "is_dostel2": int(det == "DosTel2"),
    }])
    st.metric("Predicted dose", f"{model.predict(x[FEATURES])[0]:.2f} μGy/h")
