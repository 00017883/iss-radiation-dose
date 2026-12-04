import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
import streamlit as st

st.set_page_config(page_title="Evaluation", layout="wide")

MODELS = ["Random Forest", "LightGBM", "Neural network"]
TARGET = "absorbed_dose_rate"


@st.cache_data
def load_data():
    results = pd.read_csv("data/results.csv", index_col=0)
    test = pd.read_csv("data/test_predictions.csv", parse_dates=["timestamp"])
    return results, test


@st.cache_resource
def load_model():
    return lgb.Booster(model_file="models/lgbm.txt")


results, test = load_data()
model = load_model()

st.title("Evaluation on the test set (1 Aug – 4 Nov 2024)")

st.subheader("Metrics on all 143,902 test readings")
st.dataframe(results, width="stretch")
st.bar_chart(results[["MAE", "RMSE"]], y_label="μGy/h", stack=False)
st.caption("MAE: typical error. RMSE: punishes large misses (SAA readings). R²: share of variation explained. "
           "LightGBM was chosen as the final model: within ~3% of the best scores, under 1 MB and fastest to train.")

name = st.selectbox("Model", MODELS, index=1)

st.subheader("Errors inside and outside the South Atlantic Anomaly")
saa = test["latitude"].between(-50, 0) & test["longitude"].between(-90, 40)
err = pd.DataFrame({"region": np.where(saa, "SAA", "outside SAA"),
                    "abs_err": (test[TARGET] - test[name]).abs(),
                    "sq_err": (test[TARGET] - test[name]) ** 2})
table = err.groupby("region").agg(MAE=("abs_err", "mean"), RMSE=("sq_err", lambda s: np.sqrt(s.mean())),
                                  readings=("abs_err", "size"))
st.dataframe(table.round(2), width="stretch")
st.caption("Computed on a 20,000-reading sample of the test set.")

st.subheader("Predicted vs measured")
fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(test[TARGET], test[name].clip(lower=0.5), s=2, alpha=0.3)
ax.plot([1, 650], [1, 650], "r--", label="perfect prediction")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Measured dose (μGy/h)")
ax.set_ylabel("Predicted dose (μGy/h)")
ax.legend()
st.pyplot(fig)

st.subheader("What the final model relies on (LightGBM, total gain)")
imp = pd.Series(model.feature_importance("gain"), index=model.feature_name()).sort_values()
st.bar_chart(imp / imp.sum(), horizontal=True, x_label="Share of total gain")
