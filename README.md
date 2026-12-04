# Predicting radiation dose on the ISS

Machine Learning and Data Analytics coursework (6COSC017C-n, CW1).

The project predicts the absorbed radiation dose rate (μGy/h) on the International Space Station from the station's position and magnetic environment. It uses NASA OSDR RadLab data from the DosTel1 and DosTel2 detectors in the Columbus module, covering 24 January – 4 November 2024. Three models are compared (Random Forest, LightGBM and a neural network), and LightGBM is used in the app.

**Live app:** https://iss-radiation-dose-gbhy9fvem5p5y7y6iwoe5l.streamlit.app/

## Repository structure

```
setup.py                  downloads the 2024 DosTel1 and DosTel2 data from the RadLab API
eda.ipynb                 EDA, data preparation, model training and evaluation
app.py                    Streamlit app: home page (dashboard)
pages/                    Streamlit pages: data exploration, preprocessing, model, evaluation
models/lgbm.txt           final LightGBM model used by the app
data/
  radlab_DosTel1_2024.csv, radlab_DosTel2_2024.csv     data downloaded by setup.py
  train.csv, test.csv                                  train/test split saved by the notebook
  app_sample.csv, results.csv, test_predictions.csv    files used by the app
requirements.txt          Python packages
packages.txt              system library LightGBM needs on Streamlit Community Cloud
```

## Setup

Requires Python 3.12 or later.

```
git clone https://github.com/00017883/iss-radiation-dose.git
cd iss-radiation-dose
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

## Running the notebook

The 2024 data is already in `data/`. To download it again from the RadLab API:

```
mkdir data/raw_24
python setup.py
```

Then open the notebook and run all cells (Kernel → Restart & Run All):

```
jupyter notebook eda.ipynb
```

The notebook saves the train/test split, the trained models and the files the app uses. Hyperparameter tuning can take a while.

## Running the app

```
streamlit run app.py
```

## Data

NASA Open Science Data Repository (OSDR), RadLab API: https://visualization.osdr.nasa.gov/radlab/api/
The data is provided by NASA under its open-data policy and is credited to NASA OSDR.

## Licence

The code is released under the MIT Licence (see `LICENSE`).
