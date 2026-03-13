# Snow Depth Prediction using Machine Learning

This project predicts snow depth (`sd`) in Alpine ski resorts using meteorological data and a machine learning model (Random Forest).

Predictions are applied to both historical data and future climate projections under different emission scenarios (RCP2.6, RCP4.5, RCP8.5).

Studied stations (French Alps):
- Les 7 Laux
- Les 2 Alpes
- Alpe d'Huez
- Chamrousse

---

## Methods

Machine learning model:
- Random Forest Regressor (scikit-learn)

Main steps:

1. Data preprocessing
   - Loading historical meteorological data
   - Computation of wind speed from `u10` and `v10`
   - Feature engineering:
     - snowfall_rate
     - temperature thresholds
     - lagged variables for `t2m` and `tp`

2. Model training
   - Train/test split based on years
   - Time-series cross-validation (sliding window)
   - Hyperparameter tuning using Grid Search:
     - `max_depth`
     - `n_estimators`

3. Climate scenario prediction
   - Generation of the same explanatory variables
   - Snow depth prediction for scenarios:
     - RCP2.6
     - RCP4.5
     - RCP8.5

4. Post-processing
   - Snow depth set to zero during summer months (June–September)
   - Temperature-based correction
   - Moving average smoothing

---

## Data

### Historical data

File: `all_5_points_chaque_1_heure.csv`

Hourly meteorological data including:

| Variable | Description |
|--------|--------|
| t2m | Air temperature at 2m (°C) |
| tp | Total precipitation (mm) |
| sf | Snowfall (mm) |
| sd | Snow depth (cm) |
| u10, v10 | Wind components at 10m |
| altitude | Station altitude |

Additional time variables:
- year
- month
- day
- hour

---

### Climate scenarios

CMIP6 climate projections:

- RCP2.6 (low emissions scenario)
- RCP4.5 (intermediate scenario)
- RCP8.5 (high emissions scenario)

Each scenario contains meteorological predictors used to estimate future snow depth.

---

## Results

The model produces:

- Predicted snow depth for each climate scenario
- CSV files:
station_RCP2.6_predit.csv
station_RCP4.5_predit.csv
station_RCP8.5_predit.csv


- Visualization of snow depth evolution for the three climate scenarios.

These results allow analysis of the seasonal and long-term evolution of snow cover in Alpine ski resorts.

---

## Tools

Python  
Pandas  
NumPy  
Scikit-learn  
Matplotlib
