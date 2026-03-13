#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May 19 10:34:21 2025

"""

import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

def corriger_sd_temperature(sd_pred, t2m):
    conditions = [
        t2m > 12.0,  # Trop chaud pour garder de la neige
        t2m > 9.0,   # Fonte importante
        t2m > 6.0,   # Fonte modérée
        t2m > 3.0,   # Fonte légère
        t2m > 0.0    # Près du point de fusion
    ]
    
    facteurs = [0.1, 0.3, 0.5, 0.7, 0.9]  # Facteurs de réduction
    default_facteur = 1.0  # Neige stable en dessous de 0°C

    facteur = np.select(conditions, facteurs, default=default_facteur)
    return sd_pred * facteur

def lisser_series(sd_corrigee, fenetre=21):
    """
    Lisse les valeurs avec une moyenne glissante centrée sur chaque point.
    fenetre doit être impair pour un meilleur centrage.
    """
    sd_corrigee_serie = pd.Series(sd_corrigee)
    return sd_corrigee_serie.rolling(window=fenetre, center=True, min_periods=1).mean().values

# Chargement et préparation des données historiques
df = pd.read_csv("all_5_points_chaque_1_heure.csv")
df = df.sort_values('time')
df['time'] = pd.to_datetime(df['time'])
df['w10'] = np.sqrt(df['u10']**2 + df['v10']**2) # Calcul de la vitesse du vent à 10 mètres

# Création de nouvelles variables explicatives
df['temp_snow_threshold'] = (df['t2m'] < 0).astype(int)
df['snowfall_rate'] = df['sf'] / (df['tp'] + 1e-6)
df['dayofyear'] = df['time'].dt.dayofyear

# Ajout de variables décalées (lags)
lags = [1, 2, 3, 6]
for lag in lags:
    df[f't2m_lag_{lag}'] = df['t2m'].shift(lag)
    df[f'tp_lag_{lag}'] = df['tp'].shift(lag)

df = df.dropna()

features = [
    'latitude', 
    'longitude',  
    'es', 
    'sf', 
    't2m', 
    'tp', 
    'year',
    'month',
    'w10', 
    'temp_snow_threshold',
    'snowfall_rate',
]

features += [f't2m_lag_{lag}' for lag in lags]
features += [f'tp_lag_{lag}' for lag in lags]

X = df[features]
y = df['sd']

# Séparation des données d'entraînement et de test (2023–2024 pour le test)
test_year = [2023, 2024]
X_train_val = X[~df['time'].dt.year.isin(test_year)]
y_train_val = y[~df['time'].dt.year.isin(test_year)]

# Définition d’une 'Cross Validation' temporelle (Sliding Window)
tscv_years_dict = {
    0: {'train': [2015, 2016], 'val': [2017, 2018]},
    1: {'train': [2016, 2017], 'val': [2018, 2019]},
    2: {'train': [2017, 2018], 'val': [2019, 2020]},
    3: {'train': [2018, 2019], 'val': [2020, 2021]},
    4: {'train': [2019, 2020], 'val': [2021, 2022]}
}

# Entraînement et évaluation du modèle Random Forest avec Cross Validation
rf_results = {}
best_model = None
best_key = None
best_r2_mean = -np.inf
best_mse_mean = np.inf

for max_depth in range(6, 7):
    for n_estimators in [100]:
        key = f"depth_{max_depth}_estim_{n_estimators}"
        rf_r2_scores = []
        rf_mse_scores = []
        
        for i in range(len(tscv_years_dict)):
            train_mask = X_train_val['year'].isin(tscv_years_dict[i]['train'])
            val_mask = X_train_val['year'].isin(tscv_years_dict[i]['val'])
        
            X_train = X_train_val[train_mask].drop(columns=['year'], errors='ignore')
            y_train = y_train_val[train_mask]
            X_val = X_train_val[val_mask].drop(columns=['year'], errors='ignore')
            y_val = y_train_val[val_mask]
        
            model_rf = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=42
            )
            model_rf.fit(X_train, y_train)
            y_val_pred = model_rf.predict(X_val)
        
            rf_r2_scores.append(r2_score(y_val, y_val_pred))
            rf_mse_scores.append(mean_squared_error(y_val, y_val_pred))
        
        r2_mean = np.mean(rf_r2_scores)
        mse_mean = np.mean(rf_mse_scores)
        rf_results[key] = {
            'r2': rf_r2_scores,
            'mse': rf_mse_scores
        }

        print(f"{key} -> R² moyen: {r2_mean:.4f}, MSE moyen: {mse_mean:.4f}")
        
        if r2_mean > best_r2_mean:
            best_r2_mean = r2_mean
            best_mse_mean = mse_mean
            best_model = model_rf
            best_key = key

# Entraînement du meilleur modèle sur toutes les données d'entraînement(2016-2022)
best_model.fit(X_train_val.drop(columns=['year'], errors='ignore'), y_train_val)

# Chargement des données futures pour les trois scénarios climatiques
data2 = pd.read_csv('RCP2.6_LES7LAUX.csv', delimiter=',') # PEUT ETRE CHANGER PAR RCP2.6_HUEZ.csv | RCP2.6_LES2ALPES.csv | RCP2.6_CHAMROUSSE.csv
data3 = pd.read_csv('RCP4.5_LES7LAUX.csv', delimiter=',') # PEUT ETRE CHANGER PAR RCP4.5_HUEZ.csv | RCP4.5_LES2ALPES.csv | RCP4.5_CHAMROUSSE.csv
data4 = pd.read_csv('RCP8.5_LES7LAUX.csv', delimiter=',') # PEUT ETRE CHANGER PAR RCP8.5_HUEZ.csv | RCP8.5_LES2ALPES.csv | RCP8.5_CHAMROUSSE.csv
data2['time'] = pd.to_datetime(data2['time'])
data3['time'] = pd.to_datetime(data3['time'])
data4['time'] = pd.to_datetime(data4['time'])

# Ajout des variables dérivées aux jeux de données futurs
for lag in lags:
    data2[f't2m_lag_{lag}'] = data2['t2m'].shift(lag)
    data2[f'tp_lag_{lag}'] = data2['tp'].shift(lag)
    
    data3[f't2m_lag_{lag}'] = data3['t2m'].shift(lag)
    data3[f'tp_lag_{lag}'] = data3['tp'].shift(lag)
    
    data4[f't2m_lag_{lag}'] = data4['t2m'].shift(lag)
    data4[f'tp_lag_{lag}'] = data4['tp'].shift(lag)  
    
for data in [data2, data3, data4]:
    data['temp_snow_threshold'] = (data['t2m'] < 0).astype(int)
    data['snowfall_rate'] = data['sf'] / (data['tp'] + 1e-6)
    data['dayofyear'] = data['time'].dt.dayofyear
    data['month'] = data['time'].dt.month
    data['year'] = data['time'].dt.year
    data.dropna()

 
data2 = data2.dropna()
data3 = data3.dropna()
data4 = data4.dropna()

# Prédictions sur les scénarios futurs
X_test = data2[features].drop(columns=['year'], errors='ignore')
X_test1 = data3[features].drop(columns=['year'], errors='ignore')
X_test2 = data4[features].drop(columns=['year'], errors='ignore')
pred_test = best_model.predict(X_test)
pred_test1 = best_model.predict(X_test1)
pred_test2 = best_model.predict(X_test2)

# Mise à zéro de la neige pendant l’été
month = data2['time'].dt.month
is_summer = month.between(6, 9)
cond_no_snow = is_summer
pred_test[cond_no_snow] = 0
pred_test1[cond_no_snow] = 0
pred_test2[cond_no_snow] = 0
df['sd_corr'] = corriger_sd_temperature(df['sd'], df['t2m'])

# Correction par température et lissage des séries
data2['sd'] = pred_test
data3['sd'] = pred_test1
data4['sd'] = pred_test2
data2['sd'] = corriger_sd_temperature(data2['sd'], data2['t2m'])
data3['sd'] = corriger_sd_temperature(data3['sd'], data3['t2m'])
data4['sd'] = corriger_sd_temperature(data4['sd'], data4['t2m'])
data2['sd'] = lisser_series(data2['sd'] , fenetre=21)
data3['sd'] = lisser_series(data3['sd'] , fenetre=21)
data4['sd'] = lisser_series(data4['sd'] , fenetre=21)

# Sauvegarde des prédictions
data2.to_csv('les7laux_RCP2.6_predit.csv', index=False) # PEUT ETRE CHANGER PAR alpedhuez_RCP2.6_predit.csv | les2alpes_RCP2.6_predit.csv | chamrousse_RCP2.6_predit.csv
data3.to_csv('les7laux_RCP4.5_predit.csv', index=False) # PEUT ETRE CHANGER PAR alpedhuez_RCP4.5_predit.csv | les2alpes_RCP4.5_predit.csv | chamrousse_RCP4.5_predit.csv
data4.to_csv('les7laux_RCP8.5_predit.csv', index=False) # PEUT ETRE CHANGER PAR alpedhuez_RCP8.5_predit.csv | les2alpes_RCP8.5_predit.csv | chamrousse_RCP8.5_predit.csv

data2['date_only'] = data2['time'].dt.date
data3['date_only'] = data3['time'].dt.date
data4['date_only'] = data4['time'].dt.date

# Visualisation finale des résultats à partir de 2099
plt.figure(figsize=(12, 6))
plt.plot(data2[data2['time'].dt.year >= 2099]['time'], data2[data2['time'].dt.year >= 2099]['sd'], label='RCP2.6', color='blue')
plt.plot(data3[data3['time'].dt.year >= 2099]['time'], data3[data3['time'].dt.year >= 2099]['sd'], label='RCP4.5', color='green')
plt.plot(data4[data4['time'].dt.year >= 2099]['time'], data4[data4['time'].dt.year >= 2099]['sd'], label='RCP8.5', color='red')

plt.title("Prédiction selon les 3 scénarios")
plt.xlabel("Date")
plt.ylabel("Hauteur de neige (m)")
plt.legend()
plt.grid(True)
plt.tight_layout()

# Formatage des dates sur l’axe des X
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
plt.gca().xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.xticks(rotation=45)
plt.show()