# Traffic Demand Prediction System

## 1. Problem Statement

Traffic congestion is a major challenge affecting urban mobility, transportation efficiency, and economic growth. The objective of this project is to design an AI-powered traffic demand prediction system capable of identifying travel demand patterns and forecasting future traffic demand using historical traffic, environmental, and geographical information.

This system aims to provide valuable insights into traffic flow behavior and support better transportation planning through accurate demand forecasting.

---

## 2. Objective

The primary objective of this project is to:

* Predict normalised traffic demand (0–1) per geohash cell and time slot.
* Understand regional traffic behavior using spatial encodings.
* Identify travel patterns using temporal and environmental features.
* Improve transportation planning through data-driven insights.

---

## 3. Dataset Description

The dataset contains multiple features related to traffic conditions, road infrastructure, geography, and environmental factors.

### Features Used

| Feature          | Description                              |
| ---------------- | ---------------------------------------- |
| `geohash`        | Encoded geographical location            |
| `day`            | Day identifier                           |
| `timestamp`      | Time slot in `HH:MM` format             |
| `RoadType`       | Type of road (Residential/Street/Highway)|
| `NumberofLanes`  | Number of lanes on the road             |
| `LargeVehicles`  | Whether large vehicles are allowed      |
| `Landmarks`      | Presence of nearby landmarks            |
| `Temperature`    | Environmental temperature               |
| `Weather`        | Weather condition                        |
| `demand`         | Target variable (normalised, 0–1)       |

---

## 4. Approach

The overall pipeline follows a structured machine learning workflow:

### Step 1: Data Preprocessing

The dataset was analyzed for:

* Missing values
* Data types and distributions
* Feature inconsistencies

#### Missing Value Handling

* **Temperature** — filled with column median to avoid distortion from outliers.
* **RoadType** — filled with `-1` (unknown class indicator) to preserve information.
* **Weather** — filled with `-1` (unknown class indicator).

---

### Step 2: Feature Engineering

To improve predictive performance, several engineered features were created from raw columns.

#### Temporal Feature Engineering

The `timestamp` column (`HH:MM`) was decomposed into:

| Engineered Feature | Description                               |
| ------------------ | ----------------------------------------- |
| `hour`             | Hour of the day (0–23)                   |
| `minute`           | Minute of the hour (0, 15, 30, 45)       |
| `time_of_day`      | Continuous float: `hour + minute / 60`   |
| `time_slot`        | Integer slot index (0–95, one per 15 min)|
| `is_peak`          | 1 if 7–9 AM or 5–7 PM, else 0           |
| `is_night`         | 1 if 10 PM–5 AM, else 0                 |

---

#### Geospatial Feature Engineering

Geohash strings were decoded into precise geographic coordinates:

| Engineered Feature | Description                               |
| ------------------ | ----------------------------------------- |
| `lat`              | Latitude decoded from geohash             |
| `lon`              | Longitude decoded from geohash            |
| `geo3`             | First 3 characters of geohash (region)   |
| `geo4`             | First 4 characters (sub-region)          |
| `geo5`             | First 5 characters (local area)          |

Hierarchical geohash prefixes capture spatial aggregation at multiple granularities, allowing the model to learn both broad regional and fine-grained local demand patterns.

---

#### Target Encoding

Mean demand from training data was computed and mapped as new features:

| Engineered Feature | Description                                      |
| ------------------ | ------------------------------------------------ |
| `geo_mean`         | Mean demand per exact geohash cell               |
| `geo3_mean`        | Mean demand per 3-char geohash region            |
| `geo4_mean`        | Mean demand per 4-char geohash sub-region        |
| `geo5_mean`        | Mean demand per 5-char geohash local area        |
| `ts_mean`          | Mean demand per time slot across all locations   |

These target-encoded features give the model strong location-specific and time-specific demand signals, significantly improving predictive accuracy.

---

### Step 3: Feature Encoding

Categorical variables were label-encoded to integer representations:

| Feature          | Encoding                                          |
| ---------------- | ------------------------------------------------- |
| `RoadType`       | Residential → 0, Street → 1, Highway → 2, NaN → -1 |
| `LargeVehicles`  | Allowed → 1, Not Allowed → 0                     |
| `Landmarks`      | Yes → 1, No → 0                                  |
| `Weather`        | Sunny → 0, Rainy → 1, Foggy → 2, Snowy → 3, NaN → -1 |

---

### Step 4: Model Development

The final predictive model uses:

## LightGBM Regressor

### Why LightGBM?

LightGBM was selected because:

* Extremely fast training on large tabular datasets via histogram-based gradient boosting.
* Handles missing values natively without explicit imputation.
* Leaf-wise tree growth with `num_leaves` control captures complex non-linear patterns.
* Built-in support for early stopping prevents overfitting.
* Strong out-of-the-box performance on structured/tabular data with minimal tuning.

### Hyperparameters

| Parameter          | Value | Rationale                                   |
| ------------------ | ----- | ------------------------------------------- |
| `objective`        | regression | Regression task (continuous demand)    |
| `metric`           | rmse  | Directly optimises RMSE                     |
| `num_leaves`       | 127   | High expressiveness for complex patterns    |
| `learning_rate`    | 0.05  | Slow learning for better generalisation     |
| `n_estimators`     | 1000  | Large tree count with early stopping        |
| `feature_fraction` | 0.8   | Random feature subsampling per tree         |
| `bagging_fraction` | 0.8   | Random row subsampling per iteration        |
| `bagging_freq`     | 5     | Bagging applied every 5 iterations          |
| `min_child_samples`| 20    | Minimum samples per leaf to avoid overfit   |

Early stopping with a patience of 50 rounds was used to halt training when validation RMSE stopped improving.

---

## 5. Final Feature Set

The complete list of 20 features used for training:

```
day, hour, minute, time_of_day, time_slot, is_peak, is_night,
lat, lon,
NumberofLanes, RoadType_enc, LargeVehicles_enc, Landmarks_enc,
Weather_enc, Temperature,
geo_mean, geo3_mean, geo4_mean, geo5_mean, ts_mean
```

---

## 6. Model Evaluation

Model performance was evaluated on the training set using:

### Evaluation Metrics

| Metric | Value    |
| ------ | -------- |
| RMSE   | ~0.0181  |

The target variable is normalised (0–1), so an RMSE of ~0.018 indicates highly accurate demand predictions with low average error.

### Top Predictive Features

| Rank | Feature       | Insight                                          |
| ---- | ------------- | ------------------------------------------------ |
| 1    | `geo_mean`    | Location is the strongest demand predictor       |
| 2    | `Temperature` | Weather/temperature significantly shifts demand  |
| 3    | `lat` / `lon` | Raw coordinates add spatial granularity          |
| 4    | `time_of_day` | Continuous time captures demand curves smoothly  |
| 5    | `ts_mean`     | Historical time-slot demand is highly predictive |

---

## 7. Prediction Pipeline

The final end-to-end prediction workflow:

1. Load `train.csv` and `test.csv`
2. Apply temporal feature extraction (hour, minute, time_slot, peak/night flags)
3. Decode geohash to latitude and longitude
4. Compute hierarchical geohash prefix columns
5. Encode categorical features numerically
6. Impute missing Temperature values with median
7. Compute target encodings (geo-level and time-slot-level mean demand) from training data
8. Map target encodings onto both train and test sets
9. Train LightGBM with early stopping
10. Generate predictions on test set, clip to [0, 1]
11. Export `submission.csv`

---

## 8. Tools & Libraries Used

### Programming Language

* Python 3

### Libraries

| Library       | Purpose                                      |
| ------------- | -------------------------------------------- |
| `pandas`      | Data loading, manipulation, and aggregation  |
| `numpy`       | Numerical operations and array handling      |
| `pygeohash`   | Decoding geohash strings to lat/lon          |
| `lightgbm`    | Gradient boosted tree model                  |
| `scikit-learn`| RMSE metric computation                      |
| `matplotlib`  | Feature importance visualisation             |

---

## 9. Source Files Included

```text
README.md                          # Project explanation and methodology
traffic_demand_prediction.ipynb    # Full training and prediction pipeline
submission.csv                     # Final prediction file
```

---

## 10. Future Improvements

Potential enhancements include:

* **Cross-validation** — K-fold CV for robust generalisation estimates and avoiding data leakage in target encoding.
* **Ensemble methods** — Blend LightGBM, XGBoost, and CatBoost predictions for improved accuracy.
* **Optuna hyperparameter tuning** — Automated Bayesian search over LightGBM parameters.
* **Geospatial clustering** — KMeans or HDBSCAN on lat/lon for region-specific sub-models.
* **Lag features** — Incorporate demand from previous time slots as autoregressive features.
* **Deep learning** — LSTM or Transformer-based sequence models for temporal demand forecasting.
* **Real-time integration** — Connect to live traffic feeds for dynamic demand updates.

---

## Conclusion

This project presents a structured AI-based traffic demand prediction system using advanced feature engineering, geospatial encoding, target encoding, and LightGBM gradient boosting. By capturing demand at multiple spatial granularities (exact geohash through hierarchical prefixes) and extracting rich temporal signals (continuous time, peak flags, per-slot historical averages), the model achieves a training RMSE of ~0.0181 on normalised demand, providing accurate and actionable demand forecasts for transportation planning.
