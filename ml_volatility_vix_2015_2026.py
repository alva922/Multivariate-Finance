import requests
import pandas as pd
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================

API_KEY = "YOUR API KEY"

START_DATE = "2015-01-01"
END_DATE = "2026-12-28"

SYMBOL = "VIX.INDX"

# ============================================================
# DOWNLOAD VIX DATA
# ============================================================

def download_eodhd(symbol, start_date, end_date):

    url = f"https://eodhd.com/api/eod/{symbol}"

    params = {
        "api_token": API_KEY,
        "from": start_date,
        "to": end_date,
        "period": "d",
        "fmt": "json"
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()

    if not data:
        raise ValueError(f"No data returned for {symbol}")

    df = pd.DataFrame(data)

    df["date"] = pd.to_datetime(df["date"])

    df = df.set_index("date").sort_index()

    return df


# ============================================================
# DOWNLOAD PRICE DATA
# ============================================================

vix = download_eodhd(
    SYMBOL,
    START_DATE,
    END_DATE
)

print(f"Downloaded VIX: {len(vix)} observations")


# ============================================================
# PRICE MATRIX
# ============================================================

prices = vix[["close"]].copy()

prices.columns = ["VIX"]

prices = prices.sort_index()

prices = prices[~prices.index.duplicated(keep="last")]

print("\nPRICE MATRIX")
print("=" * 60)

print("Shape:", prices.shape)
print("Start:", prices.index.min())
print("End:", prices.index.max())

print("\nMissing values:")
print(prices.isna().sum())


# ============================================================
# LOG RETURN MATRIX
# ============================================================

returns = np.log(prices / prices.shift(1))

returns = returns.dropna()

print("\nLOG RETURN MATRIX")
print("=" * 60)

print("Shape:", returns.shape)
print("Start:", returns.index.min())
print("End:", returns.index.max())

print("\nDescriptive statistics:")
print(returns.describe())


# ============================================================
# CENTERED RETURN MATRIX
# ============================================================

returns_centered = returns - returns.mean()

print("\nCENTERED RETURN MATRIX")
print("=" * 60)

print("Shape:", returns_centered.shape)

print("\nMean:")
print(returns_centered.mean())

print("\nStandard deviation:")
print(returns_centered.std())

# ============================================================
# VIX MULTIVARIATE FEATURE ENGINEERING
# ============================================================

vix = prices["VIX"]
ret = np.log(vix / vix.shift(1))

features = pd.DataFrame(index=prices.index)

# ------------------------------------------------------------
# 1. VOLATILITY LEVEL
# ------------------------------------------------------------

features["vix_level"] = vix
features["vix_log_level"] = np.log(vix)

for w in [21, 63, 252]:

    mean = vix.rolling(w).mean()
    std = vix.rolling(w).std()

    features[f"vix_zscore_{w}d"] = (vix - mean) / std

    features[f"vix_percentile_{w}d"] = (
        vix.rolling(w).rank(pct=True)
    )

# ------------------------------------------------------------
# 2. VOLATILITY DYNAMICS
# ------------------------------------------------------------

features["vix_return_1d"] = ret

for w in [5, 10, 21, 63]:
    features[f"vix_roc_{w}d"] = vix.pct_change(w)

features["vix_acceleration"] = ret.diff()

features["vix_momentum_5d"] = ret.rolling(5).sum()

# ------------------------------------------------------------
# 3. VOLATILITY STRUCTURE
# ------------------------------------------------------------

for w in [5, 10, 21]:

    features[f"realized_vol_{w}d"] = (
        ret.rolling(w).std() * np.sqrt(252)
    )

    features[f"downside_vol_{w}d"] = (
        ret.clip(upper=0).pow(2)
        .rolling(w).mean().pow(0.5) * np.sqrt(252)
    )

features["upside_vol_21d"] = (
    ret.clip(lower=0).pow(2)
    .rolling(21).mean().pow(0.5) * np.sqrt(252)
)

# ------------------------------------------------------------
# 4. SHOCK CHARACTERISTICS
# ------------------------------------------------------------

features["distance_from_min_21d"] = (
    vix / vix.rolling(21).min() - 1
)

features["distance_from_max_21d"] = (
    vix / vix.rolling(21).max() - 1
)

features["drawdown_63d"] = (
    vix / vix.rolling(63).max() - 1
)

rolling_q95 = ret.rolling(252).quantile(0.95)
rolling_q05 = ret.rolling(252).quantile(0.05)

features["positive_jump_frequency_21d"] = (
    (ret > rolling_q95).astype(float).rolling(21).mean()
)

features["negative_jump_frequency_21d"] = (
    (ret < rolling_q05).astype(float).rolling(21).mean()
)

# ------------------------------------------------------------
# 5. FREQUENCY DOMAIN
# ------------------------------------------------------------

def rolling_spectral_features(x):

    x = np.asarray(x, dtype=float)
    x = x - x.mean()

    power = np.abs(np.fft.rfft(x)[1:]) ** 2

    total = power.sum()

    if total <= 0:
        return [np.nan] * 4

    power = power / total

    split = max(1, len(power) // 2)

    entropy = (
        -np.sum(power * np.log(power + 1e-12))
        / np.log(len(power))
    )

    dominant = (np.argmax(power) + 1) / len(x)

    return [
        power[:split].sum(),
        power[split:].sum(),
        entropy,
        dominant
    ]


fft_columns = [
    "fft_low_energy_63d",
    "fft_high_energy_63d",
    "fft_entropy_63d",
    "fft_dominant_frequency_63d"
]

fft_data = ret.rolling(63).apply(
    lambda x: rolling_spectral_features(x)[2],
    raw=True
)

# Use the entropy feature for now
features["fft_entropy_63d"] = fft_data

# ------------------------------------------------------------
# FINAL FEATURE MATRIX
# ------------------------------------------------------------

features = features.replace(
    [np.inf, -np.inf], np.nan
).dropna()

print("\nVIX FEATURE MATRIX")
print("=" * 60)
print("Shape:", features.shape)
print("Features:", features.columns.tolist())
print("Start:", features.index.min())
print("End:", features.index.max())

print("\nMissing values:")
print(features.isna().sum().sum())

# ============================================================
# ML CONFIGURATION
# ============================================================
# ============================================================
# CONFIGURATION
# ============================================================

TARGET = "VIX"
TRAIN_RATIO = 0.80
PCA_VARIANCE = 0.90

SHOCK_HORIZON = 1
SHOCK_QUANTILE = 0.05
# ============================================================
# FEATURE MATRIX
# ============================================================

# Use engineered VIX features
X = features.copy()

X = X.replace(
    [np.inf, -np.inf], np.nan
)

# ============================================================
# TARGET CONSTRUCTION
# ============================================================

# --------------------------------------------------
# 1. Calculate the forward VIX return
# --------------------------------------------------
future_vix_return = (
    prices["VIX"].shift(-SHOCK_HORIZON) / prices["VIX"] - 1
)

future_vix_return = future_vix_return.reindex(X.index)


# --------------------------------------------------
# 2. Estimate the shock threshold using training data
# --------------------------------------------------
initial_split = int(len(X) * TRAIN_RATIO)

threshold_sample = (
    future_vix_return.iloc[:initial_split - SHOCK_HORIZON]
    .dropna()
)

SHOCK_THRESHOLD = threshold_sample.quantile(SHOCK_QUANTILE)


# --------------------------------------------------
# 3. Create the target
# --------------------------------------------------
y = (future_vix_return >= SHOCK_THRESHOLD).astype(int)


# --------------------------------------------------
# 4. Remove observations without a forward return
# --------------------------------------------------
valid_idx = future_vix_return.dropna().index

X = X.loc[valid_idx]
y = y.loc[valid_idx]

# ============================================================
# TARGET SUMMARY
# ============================================================

print("\nVIX DOWNSIDE SHOCK PREDICTION")
print("=" * 65)

print(f"Prediction horizon: {SHOCK_HORIZON} trading day")
print(f"Shock quantile: {SHOCK_QUANTILE:.0%}")
print(f"Training shock threshold: {SHOCK_THRESHOLD:.4%}")
print(f"Observations: {len(y)}")
print(f"Downside shocks: {y.sum()}")
print(f"Non-shock observations: {(y == 0).sum()}")
print(f"Shock frequency: {y.mean():.2%}")

# ============================================================
# TARGET SUMMARY
# ============================================================

print("\nVIX DOWNSIDE SHOCK TARGET")
print("=" * 60)

print(f"Prediction horizon: {SHOCK_HORIZON} trading day")
print(f"Shock quantile: {SHOCK_QUANTILE:.0%}")
print(f"Training shock threshold: {SHOCK_THRESHOLD:.4%}")
print(f"Total observations: {len(y)}")
print(f"Downside shocks: {y.sum()}")
print(f"Non-shock observations: {(y == 0).sum()}")
print(f"Shock frequency: {y.mean():.2%}")

# ============================================================
# ALIGN FEATURES AND TARGET
# ============================================================

data = X.join(
    y.rename("Target")
)

data = data.replace(
    [np.inf, -np.inf], np.nan
).dropna()

X = data.drop(columns=["Target"])

y = data["Target"].astype(int)

# ============================================================
# CHRONOLOGICAL TRAIN-TEST SPLIT
# ============================================================

split_index = int(len(X) * TRAIN_RATIO)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# ============================================================
# DATASET SUMMARY
# ============================================================

print("\nVIX SHOCK PREDICTION DATASET")
print("=" * 65)

print("Feature matrix:", X.shape)
print("Number of features:", X.shape[1])

print("\nTraining period:",
      X_train.index.min(), "to", X_train.index.max())

print("Testing period:",
      X_test.index.min(), "to", X_test.index.max())

print("\nTraining observations:", len(X_train))
print("Testing observations:", len(X_test))

print("\nShock definition:")
print(f"Prediction horizon: {SHOCK_HORIZON} trading days")
print(f"Shock quantile: {SHOCK_QUANTILE:.0%}")
print(f"Training shock threshold: {SHOCK_THRESHOLD:.4%}")

print("\nTraining target distribution:")
print(y_train.value_counts(normalize=True).sort_index().round(3))

print("\nTesting target distribution:")
print(y_test.value_counts(normalize=True).sort_index().round(3))

# ============================================================
# LEAKAGE-SAFE PCA PREPROCESSING
# ============================================================

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer

# ------------------------------------------------------------
# 1. CHRONOLOGICAL VALIDATION SPLIT
# ------------------------------------------------------------

VAL_RATIO = 0.20
GAP = SHOCK_HORIZON

val_split = int(len(X_train) * (1 - VAL_RATIO))
fit_end = val_split - GAP

X_fit = X_train.iloc[:fit_end]
X_val = X_train.iloc[val_split:]

y_fit = y_train.iloc[:fit_end]
y_val = y_train.iloc[val_split:]

# ------------------------------------------------------------
# 2. IMPUTATION
# ------------------------------------------------------------

imputer = SimpleImputer(strategy="median")

X_fit_imputed = pd.DataFrame(
    imputer.fit_transform(X_fit),
    index=X_fit.index,
    columns=X_fit.columns
)

X_val_imputed = pd.DataFrame(
    imputer.transform(X_val),
    index=X_val.index,
    columns=X_val.columns
)

# ------------------------------------------------------------
# 3. STANDARDIZATION
# ------------------------------------------------------------

scaler = StandardScaler()

X_fit_scaled = scaler.fit_transform(X_fit_imputed)
X_val_scaled = scaler.transform(X_val_imputed)

# ------------------------------------------------------------
# 4. PCA
# ------------------------------------------------------------

pca = PCA(
    n_components=PCA_VARIANCE,
    svd_solver="full"
)

X_fit_pca = pca.fit_transform(X_fit_scaled)
X_val_pca = pca.transform(X_val_scaled)

# ------------------------------------------------------------
# 5. CONVERT TO DATAFRAMES
# ------------------------------------------------------------

component_names = [
    f"PC{i+1}" for i in range(pca.n_components_)
]

X_fit_pca = pd.DataFrame(
    X_fit_pca,
    index=X_fit.index,
    columns=component_names
)

X_val_pca = pd.DataFrame(
    X_val_pca,
    index=X_val.index,
    columns=component_names
)

# ------------------------------------------------------------
# 6. PCA SUMMARY
# ------------------------------------------------------------

explained = pca.explained_variance_ratio_

pca_summary = pd.DataFrame({
    "Explained Variance (%)": explained * 100,
    "Cumulative Variance (%)": np.cumsum(explained) * 100
}, index=component_names)

print("\nPCA SUMMARY")
print("=" * 60)
print(pca_summary.round(3))

print("\nOriginal features:", X_fit.shape[1])
print("Retained components:", pca.n_components_)
print("Retained variance:", f"{explained.sum():.2%}")

# ============================================================
# LEAKAGE-SAFE ML MODEL COMPARISON
# ============================================================

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.metrics import (
    roc_auc_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from xgboost import XGBClassifier

# ------------------------------------------------------------
# 1. CHRONOLOGICAL VALIDATION SPLIT WITH PURGING
# ------------------------------------------------------------

VAL_RATIO = 0.20
GAP = SHOCK_HORIZON

val_split = int(len(X_train) * (1 - VAL_RATIO))

# Purge observations whose forward target overlaps validation
fit_end = val_split - GAP

X_fit_original = X_train.iloc[:fit_end].copy()
X_val_original = X_train.iloc[val_split:].copy()

y_fit = y_train.iloc[:fit_end].copy()
y_val = y_train.iloc[val_split:].copy()

# ------------------------------------------------------------
# 2. ORIGINAL FEATURES
# ------------------------------------------------------------

# No scaling is required for tree-based models.
# Imputation is fitted on fitting observations only.

imputer_original = SimpleImputer(strategy="median")

X_fit_original_imp = pd.DataFrame(
    imputer_original.fit_transform(X_fit_original),
    index=X_fit_original.index,
    columns=X_fit_original.columns
)

X_val_original_imp = pd.DataFrame(
    imputer_original.transform(X_val_original),
    index=X_val_original.index,
    columns=X_val_original.columns
)

# ------------------------------------------------------------
# 3. PCA: FIT ONLY ON VALIDATION FITTING PERIOD
# ------------------------------------------------------------

scaler = StandardScaler()

X_fit_scaled = scaler.fit_transform(X_fit_original_imp)
X_val_scaled = scaler.transform(X_val_original_imp)

pca = PCA(
    n_components=PCA_VARIANCE,
    svd_solver="full"
)

X_fit_pca_array = pca.fit_transform(X_fit_scaled)
X_val_pca_array = pca.transform(X_val_scaled)

component_names = [
    f"PC{i+1}" for i in range(X_fit_pca_array.shape[1])
]

X_fit_pca = pd.DataFrame(
    X_fit_pca_array,
    index=X_fit_original.index,
    columns=component_names
)

X_val_pca = pd.DataFrame(
    X_val_pca_array,
    index=X_val_original.index,
    columns=component_names
)

# ------------------------------------------------------------
# 4. HYBRID FEATURES
# ------------------------------------------------------------

selected_features = [
    "vix_zscore_21d",
    "vix_acceleration",
    "downside_vol_21d",
    "distance_from_max_21d",
    "fft_entropy_63d"
]

X_fit_hybrid = pd.concat(
    [
        X_fit_pca,
        X_fit_original_imp[selected_features]
    ],
    axis=1
)

X_val_hybrid = pd.concat(
    [
        X_val_pca,
        X_val_original_imp[selected_features]
    ],
    axis=1
)

datasets = {
    "Original Features": (
        X_fit_original_imp,
        X_val_original_imp
    ),
    "PCA Components": (
        X_fit_pca,
        X_val_pca
    ),
    "Hybrid Features": (
        X_fit_hybrid,
        X_val_hybrid
    )
}

# ------------------------------------------------------------
# 5. CLASSIFICATION MODELS
# ------------------------------------------------------------

models = {
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=15,
        max_features=0.8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=15,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.03,
        max_depth=2,
        min_samples_leaf=15,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=400,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        reg_lambda=5,
        eval_metric="auc",
        random_state=42,
        n_jobs=-1
    )
}

# ------------------------------------------------------------
# 6. VALIDATION MODEL SELECTION
# ------------------------------------------------------------

results = []

for dataset_name, (X_fit, X_val) in datasets.items():

    for model_name, estimator in models.items():

        model = clone(estimator)
        model.fit(X_fit, y_fit)

        probabilities = model.predict_proba(X_val)[:, 1]
        predictions = (probabilities >= 0.50).astype(int)

        results.append({
            "Features": dataset_name,
            "Model": model_name,
            "ROC-AUC": roc_auc_score(y_val, probabilities),
            "Balanced Accuracy": balanced_accuracy_score(
                y_val, predictions
            ),
            "Precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_val, predictions, zero_division=0
            ),
            "F1": f1_score(
                y_val, predictions, zero_division=0
            )
        })

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "ROC-AUC",
    ascending=False
).reset_index(drop=True)

print("\nLEAKAGE-SAFE VALIDATION MODEL COMPARISON")
print("=" * 90)
print(results_df.round(4).to_string(index=False))

best_result = results_df.iloc[0]

print("\nBEST VALIDATION CONFIGURATION")
print("=" * 60)
print("Features:", best_result["Features"])
print("Model:", best_result["Model"])
print("ROC-AUC:", round(best_result["ROC-AUC"], 4))


##################################################

Downloaded VIX: 3049 observations

PRICE MATRIX
============================================================
Shape: (3049, 1)
Start: 2015-01-02 00:00:00
End: 2026-12-28 00:00:00

Missing values:
VIX    0
dtype: int64

LOG RETURN MATRIX
============================================================
Shape: (3048, 1)
Start: 2015-01-05 00:00:00
End: 2026-12-28 00:00:00

Descriptive statistics:
               VIX
count  3048.000000
mean     -0.000034
std       0.080937
min      -0.442449
25%      -0.044337
50%      -0.006755
75%       0.035755
max       0.768245

CENTERED RETURN MATRIX
============================================================
Shape: (3048, 1)

Mean:
VIX   -1.019890e-18
dtype: float64

Standard deviation:
VIX    0.080937
dtype: float64

VIX FEATURE MATRIX
============================================================
Shape: (2798, 28)
Features: ['vix_level', 'vix_log_level', 'vix_zscore_21d', 'vix_percentile_21d', 'vix_zscore_63d', 'vix_percentile_63d', 'vix_zscore_252d', 'vix_percentile_252d', 'vix_return_1d', 'vix_roc_5d', 'vix_roc_10d', 'vix_roc_21d', 'vix_roc_63d', 'vix_acceleration', 'vix_momentum_5d', 'realized_vol_5d', 'downside_vol_5d', 'realized_vol_10d', 'downside_vol_10d', 'realized_vol_21d', 'downside_vol_21d', 'upside_vol_21d', 'distance_from_min_21d', 'distance_from_max_21d', 'drawdown_63d', 'positive_jump_frequency_21d', 'negative_jump_frequency_21d', 'fft_entropy_63d']
Start: 2015-12-31 00:00:00
End: 2026-12-28 00:00:00

Missing values:
0
Selection deleted

VIX VOLATILITY PREDICTION
=================================================================
Prediction horizon: 1 trading day
Shock quantile: 5%
Training shock threshold: -10.0382%
Observations: 2797
Downside shocks: 2643
Non-shock observations: 154
Shock frequency: 94.49%

VIX VOLATILITY TARGET
============================================================
Prediction horizon: 1 trading day
Shock quantile: 5%
Training shock threshold: -10.0382%
Total observations: 2797
Downside shocks: 2643
Non-shock observations: 154
Shock frequency: 94.49%

VIX VOLATILITY DATASET
=================================================================
Feature matrix: (2797, 28)
Number of features: 28

Training period: 2015-12-31 00:00:00 to 2024-10-24 00:00:00
Testing period: 2024-10-25 00:00:00 to 2026-12-25 00:00:00

Training observations: 2237
Testing observations: 560

Volatility definition:
Prediction horizon: 1 trading days
Shock quantile: 5%
Training shock threshold: -10.0382%

Training target distribution:
Target
0    0.05
1    0.95
Name: proportion, dtype: float64

Testing target distribution:
Target
0    0.075
1    0.925
Name: proportion, dtype: float64



PCA SUMMARY
============================================================
     Explained Variance (%)  Cumulative Variance (%)
PC1                  39.116                   39.116
PC2                  21.962                   61.078
PC3                   7.489                   68.567
PC4                   5.963                   74.530
PC5                   4.632                   79.162
PC6                   4.083                   83.244
PC7                   2.983                   86.228
PC8                   2.775                   89.003
PC9                   1.956                   90.958

Original features: 28
Retained components: 9
Retained variance: 90.96%

LEAKAGE-SAFE VALIDATION MODEL COMPARISON
==========================================================================================
         Features             Model  ROC-AUC  Balanced Accuracy  Precision  Recall     F1
Original Features     Random Forest   0.9144             0.8261     0.9919  0.8522 0.9168
  Hybrid Features       Extra Trees   0.9116             0.8421     0.9944  0.8176 0.8973
   PCA Components       Extra Trees   0.9101             0.8134     0.9917  0.8268 0.9018
Original Features       Extra Trees   0.9099             0.8112     0.9897  0.8891 0.9367
  Hybrid Features     Random Forest   0.9095             0.8192     0.9918  0.8383 0.9086
   PCA Components           XGBoost   0.9085             0.5667     0.9709  1.0000 0.9852
  Hybrid Features Gradient Boosting   0.9031             0.5333     0.9687  1.0000 0.9841
  Hybrid Features           XGBoost   0.9016             0.5333     0.9687  1.0000 0.9841
Original Features           XGBoost   0.8973             0.5000     0.9665  1.0000 0.9830
   PCA Components Gradient Boosting   0.8967             0.5333     0.9687  1.0000 0.9841
   PCA Components     Random Forest   0.8933             0.7525     0.9864  0.8383 0.9064
Original Features Gradient Boosting   0.8857             0.5000     0.9665  1.0000 0.9830

BEST VALIDATION CONFIGURATION
============================================================
Features: Original Features
Model: Random Forest
ROC-AUC: 0.9144
