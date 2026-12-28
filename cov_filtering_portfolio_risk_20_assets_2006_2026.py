import os
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# 1. CONFIGURATION
# ============================================================

API_TOKEN = "YOUR API KEY"

if not API_TOKEN:
    raise ValueError("Set the EODHD_API_TOKEN environment variable.")

START_DATE = "2006-01-01"
END_DATE = "2026-12-18"

TRADING_DAYS = 252

ASSETS = {
    "SPY": "Equity ETF",
    "QQQ": "Equity ETF",
    "IWM": "Equity ETF",
    "TLT": "Bonds",
    "GLD": "Gold",
    "AAPL": "Technology",
    "MSFT": "Technology",
    "NFLX": "Technology",
    "XOM": "Energy",
    "CVX": "Energy",
    "GS": "Financials",
    "JPM": "Financials",
    "CAT": "Industrials",
    "WM": "Industrials",
    "WMT": "Consumer Staples",
    "PG": "Consumer Staples",
    "KO": "Consumer Staples",
    "JNJ": "Healthcare",
    "UNH": "Healthcare",
    "LLY": "Healthcare"
}

# ============================================================
# 2. DOWNLOAD REAL EODHD MARKET DATA
# ============================================================

def download_eodhd(symbol):

    url = f"https://eodhd.com/api/eod/{symbol}.US"

    params = {
        "api_token": API_TOKEN,
        "from": START_DATE,
        "to": END_DATE,
        "period": "d",
        "fmt": "json"
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()

    if not isinstance(data, list) or not data:
        raise ValueError(f"No valid data returned for {symbol}")

    df = pd.DataFrame(data)

    if "adjusted_close" not in df.columns:
        raise ValueError(f"Missing adjusted_close for {symbol}")

    df["date"] = pd.to_datetime(df["date"])

    return (
        df.set_index("date")["adjusted_close"]
        .rename(symbol)
        .astype(float)
    )


price_series = []

for symbol in ASSETS:

    try:
        series = download_eodhd(symbol)
        price_series.append(series)
        print(f"Downloaded {symbol}: {len(series)} observations")

    except Exception as e:
        print(f"Error downloading {symbol}: {e}")
        raise

prices = pd.concat(price_series, axis=1).sort_index()

# Align observations across all assets.
# Drop missing observations instead of generating artificial prices.

prices = prices.dropna()

# Remove invalid prices
prices = prices.loc[(prices > 0).all(axis=1)]

print("\nPrice matrix:", prices.shape)
print("Start:", prices.index.min())
print("End:", prices.index.max())

prices.to_csv("20_assets_adjusted_prices.csv")

# ============================================================
# 3. CALCULATE LOG RETURNS
# ============================================================

returns = np.log(prices / prices.shift(1)).dropna()

#COVARIANCE ANALYSIS

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.covariance import LedoitWolf
from scipy.optimize import minimize

# ============================================================
# CONFIGURATION
# ============================================================

TRADING_DAYS = 252
N_ASSETS = returns.shape[1]

# Use daily log returns from the previous EODHD analysis
R = returns.dropna().copy()

assets = R.columns.tolist()
T, N = R.shape

print("Observation period:", R.index.min(), "to", R.index.max())
print("Observations:", T)
print("Assets:", N)

# ============================================================
# 1. SAMPLE COVARIANCE
# ============================================================

sample_cov = R.cov() * TRADING_DAYS

# ============================================================
# 2. LEDOIT-WOLF SHRINKAGE
# ============================================================

lw = LedoitWolf()
lw.fit(R.values)

lw_cov = pd.DataFrame(
    lw.covariance_ * TRADING_DAYS,
    index=assets,
    columns=assets
)

print("\nLedoit-Wolf shrinkage intensity:", round(lw.shrinkage_, 4))

# ============================================================
# 3. RMT FILTERING OF THE CORRELATION MATRIX
# ============================================================

# Standardize returns to avoid differences in asset volatility
daily_vol = R.std()
Z = (R - R.mean()) / daily_vol

# Sample correlation matrix
corr = Z.corr()

# Eigenvalue decomposition
eigenvalues, eigenvectors = np.linalg.eigh(corr)

# Sort eigenvalues in descending order
idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

# Marchenko-Pastur upper bound
q = T / N
sigma_squared = 1.0

lambda_min = sigma_squared * (1 - np.sqrt(1 / q))**2
lambda_max = sigma_squared * (1 + np.sqrt(1 / q))**2

print("\nRMT eigenvalue bounds")
print("Lower bound:", round(lambda_min, 4))
print("Upper bound:", round(lambda_max, 4))

# Identify eigenvalues outside the noise bulk
signal_mask = eigenvalues > lambda_max
noise_mask = ~signal_mask

# Replace eigenvalues inside the noise bulk with their average
filtered_eigenvalues = eigenvalues.copy()

if noise_mask.any():
    filtered_eigenvalues[noise_mask] = eigenvalues[noise_mask].mean()

# Reconstruct filtered correlation matrix
filtered_corr = (
    eigenvectors
    @ np.diag(filtered_eigenvalues)
    @ eigenvectors.T
)

# Normalize to unit diagonal to restore correlation structure
scale = np.sqrt(np.diag(filtered_corr))

filtered_corr = (
    filtered_corr
    / np.outer(scale, scale)
)

filtered_corr = pd.DataFrame(
    filtered_corr,
    index=assets,
    columns=assets
)

# Convert filtered correlation back into covariance
annual_vol = R.std() * np.sqrt(TRADING_DAYS)

rmt_cov = filtered_corr.mul(annual_vol, axis=0)
rmt_cov = rmt_cov.mul(annual_vol, axis=1)

print("\nEigenvalues above RMT noise threshold:",
      signal_mask.sum())

print("Eigenvalues filtered:",
      noise_mask.sum())

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.covariance import LedoitWolf
from scipy.optimize import minimize

# ============================================================
# CONFIGURATION
# ============================================================

TRADING_DAYS = 252

# Use existing EODHD daily log returns
R = returns.copy()

R = R.replace([np.inf, -np.inf], np.nan).dropna()

# Ensure numeric data
R = R.astype(float)

assets = R.columns.tolist()

T, N = R.shape

print("=" * 60)
print("COVARIANCE FILTERING AND PORTFOLIO RISK ESTIMATION")
print("=" * 60)

print("Number of observations:", T)
print("Number of assets:", N)
print("Start date:", R.index.min())
print("End date:", R.index.max())

# Check for invalid or constant return series
if R.isna().any().any():
    raise ValueError("Missing values remain in the return matrix.")

if (R.std() == 0).any():
    raise ValueError("At least one asset has zero return volatility.")


# ============================================================
# 1. SAMPLE COVARIANCE
# ============================================================

sample_cov = R.cov() * TRADING_DAYS

# ============================================================
# 2. LEDOIT-WOLF SHRINKAGE
# ============================================================

lw = LedoitWolf()

lw.fit(R.values)

lw_cov = pd.DataFrame(
    lw.covariance_ * TRADING_DAYS,
    index=assets,
    columns=assets
)

print("\nLedoit-Wolf shrinkage intensity:",
      round(lw.shrinkage_, 4))

# ============================================================
# 3. RMT CORRELATION FILTERING
# ============================================================

# Standardize daily returns
Z = (R - R.mean()) / R.std()

# Sample correlation matrix
corr = Z.corr()

# Convert to NumPy array
corr_array = corr.to_numpy()

# Eigenvalue decomposition
eigenvalues, eigenvectors = np.linalg.eigh(corr_array)

# Sort eigenvalues in descending order
idx = np.argsort(eigenvalues)[::-1]

eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

# Marchenko-Pastur bounds
q = T / N

lambda_min = (1 - np.sqrt(1 / q))**2
lambda_max = (1 + np.sqrt(1 / q))**2

# Identify signal and noise eigenvalues
signal_mask = eigenvalues > lambda_max
noise_mask = ~signal_mask

# Filter eigenvalues inside the noise bulk
filtered_eigenvalues = eigenvalues.copy()

if noise_mask.any():

    noise_average = eigenvalues[noise_mask].mean()

    filtered_eigenvalues[noise_mask] = noise_average

# Reconstruct filtered correlation matrix
filtered_corr_array = (
    eigenvectors
    @ np.diag(filtered_eigenvalues)
    @ eigenvectors.T
)

# Symmetrize against numerical floating-point errors
filtered_corr_array = (
    filtered_corr_array + filtered_corr_array.T
) / 2

# Normalize diagonal elements to one
diagonal_scale = np.sqrt(
    np.diag(filtered_corr_array)
)

filtered_corr_array = (
    filtered_corr_array
    / np.outer(diagonal_scale, diagonal_scale)
)

# Convert back to DataFrame
filtered_corr = pd.DataFrame(
    filtered_corr_array,
    index=assets,
    columns=assets
)

# ============================================================
# 4. CONVERT FILTERED CORRELATION TO COVARIANCE
# ============================================================

annual_vol = R.std() * np.sqrt(TRADING_DAYS)

rmt_cov = filtered_corr.mul(annual_vol, axis=0)

rmt_cov = rmt_cov.mul(annual_vol, axis=1)

# Final numerical symmetrization
rmt_cov = (rmt_cov + rmt_cov.T) / 2

# ============================================================
# RMT DIAGNOSTICS
# ============================================================

print("\nRMT eigenvalue diagnostics")
print("-" * 40)

print("Lower Marchenko-Pastur bound:",
      round(lambda_min, 4))

print("Upper Marchenko-Pastur bound:",
      round(lambda_max, 4))

print("Signal eigenvalues:",
      signal_mask.sum())

print("Noise eigenvalues:",
      noise_mask.sum())

print("Average noise eigenvalue:",
      round(eigenvalues[noise_mask].mean(), 4)
      if noise_mask.any() else "None")

# ============================================================
# COVARIANCE MATRIX COMPARISON
# ============================================================

covariance_methods = {
    "Sample": sample_cov,
    "Ledoit-Wolf": lw_cov,
    "RMT Filtered": rmt_cov
}

correlation_comparison = {}

for name, cov in covariance_methods.items():

    cov_array = cov.to_numpy()

    # Recover correlation matrix
    vol = np.sqrt(np.diag(cov_array))

    corr_array = cov_array / np.outer(vol, vol)

    # Extract unique pairwise correlations
    upper_triangle = corr_array[
        np.triu_indices_from(corr_array, k=1)
    ]

    correlation_comparison[name] = {
        "Average Correlation": upper_triangle.mean(),
        "Correlation Dispersion": upper_triangle.std()
    }

comparison_df = pd.DataFrame(
    correlation_comparison
).T

print("\nCorrelation structure comparison")
print(comparison_df.round(4))

# ============================================================
# COVARIANCE MATRIX HEATMAPS
# ============================================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(22, 7)
)

for ax, (name, cov) in zip(
    axes,
    covariance_methods.items()
):

    sns.heatmap(
        cov,
        cmap="RdBu_r",
        center=0,
        square=True,
        xticklabels=True,
        yticklabels=True,
        ax=ax,
        cbar=False
    )

    ax.set_title(name)
    ax.tick_params(axis="x", rotation=90)
    ax.tick_params(axis="y", rotation=0)

fig.suptitle(
    "Covariance Matrix Comparison",
    fontsize=16,
    y=1.02
)

plt.tight_layout()
plt.show()

# ============================================================
# RMT EIGENVALUE SPECTRUM
# ============================================================

fig, ax = plt.subplots(figsize=(11, 6))

components = np.arange(1, N + 1)

ax.bar(
    components,
    eigenvalues,
    alpha=0.65,
    label="Sample eigenvalues"
)

ax.plot(
    components,
    filtered_eigenvalues,
    marker="o",
    linewidth=2,
    label="Filtered eigenvalues"
)

ax.axhline(
    lambda_max,
    linestyle="--",
    linewidth=2,
    label="Marchenko-Pastur upper bound"
)

ax.set_title("RMT-Based Correlation Filtering")
ax.set_xlabel("Principal component")
ax.set_ylabel("Eigenvalue")

ax.legend()
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.show()


# ============================================================
# GLOBAL MINIMUM-VARIANCE OPTIMIZATION
# ============================================================

def minimum_variance_portfolio(cov):

    cov_array = cov.to_numpy()

    n = len(cov)

    def portfolio_variance(weights):

        return weights @ cov_array @ weights

    constraints = [
        {
            "type": "eq",
            "fun": lambda weights: np.sum(weights) - 1
        }
    ]

    bounds = [(0, 1) for _ in range(n)]

    initial_weights = np.ones(n) / n

    result = minimize(
        portfolio_variance,
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={
            "maxiter": 2000,
            "ftol": 1e-12
        }
    )

    if not result.success:
        raise RuntimeError(
            f"Optimization failed: {result.message}"
        )

    return pd.Series(
        result.x,
        index=cov.index
    )


# ============================================================
# ESTIMATE PORTFOLIO WEIGHTS
# ============================================================

portfolio_weights = pd.DataFrame({
    name: minimum_variance_portfolio(cov)
    for name, cov in covariance_methods.items()
})

portfolio_weights["Equal Weight"] = 1 / N

print("\nMinimum-variance portfolio allocations")
print(portfolio_weights.round(4))

# ============================================================
# DOUGHNUT CHARTS: MINIMUM-VARIANCE PORTFOLIO ALLOCATIONS
# ============================================================

import matplotlib.pyplot as plt
import numpy as np

plt.style.use("dark_background")

methods = [
    "Sample",
    "Ledoit-Wolf",
    "RMT Filtered",
    "Equal Weight"
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 12)
)

axes = axes.flatten()

# Consistent asset colors across all charts
colors = plt.cm.tab20(
    np.linspace(0, 1, N)
)

for ax, method in zip(axes, methods):

    weights = portfolio_weights[method]

    # Remove negligible allocations
    weights = weights[weights > 0.0001]

    # Convert weights to percentages
    percentages = weights * 100

    wedges, texts, autotexts = ax.pie(
        percentages,
        labels=None,
        colors=[colors[assets.index(a)] for a in weights.index],
        startangle=90,
        counterclock=False,
        autopct=lambda p: f"{p:.1f}%" if p >= 4 else "",
        pctdistance=0.78,
        wedgeprops={
            "width": 0.38,
            "edgecolor": "#151515",
            "linewidth": 1.5
        },
        textprops={
            "color": "white",
            "fontsize": 9
        }
    )

    # Center label
    ax.text(
        0,
        0,
        method,
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold"
    )

    ax.set_title(
        f"{method} Portfolio Allocation",
        fontsize=13,
        pad=15
    )

    # Asset allocation legend
    legend_labels = [
        f"{asset}: {weight:.1f}%"
        for asset, weight in percentages.items()
    ]

    ax.legend(
        wedges,
        legend_labels,
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        fontsize=8,
        frameon=False
    )

fig.suptitle(
    "Minimum-Variance Portfolio Allocation",
    fontsize=17,
    fontweight="bold",
    y=0.98
)

plt.tight_layout(rect=[0, 0, 1, 0.95])

plt.savefig(
    "covariance_portfolio_doughnut_charts.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ============================================================
# PORTFOLIO RISK ESTIMATION
# ============================================================

risk_results = []

for portfolio_name in portfolio_weights.columns:

    weights = portfolio_weights[
        portfolio_name
    ].to_numpy()

    for covariance_name, cov in covariance_methods.items():

        cov_array = cov.to_numpy()

        variance = weights @ cov_array @ weights

        volatility = np.sqrt(max(variance, 0))

        risk_results.append({

            "Portfolio": portfolio_name,

            "Risk Model": covariance_name,

            "Annualized Volatility (%)":
                volatility * 100

        })


risk_df = pd.DataFrame(risk_results)

risk_pivot = risk_df.pivot(
    index="Portfolio",
    columns="Risk Model",
    values="Annualized Volatility (%)"
)

print("\nAnnualized portfolio volatility (%)")
print(risk_pivot.round(2))

# ============================================================
# PORTFOLIO RISK COMPARISON
# ============================================================

plt.style.use("dark_background")

fig, ax = plt.subplots(figsize=(12, 6))

risk_pivot.plot(
    kind="bar",
    ax=ax,
    width=0.75
)

ax.set_title(
    "Portfolio Risk Under Alternative Covariance Models"
)

ax.set_xlabel("Portfolio construction method")
ax.set_ylabel("Annualized volatility (%)")

ax.tick_params(axis="x", rotation=0)

ax.grid(axis="y", alpha=0.25)

ax.legend(title="Covariance estimator")

plt.tight_layout()
plt.show()


# ============================================================
# PORTFOLIO ALLOCATION COMPARISON
# ============================================================

fig, ax = plt.subplots(figsize=(14, 7))

portfolio_weights[
    ["Sample", "Ledoit-Wolf", "RMT Filtered"]
].T.plot(
    kind="bar",
    stacked=True,
    ax=ax,
    width=0.8
)

ax.set_title(
    "Minimum-Variance Portfolio Allocations"
)

ax.set_xlabel("Covariance estimation method")
ax.set_ylabel("Portfolio weight")

ax.tick_params(axis="x", rotation=0)

ax.legend(
    title="Assets",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

ax.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.show()

# ============================================================
# ASSET-LEVEL RISK CONTRIBUTIONS
# ============================================================

def risk_contributions(weights, cov):

    weights_array = weights.to_numpy()

    cov_array = cov.to_numpy()

    portfolio_variance = (
        weights_array
        @ cov_array
        @ weights_array
    )

    marginal_risk = cov_array @ weights_array

    contributions = (
        weights_array * marginal_risk
    ) / portfolio_variance

    return pd.Series(
        contributions,
        index=cov.index
    )


# Calculate contributions for each optimized portfolio
risk_contribution_results = {}

for name in ["Sample", "Ledoit-Wolf", "RMT Filtered"]:

    risk_contribution_results[name] = risk_contributions(
        portfolio_weights[name],
        covariance_methods[name]
    )

risk_contributions_df = pd.DataFrame(
    risk_contribution_results
)

print("\nAsset-level variance contributions (%)")

print(
    (risk_contributions_df * 100)
    .round(2)
)

# ============================================================
# VISUALIZE RMT PORTFOLIO CONTRIBUTIONS
# ============================================================

rmt_contributions = (
    risk_contributions_df["RMT Filtered"]
    .sort_values(ascending=True)
)

fig, ax = plt.subplots(figsize=(11, 7))

rmt_contributions.mul(100).plot(
    kind="barh",
    ax=ax
)

ax.set_title(
    "Asset-Level Risk Contributions: RMT Portfolio"
)

ax.set_xlabel("Contribution to portfolio variance (%)")
ax.set_ylabel("Asset")

ax.grid(axis="x", alpha=0.25)

plt.tight_layout()
plt.show()

# ============================================================
# FINAL PORTFOLIO SUMMARY
# ============================================================

summary = []

for name in ["Sample", "Ledoit-Wolf", "RMT Filtered"]:

    weights = portfolio_weights[name]

    cov = covariance_methods[name]

    variance = (
        weights.to_numpy()
        @ cov.to_numpy()
        @ weights.to_numpy()
    )

    volatility = np.sqrt(variance)

    summary.append({

        "Method": name,

        "Annualized Volatility (%)":
            volatility * 100,

        "Largest Weight (%)":
            weights.max() * 100,

        "Smallest Weight (%)":
            weights.min() * 100,

        "Number of Active Assets":
            (weights > 1e-5).sum(),

        "Portfolio Variance":
            variance

    })


summary_df = pd.DataFrame(summary).set_index("Method")

print("\n" + "=" * 65)
print("FINAL PORTFOLIO RISK SUMMARY")
print("=" * 65)

print(summary_df.round(4))


########################################################

Observation period: 2006-01-04 00:00:00 to 2026-12-18 00:00:00
Observations: 5273
Assets: 20

Ledoit-Wolf shrinkage intensity: 0.0066

RMT eigenvalue bounds
Lower bound: 0.8806
Upper bound: 1.127

Eigenvalues above RMT noise threshold: 4
Eigenvalues filtered: 16

============================================================
COVARIANCE FILTERING AND PORTFOLIO RISK ESTIMATION
============================================================
Number of observations: 5273
Number of assets: 20
Start date: 2006-01-04 00:00:00
End date: 2026-12-18 00:00:00

Ledoit-Wolf shrinkage intensity: 0.0066

RMT eigenvalue diagnostics
----------------------------------------
Lower Marchenko-Pastur bound: 0.8806
Upper Marchenko-Pastur bound: 1.127
Signal eigenvalues: 4
Noise eigenvalues: 16
Average noise eigenvalue: 0.4532

Correlation structure comparison
              Average Correlation  Correlation Dispersion
Sample                     0.3324                  0.2513
Ledoit-Wolf                0.3297                  0.2488
RMT Filtered               0.3235                  0.2318

Minimum-variance portfolio allocations
      Sample  Ledoit-Wolf  RMT Filtered  Equal Weight
SPY   0.0000       0.0000        0.0819          0.05
QQQ   0.0446       0.0447        0.0271          0.05
IWM   0.0000       0.0000        0.0169          0.05
TLT   0.4305       0.4259        0.4601          0.05
GLD   0.1381       0.1398        0.0864          0.05
AAPL  0.0000       0.0000        0.0000          0.05
MSFT  0.0000       0.0000        0.0000          0.05
NFLX  0.0044       0.0046        0.0000          0.05
XOM   0.0429       0.0426        0.0305          0.05
CVX   0.0000       0.0000        0.0046          0.05
GS    0.0000       0.0000        0.0113          0.05
JPM   0.0232       0.0226        0.0243          0.05
CAT   0.0016       0.0016        0.0000          0.05
WM    0.0337       0.0344        0.0188          0.05
WMT   0.0575       0.0583        0.0260          0.05
PG    0.0331       0.0350        0.0467          0.05
KO    0.0663       0.0668        0.0611          0.05
JNJ   0.1204       0.1195        0.1043          0.05
UNH   0.0038       0.0041        0.0000          0.05
LLY   0.0000       0.0000        0.0000          0.05

Annualized portfolio volatility (%)
Risk Model    Ledoit-Wolf  RMT Filtered  Sample
Portfolio                                      
Equal Weight        16.17         16.16   16.21
Ledoit-Wolf          8.53          8.68    8.49
RMT Filtered         8.71          8.50    8.67
Sample               8.53          8.67    8.49

Asset-level variance contributions (%)
      Sample  Ledoit-Wolf  RMT Filtered
SPY     0.00         0.00          8.19
QQQ     4.46         4.47          2.71
IWM     0.00         0.00          1.69
TLT    43.05        42.59         46.01
GLD    13.80        13.98          8.64
AAPL    0.00         0.00          0.00
MSFT    0.00         0.00          0.00
NFLX    0.44         0.46          0.00
XOM     4.29         4.26          3.05
CVX     0.00         0.00          0.46
GS      0.00         0.00          1.13
JPM     2.32         2.26          2.43
CAT     0.16         0.16          0.00
WM      3.37         3.44          1.88
WMT     5.75         5.83          2.60
PG      3.31         3.50          4.67
KO      6.63         6.68          6.11
JNJ    12.04        11.95         10.43
UNH     0.38         0.41          0.00
LLY     0.00         0.00          0.00

=================================================================
FINAL PORTFOLIO RISK SUMMARY
=================================================================
              Annualized Volatility (%)  Largest Weight (%)  \
Method                                                        
Sample                           8.4865             43.0534   
Ledoit-Wolf                      8.5252             42.5906   
RMT Filtered                     8.5041             46.0126   

              Smallest Weight (%)  Number of Active Assets  Portfolio Variance  
Method                                                                          
Sample                        0.0                       13              0.0072  
Ledoit-Wolf                   0.0                       13              0.0073  
RMT Filtered                  0.0                       14              0.0072  
