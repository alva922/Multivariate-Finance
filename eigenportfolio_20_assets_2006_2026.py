
import os
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# 1. CONFIGURATION
# ============================================================

API_TOKEN = "64469ca80bd5a1.03505250"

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

# Center returns before covariance estimation
X = returns - returns.mean()

print("\nReturn matrix:", X.shape)

X.to_csv("20_assets_log_returns.csv")

# ============================================================
# 4. COVARIANCE MATRIX
# ============================================================

cov_matrix = X.cov()

# Annualized covariance matrix
cov_annual = cov_matrix * TRADING_DAYS

# Correlation matrix
corr_matrix = X.corr()

print("\nAnnualized Covariance Matrix")
print(cov_annual.round(4))

# ============================================================
# 5. EIGENVALUE DECOMPOSITION
# ============================================================

# Symmetric covariance matrix:
# np.linalg.eigh returns eigenvalues in ascending order

eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

# Sort from largest to smallest
idx = np.argsort(eigenvalues)[::-1]

eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

# Explained variance
explained_variance = eigenvalues / eigenvalues.sum()

cumulative_variance = np.cumsum(explained_variance)

eigen_summary = pd.DataFrame({
    "Eigenvalue": eigenvalues * TRADING_DAYS,
    "Explained Variance (%)": explained_variance * 100,
    "Cumulative Variance (%)": cumulative_variance * 100
})

eigen_summary.index = [
    f"PC{i+1}" for i in range(len(eigenvalues))
]

print("\nEIGENVALUE ANALYSIS")
print(eigen_summary.round(3))

# ============================================================
# 6. CONSTRUCT EIGENPORTFOLIOS
# ============================================================

# Each eigenvector defines a portfolio direction.
# Normalize by gross exposure for interpretable weights.

eigenportfolio_weights = pd.DataFrame(
    eigenvectors,
    index=returns.columns,
    columns=eigen_summary.index
)

gross_weights = eigenportfolio_weights.copy()

gross_weights = gross_weights.div(
    gross_weights.abs().sum(axis=0),
    axis=1
)

print("\nTOP 3 EIGENPORTFOLIOS")
print(gross_weights.iloc[:, :3].round(4))

# Save eigenportfolio weights
gross_weights.to_csv("eigenportfolio_weights.csv")

# ============================================================
# 7. EIGENPORTFOLIO RETURNS
# ============================================================

# Project centered returns onto the original orthonormal
# eigenvectors. These are the PCA factor scores.

factor_returns = X @ eigenvectors

factor_returns.columns = eigen_summary.index

# Annualized eigenportfolio volatility
factor_volatility = (
    np.sqrt(eigenvalues * TRADING_DAYS)
)

factor_stats = pd.DataFrame({
    "Annualized Volatility (%)":
        factor_volatility * 100,

    "Explained Variance (%)":
        explained_variance * 100,

    "Cumulative Variance (%)":
        cumulative_variance * 100
}, index=eigen_summary.index)

print("\nEIGENPORTFOLIO STATISTICS")
print(factor_stats.round(3))

# ============================================================
# 8. SYSTEMATIC VS IDIOSYNCRATIC RISK
# ============================================================

# Retain the first K principal components

K = 3

Q_K = eigenvectors[:, :K]

# Factor scores for the retained components
F_K = X.values @ Q_K

# Reconstructed returns using the dominant components
X_systematic = F_K @ Q_K.T

# Residual returns represent the discarded components
X_idiosyncratic = X.values - X_systematic

systematic_returns = pd.DataFrame(
    X_systematic,
    index=X.index,
    columns=X.columns
)

idiosyncratic_returns = pd.DataFrame(
    X_idiosyncratic,
    index=X.index,
    columns=X.columns
)

# Variance decomposition
systematic_variance = systematic_returns.var()
idiosyncratic_variance = idiosyncratic_returns.var()

total_variance = X.var()

risk_decomposition = pd.DataFrame({

    "Total Variance":
        total_variance * TRADING_DAYS,

    "Systematic Variance":
        systematic_variance * TRADING_DAYS,

    "Idiosyncratic Variance":
        idiosyncratic_variance * TRADING_DAYS,

    "Systematic Risk (%)":
        systematic_variance / total_variance * 100,

    "Idiosyncratic Risk (%)":
        idiosyncratic_variance / total_variance * 100

})

print(f"\nRISK DECOMPOSITION USING TOP {K} PCs")
print(risk_decomposition.round(3))

risk_decomposition.to_csv("risk_decomposition.csv")

# ============================================================
# 9. FACTOR EXPOSURES / LOADINGS
# ============================================================

loadings = pd.DataFrame(
    eigenvectors[:, :K],
    index=returns.columns,
    columns=[f"PC{i+1}" for i in range(K)]
)

print("\nDOMINANT FACTOR LOADINGS")
print(loadings.round(4))

loadings.to_csv("factor_loadings.csv")

# ============================================================
# 10. VISUALIZATION
# ============================================================

plt.style.use("dark_background")

fig, axes = plt.subplots(
    2, 2,
    figsize=(17, 12)
)

# ------------------------------------------------------------
# A. Eigenvalue spectrum
# ------------------------------------------------------------

axes[0, 0].bar(
    eigen_summary.index,
    eigen_summary["Explained Variance (%)"],
    color="#66AADD"
)

axes[0, 0].set_title("Eigenvalue Spectrum")
axes[0, 0].set_ylabel("Explained Variance (%)")
axes[0, 0].tick_params(axis="x", rotation=45)
axes[0, 0].grid(alpha=0.2)

# ------------------------------------------------------------
# B. Cumulative explained variance
# ------------------------------------------------------------

axes[0, 1].plot(
    eigen_summary.index,
    cumulative_variance * 100,
    marker="o",
    color="#DDAA33",
    linewidth=2
)

axes[0, 1].axhline(
    80,
    color="#228833",
    linestyle="--",
    label="80% threshold"
)

axes[0, 1].set_title("Cumulative Explained Variance")
axes[0, 1].set_ylabel("Variance Explained (%)")
axes[0, 1].tick_params(axis="x", rotation=45)
axes[0, 1].legend()
axes[0, 1].grid(alpha=0.2)

# ------------------------------------------------------------
# C. Eigenportfolio loadings
# ------------------------------------------------------------

sns.heatmap(
    loadings,
    cmap="RdBu_r",
    center=0,
    annot=True,
    fmt=".2f",
    ax=axes[1, 0],
    cbar_kws={"label": "Eigenvector Loading"}
)

axes[1, 0].set_title("Dominant Eigenportfolio Loadings")

# ------------------------------------------------------------
# D. Systematic vs idiosyncratic risk
# ------------------------------------------------------------

risk_decomposition[
    ["Systematic Risk (%)", "Idiosyncratic Risk (%)"]
].plot(
    kind="bar",
    stacked=True,
    ax=axes[1, 1],
    color=["#228833", "#D62728"]
)

axes[1, 1].set_title(
    f"Systematic vs Idiosyncratic Risk (Top {K} PCs)"
)

axes[1, 1].set_ylabel("Variance Contribution (%)")
axes[1, 1].tick_params(axis="x", rotation=45)
axes[1, 1].legend()
axes[1, 1].grid(alpha=0.2)

plt.tight_layout()
plt.show()

# ============================================================
# 11. EXPORT FACTOR RETURNS
# ============================================================

factor_returns.to_csv("eigenportfolio_factor_returns.csv")

print("\nAnalysis completed successfully.")

Downloaded SPY: 5274 observations
Downloaded QQQ: 5274 observations
Downloaded IWM: 5274 observations
Downloaded TLT: 5274 observations
Downloaded GLD: 5274 observations
Downloaded AAPL: 5274 observations
Downloaded MSFT: 5274 observations
Downloaded NFLX: 5274 observations
Downloaded XOM: 5274 observations
Downloaded CVX: 5274 observations
Downloaded GS: 5274 observations
Downloaded JPM: 5274 observations
Downloaded CAT: 5274 observations
Downloaded WM: 5274 observations
Downloaded WMT: 5274 observations
Downloaded PG: 5274 observations
Downloaded KO: 5274 observations
Downloaded JNJ: 5274 observations
Downloaded UNH: 5274 observations
Downloaded LLY: 5274 observations

Price matrix: (5274, 20)
Start: 2006-01-03 00:00:00
End: 2026-12-18 00:00:00

Return matrix: (5273, 20)

Annualized Covariance Matrix
         SPY     QQQ     IWM     TLT     GLD    AAPL    MSFT    NFLX     XOM  \
SPY   0.0371  0.0392  0.0419 -0.0085  0.0028  0.0391  0.0384  0.0363  0.0318   
QQQ   0.0392  0.0489  0.0441 -0.0081  0.0029  0.0511  0.0469  0.0484  0.0268   
IWM   0.0419  0.0441  0.0593 -0.0100  0.0036  0.0427  0.0391  0.0426  0.0370   
TLT  -0.0085 -0.0081 -0.0100  0.0216  0.0043 -0.0084 -0.0080 -0.0074 -0.0116   
GLD   0.0028  0.0029  0.0036  0.0043  0.0348  0.0009  0.0018  0.0019  0.0050   
AAPL  0.0391  0.0511  0.0427 -0.0084  0.0009  0.0994  0.0460  0.0485  0.0277   
MSFT  0.0384  0.0469  0.0391 -0.0080  0.0018  0.0460  0.0776  0.0458  0.0273   
NFLX  0.0363  0.0484  0.0426 -0.0074  0.0019  0.0485  0.0458  0.2446  0.0214   
XOM   0.0318  0.0268  0.0370 -0.0116  0.0050  0.0277  0.0273  0.0214  0.0711   
CVX   0.0359  0.0309  0.0416 -0.0113  0.0060  0.0321  0.0320  0.0247  0.0649   
GS    0.0497  0.0488  0.0602 -0.0144  0.0015  0.0484  0.0456  0.0419  0.0431   
JPM   0.0496  0.0454  0.0615 -0.0174 -0.0030  0.0464  0.0436  0.0396  0.0448   
CAT   0.0435  0.0442  0.0550 -0.0133  0.0068  0.0405  0.0377  0.0359  0.0456   
WM    0.0239  0.0218  0.0263 -0.0057  0.0015  0.0223  0.0233  0.0203  0.0242   
WMT   0.0187  0.0186  0.0195 -0.0033 -0.0000  0.0198  0.0190  0.0192  0.0156   
PG    0.0192  0.0172  0.0187 -0.0035  0.0013  0.0190  0.0196  0.0150  0.0177   
KO    0.0196  0.0173  0.0205 -0.0044  0.0012  0.0190  0.0198  0.0143  0.0209   
JNJ   0.0184  0.0163  0.0187 -0.0047  0.0006  0.0171  0.0177  0.0138  0.0189   
UNH   0.0318  0.0301  0.0349 -0.0087 -0.0007  0.0315  0.0312  0.0295  0.0289   
LLY   0.0259  0.0250  0.0267 -0.0049  0.0018  0.0239  0.0254  0.0228  0.0227   

         CVX      GS     JPM     CAT      WM     WMT      PG      KO     JNJ  \
SPY   0.0359  0.0497  0.0496  0.0435  0.0239  0.0187  0.0192  0.0196  0.0184   
QQQ   0.0309  0.0488  0.0454  0.0442  0.0218  0.0186  0.0172  0.0173  0.0163   
IWM   0.0416  0.0602  0.0615  0.0550  0.0263  0.0195  0.0187  0.0205  0.0187   
TLT  -0.0113 -0.0144 -0.0174 -0.0133 -0.0057 -0.0033 -0.0035 -0.0044 -0.0047   
GLD   0.0060  0.0015 -0.0030  0.0068  0.0015 -0.0000  0.0013  0.0012  0.0006   
AAPL  0.0321  0.0484  0.0464  0.0405  0.0223  0.0198  0.0190  0.0190  0.0171   
MSFT  0.0320  0.0456  0.0436  0.0377  0.0233  0.0190  0.0196  0.0198  0.0177   
NFLX  0.0247  0.0419  0.0396  0.0359  0.0203  0.0192  0.0150  0.0143  0.0138   
XOM   0.0649  0.0431  0.0448  0.0456  0.0242  0.0156  0.0177  0.0209  0.0189   
CVX   0.0808  0.0498  0.0513  0.0501  0.0266  0.0162  0.0185  0.0223  0.0207   
GS    0.0498  0.1235  0.0962  0.0648  0.0305  0.0215  0.0209  0.0223  0.0220   
JPM   0.0513  0.0962  0.1292  0.0623  0.0324  0.0228  0.0245  0.0252  0.0235   
CAT   0.0501  0.0648  0.0623  0.1061  0.0261  0.0183  0.0178  0.0197  0.0196   
WM    0.0266  0.0305  0.0324  0.0261  0.0443  0.0166  0.0191  0.0198  0.0172   
WMT   0.0162  0.0215  0.0228  0.0183  0.0166  0.0435  0.0176  0.0151  0.0148   
PG    0.0185  0.0209  0.0245  0.0178  0.0191  0.0176  0.0337  0.0201  0.0179   
KO    0.0223  0.0223  0.0252  0.0197  0.0198  0.0151  0.0201  0.0338  0.0170   
JNJ   0.0207  0.0220  0.0235  0.0196  0.0172  0.0148  0.0179  0.0170  0.0309   
UNH   0.0350  0.0423  0.0425  0.0319  0.0264  0.0184  0.0206  0.0219  0.0233   
LLY   0.0245  0.0299  0.0313  0.0257  0.0214  0.0185  0.0200  0.0182  0.0236   

         UNH     LLY  
SPY   0.0318  0.0259  
QQQ   0.0301  0.0250  
IWM   0.0349  0.0267  
TLT  -0.0087 -0.0049  
GLD  -0.0007  0.0018  
AAPL  0.0315  0.0239  
MSFT  0.0312  0.0254  
NFLX  0.0295  0.0228  
XOM   0.0289  0.0227  
CVX   0.0350  0.0245  
GS    0.0423  0.0299  
JPM   0.0425  0.0313  
CAT   0.0319  0.0257  
WM    0.0264  0.0214  
WMT   0.0184  0.0185  
PG    0.0206  0.0200  
KO    0.0219  0.0182  
JNJ   0.0233  0.0236  
UNH   0.1057  0.0293  
LLY   0.0293  0.0721  

EIGENVALUE ANALYSIS
      Eigenvalue  Explained Variance (%)  Cumulative Variance (%)
PC1        0.649                  43.302                   43.302
PC2        0.210                  13.986                   57.288
PC3        0.098                   6.566                   63.855
PC4        0.083                   5.531                   69.385
PC5        0.077                   5.130                   74.515
PC6        0.061                   4.086                   78.601
PC7        0.051                   3.427                   82.028
PC8        0.041                   2.729                   84.757
PC9        0.040                   2.643                   87.400
PC10       0.035                   2.357                   89.758
PC11       0.029                   1.908                   91.665
PC12       0.026                   1.757                   93.423
PC13       0.021                   1.426                   94.849
PC14       0.017                   1.162                   96.011
PC15       0.016                   1.048                   97.059
PC16       0.014                   0.943                   98.003
PC17       0.013                   0.868                   98.871
PC18       0.010                   0.695                   99.566
PC19       0.005                   0.365                   99.931
PC20       0.001                   0.069                  100.000

TOP 3 EIGENPORTFOLIOS
         PC1     PC2     PC3
SPY   0.0554  0.0175  0.0061
QQQ   0.0579 -0.0135  0.0060
IWM   0.0648  0.0226 -0.0228
TLT  -0.0150 -0.0136  0.0136
GLD   0.0032  0.0021  0.0040
AAPL  0.0627 -0.0174  0.0252
MSFT  0.0584 -0.0122  0.0349
NFLX  0.0758 -0.3994 -0.0164
XOM   0.0537  0.0653  0.0137
CVX   0.0602  0.0700  0.0132
GS    0.0836  0.0674 -0.1186
JPM   0.0842  0.0778 -0.1156
CAT   0.0708  0.0557 -0.0689
WM    0.0384  0.0266  0.0499
WMT   0.0296  0.0081  0.0541
PG    0.0297  0.0204  0.0618
KO    0.0309  0.0258  0.0563
JNJ   0.0296  0.0249  0.0616
UNH   0.0547  0.0359  0.1535
LLY   0.0414  0.0237  0.1039

EIGENPORTFOLIO STATISTICS
      Annualized Volatility (%)  Explained Variance (%)  \
PC1                      80.537                  43.302   
PC2                      45.771                  13.986   
PC3                      31.362                   6.566   
PC4                      28.783                   5.531   
PC5                      27.720                   5.130   
PC6                      24.740                   4.086   
PC7                      22.657                   3.427   
PC8                      20.218                   2.729   
PC9                      19.898                   2.643   
PC10                     18.791                   2.357   
PC11                     16.904                   1.908   
PC12                     16.225                   1.757   
PC13                     14.614                   1.426   
PC14                     13.194                   1.162   
PC15                     12.531                   1.048   
PC16                     11.887                   0.943   
PC17                     11.405                   0.868   
PC18                     10.205                   0.695   
PC19                      7.397                   0.365   
PC20                      3.204                   0.069   

      Cumulative Variance (%)  
PC1                    43.302  
PC2                    57.288  
PC3                    63.855  
PC4                    69.385  
PC5                    74.515  
PC6                    78.601  
PC7                    82.028  
PC8                    84.757  
PC9                    87.400  
PC10                   89.758  
PC11                   91.665  
PC12                   93.423  
PC13                   94.849  
PC14                   96.011  
PC15                   97.059  
PC16                   98.003  
PC17                   98.871  
PC18                   99.566  
PC19                   99.931  
PC20                  100.000  

RISK DECOMPOSITION USING TOP 3 PCs
      Total Variance  Systematic Variance  Idiosyncratic Variance  \
SPY            0.037                0.034                   0.003   
QQQ            0.049                0.037                   0.012   
IWM            0.059                0.047                   0.012   
TLT            0.022                0.003                   0.019   
GLD            0.035                0.000                   0.035   
AAPL           0.099                0.044                   0.055   
MSFT           0.078                0.039                   0.039   
NFLX           0.245                0.241                   0.004   
XOM            0.071                0.036                   0.035   
CVX            0.081                0.045                   0.035   
GS             0.123                0.098                   0.026   
JPM            0.129                0.100                   0.030   
CAT            0.106                0.064                   0.042   
WM             0.044                0.020                   0.025   
WMT            0.043                0.013                   0.030   
PG             0.034                0.014                   0.019   
KO             0.034                0.015                   0.019   
JNJ            0.031                0.015                   0.016   
UNH            0.106                0.061                   0.045   
LLY            0.072                0.032                   0.040   

      Systematic Risk (%)  Idiosyncratic Risk (%)  
SPY                91.422                   8.578  
QQQ                75.375                  24.625  
IWM                79.317                  20.683  
TLT                13.339                  86.661  
GLD                 0.389                  99.611  
AAPL               44.337                  55.663  
MSFT               50.036                  49.964  
NFLX               98.364                   1.636  
XOM                51.281                  48.719  
CVX                56.141                  43.859  
GS                 78.989                  21.011  
JPM                77.141                  22.859  
CAT                60.052                  39.948  
WM                 44.631                  55.369  
WMT                29.872                  70.128  
PG                 43.004                  56.996  
KO                 43.874                  56.126  
JNJ                47.234                  52.766  
UNH                57.814                  42.186  
LLY                44.001                  55.999  

DOMINANT FACTOR LOADINGS
         PC1     PC2     PC3
SPY   0.2273  0.0403  0.0207
QQQ   0.2376 -0.0311  0.0206
IWM   0.2660  0.0520 -0.0778
TLT  -0.0617 -0.0314  0.0464
GLD   0.0132  0.0049  0.0135
AAPL  0.2575 -0.0400  0.0858
MSFT  0.2396 -0.0282  0.1190
NFLX  0.3112 -0.9203 -0.0560
XOM   0.2205  0.1504  0.0466
CVX   0.2473  0.1614  0.0449
GS    0.3432  0.1553 -0.4044
JPM   0.3459  0.1793 -0.3943
CAT   0.2907  0.1284 -0.2351
WM    0.1577  0.0613  0.1700
WMT   0.1215  0.0188  0.1843
PG    0.1221  0.0470  0.2106
KO    0.1271  0.0595  0.1920
JNJ   0.1215  0.0573  0.2101
UNH   0.2247  0.0828  0.5233
LLY   0.1700  0.0545  0.3544

