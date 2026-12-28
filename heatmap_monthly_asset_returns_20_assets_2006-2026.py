import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.dates as mdates
import numpy as np

# Convert daily log returns to monthly log returns
monthly_returns = returns.resample("ME").sum()

# Format dates as YYYY-MM-DD
monthly_returns.index = monthly_returns.index.strftime("%Y-%m-%d")

# Symmetric color scale
vmax = np.nanquantile(np.abs(monthly_returns.values), 0.98)

fig, ax = plt.subplots(figsize=(20, 16))

sns.heatmap(
    monthly_returns.T,
    ax=ax,
    cmap="RdYlGn",
    center=0,
    vmin=-vmax,
    vmax=vmax,
    xticklabels=12,
    yticklabels=True,
    cbar_kws={
        "label": "Monthly Log Return",
        "shrink": 0.75,
        "pad": 0.02
    }
)

ax.set_title(
    "Monthly Asset Return Matrix",
    fontsize=30,
    fontweight="bold",
    pad=25
)

ax.set_xlabel("Month", fontsize=22, labelpad=15)
ax.set_ylabel("Assets", fontsize=22, labelpad=15)

ax.tick_params(axis="x", labelsize=14, rotation=45)
ax.tick_params(axis="y", labelsize=16, rotation=0)

cbar = ax.collections[0].colorbar
cbar.ax.tick_params(labelsize=14)
cbar.set_label("Monthly Log Return", fontsize=18, labelpad=15)

plt.tight_layout()
plt.show()
