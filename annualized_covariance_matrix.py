import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Annualize daily covariance matrix
annualized_cov = cov_matrix * 252

# Figure
fig, ax = plt.subplots(figsize=(20, 17))

sns.heatmap(
    annualized_cov,
    ax=ax,
    cmap="RdBu_r",
    center=0,
    annot=True,
    fmt=".3f",
    linewidths=0.6,
    linecolor="#333333",
    square=True,
    cbar_kws={
        "label": "Annualized Covariance",
        "shrink": 0.80,
        "pad": 0.02
    },
    annot_kws={
        "size": 11,
        "weight": "medium"
    }
)

# Titles and labels
ax.set_title(
    "Annualized Covariance Matrix",
    fontsize=30,
    fontweight="bold",
    pad=25
)

ax.set_xlabel("Assets", fontsize=22, labelpad=15)
ax.set_ylabel("Assets", fontsize=22, labelpad=15)

# Axis ticks
ax.tick_params(
    axis="both",
    labelsize=15,
    rotation=45
)

plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
plt.setp(ax.get_yticklabels(), rotation=0)

# Colorbar formatting
cbar = ax.collections[0].colorbar
cbar.ax.tick_params(labelsize=14)
cbar.set_label(
    "Annualized Covariance",
    fontsize=18,
    labelpad=15
)

plt.tight_layout()
plt.show()
