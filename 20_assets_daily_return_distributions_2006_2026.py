import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# ============================================================
# SKEWNESS AND KURTOSIS OF DAILY RETURNS
# ============================================================

distribution_stats = pd.DataFrame({
    "Skewness": returns.skew(),
    "Kurtosis": returns.kurt()
})

print("\nDAILY RETURN DISTRIBUTION STATISTICS")
print("=" * 65)
print(distribution_stats.round(4).to_string())

# ============================================================
# PLOT
# ============================================================

plt.style.use("dark_background")

fig, axes = plt.subplots(
    2, 1,
    figsize=(20, 14),
    sharex=True
)

# Skewness
sns.barplot(
    x=distribution_stats.index,
    y=distribution_stats["Skewness"],
    ax=axes[0],
    color="#4C9BE8"
)

axes[0].axhline(0, color="white", linewidth=1, alpha=0.7)
axes[0].set_title(
    "Skewness of Daily Asset Returns",
    fontsize=26,
    fontweight="bold",
    pad=15
)
axes[0].set_ylabel("Skewness", fontsize=20)
axes[0].tick_params(axis="both", labelsize=15)

# Kurtosis
sns.barplot(
    x=distribution_stats.index,
    y=distribution_stats["Kurtosis"],
    ax=axes[1],
    color="#E5A33D"
)

axes[1].axhline(0, color="white", linewidth=1, alpha=0.7)
axes[1].set_title(
    "Excess Kurtosis of Daily Asset Returns",
    fontsize=26,
    fontweight="bold",
    pad=15
)
axes[1].set_ylabel("Excess Kurtosis", fontsize=20)
axes[1].set_xlabel("Assets", fontsize=20)
axes[1].tick_params(axis="both", labelsize=15)

plt.xticks(rotation=45, ha="right")

fig.suptitle(
    "Daily Return Distribution Analysis",
    fontsize=30,
    fontweight="bold",
    y=1.02
)

plt.tight_layout()
plt.show()
