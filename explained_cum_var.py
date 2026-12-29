 ============================================================
# PCA EXPLAINED VARIANCE AND CUMULATIVE VARIANCE
# TWO DONUT CHARTS
# ============================================================

plt.style.use("dark_background")

TOP_N = 7

# ------------------------------------------------------------
# Prepare data
# ------------------------------------------------------------

# Individual explained variance
explained = eigen_summary[
    "Explained Variance (%)"
].iloc[:TOP_N].copy()

other_variance = (
    100 - explained.sum()
)

explained.loc["Other"] = other_variance

# Cumulative variance after selected PCs
captured_variance = (
    eigen_summary["Cumulative Variance (%)"].iloc[TOP_N - 1]
)

remaining_variance = 100 - captured_variance

# Ensure valid non-negative values
cumulative_values = [
    max(0, captured_variance),
    max(0, remaining_variance)
]

colors = [
    "#66AADD",
    "#DDAA33",
    "#228833",
    "#D62728",
    "#9467BD",
    "#17BECF",
    "#E377C2",
    "#7A8797"
]

# ------------------------------------------------------------
# Create charts
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(18, 9)
)

# ------------------------------------------------------------
# A. Individual explained variance
# ------------------------------------------------------------

axes[0].pie(
    explained.values,
    labels=explained.index,
    colors=colors,
    startangle=90,
    counterclock=False,
    autopct="%1.1f%%",
    pctdistance=0.78,
    wedgeprops=dict(
        width=0.38,
        edgecolor="white",
        linewidth=1.5
    ),
    textprops=dict(fontsize=14)
)

axes[0].text(
    0, 0,
    "Explained\nVariance",
    ha="center",
    va="center",
    fontsize=20,
    fontweight="bold"
)

axes[0].set_title(
    "Individual Explained Variance",
    fontsize=23,
    pad=25
)

# ------------------------------------------------------------
# B. Cumulative explained variance
# ------------------------------------------------------------

axes[1].pie(
    cumulative_values,
    labels=["First 7 PCs", "Remaining PCs"],
    colors=["#228833", "#7A8797"],
    startangle=90,
    counterclock=False,
    autopct="%1.1f%%",
    pctdistance=0.78,
    wedgeprops=dict(
        width=0.38,
        edgecolor="white",
        linewidth=1.5
    ),
    textprops=dict(fontsize=15)
)

axes[1].text(
    0, 0,
    f"{captured_variance:.1f}%\nCaptured",
    ha="center",
    va="center",
    fontsize=21,
    fontweight="bold"
)

axes[1].set_title(
    "Cumulative Explained Variance",
    fontsize=23,
    pad=25
)

# ------------------------------------------------------------
# Main title
# ------------------------------------------------------------

fig.suptitle(
    "Principal Component Variance Decomposition",
    fontsize=30,
    y=1.02
)

plt.tight_layout()
plt.show()
