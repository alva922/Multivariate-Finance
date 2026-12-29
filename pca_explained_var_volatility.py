
# ============================================================
# PCA EXPLAINED VARIANCE + ANNUALIZED VOLATILITY
# TWO-RING DONUT CHART
# ============================================================

plt.style.use("dark_background")

TOP_N = 7

# ------------------------------------------------------------
# Prepare data
# ------------------------------------------------------------

# Explained variance
explained = eigen_summary[
    "Explained Variance (%)"
].iloc[:TOP_N].copy()

explained.loc["Other"] = (
    eigen_summary["Explained Variance (%)"]
    .iloc[TOP_N:].sum()
)

# Annualized volatility
volatility = eigen_summary[
    "Eigenvalue"
].iloc[:TOP_N].copy()

volatility = np.sqrt(volatility) * 100

# Combine remaining PCs using their total variance
other_volatility = np.sqrt(
    eigen_summary["Eigenvalue"].iloc[TOP_N:].sum()
) * 100

volatility.loc["Other"] = other_volatility

# ------------------------------------------------------------
# Plot two-ring donut
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(13, 11))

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

# Inner ring: Explained variance
wedges1, texts1, autotexts1 = ax.pie(
    explained.values,
    radius=0.85,
    labels=explained.index,
    colors=colors,
    startangle=90,
    counterclock=False,
    autopct="%1.1f%%",
    pctdistance=0.72,
    wedgeprops=dict(
        width=0.28,
        edgecolor="white",
        linewidth=1.5
    ),
    textprops=dict(fontsize=14)
)

# Outer ring: Annualized volatility
wedges2, texts2, autotexts2 = ax.pie(
    volatility.values,
    radius=1.18,
    labels=None,
    colors=colors,
    startangle=90,
    counterclock=False,
    autopct=lambda p: f"{p:.1f}%",
    pctdistance=0.87,
    wedgeprops=dict(
        width=0.28,
        edgecolor="white",
        linewidth=1.5,
        alpha=0.65
    ),
    textprops=dict(fontsize=13)
)

# Percentage labels
for t in autotexts1 + autotexts2:
    t.set_color("white")
    t.set_fontsize(12)
    t.set_fontweight("bold")

# Center annotation
ax.text(
    0,
    0,
    "PCA\nANALYSIS",
    ha="center",
    va="center",
    fontsize=22,
    fontweight="bold"
)

# Title
ax.set_title(
    "Principal Component Variance and Volatility",
    fontsize=27,
    pad=30
)

# Ring descriptions
ax.text(
    0.5,
    -0.02,
    "Inner: Explained Variance (%)\nOuter: Annualized Volatility (%)",
    transform=ax.transAxes,
    ha="center",
    fontsize=15
)

ax.axis("equal")

plt.tight_layout()
plt.show()
