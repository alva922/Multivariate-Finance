# ============================================================
# DONUT CHART - PCA EXPLAINED VARIANCE
# ============================================================

plt.style.use("dark_background")

# Select first 7 principal components
TOP_N = 7

donut_data = eigen_summary[
    "Explained Variance (%)"
].iloc[:TOP_N].copy()

# Combine remaining components
other_variance = (
    eigen_summary["Explained Variance (%)"].iloc[TOP_N:].sum()
)

donut_data.loc["Other"] = other_variance

# Plot
fig, ax = plt.subplots(figsize=(11, 9))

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

wedges, texts, autotexts = ax.pie(
    donut_data.values,
    labels=donut_data.index,
    colors=colors,
    startangle=90,
    counterclock=False,
    autopct="%1.1f%%",
    pctdistance=0.78,
    wedgeprops={
        "width": 0.38,
        "edgecolor": "white",
        "linewidth": 1.5
    },
    textprops={
        "fontsize": 16
    }
)

# Percentage labels
for text in autotexts:
    text.set_fontsize(14)
    text.set_fontweight("bold")
    text.set_color("white")

# Center annotation
ax.text(
    0,
    0,
    "PCA\nVariance\n100%",
    ha="center",
    va="center",
    fontsize=21,
    fontweight="bold"
)

ax.set_title(
    "Principal Component Explained Variance",
    fontsize=27,
    pad=25
)

ax.axis("equal")

plt.tight_layout()
plt.show()
