import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# CONFIGURATION
# ============================================================

plt.style.use("dark_background")

BG = "#111827"
GRID = "#374151"
CYAN = "#35BCE8"
BLUE = "#4472C4"
GREEN = "#25A879"
RED = "#E05A67"
GOLD = "#DDAA33"
PURPLE = "#9B82D7"
GREY = "#8492A6"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.facecolor": BG,
    "axes.edgecolor": GRID,
    "axes.labelcolor": "#D1D5DB",
    "text.color": "#F3F4F6",
    "xtick.color": "#D1D5DB",
    "ytick.color": "#D1D5DB",
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titleweight": "bold",
    "axes.titlesize": 13,
    "grid.color": GRID,
    "grid.alpha": 0.35
})

# ============================================================
# 1. EIGENPORTFOLIO VOLATILITY
# DOUGHNUT CHART
# ============================================================

# Annualized eigenportfolio volatility
# eigen_summary["Eigenvalue"] contains annualized eigenvalues.

eigen_volatility = np.sqrt(
    eigen_summary["Eigenvalue"]
) * 100

# Display the first seven principal components
top_n = 7

vol_data = eigen_volatility.iloc[:top_n]
vol_labels = vol_data.index.tolist()

fig, ax = plt.subplots(figsize=(10, 7))

wedges, texts, autotexts = ax.pie(
    vol_data.values,
    labels=vol_labels,
    autopct=lambda p: f"{p:.1f}%",
    startangle=90,
    counterclock=False,
    pctdistance=0.78,
    wedgeprops={
        "width": 0.38,
        "edgecolor": BG,
        "linewidth": 2
    },
    colors=[
        CYAN, BLUE, GREEN, GOLD,
        PURPLE, RED, GREY
    ],
    textprops={"color": "#F3F4F6"}
)

for t in autotexts:
    t.set_fontsize(9)
    t.set_fontweight("bold")

ax.text(
    0, 0,
    "Eigenportfolio\nVolatility",
    ha="center",
    va="center",
    fontsize=14,
    fontweight="bold"
)

ax.set_title(
    "Annualized Eigenportfolio Volatility",
    pad=20
)

ax.legend(
    wedges,
    [
        f"{pc}: {vol:.2f}%"
        for pc, vol in zip(vol_labels, vol_data.values)
    ],
    loc="lower center",
    bbox_to_anchor=(0.5, -0.15),
    ncol=4,
    frameon=False
)

plt.tight_layout()
plt.savefig(
    "01_eigenportfolio_volatility.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


# ============================================================
# 2. ASSET-LEVEL RISK DECOMPOSITION
# STACKED HORIZONTAL BAR CHART
# ============================================================

risk = risk_decomposition[
    ["Systematic Risk (%)", "Idiosyncratic Risk (%)"]
].copy()

# Sort by systematic risk
risk = risk.sort_values(
    "Systematic Risk (%)",
    ascending=True
)

fig, ax = plt.subplots(figsize=(12, 9))

y = np.arange(len(risk))

ax.barh(
    y,
    risk["Systematic Risk (%)"],
    color=GREEN,
    label="Systematic Risk"
)

ax.barh(
    y,
    risk["Idiosyncratic Risk (%)"],
    left=risk["Systematic Risk (%)"],
    color=RED,
    label="Idiosyncratic Risk"
)

ax.set_yticks(y)
ax.set_yticklabels(risk.index)

ax.set_xlim(0, 100)
ax.set_xlabel("Variance Contribution (%)")

ax.set_title(
    "Asset-Level Systematic vs Idiosyncratic Risk",
    pad=18
)

ax.axvline(
    50,
    color=GREY,
    linestyle="--",
    alpha=0.6
)

ax.grid(axis="x")

ax.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=2,
    frameon=False
)

# Annotate selected extreme values
for i, (_, row) in enumerate(risk.iterrows()):
    if row["Systematic Risk (%)"] > 15:
        ax.text(
            row["Systematic Risk (%)"] / 2,
            i,
            f'{row["Systematic Risk (%)"]:.1f}%',
            ha="center",
            va="center",
            fontsize=8,
            color="white"
        )

plt.tight_layout()
plt.savefig(
    "02_asset_risk_decomposition.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


# ============================================================
# 3. PC1: DOMINANT COMMON MARKET-RISK DIRECTION
# HORIZONTAL BAR CHART
# ============================================================

def plot_component(
    component,
    title,
    subtitle,
    filename
):

    values = loadings[component].sort_values()

    fig, ax = plt.subplots(figsize=(12, 8))

    colors = [
        RED if value < 0 else CYAN
        for value in values.values
    ]

    ax.barh(
        values.index,
        values.values,
        color=colors,
        height=0.68
    )

    ax.axvline(
        0,
        color="#F3F4F6",
        linewidth=1
    )

    ax.set_xlabel("Eigenvector Loading")

    ax.set_title(
        title,
        pad=18
    )

    ax.text(
        0.5,
        1.015,
        subtitle,
        transform=ax.transAxes,
        ha="center",
        color=GREY,
        fontsize=9
    )

    ax.grid(axis="x")

    # Loading labels
    for i, value in enumerate(values.values):

        offset = 0.008 if value >= 0 else -0.008

        ax.text(
            value + offset,
            i,
            f"{value:.3f}",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=8
        )

    plt.tight_layout()
    plt.savefig(
        filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()


# PC1
plot_component(
    component="PC1",
    title="PC1: Dominant Common Market-Risk Direction",
    subtitle="43.30% of total variance explained",
    filename="03_PC1_market_risk.png"
)


# ============================================================
# 4. PC2: CONCENTRATED SECONDARY RISK DIRECTION
# HORIZONTAL BAR CHART
# ============================================================

plot_component(
    component="PC2",
    title="PC2: A Concentrated Secondary Risk Direction",
    subtitle="13.99% of total variance explained",
    filename="04_PC2_secondary_risk.png"
)


# ============================================================
# 5. PC3: HEALTHCARE AND DEFENSIVE-SECTOR
# DIFFERENTIATION
# ============================================================

plot_component(
    component="PC3",
    title="PC3: Healthcare and Defensive-Sector Differentiation",
    subtitle="6.57% of total variance explained",
    filename="05_PC3_sector_differentiation.png"
)


# ============================================================
# 6. EIGENVALUE SPECTRUM
# EXPLAINED AND CUMULATIVE VARIANCE BAR CHARTS
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(17, 7)
)

components = eigen_summary.index

explained = eigen_summary[
    "Explained Variance (%)"
]

cumulative = eigen_summary[
    "Cumulative Variance (%)"
]

x = np.arange(len(components))

# ------------------------------------------------------------
# A. Individual explained variance
# ------------------------------------------------------------

axes[0].bar(
    x,
    explained.values,
    color=[
        CYAN if i < 3 else BLUE
        for i in range(len(components))
    ],
    width=0.7
)

axes[0].set_title(
    "Eigenvalue Spectrum: Individual Variance"
)

axes[0].set_ylabel("Explained Variance (%)")
axes[0].set_xlabel("Principal Component")

axes[0].set_xticks(x)
axes[0].set_xticklabels(
    components,
    rotation=45
)

axes[0].grid(axis="y")

# Highlight first three components
for i in range(3):
    axes[0].text(
        i,
        explained.iloc[i] + 0.7,
        f"{explained.iloc[i]:.1f}%",
        ha="center",
        fontsize=9
    )

# ------------------------------------------------------------
# B. Cumulative explained variance
# ------------------------------------------------------------

axes[1].bar(
    x,
    cumulative.values,
    color=[
        GREEN if i < 3 else GREY
        for i in range(len(components))
    ],
    width=0.7
)

axes[1].axhline(
    80,
    color=GOLD,
    linestyle="--",
    linewidth=1.5,
    label="80% threshold"
)

axes[1].set_title(
    "Cumulative Explained Variance"
)

axes[1].set_ylabel("Cumulative Variance (%)")
axes[1].set_xlabel("Principal Component")

axes[1].set_xticks(x)
axes[1].set_xticklabels(
    components,
    rotation=45
)

axes[1].set_ylim(0, 105)
axes[1].legend(frameon=False)
axes[1].grid(axis="y")

# Annotate three-component threshold
axes[1].annotate(
    f"Top 3 PCs: {cumulative.iloc[2]:.2f}%",
    xy=(2, cumulative.iloc[2]),
    xytext=(5, 58),
    arrowprops={"arrowstyle": "->", "color": CYAN},
    color=CYAN,
    fontsize=10
)

plt.suptitle(
    "Eigenvalue Spectrum and Concentration of Market Risk",
    fontsize=16,
    fontweight="bold",
    y=1.02
)

plt.tight_layout()

plt.savefig(
    "06_eigenvalue_spectrum.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nAll six PCA visualizations generated.")
