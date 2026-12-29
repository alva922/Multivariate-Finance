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
