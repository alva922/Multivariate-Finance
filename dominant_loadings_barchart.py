
# ============================================================
# DOMINANT FACTOR LOADINGS - THREE VERTICAL BAR CHARTS
# ============================================================

plt.style.use("dark_background")

fig, axes = plt.subplots(
    3, 1,
    figsize=(18, 15),
    sharex=True
)

components = ["PC1", "PC2", "PC3"]

colors = ["#66AADD", "#DDAA33", "#228833"]

for ax, pc, color in zip(axes, components, colors):

    values = loadings[pc]

    # Vertical bar chart
    bars = ax.bar(
        values.index,
        values.values,
        color=color,
        alpha=0.85,
        width=0.7,
        edgecolor="white",
        linewidth=0.5
    )

    # Zero reference line
    ax.axhline(
        0,
        color="white",
        linewidth=1.2,
        alpha=0.8
    )

    # Value labels
    for bar, value in zip(bars, values.values):

        offset = 0.015 if value >= 0 else -0.025

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + offset,
            f"{value:.2f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=12
        )

    # Titles and labels
    ax.set_title(
        f"{pc} Factor Loadings",
        loc="left",
        fontsize=24,
        pad=12
    )

    ax.set_ylabel(
        "Loading",
        fontsize=20
    )

    ax.tick_params(
        axis="both",
        labelsize=16
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    ax.set_axisbelow(True)

# X-axis labels
axes[-1].set_xticks(range(len(loadings.index)))
axes[-1].set_xticklabels(
    loadings.index,
    rotation=45,
    ha="right",
    fontsize=16
)

axes[-1].set_xlabel(
    "Assets",
    fontsize=22,
    labelpad=12
)

# Main title
fig.suptitle(
    "Dominant Principal Component Factor Loadings",
    fontsize=30,
    y=1.002
)

plt.tight_layout()

plt.show()

# Optional high-resolution export
# fig.savefig(
#     "dominant_factor_loadings.png",
#     dpi=300,
#     bbox_inches="tight",
#     facecolor=fig.get_facecolor()
# )
