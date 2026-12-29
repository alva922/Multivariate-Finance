# ============================================================
# RISK DECOMPOSITION USING TOP 3 PCs
# THREE VERTICAL BAR CHARTS
# ============================================================

plt.style.use("dark_background")

fig, axes = plt.subplots(
    3, 1,
    figsize=(18, 15),
    sharex=True
)

risk_components = [
    ("Total Variance", "#66AADD"),
    ("Systematic Variance", "#228833"),
    ("Idiosyncratic Variance", "#D62728")
]

for ax, (column, color) in zip(axes, risk_components):

    values = risk_decomposition[column]

    bars = ax.bar(
        values.index,
        values.values,
        color=color,
        alpha=0.85,
        width=0.7,
        edgecolor="white",
        linewidth=0.5
    )

    # --------------------------------------------------------
    # Value labels
    # --------------------------------------------------------

    for bar, value in zip(bars, values.values):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + values.max() * 0.025,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=12
        )

    # --------------------------------------------------------
    # Titles and formatting
    # --------------------------------------------------------

    ax.set_title(
        column,
        loc="left",
        fontsize=24,
        pad=12
    )

    ax.set_ylabel(
        "Annualized Variance",
        fontsize=19
    )

    ax.tick_params(
        axis="both",
        labelsize=17
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    ax.set_axisbelow(True)

    ax.set_ylim(
        0,
        values.max() * 1.18
    )

# ------------------------------------------------------------
# X-axis labels
# ------------------------------------------------------------

axes[-1].set_xticks(
    range(len(risk_decomposition.index))
)

axes[-1].set_xticklabels(
    risk_decomposition.index,
    rotation=45,
    ha="right",
    fontsize=17
)

axes[-1].set_xlabel(
    "Assets",
    fontsize=22,
    labelpad=12
)

# ------------------------------------------------------------
# Main title
# ------------------------------------------------------------

fig.suptitle(
    "Risk Decomposition Across Assets (Top 3 PCs)",
    fontsize=30,
    y=1.002
)

plt.tight_layout()

plt.show()

# ------------------------------------------------------------
# Optional high-resolution export
# ------------------------------------------------------------

# fig.savefig(
#     "risk_decomposition_top3_pcs.png",
#     dpi=300,
#     bbox_inches="tight",
#     facecolor=fig.get_facecolor()
# )
