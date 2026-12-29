# ============================================================
# SYSTEMATIC VS IDIOSYNCRATIC RISK
# TWO VERTICAL BAR CHARTS
# ============================================================

plt.style.use("dark_background")

fig, axes = plt.subplots(
    2, 1,
    figsize=(18, 11),
    sharex=True
)

risk_components = [
    ("Systematic Risk (%)", "#228833"),
    ("Idiosyncratic Risk (%)", "#D62728")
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

    # Value labels
    for bar, value in zip(bars, values.values):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1.5,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
            fontsize=13
        )

    # Formatting
    ax.set_title(
        column,
        loc="left",
        fontsize=24,
        pad=12
    )

    ax.set_ylabel(
        "Risk Contribution (%)",
        fontsize=20
    )

    ax.set_ylim(0, 115)

    ax.set_yticks(range(0, 101, 20))

    ax.tick_params(
        axis="both",
        labelsize=17
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    ax.set_axisbelow(True)

# X-axis labels
axes[-1].set_xticks(range(len(risk_decomposition.index)))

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

# Main title
fig.suptitle(
    "Systematic vs Idiosyncratic Risk Across Assets",
    fontsize=30,
    y=1.002
)

plt.tight_layout()

plt.show()

# Optional export
# fig.savefig(
#     "systematic_vs_idiosyncratic_risk.png",
#     dpi=300,
#     bbox_inches="tight",
#     facecolor=fig.get_facecolor()
# )
