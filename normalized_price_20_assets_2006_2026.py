
# ============================================================
# NORMALIZED PRICES BY ASSET CLASS
# ============================================================

categories = list(dict.fromkeys(ASSETS.values()))

plt.style.use("dark_background")

fig, axes = plt.subplots(
    len(categories),
    1,
    figsize=(18, 4.5 * len(categories)),
    sharex=True
)

# Ensure axes is iterable
axes = np.atleast_1d(axes)

for ax, category in zip(axes, categories):

    symbols = [
        symbol
        for symbol, asset_class in ASSETS.items()
        if asset_class == category
        and symbol in normalized_prices.columns
    ]

    # --------------------------------------------------------
    # Plot normalized prices
    # --------------------------------------------------------

    for symbol in symbols:

        ax.plot(
            normalized_prices.index,
            normalized_prices[symbol],
            label=symbol,
            linewidth=1.8
        )

    # Base reference line
    ax.axhline(
        100,
        color="white",
        linestyle="--",
        linewidth=1.2,
        alpha=0.5
    )

    # --------------------------------------------------------
    # Titles and labels
    # --------------------------------------------------------

    ax.set_title(
        category,
        loc="left",
        fontsize=22,
        pad=12
    )

    ax.set_ylabel(
        "Base = 100",
        fontsize=20
    )

    ax.tick_params(
        axis="both",
        labelsize=18
    )

    # Grid
    ax.grid(alpha=0.2)

    # --------------------------------------------------------
    # Legend
    # --------------------------------------------------------

    ax.legend(
        loc="upper left",
        ncol=5,
        fontsize=16,
        frameon=False,
        title="Assets",
        title_fontsize=18
    )

# ------------------------------------------------------------
# Main figure title and X-axis
# ------------------------------------------------------------

axes[-1].set_xlabel(
    "Date",
    fontsize=22
)

fig.suptitle(
    "Cross-Asset Performance by Asset Class (Base = 100)",
    fontsize=30,
    y=1.002
)

# ------------------------------------------------------------
# Layout
# ------------------------------------------------------------

plt.tight_layout(rect=[0, 0, 1, 0.99])

plt.show()

# Export high-resolution figure if required
# fig.savefig(
#     "normalized_prices_by_asset_class.png",
#     dpi=300,
#     bbox_inches="tight",
#     facecolor=fig.get_facecolor()
# )
