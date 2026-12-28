# ============================================================
# EIGENVALUE ANALYSIS - PCA VISUALIZATION
# THREE VERTICAL CHARTS
# ============================================================

plt.style.use("dark_background")

fig, axes = plt.subplots(
    3, 1,
    figsize=(18, 16),
    sharex=True
)

components = eigen_summary.index
x = np.arange(len(components))

# ============================================================
# A. EIGENVALUE SPECTRUM
# ============================================================

ax = axes[0]

bars = ax.bar(
    x,
    eigen_summary["Eigenvalue"],
    color="#66AADD",
    alpha=0.85,
    width=0.7,
    edgecolor="white",
    linewidth=0.5
)

# Value labels
for bar, value in zip(
    bars,
    eigen_summary["Eigenvalue"]
):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.008,
        f"{value:.3f}",
        ha="center",
        va="bottom",
        fontsize=11
    )

ax.set_title(
    "Eigenvalue Spectrum",
    loc="left",
    fontsize=24,
    pad=12
)

ax.set_ylabel(
    "Eigenvalue",
    fontsize=20
)

ax.tick_params(axis="both", labelsize=16)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)


# ============================================================
# B. INDIVIDUAL EXPLAINED VARIANCE
# ============================================================

ax = axes[1]

bars = ax.bar(
    x,
    eigen_summary["Explained Variance (%)"],
    color="#DDAA33",
    alpha=0.85,
    width=0.7,
    edgecolor="white",
    linewidth=0.5
)

# Value labels
for bar, value in zip(
    bars,
    eigen_summary["Explained Variance (%)"]
):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.5,
        f"{value:.1f}%",
        ha="center",
        va="bottom",
        fontsize=11
    )

ax.set_title(
    "Individual Explained Variance",
    loc="left",
    fontsize=24,
    pad=12
)

ax.set_ylabel(
    "Explained Variance (%)",
    fontsize=20
)

ax.tick_params(axis="both", labelsize=16)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)


# ============================================================
# C. CUMULATIVE EXPLAINED VARIANCE
# ============================================================

ax = axes[2]

ax.plot(
    x,
    eigen_summary["Cumulative Variance (%)"],
    color="#228833",
    marker="o",
    markersize=8,
    linewidth=2.5,
    label="Cumulative Variance"
)

# Reference thresholds
thresholds = [
    (80, "#DDAA33", "80%"),
    (90, "#D62728", "90%"),
    (95, "#66AADD", "95%")
]

for threshold, color, label in thresholds:

    ax.axhline(
        threshold,
        color=color,
        linestyle="--",
        linewidth=1.5,
        alpha=0.8,
        label=f"{label} threshold"
    )

# Annotate first PC reaching each threshold
cumulative = eigen_summary["Cumulative Variance (%)"]

for threshold, color, _ in thresholds:

    idx = np.argmax(cumulative.values >= threshold)

    ax.annotate(
        f"PC{idx + 1}: {cumulative.iloc[idx]:.1f}%",
        xy=(idx, cumulative.iloc[idx]),
        xytext=(10, -20),
        textcoords="offset points",
        fontsize=12,
        color=color,
        fontweight="bold"
    )

ax.set_title(
    "Cumulative Explained Variance",
    loc="left",
    fontsize=24,
    pad=12
)

ax.set_ylabel(
    "Cumulative Variance (%)",
    fontsize=20
)

ax.set_ylim(0, 110)

ax.tick_params(axis="both", labelsize=16)
ax.grid(alpha=0.2)
ax.legend(
    fontsize=14,
    frameon=False,
    loc="lower right"
)

ax.set_axisbelow(True)


# ============================================================
# SHARED X-AXIS
# ============================================================

axes[-1].set_xticks(x)

axes[-1].set_xticklabels(
    components,
    rotation=45,
    ha="right",
    fontsize=16
)

axes[-1].set_xlabel(
    "Principal Components",
    fontsize=22,
    labelpad=12
)


# ============================================================
# MAIN TITLE AND LAYOUT
# ============================================================

fig.suptitle(
    "Principal Component Eigenvalue Analysis",
    fontsize=30,
    y=1.002
)

plt.tight_layout()

plt.show()


# ============================================================
# OPTIONAL HIGH-RESOLUTION EXPORT
# ============================================================

# fig.savefig(
#     "eigenvalue_analysis.png",
#     dpi=300,
#     bbox_inches="tight",
#     facecolor=fig.get_facecolor()
# )
