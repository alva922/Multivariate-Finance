# ------------------------------------------------------------
# 7. PCA COMPONENTS — EXPLAINED & CUMULATIVE VARIANCE
# ------------------------------------------------------------

import matplotlib.pyplot as plt
import numpy as np

fig, ax1 = plt.subplots(figsize=(12, 6))

# Bar chart: explained variance per component
bars = ax1.bar(
    component_names,
    explained * 100,
    color="#3498DB",
    alpha=0.85,
    edgecolor="black",
    linewidth=0.6,
    label="Explained Variance (%)"
)

ax1.set_xlabel("PCA Components", fontsize=12)
ax1.set_ylabel("Explained Variance (%)", fontsize=12)
ax1.set_title(
    "PCA Components — Explained and Cumulative Variance",
    fontsize=15,
    fontweight="bold"
)

ax1.tick_params(axis="x", rotation=0)
ax1.grid(axis="y", alpha=0.25)

# Bar labels
for bar in bars:
    height = bar.get_height()
    ax1.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.1f}%",
        ha="center",
        va="bottom",
        fontsize=9
    )

# Secondary axis: cumulative variance
ax2 = ax1.twinx()

ax2.plot(
    component_names,
    np.cumsum(explained) * 100,
    color="#E74C3C",
    marker="o",
    linewidth=2.5,
    markersize=6,
    label="Cumulative Variance (%)"
)

ax2.set_ylabel("Cumulative Variance (%)", fontsize=12)
ax2.set_ylim(0, 105)

# Combined legend
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()

ax1.legend(
    lines1 + lines2,
    labels1 + labels2,
    loc="center",
    frameon=True
)

plt.tight_layout()
plt.show()
