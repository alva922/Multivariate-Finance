# ============================================================
# PORTFOLIO RISK COMPARISON
# ============================================================

plt.style.use("dark_background")

fig, ax = plt.subplots(figsize=(12, 6))

risk_pivot.plot(
    kind="bar",
    ax=ax,
    width=0.75
)

ax.set_title(
    "Portfolio Risk Under Alternative Covariance Models"
)

ax.set_xlabel("Portfolio construction method")
ax.set_ylabel("Annualized volatility (%)")

ax.tick_params(axis="x", rotation=0)

ax.grid(axis="y", alpha=0.25)

ax.legend(title="Covariance estimator")

plt.tight_layout()
plt.show()


# ============================================================
# PORTFOLIO ALLOCATION COMPARISON
# ============================================================

fig, ax = plt.subplots(figsize=(14, 7))

portfolio_weights[
    ["Sample", "Ledoit-Wolf", "RMT Filtered"]
].T.plot(
    kind="bar",
    stacked=True,
    ax=ax,
    width=0.8
)

ax.set_title(
    "Minimum-Variance Portfolio Allocations"
)

ax.set_xlabel("Covariance estimation method")
ax.set_ylabel("Portfolio weight")

ax.tick_params(axis="x", rotation=0)

ax.legend(
    title="Assets",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

ax.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.show()
