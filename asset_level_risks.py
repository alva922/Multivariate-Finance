# ============================================================
# ASSET-LEVEL RISK CONTRIBUTIONS
# ============================================================

def risk_contributions(weights, cov):

    weights_array = weights.to_numpy()

    cov_array = cov.to_numpy()

    portfolio_variance = (
        weights_array
        @ cov_array
        @ weights_array
    )

    marginal_risk = cov_array @ weights_array

    contributions = (
        weights_array * marginal_risk
    ) / portfolio_variance

    return pd.Series(
        contributions,
        index=cov.index
    )


# Calculate contributions for each optimized portfolio
risk_contribution_results = {}

for name in ["Sample", "Ledoit-Wolf", "RMT Filtered"]:

    risk_contribution_results[name] = risk_contributions(
        portfolio_weights[name],
        covariance_methods[name]
    )

risk_contributions_df = pd.DataFrame(
    risk_contribution_results
)

print("\nAsset-level variance contributions (%)")

print(
    (risk_contributions_df * 100)
    .round(2)
)

# ============================================================
# VISUALIZE RMT PORTFOLIO CONTRIBUTIONS
# ============================================================

rmt_contributions = (
    risk_contributions_df["RMT Filtered"]
    .sort_values(ascending=True)
)

fig, ax = plt.subplots(figsize=(11, 7))

rmt_contributions.mul(100).plot(
    kind="barh",
    ax=ax
)

ax.set_title(
    "Asset-Level Risk Contributions: RMT Portfolio"
)

ax.set_xlabel("Contribution to portfolio variance (%)")
ax.set_ylabel("Asset")

ax.grid(axis="x", alpha=0.25)

plt.tight_layout()
plt.show()
