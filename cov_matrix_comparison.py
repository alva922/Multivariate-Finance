# ============================================================
# COVARIANCE MATRIX COMPARISON
# ============================================================

covariance_methods = {
    "Sample": sample_cov,
    "Ledoit-Wolf": lw_cov,
    "RMT Filtered": rmt_cov
}

correlation_comparison = {}

for name, cov in covariance_methods.items():

    cov_array = cov.to_numpy()

    # Recover correlation matrix
    vol = np.sqrt(np.diag(cov_array))

    corr_array = cov_array / np.outer(vol, vol)

    # Extract unique pairwise correlations
    upper_triangle = corr_array[
        np.triu_indices_from(corr_array, k=1)
    ]

    correlation_comparison[name] = {
        "Average Correlation": upper_triangle.mean(),
        "Correlation Dispersion": upper_triangle.std()
    }

comparison_df = pd.DataFrame(
    correlation_comparison
).T

print("\nCorrelation structure comparison")
print(comparison_df.round(4))

# ============================================================
# COVARIANCE MATRIX HEATMAPS
# ============================================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(22, 7)
)

for ax, (name, cov) in zip(
    axes,
    covariance_methods.items()
):

    sns.heatmap(
        cov,
        cmap="RdBu_r",
        center=0,
        square=True,
        xticklabels=True,
        yticklabels=True,
        ax=ax,
        cbar=False
    )

    ax.set_title(name)
    ax.tick_params(axis="x", rotation=90)
    ax.tick_params(axis="y", rotation=0)

fig.suptitle(
    "Covariance Matrix Comparison",
    fontsize=16,
    y=1.02
)

plt.tight_layout()
plt.show()
