# ============================================================
# RMT EIGENVALUE SPECTRUM
# ============================================================

fig, ax = plt.subplots(figsize=(11, 6))

components = np.arange(1, N + 1)

ax.bar(
    components,
    eigenvalues,
    alpha=0.65,
    label="Sample eigenvalues"
)

ax.plot(
    components,
    filtered_eigenvalues,
    marker="o",
    linewidth=2,
    label="Filtered eigenvalues"
)

ax.axhline(
    lambda_max,
    linestyle="--",
    linewidth=2,
    label="Marchenko-Pastur upper bound"
)

ax.set_title("RMT-Based Correlation Filtering")
ax.set_xlabel("Principal component")
ax.set_ylabel("Eigenvalue")

ax.legend()
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.show()
