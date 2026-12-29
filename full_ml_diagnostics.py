# ============================================================
# 7. FULL ML VALIDATION DIAGNOSTICS
# ============================================================

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.base import clone

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    roc_auc_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    brier_score_loss,
    log_loss,
    matthews_corrcoef
)

from sklearn.calibration import calibration_curve


# ------------------------------------------------------------
# 7.1 SELECT BEST VALIDATION MODEL
# ------------------------------------------------------------

best_result = results_df.iloc[0]

BEST_FEATURES = best_result["Features"]
BEST_MODEL = best_result["Model"]

X_fit_best, X_val_best = datasets[BEST_FEATURES]

best_estimator = clone(models[BEST_MODEL])

best_estimator.fit(
    X_fit_best,
    y_fit
)

y_prob = best_estimator.predict_proba(X_val_best)[:, 1]

THRESHOLD = 0.50

y_pred = (y_prob >= THRESHOLD).astype(int)

y_true = y_val.to_numpy()

print("\nFULL ML VALIDATION DIAGNOSTICS")
print("=" * 75)

print("Best features:", BEST_FEATURES)
print("Best model:", BEST_MODEL)
print("Classification threshold:", THRESHOLD)
print("Validation observations:", len(y_true))
print("Actual positive rate:", f"{y_true.mean():.4%}")
print("Predicted positive rate:", f"{y_pred.mean():.4%}")


# ------------------------------------------------------------
# 7.2 CLASSIFICATION REPORT
# ------------------------------------------------------------

print("\nCLASSIFICATION REPORT")
print("=" * 75)

print(
    classification_report(
        y_true,
        y_pred,
        target_names=["Normal Market", "VIX Shock"],
        digits=4,
        zero_division=0
    )
)


# ------------------------------------------------------------
# 7.3 VALIDATION METRICS
# ------------------------------------------------------------

diagnostics = {
    "Accuracy": accuracy_score(y_true, y_pred),

    "ROC-AUC": roc_auc_score(y_true, y_prob),

    "PR-AUC": average_precision_score(y_true, y_prob),

    "Balanced Accuracy": balanced_accuracy_score(
        y_true, y_pred
    ),

    "Precision": precision_score(
        y_true, y_pred, zero_division=0
    ),

    "Recall": recall_score(
        y_true, y_pred, zero_division=0
    ),

    "F1 Score": f1_score(
        y_true, y_pred, zero_division=0
    ),

    "MCC": matthews_corrcoef(y_true, y_pred),

    "Brier Score": brier_score_loss(y_true, y_prob),

    "Log Loss": log_loss(y_true, y_prob),

    "Actual Positive Rate": y_true.mean(),

    "Predicted Positive Rate": y_pred.mean()
}

diagnostics_df = pd.DataFrame(
    diagnostics.items(),
    columns=["Metric", "Value"]
)

print("\nVALIDATION DIAGNOSTICS")
print("=" * 75)

print(diagnostics_df.round(4).to_string(index=False))


# ------------------------------------------------------------
# 7.4 NORMALIZED CONFUSION MATRIX
# ------------------------------------------------------------

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

cm_normalized = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1],
    normalize="true"
)

plt.figure(figsize=(8, 6))

ax = sns.heatmap(
    cm_normalized,
    annot=True,
    fmt=".1%",
    cmap="Blues",
    vmin=0,
    vmax=1,
    linewidths=2,
    linecolor="black",
    square=True,
    cbar=True,
    xticklabels=["Normal Market", "VIX Shock"],
    yticklabels=["Normal Market", "VIX Shock"],
    annot_kws={"size": 14, "weight": "bold"}
)

ax.set_xlabel("Predicted Class", fontsize=12)
ax.set_ylabel("Actual Class", fontsize=12)

ax.set_title(
    f"Normalized Confusion Matrix — {BEST_MODEL}\n"
    f"{BEST_FEATURES}",
    fontsize=14,
    fontweight="bold",
    pad=15
)

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 7.5 ROC CURVE
# ------------------------------------------------------------

fpr, tpr, roc_thresholds = roc_curve(
    y_true,
    y_prob
)

roc_auc = roc_auc_score(
    y_true,
    y_prob
)

fig, ax = plt.subplots(figsize=(8, 6))

ax.plot(
    fpr,
    tpr,
    color="#3498DB",
    linewidth=2.5,
    label=f"ROC-AUC = {roc_auc:.4f}"
)

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    linewidth=1.5,
    label="Random Classifier"
)

ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")

ax.set_title(
    "ROC Curve — VIX Shock Prediction",
    fontsize=14,
    fontweight="bold"
)

ax.legend(loc="lower right")
ax.grid(alpha=0.25)

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 7.6 PRECISION-RECALL CURVE
# ------------------------------------------------------------

precision_curve, recall_curve, pr_thresholds = (
    precision_recall_curve(y_true, y_prob)
)

pr_auc = average_precision_score(
    y_true,
    y_prob
)

fig, ax = plt.subplots(figsize=(8, 6))

ax.plot(
    recall_curve,
    precision_curve,
    color="#E67E22",
    linewidth=2.5,
    label=f"Average Precision = {pr_auc:.4f}"
)

ax.axhline(
    y=y_true.mean(),
    color="gray",
    linestyle="--",
    label="Positive Class Baseline"
)

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")

ax.set_title(
    "Precision-Recall Curve — VIX Shock Prediction",
    fontsize=14,
    fontweight="bold"
)

ax.legend(loc="best")
ax.grid(alpha=0.25)

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 7.7 PREDICTED PROBABILITY DISTRIBUTION
# ------------------------------------------------------------

prob_df = pd.DataFrame({
    "Actual Class": y_true,
    "Predicted Probability": y_prob
})

fig, ax = plt.subplots(figsize=(9, 6))

ax.hist(
    prob_df.loc[
        prob_df["Actual Class"] == 0,
        "Predicted Probability"
    ],
    bins=30,
    alpha=0.65,
    color="#3498DB",
    label="Normal Market"
)

ax.hist(
    prob_df.loc[
        prob_df["Actual Class"] == 1,
        "Predicted Probability"
    ],
    bins=30,
    alpha=0.65,
    color="#E74C3C",
    label="VIX Shock"
)

ax.axvline(
    THRESHOLD,
    color="black",
    linestyle="--",
    linewidth=2,
    label=f"Decision Threshold = {THRESHOLD}"
)

ax.set_xlabel("Predicted Shock Probability")
ax.set_ylabel("Frequency")

ax.set_title(
    "Predicted Probability Distribution by Actual Class",
    fontsize=14,
    fontweight="bold"
)

ax.legend()
ax.grid(alpha=0.2)

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 7.8 CLASSIFICATION THRESHOLD ANALYSIS
# ------------------------------------------------------------

thresholds = np.arange(
    0.05,
    0.96,
    0.01
)

threshold_results = []

for threshold in thresholds:

    pred_threshold = (
        y_prob >= threshold
    ).astype(int)

    threshold_results.append({

        "Threshold": threshold,

        "Precision": precision_score(
            y_true,
            pred_threshold,
            zero_division=0
        ),

        "Recall": recall_score(
            y_true,
            pred_threshold,
            zero_division=0
        ),

        "F1": f1_score(
            y_true,
            pred_threshold,
            zero_division=0
        ),

        "Balanced Accuracy": balanced_accuracy_score(
            y_true,
            pred_threshold
        ),

        "Predicted Positive Rate": pred_threshold.mean()
    })


threshold_df = pd.DataFrame(
    threshold_results
)

print("\nTHRESHOLD ANALYSIS")
print("=" * 75)

print(
    threshold_df.iloc[
        threshold_df["F1"].nlargest(10).index
    ].round(4).to_string(index=False)
)


fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    threshold_df["Threshold"],
    threshold_df["Precision"],
    label="Precision",
    linewidth=2
)

ax.plot(
    threshold_df["Threshold"],
    threshold_df["Recall"],
    label="Recall",
    linewidth=2
)

ax.plot(
    threshold_df["Threshold"],
    threshold_df["F1"],
    label="F1 Score",
    linewidth=2.5
)

ax.plot(
    threshold_df["Threshold"],
    threshold_df["Balanced Accuracy"],
    label="Balanced Accuracy",
    linewidth=2
)

ax.axvline(
    THRESHOLD,
    color="black",
    linestyle="--",
    label="Current Threshold"
)

ax.set_xlabel("Classification Threshold")
ax.set_ylabel("Score")

ax.set_title(
    "Classification Metrics vs Probability Threshold",
    fontsize=14,
    fontweight="bold"
)

ax.legend()
ax.grid(alpha=0.25)

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 7.9 PROBABILITY CALIBRATION
# ------------------------------------------------------------

fraction_positive, mean_probability = calibration_curve(
    y_true,
    y_prob,
    n_bins=10,
    strategy="quantile"
)

fig, ax = plt.subplots(figsize=(8, 6))

ax.plot(
    mean_probability,
    fraction_positive,
    marker="o",
    color="#8E44AD",
    linewidth=2.5,
    label="Model Calibration"
)

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Perfect Calibration"
)

ax.set_xlabel("Mean Predicted Probability")
ax.set_ylabel("Observed Positive Frequency")

ax.set_title(
    "Probability Calibration — VIX Shock Model",
    fontsize=14,
    fontweight="bold"
)

ax.legend()
ax.grid(alpha=0.25)

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 7.10 VALIDATION PREDICTIONS OVER TIME
# ------------------------------------------------------------

prediction_df = pd.DataFrame(
    {
        "Actual": y_true,
        "Predicted": y_pred,
        "Shock Probability": y_prob
    },
    index=y_val.index
)

fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(
    prediction_df.index,
    prediction_df["Shock Probability"],
    color="#3498DB",
    linewidth=1.5,
    label="Predicted Shock Probability"
)

ax.axhline(
    THRESHOLD,
    color="black",
    linestyle="--",
    label="Classification Threshold"
)

actual_shocks = prediction_df[
    prediction_df["Actual"] == 1
]

predicted_shocks = prediction_df[
    prediction_df["Predicted"] == 1
]

ax.scatter(
    actual_shocks.index,
    actual_shocks["Shock Probability"],
    color="#E74C3C",
    s=25,
    label="Actual Shock"
)

ax.scatter(
    predicted_shocks.index,
    predicted_shocks["Shock Probability"],
    color="#2ECC71",
    s=20,
    marker="x",
    label="Predicted Shock"
)

ax.set_xlabel("Date")
ax.set_ylabel("Shock Probability")

ax.set_title(
    "VIX Shock Predictions — Chronological Validation Period",
    fontsize=14,
    fontweight="bold"
)

ax.legend()
ax.grid(alpha=0.2)

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 7.11 VALIDATION ERROR ANALYSIS
# ------------------------------------------------------------

prediction_df["Error Type"] = "Correct"

prediction_df.loc[
    (prediction_df["Actual"] == 1) &
    (prediction_df["Predicted"] == 0),
    "Error Type"
] = "False Negative"

prediction_df.loc[
    (prediction_df["Actual"] == 0) &
    (prediction_df["Predicted"] == 1),
    "Error Type"
] = "False Positive"


error_counts = prediction_df[
    "Error Type"
].value_counts()

print("\nVALIDATION ERROR ANALYSIS")
print("=" * 75)

print(error_counts.to_string())

print("\nFALSE NEGATIVE SHOCK EVENTS")

print(
    prediction_df[
        prediction_df["Error Type"] == "False Negative"
    ].head(20).to_string()
)

print("\nFALSE POSITIVE SHOCK EVENTS")

print(
    prediction_df[
        prediction_df["Error Type"] == "False Positive"
    ].head(20).to_string()
)


# ------------------------------------------------------------
# 7.12 FEATURE IMPORTANCE
# ------------------------------------------------------------

if hasattr(best_estimator, "feature_importances_"):

    importance_df = pd.DataFrame({

        "Feature": X_fit_best.columns,

        "Importance": best_estimator.feature_importances_

    })

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    ).reset_index(drop=True)

    print("\nFEATURE IMPORTANCE")
    print("=" * 75)

    print(
        importance_df.head(30).round(5).to_string(index=False)
    )

    top_features = importance_df.head(25).sort_values(
        "Importance",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(10, 9))

    ax.barh(
        top_features["Feature"],
        top_features["Importance"],
        color="#3498DB",
        alpha=0.85
    )

    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")

    ax.set_title(
        f"Top 25 Feature Importance — {BEST_MODEL}\n"
        f"{BEST_FEATURES}",
        fontsize=13,
        fontweight="bold"
    )

    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------
# 7.13 PCA EXPLAINED VARIANCE
# ------------------------------------------------------------

if BEST_FEATURES in ["PCA Components", "Hybrid Features"]:

    explained = pca.explained_variance_ratio_

    component_names = [
        f"PC{i+1}" for i in range(len(explained))
    ]

    fig, ax1 = plt.subplots(figsize=(12, 6))

    ax1.bar(
        component_names,
        explained * 100,
        color="#3498DB",
        alpha=0.85,
        label="Individual Variance"
    )

    ax1.set_xlabel("Principal Components")
    ax1.set_ylabel("Explained Variance (%)")

    ax2 = ax1.twinx()

    ax2.plot(
        component_names,
        np.cumsum(explained) * 100,
        color="#E74C3C",
        marker="o",
        linewidth=2.5,
        label="Cumulative Variance"
    )

    ax2.set_ylabel("Cumulative Variance (%)")
    ax2.set_ylim(0, 105)

    ax1.set_title(
        "PCA Explained Variance Diagnostics",
        fontsize=14,
        fontweight="bold"
    )

    ax1.grid(axis="y", alpha=0.25)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper left"
    )

    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------
# 7.14 SAVE VALIDATION DIAGNOSTICS
# ------------------------------------------------------------

prediction_df.to_csv(
    "ml_validation_predictions.csv"
)

threshold_df.to_csv(
    "ml_threshold_diagnostics.csv",
    index=False
)

diagnostics_df.to_csv(
    "ml_validation_metrics.csv",
    index=False
)

print("\nDIAGNOSTIC FILES SAVED")
print("=" * 75)

print("ml_validation_predictions.csv")
print("ml_threshold_diagnostics.csv")
print("ml_validation_metrics.csv")
