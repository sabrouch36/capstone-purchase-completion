from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Read the saved test results; the first column contains row labels.
matrix = pd.read_csv(
    "output/test_confusion_matrix.csv",
    index_col=0,
)

chart_dir = Path("output/charts")
chart_dir.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(8, 6))

sns.heatmap(
    matrix,
    annot=True,
    fmt="d",
    cmap="Blues",
    cbar=False,
    linewidths=1,
    xticklabels=["No purchase", "Purchase"],
    yticklabels=["No purchase", "Purchase"],
    ax=ax,
)

ax.set_title(
    "Balanced Logistic Regression\n"
    "Test Confusion Matrix (2,466 Sessions)"
)
ax.set_xlabel("Predicted outcome")
ax.set_ylabel("Actual outcome")
ax.tick_params(axis="y", rotation=0)

fig.tight_layout()

chart_path = chart_dir / "06_test_confusion_matrix.png"
fig.savefig(chart_path, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Chart saved: {chart_path}")
# Compare final test performance.
results = pd.read_csv("output/test_metrics.csv")

model_names = [
    "Majority baseline",
    "Logistic regression balanced",
]

metric_names = ["accuracy", "precision", "recall", "f1"]

scores = (
    results.set_index("model")
    .loc[model_names, metric_names]
    .T
)

scores.index = ["Accuracy", "Precision", "Recall", "F1"]
scores.columns = [
    "Majority baseline",
    "Balanced logistic regression",
]

ax = scores.plot.bar(
    figsize=(10, 6),
    color=["#9CA3AF", "#2563EB"],
    rot=0,
    width=0.75,
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", padding=3, fontsize=9)

ax.set_title("Model Performance on the Test Set (2,466 Sessions)")
ax.set_xlabel("")
ax.set_ylabel("Score")
ax.set_ylim(0, 1)
ax.legend(loc="upper right")
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

fig = ax.get_figure()
fig.tight_layout()

chart_path = chart_dir / "07_test_model_comparison.png"
fig.savefig(chart_path, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Chart saved: {chart_path}")