from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent

# Load the original data, cleaned data, and saved partitions.
raw = pd.read_csv(ROOT / "raw/online_shoppers_intention.csv")
df = pd.read_csv(ROOT / "output/online_shoppers_cleaned.csv")
manifest = pd.read_csv(ROOT / "output/partition_manifest.csv")

# Verify that cleaning preserved the original row order.
expected = raw.drop(columns="PageValues").copy()
expected[["Revenue", "Weekend"]] = expected[
    ["Revenue", "Weekend"]
].astype("int8")

pd.testing.assert_frame_equal(
    df,
    expected,
    check_dtype=False,
    check_exact=False,
    rtol=1e-12,
    atol=1e-12,
)

assert len(df) == len(manifest) == 12330
assert manifest["source_row"].tolist() == list(range(1, len(df) + 1))

# Verify predictor groups and their separation across partitions.
features = df.drop(columns="Revenue")
groups = features.groupby(
    list(features.columns), sort=False, dropna=False
).ngroup()

assert groups.tolist() == manifest["feature_group"].tolist()
assert manifest.groupby("feature_group")["partition"].nunique().max() == 1

# Use only the saved training rows for detailed exploration.
train = df.loc[manifest["partition"].eq("train")].copy()

print("Data and partitions verified.")
print("Training shape:", train.shape)
print("\nTraining purchase outcomes:")
print(train["Revenue"].value_counts().sort_index())
print(f"\nTraining purchase rate: {train['Revenue'].mean():.2%}")

import matplotlib.pyplot as plt

charts_dir = ROOT / "output/charts"
charts_dir.mkdir(parents=True, exist_ok=True)

counts = train["Revenue"].value_counts().reindex([0, 1])

fig, ax = plt.subplots(figsize=(7, 5))

bars = ax.bar(
    ["No purchase", "Purchase"],
    counts,
    color=["#52677D", "#0D8A83"],
    width=0.55,
)

for bar, count in zip(bars, counts):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        count + 100,
        f"{count:,} ({count / len(train):.2%})",
        ha="center",
    )

ax.set_title("Purchase outcomes — training data")
ax.set_ylabel("Number of sessions")
ax.set_ylim(0, counts.max() * 1.2)

fig.tight_layout()

chart_path = charts_dir / "01_purchase_outcomes.png"
fig.savefig(chart_path, dpi=160, bbox_inches="tight")
print(f"\nChart saved: {chart_path}")

plt.close(fig)

import numpy as np

columns = ["ProductRelated", "ProductRelated_Duration"]

# Summarize the two variables using training data only.
summary = train[columns].describe()
print("\nProduct browsing statistics:")
print(summary.round(2))

summary.to_csv(ROOT / "output/training_product_statistics.csv")

# Compare original distributions with logarithmic views.
fig, axes = plt.subplots(2, 2, figsize=(11, 7))

labels = [
    "Product pages visited",
    "Total product-page duration",
]

for j, (column, label) in enumerate(zip(columns, labels)):
    values = train[column]

    axes[0, j].hist(
        values, bins=45, color="#52677D", edgecolor="white"
    )
    axes[0, j].set_xlabel(label)

    axes[1, j].hist(
        np.log1p(values), bins=45,
        color="#0D8A83", edgecolor="white"
    )
    axes[1, j].set_xlabel(f"log(1 + {label})")

    for row in range(2):
        axes[row, j].set_ylabel("Number of sessions")

fig.suptitle("Product browsing distributions — training data")
fig.tight_layout()

chart_path = charts_dir / "02_product_distributions.png"
fig.savefig(chart_path, dpi=160, bbox_inches="tight")
print(f"\nChart saved: {chart_path}")

plt.close(fig)
# Compare medians by purchase outcome.
medians = train.groupby("Revenue")[columns].median()

print("\nMedian browsing values by purchase outcome:")
print(medians.round(2))

medians.to_csv(ROOT / "output/training_medians_by_outcome.csv")

# Visualize the distributions for both outcome groups.
fig, axes = plt.subplots(1, 2, figsize=(11, 5))

for ax, column, label in zip(axes, columns, labels):
    no_purchase = train.loc[train["Revenue"].eq(0), column]
    purchase = train.loc[train["Revenue"].eq(1), column]

    ax.boxplot(
        [no_purchase, purchase],
        tick_labels=["No purchase", "Purchase"],
        showfliers=True,
        flierprops={"markersize": 2, "alpha": 0.3},
    )

    ax.set_yscale("symlog", linthresh=1)
    ax.set_title(label)
    ax.set_ylabel(f"{label} (symlog scale)")

fig.suptitle("Browsing by purchase outcome — training data")
fig.tight_layout()

chart_path = charts_dir / "03_browsing_by_outcome.png"
fig.savefig(chart_path, dpi=160, bbox_inches="tight")
print(f"\nChart saved: {chart_path}")

plt.close(fig)
# Calculate purchase rates within each visitor category.
visitors = train.groupby("VisitorType")["Revenue"].agg(
    sessions="size",
    purchases="sum",
    purchase_rate="mean",
)

visitors["purchase_pct"] = visitors["purchase_rate"] * 100

visitors = visitors.reindex(
    ["New_Visitor", "Returning_Visitor", "Other"]
)

print("\nPurchase rates by visitor type:")
print(visitors[["sessions", "purchases", "purchase_pct"]].round(2))

visitors.to_csv(ROOT / "output/training_visitor_purchase_rates.csv")

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    ["New visitor", "Returning visitor", "Other"],
    visitors["purchase_pct"],
    color=["#0D8A83", "#52677D", "#A1AAB4"],
    width=0.55,
)

for bar, (_, row) in zip(bars, visitors.iterrows()):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.5,
        f"{row['purchase_pct']:.2f}%\nn = {int(row['sessions']):,}",
        ha="center",
    )

ax.set_ylabel("Sessions with a purchase (%)")
ax.set_title("Purchase rate by visitor type — training data")
ax.set_ylim(0, visitors["purchase_pct"].max() + 7)

fig.tight_layout()

chart_path = charts_dir / "04_visitor_purchase_rates.png"
fig.savefig(chart_path, dpi=160, bbox_inches="tight")
print(f"\nChart saved: {chart_path}")

plt.close(fig)
import seaborn as sns

# Use quantitative variables only.
correlation_columns = [
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
]

correlations = train[correlation_columns].corr(method="spearman")

print("\nSpearman correlations — training data:")
print(correlations.round(3))

correlations.to_csv(
    ROOT / "output/training_spearman_correlations.csv"
)

correlation_labels = [
    "Product pages",
    "Product duration",
    "Bounce rate",
    "Exit rate",
]

fig, ax = plt.subplots(figsize=(8, 6))

sns.heatmap(
    correlations,
    annot=True,
    fmt=".2f",
    cmap="BrBG",
    vmin=-1,
    vmax=1,
    center=0,
    square=True,
    xticklabels=correlation_labels,
    yticklabels=correlation_labels,
    cbar_kws={"label": "Spearman correlation"},
    ax=ax,
)

ax.set_title("Browsing correlations — training data")
ax.tick_params(axis="x", labelrotation=30)
ax.tick_params(axis="y", labelrotation=0)

fig.tight_layout()

chart_path = charts_dir / "05_spearman_correlations.png"
fig.savefig(chart_path, dpi=160, bbox_inches="tight")
print(f"\nChart saved: {chart_path}")

plt.close(fig)
# Flag potential outliers using training data only.
outlier_results = []
outlier_flags = pd.DataFrame({
    "source_row": train.index + 1
})

for column in columns:
    values = train[column]

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    flagged = (values < lower) | (values > upper)

    outlier_flags[f"{column}_flag"] = flagged.to_numpy()

    outlier_results.append({
        "variable": column,
        "lower_bound": lower,
        "upper_bound": upper,
        "flagged_sessions": int(flagged.sum()),
        "flagged_pct": flagged.mean() * 100,
    })

outlier_summary = pd.DataFrame(outlier_results)

print("\nPotential outliers — IQR rule:")
print(outlier_summary.round(2).to_string(index=False))
print("\nTraining rows retained:", len(train))

outlier_summary.to_csv(
    ROOT / "output/training_outlier_summary.csv",
    index=False,
)

outlier_flags.to_csv(
    ROOT / "output/training_outlier_flags.csv",
    index=False,
)
# Create a candidate feature on training data only.
train["AvgProductPageDuration"] = (
    train["ProductRelated_Duration"]
    / train["ProductRelated"].where(train["ProductRelated"] > 0)
)

valid_count = train["AvgProductPageDuration"].notna().sum()
undefined_count = train["AvgProductPageDuration"].isna().sum()

print("\nCandidate feature: AvgProductPageDuration")
print("Valid values:", valid_count)
print("Undefined values (zero product pages):", undefined_count)

feature_summary = train.groupby("Revenue")[
    "AvgProductPageDuration"
].agg(["count", "median", "mean"])

print("\nCandidate feature by purchase outcome:")
print(feature_summary.round(2))

feature_summary.to_csv(
    ROOT / "output/training_candidate_feature_summary.csv"
)

candidate_values = pd.DataFrame({
    "source_row": train.index + 1,
    "AvgProductPageDuration": train[
        "AvgProductPageDuration"
    ].to_numpy(),
})

candidate_values.to_csv(
    ROOT / "output/training_candidate_feature.csv",
    index=False,
)