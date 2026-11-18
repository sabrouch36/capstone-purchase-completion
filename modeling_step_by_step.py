from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"

data = pd.read_csv(OUTPUT / "online_shoppers_cleaned.csv")
manifest = pd.read_csv(OUTPUT / "partition_manifest.csv")

# Verify alignment and preserve the existing split.
assert data.shape == (12330, 17), "Unexpected data shape."
assert len(manifest) == len(data), "Manifest length mismatch."
assert np.array_equal(
    manifest["source_row"].to_numpy(), np.arange(1, len(data) + 1)
), "Unexpected source_row order."
assert manifest["partition"].value_counts().to_dict() == {
    "train": 7398,
    "validation": 2466,
    "test": 2466,
}, "Unexpected partition counts."
assert not data.isna().any().any(), "Missing values found."
assert set(data["Revenue"].unique()) == {0, 1}
assert "PageValues" not in data.columns

X = data.drop(columns="Revenue")
y = data["Revenue"].astype(int)

# Verify that identical predictor profiles never cross partitions.
profiles = X.groupby(
    list(X.columns), dropna=False, sort=False
).ngroup()

profile_check = pd.DataFrame({
    "profile": profiles,
    "partition": manifest["partition"],
})
assert (
    profile_check.groupby("profile")["partition"].nunique().max() == 1
), "Identical predictor profiles cross partitions."

train_mask = manifest["partition"].eq("train")
validation_mask = manifest["partition"].eq("validation")

X_train = X.loc[train_mask]
y_train = y.loc[train_mask]
X_validation = X.loc[validation_mask]
y_validation = y.loc[validation_mask]

# Numeric codes for categories should not imply a ranking.
categorical_columns = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]
numeric_columns = [
    column for column in X.columns
    if column not in categorical_columns
]

preprocessor = ColumnTransformer([
    ("numeric", StandardScaler(), numeric_columns),
    (
        "categorical",
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        categorical_columns,
    ),
])

models = {
    "Majority baseline": DummyClassifier(strategy="most_frequent"),
    "Logistic regression": Pipeline([
        ("preprocessing", preprocessor),
        (
            "classifier",
            LogisticRegression(
                C=1.0,
                solver="lbfgs",
                max_iter=2000,
                class_weight=None,
            ),
        ),
    ]),
}
models["Logistic regression balanced"] = Pipeline([
    ("preprocessing", clone(preprocessor)),
    (
        "classifier",
        LogisticRegression(
            C=1.0,
            solver="lbfgs",
        
            max_iter=2000,
            class_weight="balanced",
        ),
    ),
])
print("Data and partitions verified.")
print(f"Training rows: {len(X_train)}")
print(f"Validation rows: {len(X_validation)}")
print("Positive class: Revenue = 1 (purchase)")

results = []

for name, model in models.items():
    # All learned preprocessing is fitted on training data only.
    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)
    probabilities = model.predict_proba(X_validation)[:, 1]
    matrix = confusion_matrix(y_validation, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()

    results.append({
        "model": name,
        "accuracy": accuracy_score(y_validation, predictions),
        "precision": precision_score(
            y_validation, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_validation, predictions, zero_division=0
        ),
        "f1": f1_score(y_validation, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_validation, probabilities),
        "average_precision": average_precision_score(
            y_validation, probabilities
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    })

    print(f"\n{name} — validation confusion matrix")
    print("Rows = actual [0, 1]; columns = predicted [0, 1]")
    print(matrix)

metrics = pd.DataFrame(results)
metrics.to_csv(OUTPUT / "validation_metrics.csv", index=False)

print("\nVALIDATION RESULTS")
print(metrics.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print("\nSaved: output/validation_metrics.csv")
# Final evaluation: model chosen using validation results only.
selected_name = "Logistic regression balanced"

test_mask = manifest["partition"].eq("test")
X_test = X.loc[test_mask]
y_test = y.loc[test_mask]

test_results = []

for name in ["Majority baseline", selected_name]:
    model = models[name]  # Already fitted on training data only.

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()

    test_results.append({
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "average_precision": average_precision_score(
            y_test, probabilities
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    })

    print(f"\n{name} — FINAL TEST confusion matrix")
    print("Rows = actual [0, 1]; columns = predicted [0, 1]")
    print(matrix)

    if name == selected_name:
        pd.DataFrame(
            matrix,
            index=["Actual no purchase", "Actual purchase"],
            columns=["Predicted no purchase", "Predicted purchase"],
        ).to_csv(OUTPUT / "test_confusion_matrix.csv")

test_metrics = pd.DataFrame(test_results)
test_metrics.to_csv(OUTPUT / "test_metrics.csv", index=False)

print(f"\nFINAL TEST RESULTS — {len(X_test)} sessions")
print(
    test_metrics.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

# Save the selected fitted pipeline, including preprocessing.
from joblib import dump

model_directory = OUTPUT / "models"
model_directory.mkdir(exist_ok=True)

dump(
    models[selected_name],
    model_directory / "purchase_completion_logistic.joblib",
)

print("\nSaved final test metrics, confusion matrix, and fitted model.")