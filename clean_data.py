from pathlib import Path

import pandas as pd

data_path = (
    Path(__file__).resolve().parent
    / "raw"
    / "online_shoppers_intention.csv"
)

df = pd.read_csv(data_path)

print("Number of records:", df.shape[0])
print("Number of attributes:", df.shape[1])

print("\nColumn data types:")
print(df.dtypes)

print("\nFirst five records:")
print(df.head())
print("\nMissing values by column:")
missing_counts = df.isna().sum()
print(missing_counts)

print("\nTotal missing cells:", missing_counts.sum())

print("\nBlank text values:")
for column in ["Month", "VisitorType"]:
    blank_count = (
        df[column]
        .astype("string")
        .str.strip()
        .eq("")
        .sum()
    )
    print(f"{column}: {blank_count}")
    print("\nDuplicate records beyond the first occurrence:")
print(df.duplicated().sum())

duplicate_mask = df.duplicated(keep=False)

print("\nAll records belonging to duplicate groups:")
print(duplicate_mask.sum())

print("\nSample of repeated records:")
columns_to_show = [
    "ProductRelated",
    "ProductRelated_Duration",
    "Month",
    "VisitorType",
    "Revenue",
]

print(
    df.loc[duplicate_mask, columns_to_show]
    .head(10)
    .to_string(index=False)
)

numeric_data = df.select_dtypes(include="number")

print("\nNegative values by column:")
print((numeric_data < 0).sum())

print("\nInfinite numeric values:")
infinite_count = numeric_data.isin(
    [float("inf"), float("-inf")]
).sum().sum()
print(infinite_count)

print("\nValues outside the allowed range:")
for column in ["BounceRates", "ExitRates", "SpecialDay"]:
    invalid_count = (~df[column].between(0, 1)).sum()
    print(f"{column} outside [0, 1]: {invalid_count}")

print("\nMinimum and maximum values:")
print(numeric_data.agg(["min", "max"]).T.to_string())

print("\nExtra spaces in text values:")
for column in ["Month", "VisitorType"]:
    text_values = df[column].astype("string")
    extra_spaces = (
        text_values != text_values.str.strip()
    ).sum()
    print(f"{column}: {extra_spaces}")

print("\nObserved categories:")
categorical_columns = [
    "Month",
    "VisitorType",
    "Weekend",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
]

for column in categorical_columns:
    print(f"{column}: {sorted(df[column].unique().tolist())}")

print("\nPurchase outcome counts:")
print(df["Revenue"].value_counts(dropna=False))

# Prepare the analytical dataset without changing the raw file.
cleaned = df.drop(columns=["PageValues"]).copy()

for column in ["Weekend", "Revenue"]:
    cleaned[column] = cleaned[column].astype("int8")

# Group identical predictor profiles, regardless of their outcome.
feature_columns = [
    column for column in cleaned.columns
    if column != "Revenue"
]

split_groups = pd.DataFrame({
    "source_row": df.index + 1,
    "feature_group": cleaned.groupby(
        feature_columns,
        sort=False,
        dropna=False,
    ).ngroup(),
})

# Save the dataset and separate grouping metadata.
output_dir = data_path.parent.parent / "output"
output_dir.mkdir(exist_ok=True)

cleaned_path = output_dir / "online_shoppers_cleaned.csv"
groups_path = output_dir / "split_groups.csv"

cleaned.to_csv(cleaned_path, index=False)
split_groups.to_csv(groups_path, index=False)

# Read the files back and verify their contents.
saved = pd.read_csv(cleaned_path)
saved_groups = pd.read_csv(groups_path)

pd.testing.assert_frame_equal(
    cleaned,
    saved,
    check_dtype=False,
    check_exact=False,
    rtol=1e-12,
    atol=1e-12,
)

pd.testing.assert_frame_equal(split_groups, saved_groups)

print("\nFinal dataset shape:", cleaned.shape)
print("Independent variables:", len(feature_columns))
print("Missing cells:", cleaned.isna().sum().sum())
print("\nFinal outcome counts:")
print(cleaned["Revenue"].value_counts())
print("\nBoth saved files passed verification.")