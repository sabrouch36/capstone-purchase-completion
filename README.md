# Predicting Online Purchase Completion Using Machine Learning

An e-commerce analytics capstone by **Sabri Hamdaoui**, M.S. Data Analytics, Northwest Missouri State University.

This project examines how shopping-session characteristics relate to purchase completion. It uses Python to prepare public session data, explore conversion patterns, and develop a reproducible foundation for classification.

**Current status:** Data collection, cleaning, fixed grouped partitioning, and training-only exploratory data analysis (EDA) are complete. Predictive modeling and the Tableau dashboard are planned. No model performance has been measured yet.

## Research question

Which browsing and session characteristics are associated with purchase completion, and how accurately can classification models distinguish sessions with and without a purchase?

## Dataset and preparation

- **Source:** [Online Shoppers Purchasing Intention Dataset, UCI](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset).
- **Original data:** 12,330 sessions, 17 potential predictors, and the binary `Revenue` outcome.
- **Outcome:** `Revenue = 1` means a purchase occurred; `0` means no purchase. It is not a dollar amount.
- **Prepared CSV:** 12,330 rows and 17 columns: 16 retained predictors plus `Revenue`, before categorical encoding.
- **Quality checks:** No missing cells, negative or infinite numeric values, or values outside the expected 0–1 constraints for the checked rate/proximity fields were found. Valid zeros were retained.
- **Repeated rows:** 125 additional exact full-row copies were found beyond first occurrences. All rows were retained because identical summaries do not establish erroneous duplication.
- **Transformations:** `PageValues` was excluded as a precaution against possible outcome leakage. `Revenue` and `Weekend` were converted to binary integers.
- **Categorical codes:** Operating system, browser, region, and traffic-source codes are nominal labels, not ordered measurements.

The original CSV is preserved. No missing-value imputation, outlier deletion, capping, resampling, categorical encoding, or learned scaling has been applied.

## Fixed partitions and evaluation integrity

Identical profiles of all 16 retained predictors are grouped together, excluding `Revenue` from group construction. The saved partition was created with scikit-learn 1.8.0 `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`: fold 0 is test, fold 1 is validation, and folds 2–4 are training.

| Partition | Sessions | Purpose |
| --- | ---: | --- |
| Training | 7,398 | Detailed EDA and future model development |
| Validation | 2,466 | Future model and threshold choices |
| Test | 2,466 | Future final evaluation |

`output/partition_manifest.csv` is the authoritative assignment. Keep it unchanged; do not regenerate a split after inspecting results. `source_row` identifies the original 1-based CSV row position. Group and partition identifiers are metadata, not predictors.

The EDA script checks the cleaned data against preparation reconstructed from the raw CSV, verifies row order and saved group assignments, and checks that no predictor-profile group crosses partitions. All detailed results below use **training data only**. Learned preprocessing will be fitted within training data, using group-aware internal cross-validation where appropriate.

## EDA findings

### Purchase outcomes and browsing

Training data contain 6,254 nonpurchase sessions (84.54%) and 1,144 purchase sessions (15.46%). The outcome is imbalanced.

![Purchase outcomes in the training subset](output/charts/01_purchase_outcomes.png)

Product-page counts and durations are right-skewed. Product-page count has mean 32.13 and median 18; product-page duration has mean 1,204.20 and median 606.67. Duration values are reported as recorded, without assigning an undocumented time unit. Logarithmic histogram views change visualization only.

| Training outcome | Median product-page count | Median product-page duration |
| --- | ---: | ---: |
| No purchase | 16 | 522.27 |
| Purchase | 29 | 1,123.47 |

These are descriptive associations, not evidence that more browsing causes a purchase.

### Visitor categories

| Visitor type | Sessions | Purchases | Purchase rate within category |
| --- | ---: | ---: | ---: |
| New visitor | 1,020 | 242 | 23.73% |
| Returning visitor | 6,323 | 893 | 14.12% |
| Other | 55 | 9 | 16.36% |

New visitors have the highest observed rate, while returning visitors account for the most purchases. The small `Other` category requires cautious interpretation.

### Correlations

The selected-variable Spearman analysis found a strong positive association between product-page count and duration (0.882), a negative association between page count and `ExitRates` (-0.519), and a positive association between `BounceRates` and `ExitRates` (0.589). Nominal codes were excluded.

![Spearman correlations in training data](output/charts/05_spearman_correlations.png)

### Potential outliers and a candidate feature

The 1.5 × IQR rule flagged 611 sessions (8.26%) for product-page count and 561 (7.58%) for duration. Upper boundaries were 84.50 and 3,450.63, respectively. Flagged sets may overlap. All 7,398 training sessions were retained; statistical flags do not by themselves establish errors.

`AvgProductPageDuration` divides product-page duration by page count when the count is positive. It has 7,374 valid training values and 24 undefined values for zero-count sessions. Its median is 27.51 for nonpurchase sessions and 35.53 for purchase sessions. The candidate values are saved separately; predictive benefit has not been tested. These undefined engineered values are distinct from the source data's zero missing cells.

## Files

- `clean_data.py` — audits and prepares the analytical data and grouping metadata.
- `eda_step_by_step.py` — validates the saved partition and reproduces training EDA, charts, outlier flags, and the candidate feature.
- `raw/online_shoppers_intention.csv` — original UCI CSV.
- `output/online_shoppers_cleaned.csv` — prepared analytical data.
- `output/split_groups.csv` — grouping metadata from cleaning.
- `output/partition_manifest.csv` — fixed training, validation, and test assignments.
- `output/charts/` — five EDA figures.
- `output/` — descriptive statistics, category rates, correlations, flags, and candidate-feature summaries.
- `retrieval_record.json` — original retrieval provenance.

The local virtual environment is excluded from version control.

## Run locally on Windows

The analysis was reproduced in VS Code using Python 3.14.4, pandas 3.1.1, NumPy 2.5.4, scikit-learn 1.8.0, Matplotlib 3.11.2, and seaborn 0.13.2.

Open PowerShell in the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe clean_data.py
.\.venv\Scripts\python.exe eda_step_by_step.py
```

Keep the committed `output/partition_manifest.csv` in place when running EDA. Running the scripts writes the documented analysis outputs. CSV summaries and PNG figures are saved under `output/` and `output/charts/`. If the final figure opens in a window, close it to return to the terminal.

## Limitations and next steps

The dataset was published in 2018. Its exact observation year and United States-only representativeness are not established. Completed-session summaries do not by themselves validate early-session prediction or chronological evaluation. Other aggregates still require review for availability at the intended prediction point. Observed patterns do not demonstrate causal effects or business gains.

Planned work is to compare a majority-class reference, Logistic Regression, and Random Forest. Evaluation will include purchase-class precision, recall, F1, ROC-AUC, average precision, and confusion matrices, with accuracy interpreted alongside class imbalance. Feature selection, preprocessing, and tuning remain future work. A Tableau dashboard is planned after analysis and modeling.

## Data attribution and references

Sakar, C., & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository. [https://doi.org/10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q).

The source data are distributed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The analytical copy excludes `PageValues` and converts two Boolean fields; the original source CSV is preserved.

- [NIST: What is EDA?](https://www.itl.nist.gov/div898/handbook/eda/section1/eda11.htm)
- [NIST: Box Plot and IQR fences](https://www.itl.nist.gov/div898/handbook/eda/section3/boxplot.htm)
- [scikit-learn: Cross-validation and grouped evaluation](https://scikit-learn.org/stable/modules/cross_validation.html)
