# Predicting Online Purchase Completion Using Machine Learning

An e-commerce analytics capstone by **Sabri Hamdaoui**, M.S. Data Analytics, Northwest Missouri State University.

This project examines how shopping-session characteristics relate to purchase completion using data preparation, exploratory analysis, classification, and interpretation of results.

**Current status:** Data preparation, fixed grouped partitioning, training-only EDA, predictive modeling, held-out evaluation, and visualization of test results are complete. The Tableau dashboard remains planned.

## Research question

Which browsing and session characteristics are associated with purchase completion, and how accurately can classification models distinguish sessions with and without a purchase?

## Dataset and preparation

- **Source:** [Online Shoppers Purchasing Intention Dataset, UCI](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset).
- **Original data:** 12,330 sessions, 17 potential predictors, and the binary `Revenue` outcome.
- **Target:** `Revenue = 1` indicates a purchase; `0` indicates no purchase. It is not a dollar amount.
- **Prepared data:** 12,330 rows and 17 columns: 16 predictors plus the target, before categorical encoding.
- **Quality checks:** No missing cells, negative or infinite numeric values, or violations of the checked rate/proximity constraints were found.
- **Repeated rows:** 125 additional exact full-row copies were identified. All were retained because identical summaries do not establish erroneous duplication.
- **Transformations:** `PageValues` was excluded as a precaution against possible outcome leakage. `Revenue` and `Weekend` were converted to binary integers.
- **Categorical codes:** Operating system, browser, region, and traffic-source codes are nominal labels.

The original CSV is preserved. Valid zeros and potential outliers were retained. No missing-value imputation, capping, row deletion, or resampling was applied. Learned encoding and scaling were subsequently fitted within the training partition for modeling.

## Fixed partitions and evaluation integrity

Identical profiles of all 16 retained predictors are grouped together, excluding `Revenue` from group construction.

The saved partition uses `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`: fold 0 is test, fold 1 is validation, and folds 2-4 are training.

| Partition | Sessions | Purpose |
| --- | ---: | --- |
| Training | 7,398 | Detailed EDA and fitting preprocessing and models |
| Validation | 2,466 | Comparing configurations and selecting the model |
| Test | 2,466 | Final evaluation after model selection |

`output/partition_manifest.csv` is authoritative and must remain unchanged. `source_row` identifies the original 1-based CSV row position. Group and partition identifiers are metadata, not predictors.

The scripts validate data alignment and check that identical predictor profiles do not cross partitions. Detailed EDA uses training data only. Learned preprocessing is fitted on training data and applied to validation and test data.

## Exploratory findings

Training data contain 6,254 nonpurchase sessions and 1,144 purchase sessions: a purchase rate of 15.46%.

![Training purchase outcomes](output/charts/01_purchase_outcomes.png)

Product-page counts and durations are right-skewed. Product-page count has mean 32.13 and median 18; duration has mean 1,204.20 and median 606.67. Durations are reported as recorded without assigning an undocumented time unit.

| Training outcome | Median product-page count | Median product-page duration |
| --- | ---: | ---: |
| No purchase | 16 | 522.27 |
| Purchase | 29 | 1,123.47 |

![Training browsing behavior by purchase outcome](output/charts/03_browsing_by_outcome.png)

Purchase sessions have higher browsing medians, but the distributions overlap. These associations do not establish causality.

| Visitor type | Sessions | Purchases | Purchase rate within category |
| --- | ---: | ---: | ---: |
| New visitor | 1,020 | 242 | 23.73% |
| Returning visitor | 6,323 | 893 | 14.12% |
| Other | 55 | 9 | 16.36% |

New visitors have the highest observed rate, while returning visitors account for the most purchases. The small `Other` category requires caution.

Selected Spearman correlations are 0.882 between product-page count and duration, -0.519 between page count and `ExitRates`, and 0.589 between `BounceRates` and `ExitRates`. Nominal codes were excluded.

![Training Spearman correlations](output/charts/05_spearman_correlations.png)

The 1.5 × IQR rule flagged 611 sessions (8.26%) for page count and 561 (7.58%) for duration. Upper boundaries were 84.50 and 3,450.63. Flagged sets may overlap; all training rows were retained.

The exploratory candidate `AvgProductPageDuration` is duration divided by page count when count is positive. It has 7,374 valid training values and 24 undefined values. Its median is 27.51 for nonpurchase sessions and 35.53 for purchase sessions. This candidate was not included in the evaluated models; its predictive benefit remains untested.

## Predictive pipeline

1. Load the prepared data and existing partition manifest.
2. Validate row alignment, target values, missingness, and group separation.
3. Fit preprocessing on training data: standardize nine numeric predictors and one-hot encode seven categorical predictors.
4. Fit a majority-class reference and standard and class-balanced Logistic Regression configurations.
5. Compare validation results and select the balanced configuration for its higher purchase-class F1 and recall.
6. Evaluate the selected model and reference on the held-out test partition.
7. Save metrics, the selected model's confusion matrix, and result visualizations.

Categorical predictors are `Month`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`, `VisitorType`, and `Weekend`. Encoding handles previously unseen categories.

Both Logistic Regression configurations use `C=1.0`, `solver="lbfgs"`, and `max_iter=2000`. The balanced configuration adds `class_weight="balanced"`. The decision threshold remains 0.5.

No broad hyperparameter search, threshold optimization, calibration, or resampling was performed. The selected pipeline was fitted on training data only; it was not refitted on combined training and validation data.

## Validation results

The positive class is purchase completion (`Revenue = 1`). AP means average precision.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority reference | 0.8451 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1549 |
| Standard Logistic Regression | 0.8443 | 0.4643 | 0.0340 | 0.0634 | 0.7678 | 0.3508 |
| Balanced Logistic Regression | 0.6646 | 0.2816 | 0.7513 | 0.4097 | 0.7664 | 0.3447 |

Balanced Logistic Regression was selected because it detected substantially more purchases and achieved the highest validation F1. This came with lower precision and accuracy. Its ranking metrics did not improve over standard Logistic Regression.

## Held-out test results

The test partition contains 2,466 sessions: 2,084 nonpurchases and 382 purchases.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority reference | 0.8451 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1549 |
| Selected balanced Logistic Regression | 0.6529 | 0.2635 | 0.6911 | 0.3815 | 0.7356 | 0.3236 |

### Confusion matrix

Rows represent actual outcomes; columns represent predictions.

| Actual outcome | Predicted no purchase | Predicted purchase |
| --- | ---: | ---: |
| No purchase | 1,346 | 738 |
| Purchase | 118 | 264 |

![Selected model test confusion matrix](output/charts/06_test_confusion_matrix.png)

![Test model comparison](output/charts/07_test_model_comparison.png)

### Interpretation

The selected model detected 264 of 382 purchases, giving 69.11% recall. It missed 118 purchases and generated 738 false positives. Of 1,002 predicted purchases, 26.35% were correct.

The majority reference achieved higher accuracy by predicting no purchase for every session, but detected no purchases. Accuracy alone therefore gives an incomplete assessment.

The balanced model improves purchase detection at a substantial false-positive cost. Its modest F1 and precision limit practical usefulness. These results do not establish production readiness, profitable interventions, or reliable early-session prediction.

## Files

| File or directory | Purpose |
| --- | --- |
| `clean_data.py` | Data audit, preparation, and grouping metadata |
| `eda_step_by_step.py` | Training-only EDA and partition validation |
| `modeling_step_by_step.py` | Model fitting, validation comparison, and final test evaluation |
| `visualize_results.py` | Visualization of saved test results |
| `raw/online_shoppers_intention.csv` | Preserved original UCI data |
| `output/online_shoppers_cleaned.csv` | Prepared analytical data |
| `output/split_groups.csv` | Predictor-profile grouping metadata |
| `output/partition_manifest.csv` | Fixed partition assignments |
| `output/validation_metrics.csv` | Validation metrics for three configurations |
| `output/test_metrics.csv` | Final reference and selected-model metrics |
| `output/test_confusion_matrix.csv` | Selected-model test confusion matrix |
| `output/charts/` | Five EDA figures and two test-result figures |
| `output/training_*.csv` | Training descriptive summaries and exploratory outputs |
| `retrieval_record.json` | Original retrieval provenance |

The fitted pipeline is saved locally at `output/models/purchase_completion_logistic.joblib`. It is not included in the GitHub upload. The virtual environment is excluded from version control.

## Run locally on Windows

The project was run using Python 3.14.4, pandas 3.1.1, NumPy 2.5.4, scikit-learn 1.8.0, Matplotlib 3.11.2, and seaborn 0.13.2. Dependency versions are recorded in `requirements.txt`.

Open PowerShell in the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe clean_data.py
.\.venv\Scripts\python.exe eda_step_by_step.py
.\.venv\Scripts\python.exe modeling_step_by_step.py
.\.venv\Scripts\python.exe visualize_results.py
```

Keep the committed partition manifest in place. Scripts write their documented outputs under `output/`. Close any displayed figure window to return to the terminal.

To regenerate only the test-result figures from existing saved results:

```powershell
.\.venv\Scripts\python.exe visualize_results.py
```

## Limitations and next steps

The dataset was published in 2018. Its exact observation year and United States-only representativeness are not established.

Completed-session summaries do not validate early-session prediction. Predictor availability at the intended prediction point requires further review. The grouped evaluation is not a chronological or external validation.

Results describe associations and classification performance, not causal effects or measured business gains. The test results must not guide further model or threshold selection.

Remaining work includes the planned Tableau dashboard and final report refinement. Random Forest was part of the initial plan but has not been implemented or evaluated.

## Data attribution and references

Sakar, C., & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q.

Source data are distributed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The analytical copy excludes `PageValues` and converts two Boolean fields; the original CSV is preserved.

- [NIST: What is EDA?](https://www.itl.nist.gov/div898/handbook/eda/section1/eda11.htm)
- [NIST: Box Plot and IQR fences](https://www.itl.nist.gov/div898/handbook/eda/section3/boxplot.htm)
- [scikit-learn: Cross-validation and grouped evaluation](https://scikit-learn.org/stable/modules/cross_validation.html)