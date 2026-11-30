# Predicting Online Purchase Completion Using Machine Learning

**A data analytics capstone by Sabri Hamdaoui** · M.S. Data Analytics, Northwest Missouri State University

An analysis of 12,330 shopping sessions that connects browsing patterns with purchase completion and evaluates the practical trade-off between purchase detection and false positives.

[Project website](https://sabrouch36.github.io/capstone-purchase-completion/) · [Final report (PDF)](reports/Hamdaoui_Capstone_Final_Report.pdf) · [Detailed analysis](documentation/analysis-details.md) · [Modeling code](modeling_step_by_step.py)

![Project overview: 69.11% recall, 26.35% precision, and 0.7356 ROC-AUC on held-out test data](docs/assets/social-preview.png)

## Business question

Which browsing and session characteristics are associated with purchase completion, and how well can classification distinguish sessions with and without a purchase?

The intended audience is e-commerce analysts and marketing teams investigating conversion patterns. The study assesses predictive signal and classification errors; it does not claim measured revenue gains or production readiness.

## At a glance

| Item | Scope |
| --- | --- |
| Data | UCI Online Shoppers Purchasing Intention Dataset |
| Unit and target | Shopping session; `Revenue` indicates purchase occurrence, not a dollar amount |
| Size | 12,330 sessions; 16 retained predictors plus the target |
| Development | 7,398 training / 2,466 validation / 2,466 test sessions |
| Comparison | Majority reference, standard Logistic Regression, balanced Logistic Regression |
| Selection | Highest validation purchase-class F1 at a fixed 0.5 decision threshold |
| Tools | Python, pandas, NumPy, scikit-learn, Matplotlib, seaborn |
| Status | Analysis, final report, and project website source completed |

## Principal findings

- **Browsing patterns:** Purchase sessions had higher training medians for product pages (29 versus 16) and product-page duration (1,123.47 versus 522.27, in source-recorded units). Distributions overlap; these are associations, not causal effects.
- **Purchase detection:** The selected balanced model detected 264 of 382 actual test purchases, giving **69.11% recall**.
- **The trade-off:** It produced **738 false positives**. Only **26.35%** of its 1,002 purchase predictions were correct, which limits direct operational use.

![Balanced model confusion matrix on 2,466 test sessions](output/charts/06_test_confusion_matrix.png)

## Held-out test performance

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority reference | 0.8451 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1549 |
| Selected balanced Logistic Regression | 0.6529 | 0.2635 | 0.6911 | 0.3815 | 0.7356 | 0.3236 |

Purchase (`Revenue = 1`) is the positive class. Reference precision is reported as zero because it predicts no purchases. Its higher accuracy hides its failure to detect the minority class. Validation results and the complete interpretation are in the [analysis notes](documentation/analysis-details.md).

## Analytical workflow

1. Preserve the original CSV and retrieval provenance; audit missingness, types, repeated rows, and numeric constraints.
2. Exclude `PageValues` as a precaution against possible outcome leakage. Retain valid zeros, unusual observations, and repeated summaries.
3. Preserve a fixed grouped partition: identical profiles of the 16 predictors stay together; `Revenue` is excluded from grouping.
4. Explore training data only. Fit scaling and categorical encoding within training-only pipelines.
5. Compare standard and balanced Logistic Regression on validation data, then select balanced Logistic Regression by validation F1.
6. Evaluate the selected train-fitted pipeline once on the saved test partition and communicate errors alongside performance metrics.

The model uses `C=1.0`, L2 regularization, `solver="lbfgs"`, `max_iter=2000`, and `class_weight="balanced"`. No threshold optimization, resampling, or broad hyperparameter search was performed. It was not refitted on training plus validation.

## Explore the project

| Resource | Purpose |
| --- | --- |
| [Final report](reports/Hamdaoui_Capstone_Final_Report.pdf) / [Word version](reports/Hamdaoui_Capstone_Final_Report.docx) | Complete academic report |
| [Detailed analysis](documentation/analysis-details.md) | Data preparation, EDA, validation metrics, and interpretation |
| [Project website source](docs/) | Responsive static case study with model and chart comparisons |
| [clean_data.py](clean_data.py) | Data quality audit, preparation, and grouping |
| [eda_step_by_step.py](eda_step_by_step.py) | Training-only EDA and fixed partition validation |
| [modeling_step_by_step.py](modeling_step_by_step.py) | Pipelines, validation comparison, and final test evaluation |
| [visualize_results.py](visualize_results.py) | Charts from saved test results |
| [output/](output/) | Prepared data, immutable partition manifest, metrics, and summaries |
| [output/charts/](output/charts/) | Five EDA figures and two test-result figures |
| [raw/](raw/) / [retrieval record](retrieval_record.json) | Preserved source and provenance |

The fitted pipeline is saved locally at `output/models/purchase_completion_logistic.joblib`; it is not distributed in the repository. The virtual environment is excluded from version control.

## Run locally on Windows

Clone the repository, open PowerShell in its folder, and run:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe clean_data.py
.\.venv\Scripts\python.exe eda_step_by_step.py
.\.venv\Scripts\python.exe modeling_step_by_step.py
.\.venv\Scripts\python.exe visualize_results.py
```

Keep the committed `output/partition_manifest.csv` in place. The scripts validate row alignment and group separation. Close displayed figure windows to return to the terminal.

The recorded environment used Python 3.14.4, pandas 3.1.1, NumPy 2.5.4, scikit-learn 1.8.0, Matplotlib 3.11.2, and seaborn 0.13.2. See [requirements.txt](requirements.txt) for pinned dependencies.

The case-study website in `docs/` uses HTML, CSS, and JavaScript without a build step. It is configured for GitHub Pages publication from the `main` branch's `/docs` folder.

## Limitations and future work

The source is historical, and its exact observation year and geographic representativeness are not established. Completed-session summaries do not validate early-session prediction. The evaluation used one fixed grouped split, not chronological or external validation, and no hypothesis tests or confidence intervals were computed.

Future work could examine prediction-time feature availability, obtain independent evaluation data, and measure intervention costs and benefits. Tableau and additional model comparisons are optional extensions under a new evaluation plan. The completed test results must not guide further tuning.

## Data attribution

Sakar, C., & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q.

The source dataset is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The analytical copy excludes `PageValues` and converts two Boolean fields; the original CSV is preserved.

Method references: [NIST EDA](https://www.itl.nist.gov/div898/handbook/eda/section1/eda11.htm), [NIST boxplots](https://www.itl.nist.gov/div898/handbook/eda/section3/boxplot.htm), [scikit-learn grouped evaluation](https://scikit-learn.org/1.8/modules/cross_validation.html), and [Logistic Regression](https://scikit-learn.org/1.8/modules/generated/sklearn.linear_model.LogisticRegression.html). Full references appear in the report.
