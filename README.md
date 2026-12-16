# leakproof-ml-pipeline

A leakage-aware, end-to-end machine learning project using the California Housing dataset. The project combines exploratory analysis, distribution remediation, five-fold cross-validation, model comparison, held-out testing, and final pipeline fitting.

## Project status

This repository is not production-deployed. The current status is:

- Leakage-aware training and evaluation workflow complete
- Linear Regression and Random Forest compared with five-fold cross-validation
- Random Forest selected from cross-validation
- Random Forest refitted on all training data
- Final held-out test RMSE and R² measured
- Production serialization, API deployment, monitoring, and CI still not implemented

## Modeling objective

Estimate California housing values below the dataset's $500,000 target ceiling. The threshold is modeled as censored data rather than ordinary housing outliers.

The results therefore apply to the below-$500,000 population and do not include the 992 records at or above the target ceiling.

## Workflow

1. Load raw California housing data.
2. Explore missing values, skew, outliers, and target capping.
3. Compare raw, square-root, and Yeo-Johnson distributions.
4. Define the below-$500,000 modeling population.
5. Separate features and target.
6. Split once into 80% training and 20% held-out test data.
7. Define imputation and Yeo-Johnson transformation inside a scikit-learn pipeline.
8. Run five-fold cross-validation on the training portion only.
9. Compare Linear Regression and Random Forest.
10. Refit the selected Random Forest pipeline on all training data.
11. Predict and evaluate once on the held-out test set.

## Preprocessing pipeline

`SimpleImputer(strategy="median")` and `PowerTransformer(method="yeo-johnson")` are fitted through pipelines on training data only:

- `population`
- `total_rooms`
- `total_bedrooms`
- `households`
- `median_income`

These columns pass through unchanged:

- `longitude`
- `latitude`
- `housing_median_age`

No test median or test Yeo-Johnson parameter is used during model evaluation.

## Five-fold cross-validation results

Cross-validation was performed on the 80% training portion using shuffled five-fold splits.

| Model | Mean RMSE | RMSE standard deviation | Mean R² | R² standard deviation |
|---|---:|---:|---:|---:|
| Linear Regression | $61,449.71 | $1,078.16 | 0.5976 | 0.0139 |
| Random Forest | $44,778.04 | $1,103.21 | 0.7862 | 0.0123 |

Random Forest had lower mean RMSE and higher mean R² across all folds and was selected as the final challenger.

## Final held-out test result

The Random Forest pipeline was fitted on all training data and evaluated once on the untouched 20% test set.

| Metric | Result |
|---|---:|
| RMSE | $45,703.71 |
| R² | 0.7821 |

The held-out test RMSE was about $925 higher than the Random Forest cross-validation mean. The test R² was about 0.0041 lower. The close agreement is consistent with the cross-validation estimate, but it does not guarantee future statewide performance.

## Train and test sizes

- Training rows: 15,718
- Test rows: 3,930
- Training missing bedrooms: 151
- Test missing bedrooms: 49

Missing `total_bedrooms` values remain in the raw train/test splits. The imputer learns medians inside cross-validation folds and during the final pipeline fit.

## Project files

- `ML_pipeline_final.ipynb` — final EDA and leakage-aware modeling notebook
- `housing.csv` — source California housing data
- `recommended_ml_to_llm_roadmap.md` — next-project and learning roadmap
- `README_new.md` — earlier README draft
- `model_comparison.md` — old-versus-new methodology comparison

## Run the final notebook

Open `ML_pipeline_final.ipynb` in Jupyter Lab or VS Code and run all cells from a clean kernel.

Required Python packages:

```text
pandas
numpy
matplotlib
seaborn
scikit-learn
joblib
```

Install if needed:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

## Local inference example

After fitting `forest_pipeline`, predict a single housing block:

```python
import pandas as pd

new_house = pd.DataFrame([{
    "longitude": -122.23,
    "latitude": 37.88,
    "housing_median_age": 41,
    "total_rooms": 880,
    "total_bedrooms": 129,
    "population": 322,
    "households": 126,
    "median_income": 8.3252,
}])

predicted_value = forest_pipeline.predict(new_house)[0]
print(f"Estimated value: ${predicted_value:,.2f}")
```

Save and load the fitted pipeline:

```python
import joblib

joblib.dump(forest_pipeline, "housing_forest_pipeline.joblib")
saved_pipeline = joblib.load("housing_forest_pipeline.joblib")
```

## Next learning step

Complete one classification project before deep learning. Customer churn prediction is a strong first choice because it teaches categorical encoding, class imbalance, precision, recall, F1, ROC-AUC, and threshold decisions.

The detailed roadmap is in `recommended_ml_to_llm_roadmap.md`.

## Limitations

- The target is capped in the source data.
- The data is historical and limited to this census sample.
- The project does not model prices at or above $500,000.
- Cross-validation and test results describe the below-cap population only.
- No external deployment or monitoring is implemented yet.
