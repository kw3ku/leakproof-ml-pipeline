# Model structure comparison

This note compares the existing model with the new approach as you work
through [updated_model_pipeline.py](./updated_model_pipeline.py).

## Stage 1: Start from raw data

| | Old structure | New approach |
|---|---|---|
| Modeling data | Uses `df_numeric`, which was already filled and filtered during exploration. | Reloads `housing.csv` into a fresh dataframe. |
| Missing bedrooms | Were filled using the whole dataset before the split. | Remain missing until the training pipeline handles them. |
| Capped values | Were removed before modeling. | You can choose whether to include them and clearly describe the population being modeled. |

**Why it matters:** Your exploratory work stays useful, while the modeling
data starts clean and its preprocessing can be learned from the appropriate
training rows. During cross-validation, the imputer should learn its median
separately from each training fold, without using that fold's validation rows.

Including capped records does not recover their true values; it means the
model is evaluated against the values recorded in the dataset.
