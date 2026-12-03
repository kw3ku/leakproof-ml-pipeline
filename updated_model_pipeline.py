## 1) Initial train-test split
# 2)Split once into 80/20.
# 3)Perform 5-fold cross-validation on X_train.
# 4)Select/tune the model.
# 5) Refit on all training data
#  6) Evaluate once on X_test.

##  influence its preparation or selection decisions

# -- Fit it on fit the median imputer on each training fold and transform the training data accordingly

# These are hints, not a finished solution. Try each stage and inspect the
# results before moving on. You can copy each section into a Jupyter cell.

# Stage 1: Start from raw data
# Hint: Read housing.csv again into a new dataframe. The df and df_numeric in
# the existing analysis have already been imputed or filtered.
# Check: How many rows and missing total_bedrooms values are in the raw data?
# Decide whether this experiment includes capped targets or studies only
# targets below $500,000. Filtering cannot recover the true capped values.
# If comparing both populations, label them separately: their scores describe
# different groups and are not directly comparable as a contest.
#
# What to write (you will need to import pandas as pd first):
#     raw_data = pd.read_csv("housing.csv")
#     print(raw_data.shape)
#     print(raw_data["total_bedrooms"].isna().sum())
# Why: Reloading keeps the missing values intact, even if an earlier notebook
# cell changed df. Start with all rows if studying the full recorded dataset.

# Stage 2: Separate features and target, then split once
# Hint: Use the same eight numeric feature names as the existing model, and
# use median_house_value as y. Do not include the target in X.
# Try train_test_split with test_size=0.2 and random_state=42.
# Check: Do the train and test row counts add up? Are X and y aligned?
# Keep X_test and y_test aside until the final evaluation.

y = numeric_data["median_house_value"] 
feature_names = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income"
]
X = numeric_data[feature_names].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
#
# What to write: Make a list called feature_names using the eight features
# in the existing model, then select and split:
#     X = raw_data[feature_names].copy()
#     y = raw_data["median_house_value"].copy()
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=0.2, random_state=42
#     )
# Why: X holds the inputs and y holds the answer. The fixed random state makes
# this particular split reproducible. Import train_test_split first.

# Stage 3: Build preprocessing without fitting it yet
# Hint: SimpleImputer(strategy="median") can fill missing bedrooms.
# Keep the original grouping: power-transform population, total_rooms,
# total_bedrooms, households, and median_income; pass longitude, latitude,
# and housing_median_age through unchanged.
# Explore Pipeline and ColumnTransformer: the imputer must run before
# PowerTransformer for the transformed columns.
# Question: Why should neither imputer nor transformer be fitted on all of
# X_train before cross-validation?
#
# What to write: Import Pipeline, ColumnTransformer, SimpleImputer, and
# PowerTransformer. First define lists named power_columns and keep_columns
# from the groups above. Then create the preprocessing objects:
#     power_steps = Pipeline([
#         ("imputer", SimpleImputer(strategy="median")),
#         ("transformer", PowerTransformer(method="yeo-johnson")),
#     ])
#     preprocessing = ColumnTransformer([
#         ("power", power_steps, power_columns),
#         ("keep", "passthrough", keep_columns),
#     ])
# Why: The imputer learns medians before the transformer learns its parameters.
# Putting both inside the model pipeline lets each fold learn from its own
# training rows, not from its validation rows.

# Stage 4: Combine preprocessing and a model
# Hint: Make a Pipeline with preprocessing followed by LinearRegression.
# Try a second pipeline with RandomForestRegressor(random_state=42).
# Check: Does each pipeline accept the original, unfilled feature dataframe?
# Do not use median_house_value as an input to either pipeline.
#
# What to write: Import the two estimators and try this pattern for each:
#     linear_pipeline = Pipeline([
#         ("preprocessing", preprocessing),
#         ("model", LinearRegression()),
#     ])
# Why: A single pipeline connects raw inputs, preprocessing, and the model.
# Your turn: create a forest_pipeline using RandomForestRegressor.

# Stage 5: Five-fold cross-validation on training data
# Hint: Look up KFold(n_splits=5, shuffle=True, random_state=42) and
# cross_validate. Pass the whole pipeline and only X_train and y_train.
# Try scoring for RMSE and R2. Scikit-learn's neg_root_mean_squared_error
# returns negative scores; negate them to report positive RMSE.
# Check: Print all five scores, their mean, and standard deviation.
# Question: How much do the scores vary between folds?
#
# What to write: Import KFold and cross_validate and try one model first:
#     folds = KFold(n_splits=5, shuffle=True, random_state=42)
#     results = cross_validate(
#         linear_pipeline, X_train, y_train, cv=folds,
#         scoring={"rmse": "neg_root_mean_squared_error", "r2": "r2"},
#     )
#     rmse_scores = -results["test_rmse"]
#     print(rmse_scores, rmse_scores.mean(), rmse_scores.std())
#     print(results["test_r2"])
# Why: Every fold fits preprocessing and the model on its training portion.
# The result keys start with "test_", but here they refer to validation folds,
# not the held-out X_test. Your turn: repeat for the forest pipeline.

# Stage 6: Select and optionally tune using training data only
# Hint: Compare the cross-validation results, and consider fit time as well
# as RMSE. If you tune, look up GridSearchCV or RandomizedSearchCV and use
# pipeline parameter names such as model__... for a step named "model".
# Use a small parameter search first. Do not select settings using test scores.
#
# What to write: Start by comparing the mean and variation of each model's
# training-fold scores. If you want to tune the forest, look up GridSearchCV
# and try a small grid such as {"model__max_depth": [None, 10]}.
# Why: The "model__" prefix targets a parameter of the pipeline's model step;
# validation results guide your choice while X_test remains untouched.

# Stage 7: Fit the selected pipeline and evaluate once
# Hint: Fit your chosen pipeline on all of X_train and y_train, then predict
# X_test. Report test RMSE and R2 separately from cross-validation scores.
# If your search refits the best pipeline, use its best_estimator_ instead.
# Check: Are the scores plausible, and do they describe the full dataset or
# only the subset below the cap? Record the settings and results.
# Note: The existing exploration used the full dataset before the split, so
# choices influenced by it can still affect how independent the test is.
#
# What to write: Once you have chosen a pipeline, fit and evaluate it:
#     chosen_pipeline.fit(X_train, y_train)
#     predictions = chosen_pipeline.predict(X_test)
#     print(root_mean_squared_error(y_test, predictions))
#     print(r2_score(y_test, predictions))
# Import the metrics and assign chosen_pipeline to your chosen model first.
# Why: Fitting on all training rows uses the available training information;
# the held-out test gives a final estimate separate from the fold scores.

# ======>>>>


import sklearn
import pandas as pd
import numpy as np
import matplotlib
from matplotlib import pyplot as plt
from sklearn.preprocessing import PowerTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import RobustScaler
import seaborn as sns


df = pd.read_csv("housing.csv")

df.head() # What is in the data


df.info() # Check for data types and missing values
df.describe() # Get summary statistics for numeric columns