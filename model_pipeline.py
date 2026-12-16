# -*- coding: utf-8 -*-
"""ML_pipeline_california_dataset.ipynb
"""

import sklearn
import pandas as pd
import numpy as np
import matplotlib
from matplotlib import pyplot as plt
from sklearn.preprocessing import PowerTransformer
from sklearn.preprocessing import RobustScaler
import seaborn as sns

"""## Load Data"""

df = pd.read_csv("housing.csv")

"""###  Describe the Data"""

df.head() # What is in the data

df.describe() # Describing the numeric data

df.isnull().sum() # Identifying missing variables

"""### Fill in missing values"""

# 1. Fill missing values on the RAW data first

median_total_bedrooms = df['total_bedrooms'].median()

df['total_bedrooms'] = df['total_bedrooms'].fillna(median_total_bedrooms)


# Check the missing values again

df.isna().sum()
# 1. Handle Missing Values globally on the RAW data first

"""#### Check for outliers in the data using BoxPlots"""

df.plot(kind='box', figsize=(15,5))

df.plot(kind='box', subplots=True, figsize=(16,6))

"""##### Get the Numeric Data only"""

df_numeric = df.drop(columns='ocean_proximity')

""" #### Check for skewness"""

print(df_numeric.skew().sort_values(ascending=True))

"""#### Confirm the 500K capped in median house value"""

df_numeric.plot(kind='scatter', x = 'median_house_value', y = 'median_income')

"""##### Remove the cap on median_house_value"""

df_numeric = df_numeric[df_numeric['median_house_value'] < 500000]

### The Plot
df_numeric.plot(kind='scatter', x = 'median_house_value', y = 'median_income', alpha=0.5)
plt.title("Housing Value vs Income (Capped Data Removed)")
plt.show()

print(df_numeric.skew().sort_values(ascending=True))

"""### Introduce Yeo-Johnson and np.sqrt transformation"""

# 2. Create the log-transformed columns on the RAW data
columns_to_transform = ['population', 'total_rooms', 'total_bedrooms', 'households', 'median_income', 'median_house_value']
columns_to_keep = ['longitude', 'latitude', 'housing_median_age']

# Yeo-Johnson

yj_init = PowerTransformer(method='yeo-johnson')
yj_array = yj_init.fit_transform(df_numeric[columns_to_transform])

yj_dataframe = pd.DataFrame(yj_array, columns=columns_to_transform)


# Square Root transformation
sqrt_dataframe = np.sqrt(df_numeric[columns_to_transform])

"""### Check the skewness of each dataframe side by side in a table form"""

# 1. Calculate the skewness series for each dataframe configuration
raw_skew = df_numeric[columns_to_transform].skew()
sqrt_skew = sqrt_dataframe.skew()
yj_skew = yj_dataframe.skew()


# 2. Combine the series into a single summary DataFrame
skew_comparison_df = pd.DataFrame({
    'Raw Skewness': raw_skew,
    'Square Root Skewness': sqrt_skew,
    'Yeo-Johnson Skewness': yj_skew
})


# 3. Sort by the severity of the original raw skewness for clearer reading
skew_comparison_df = skew_comparison_df.sort_values(by='Raw Skewness', ascending=False)

# 4. Display the results directly as a clean Markdown table for your notebook/README
print("### 📊 Distribution Skewness Side-by-Side Comparison")
print(skew_comparison_df.round(4).to_markdown())

"""### The Plot side by side"""

# Set a clean, modern aesthetic for your GitHub repository and blog post
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'figure.titlesize': 15
})

# Columns matching your clean skewness dataframe exactly
columns_to_plot = ['population', 'total_rooms', 'total_bedrooms', 'households', 'median_income', 'median_house_value']

# Set up the 3-column grid structure (Rows = Features, Cols = Raw, Sqrt, YJ)
fig, axes = plt.subplots(nrows=len(columns_to_plot), ncols=3, figsize=(15, 3.5 * len(columns_to_plot)))
fig.suptitle("Visual Proof of Distribution Normalization Strategies", fontweight='bold', y=1.01)

for i, col in enumerate(columns_to_plot):
    # Column 1: Raw Data (Heavy Right Skew / Long Tails)
    sns.histplot(df_numeric[col], kde=True, ax=axes[i, 0], color='#e66101', alpha=0.6)
    axes[i, 0].set_title(f"Raw {col.replace('_', ' ').title()}")
    axes[i, 0].set_xlabel("Original Units")

    # Column 2: Square Root Data (Partial Under-Correction)
    sns.histplot(sqrt_dataframe[col], kde=True, ax=axes[i, 1], color='#fdb863', alpha=0.6)
    axes[i, 1].set_title(f"Sqrt {col.replace('_', ' ').title()}")
    axes[i, 1].set_xlabel("Transformed Units")

    # Column 3: Yeo-Johnson Data (Symmetrical Bell Curves)
    sns.histplot(yj_dataframe[col], kde=True, ax=axes[i, 2], color='#5e3c99', alpha=0.6)
    axes[i, 2].set_title(f"Yeo-Johnson {col.replace('_', ' ').title()}")
    axes[i, 2].set_xlabel("Standardized Z-Score")

# Optimize spacing to eliminate text overlapping or clipping
plt.tight_layout()

# Save as a premium visualization asset for your workspace
plt.savefig("transformation_comparison_proof.png", dpi=300, bbox_inches='tight')
plt.show()

"""## End of  feature engineering visualization

### Modeling and Training on Data
"""

print(df_numeric.columns)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PowerTransformer

# 1. HARD RESET: Filter the $500k cap from your verified raw columns list
df_pipeline = df_numeric[df_numeric['median_house_value'] < 500000].copy()

# 2. SEPARATE FEATURES AND TARGET Securely
features_list = ['longitude', 'latitude', 'housing_median_age', 'total_rooms', 'total_bedrooms', 'population', 'households', 'median_income']
X = df_pipeline[features_list].copy()
y = df_pipeline['median_house_value'].copy()

# 3. SPLIT AND DECOUPLE COPIES
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train = X_train.copy()
X_test = X_test.copy()

# 4. LEAK-PROOF IMPUTATION (Guaranteed to execute)
train_median_bedrooms = X_train['total_bedrooms'].median()
X_train['total_bedrooms'] = X_train['total_bedrooms'].fillna(train_median_bedrooms)
X_test['total_bedrooms'] = X_test['total_bedrooms'].fillna(train_median_bedrooms)

# =====================================================================
# 5. PIPELINE TRANSFORMATIONS
# =====================================================================
columns_to_transform = ['population', 'total_rooms', 'total_bedrooms', 'households', 'median_income']
columns_to_keep = ['longitude', 'latitude', 'housing_median_age']

yj_pipeline = PowerTransformer(method='yeo-johnson')

# Process Training Split
X_train_trans = yj_pipeline.fit_transform(X_train[columns_to_transform])
X_train_clean = pd.DataFrame(X_train_trans, columns=columns_to_transform, index=X_train.index)

# Process Testing Split
X_test_trans = yj_pipeline.transform(X_test[columns_to_transform])
X_test_clean = pd.DataFrame(X_test_trans, columns=columns_to_transform, index=X_test.index)

# Merge Isolated Spatial/Temporal Markers
for col in columns_to_keep:
    X_train_clean[col] = X_train[col]
    X_test_clean[col] = X_test[col]

print("🚀 Pipeline executed perfectly with absolute data symmetry!")
print(f"X_train_clean columns: {X_train_clean.columns.tolist()}")
print(f"X_test_clean columns: {X_test_clean.columns.tolist()}")

"""### Baseline and Optminal Model"""

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error, r2_score

# =====================================================================
# 1. BASELINE MODEL: LINEAR REGRESSION
# =====================================================================
lr_model = LinearRegression()
lr_model.fit(X_train_clean, y_train)
lr_preds = lr_model.predict(X_test_clean)

# =====================================================================
# 2. CHALLENGER MODEL: RANDOM FOREST
# =====================================================================
rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train_clean, y_train)
rf_preds = rf_model.predict(X_test_clean)

# =====================================================================
# 3. PRINT EVALUATION SCORECARD
# =====================================================================
print("=========================================")
print("          🏆 FINAL MODEL SCORECARD        ")
print("=========================================")
print("Linear Regression (Baseline):")
print(f"  • Test RMSE : ${root_mean_squared_error(y_test, lr_preds):,.2f}")
print(f"  • Test R²   : {r2_score(y_test, lr_preds):.4f}")
print("-" * 41)
print("Random Forest Regressor (Challenger):")
print(f"  • Test RMSE : ${root_mean_squared_error(y_test, rf_preds):,.2f}")
print(f"  • Test R²   : {r2_score(y_test, rf_preds):.4f}")
print("=========================================")

"""### Which variable is or are strong predictors?"""

# 1. Combine the training features and training target into a single temporary matrix
train_correlation_matrix = X_train.copy()
train_correlation_matrix['median_house_value'] = y_train

# 2. Compute the Pearson correlation coefficients
correlations = train_correlation_matrix.corr()['median_house_value'].sort_values(ascending=False)

# 3. Print out your official feature importance table
print("==================================================")
print(" 🔍 RAW TRAINING DATA CORRELATIONS WITH TARGET   ")
print("==================================================")
print(correlations.to_string(float_format="{:.4f}".format))
print("==================================================")

import matplotlib.pyplot as plt
import seaborn as sns

# 1. Recreate your clean training correlation dataframe
train_correlation_matrix = X_train.copy()
train_correlation_matrix['median_house_value'] = y_train

# Compute the full pairwise Pearson correlation matrix
corr_matrix = train_correlation_matrix.corr()

# 2. Set up a clean, modern style for GitHub and Medium
sns.set_theme(style="white")
plt.figure(figsize=(10, 8))

# Create a custom divergent color palette (warm colors for positive, cool for negative)
cmap = sns.diverging_palette(230, 20, as_cmap=True)

# 3. Draw the heatmap with annotations and clean formatting
sns.heatmap(
    corr_matrix,
    annot=True,             # Write the actual correlation numbers inside the squares
    fmt=".2f",              # Round numbers to 2 decimal places
    cmap=cmap,              # Apply our premium color palette
    vmax=1.0, vmin=-1.0,    # Fix the scale boundaries to standard correlation limits
    center=0,               # Center the color scale right at 0
    square=True,            # Make all cells perfectly square
    linewidths=.5,          # Add a subtle grid line between cells
    cbar_kws={"shrink": .75} # Make the color bar scale fit cleanly next to the plot
)

# 4. Add clear titles and labels
plt.title("Training Feature Correlation with Median House Value", fontsize=14, fontweight='bold', pad=15)
plt.xticks(rotation=45, ha='right') # Tilt labels so they don't overlap
plt.yticks(rotation=0)

# Adjust layout and save directly as a PNG for your project
plt.tight_layout()
plt.savefig("train_correlation_heatmap.png", dpi=300, bbox_inches='tight')
plt.show()