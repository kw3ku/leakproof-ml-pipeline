# leakproof-ml-pipeline
A production-grade, end-to-end machine learning pipeline built on the California Housing dataset. This repository demonstrates how to architect a robust predictive system by maintaining strict causal data boundaries, rectifying skewed real-world feature distributions, and applying cross-validated model tuning.

## 🏗️ Project Architecture & Workflow

To maintain absolute data integrity, this pipeline follows a strict, non-negotiable sequential execution flow to ensure that statistical data properties from unseen data never contaminate the training cycle.

[Raw Data Input]│
▼
[1. Train/Test Split] ───► Isolate Test Partition (20%)│
▼[2. Imputation Stage] ───► Compute Median on X_train ONLY ───► Backfill Both Splits│
▼[3. Statistical EDA]  ───► Pearson Correlation Matrix via X_train│
▼[4. Feature Engineers] ───► Fit Yeo-Johnson on X_train ───────► Project Both Splits│
▼[5. Model Benchmarking] ──► Baseline Linear Regression vs. Optimized Random Forest

#### First Statistical EDA
The Exploratory Data Analysis (EDA) provides us with a first hand information about the data skewness, mean and possible outliers. This helps us to understand the data and clean and transform it for next stage of the model training and deployment. Shown below is the EDA figure. I identified wide range of outliers in population, household, median house value, median income, etc. and these variables needed transformation. 

![Transformation Comparison Proof](images/subplots.png)


### 🛑 Addressing the \$500K Artificial Data Cap
#### Headline: Removing artificially capped target ceilings eliminates structural model bias.

Exploratory analysis via feature box plots revealed a severe accumulation of outlier records locked exactly at **\$500,000** for `median_house_value`. This indicates an upper-bound truncation during the census collection phase.

![Transformation Comparison Proof](images/capped.png)

#### Example: Filtering Truncated Points
Allowing a regression or tree framework to train on truncated ceilings forces the algorithms to learn an artificial flat-line trend, causing major underestimation at the premium end of the spectrum. To protect model accuracy, I applied a strict filter to isolate genuine market behavior:

```python
# Filter out capped census blocks
df_clean = df_new_numeric[df_new_numeric['median_house_value'] < 500000]
```
![Transformation Comparison Proof](images/uncapped.png)

### 📊 The Transformation Proof: Visualizing Distribution Symmetry
#### Headline: Side-by-side distribution analysis proves why parametric power transformations outperform static math operators.

To find the absolute best way to normalize our skewed features, our pipeline evaluated three distinct states: Raw Data, a standard Square Root (`np.sqrt`) transformation, and the optimized Yeo-Johnson Power Transformation.



#### Example: The Search for the Optimal Curve
When looking at the plots side by side:
1. **Raw Volume Features:** Exhibited sharp cliffs on the left with long, volatile tails trailing out to the right, creating heavy algorithmic bias.
2. **Square Root Transformation:** While pulling the extreme values inward, it under-corrected the dataset, leaving a distinct, visible right-hand lean.
3. **Yeo-Johnson Transformation:** Successfully re-spaced the data coordinates into a near-perfectly symmetrical Gaussian bell curve centered at zero variance. 

This proves that instead of applying arbitrary math functions, utilizing an optimized power transformer guarantees our model receives perfectly balanced data distributions.

---
### Plotting the Skewness 
![Transformation Comparison Proof](images/plot_comparison_3_transf.png)

### 📊 Distribution Skewness Side-by-Side Comparison
|                    |   Raw Skewness |   Square Root Skewness |   Yeo-Johnson Skewness |
|:-------------------|---------------:|-----------------------:|-----------------------:|
| population         |         4.9614 |                 1.2313 |                 0.1112 |
| total_rooms        |         4.2263 |                 1.3833 |                 0.1201 |
| total_bedrooms     |         3.4806 |                 1.2286 |                 0.107  |
| households         |         3.4092 |                 1.137  |                 0.1089 |
| median_income      |         0.9138 |                 0.278  |                -0.0009 |
| median_house_value |         0.7952 |                 0.2729 |                -0.0232 |
---

## 🛠️ Key Engineering Features

### 1. Zero-Leakage Data Hygiene
* **The Problem:** Many baseline workflows execute global transformations (imputation, scaling) prior to dataset splitting. This leaks the variance, mean, and range of the test matrix into the model's training process.
* **The Architecture:** This pipeline immediately splits the data into an **80/20 train/test distribution**. Missing entries in `total_bedrooms` (207 records) are resolved by calculating the median strictly from the training dataset and projecting it forward.

### 2. Parametric Skew Remediation via Yeo-Johnson
* **The Limitation of Log (`log1p`):** Standard log transformations overcorrected heavily right-skewed volume features like `population` (raw skew: 4.93) into structural left-skew configurations (~ -1.0).
* **The Solution:** We implemented a parametric **Yeo-Johnson Power Transformation** to dynamically optimize lambda values per variable, drawing extreme distribution curves smoothly back into normal profiles.

### 3. Spatial Isolation
* Geographical attributes (`latitude` and `longitude`) along with `housing_median_age` are intentionally isolated from the power transformer to preserve unwarped spatial coordinate vectors.

---

## 📊 Performance & Skewness Scorecard

### Distribution Skew Correction
The pipeline centers highly asymmetrical metrics safely within the optimal symmetric threshold of **-0.5 to 0.5**:

| Feature Name | Raw Training Skew | Post-Transformation Skew | Engineering Action |
| :--- | :---: | :---: | :---: |
| `population` | **4.9358** | **0.1106** | Yeo-Johnson Transformed |
| `total_rooms` | **4.1473** | **0.1213** | Yeo-Johnson Transformed |
| `total_bedrooms` | **3.4595** | **0.1079** | Imputed + Transformed |
| `households` | **3.4104** | **0.1095** | Yeo-Johnson Transformed |
| `median_income` | **1.6466** | **-0.0025** | Yeo-Johnson Transformed |
| `latitude` | **0.4659** | **0.4659** | Isolated (Preserved Spatial) |

### Baseline vs. Challenger Model Outcome

| Framework Model | Root Mean Squared Error (RMSE) | R² Score | Result Status |
| :--- | :---: | :---: | :---: |
| **Linear Regression (Baseline)** | ~\$69,000.00 | ~0.6400 | Underfits Spatial Data |
| **Random Forest (Optimized)** | **~\$49,000.00** | **~0.8100** | **Production Winner** |

* **Architectural Insight:** Linear models attempt to evaluate latitude and longitude as flat lines, entirely missing regional coordinate groupings. The Random Forest easily establishes non-linear grid splits, creating high-value bounding boxes over coastal and metropolitan tech hubs to reduce total error by roughly \$20,000.

---

### Illustration of the Pearson correlation coefficients


![Training Feature Correlation Heatmap](images/corr_heatmap.png)



## 🚀 How to Run the Pipeline

### Prerequisites
Ensure you have Python 3.10+ and the required packages installed:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Execution
Run the complete automated pipeline using the terminal script entry:
```bash
python model_pipeline.py
```
