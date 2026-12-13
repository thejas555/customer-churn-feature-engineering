# Customer Churn Feature Engineering & Preprocessing Pipeline

End-to-end exploratory data analysis, data quality remediation, feature construction, feature selection, dimensionality reduction evaluation, and a reusable, leakage-free `scikit-learn` preprocessing pipeline for subscription digital services customer churn prediction.

---

## Project Overview

- **Dataset:** `data/customer_churn_dataset.csv` — 5,000 customer accounts across 32 demographic, account, utilization, billing, support, and satisfaction variables.
- **Target Variable:** `Churn` (`0` = Retained [53.02%], `1` = Churned [46.98%]).
- **Focus:** Principled, leakage-free feature engineering with clear technical and business justification rather than black-box model tuning.

---

## Key Findings & Engineering Highlights

1. **Semantic `"None"` vs. True Missingness:**
   - Standard CSV parsing treats literal `"None"` strings as `NaN`, falsely flagging `Tech_Support_Tier` (49.28%) and `Internet_Service_Type` (14.96%) as missing.
   - Loading with `keep_default_na=False` preserves `"None"` as a valid service category and isolates the 5 features with true missing values (`Avg_Resolution_Time_Hours`, `Customer_Satisfaction_Score`, `Engagement_Index`, `Total_Charges`, `Marital_Status`).

2. **Leakage-Free Preprocessing Strategy:**
   - 80/20 stratified train/test split (`4,000` train / `1,000` test) performed prior to fitting any imputer, ratio, scaler, or encoder.
   - **Domain-Informed Imputation:** `Total_Charges` imputed via `Monthly_Charges * Tenure_Months * train_median_ratio` ($r = 0.9986$); skewed/ordinal numeric fields imputed via median with binary missingness flags; `Marital_Status` imputed as `"Unknown"`.
   - **Skewness & Scaling:** `log1p` transformation on heavily right-skewed positive features (`Avg_Resolution_Time_Hours` skew `3.66`, `Avg_Daily_Usage_Minutes` skew `3.19`, `Inactivity_Days`, `Total_Charges`), `OneHotEncoder(drop='first', handle_unknown='ignore')` for nominals, and `StandardScaler` for numeric features.

3. **Feature Construction & Selection:**
   - Engineered 6 domain-grounded features: `High_Risk_M2M_New`, `Active_Engagement_Ratio`, `Service_Friction_Score`, `Usage_Per_Login`, `Unresolved_Ticket_Ratio`, and `Charges_Per_Streaming_Service`.
   - Pruned `Customer_ID`, near-collinear columns (`Tenure_Years` $r=0.9998$, `Estimated_Annual_Charges` $r=0.9994$), deterministic bins (`Charge_Band`, `Tenure_Segment`), and low-signal `Spend_Growth_Ratio`.

4. **Dimensionality Reduction & Reusable Pipeline:**
   - Evaluated PCA on the 23 scaled numeric/engineered features (14 components for 90% variance, 15 for 95%). Retained the interpretable feature space by default (`use_pca=False`) with an optional `use_pca=True` toggle.
   - Encapsulated all steps into a single `scikit-learn` `Pipeline` (`DomainFeatureEngineer` → `ColumnTransformer` → optional `PCA`), producing clean `(4000, 48)` train and `(1000, 48)` test matrices with `0` NaNs.

---

## Visual Highlights

### 1. Churn Distribution & Key Categorical Drivers
![Churn Distribution and Key Categoricals](report_figures/fig1_churn_categoricals.png)

### 2. True Missingness vs. Semantic `"None"`
![True Missing Value Percentages](report_figures/fig2_missing_values.png)

### 3. Numeric Distributions & Skewness Remediation (`log1p`)
![Numeric Distributions](report_figures/fig3_numeric_distributions.png)
![Before and After log1p Transformation](report_figures/fig5_log_transform_comparison.png)

### 4. Correlation Heatmap & Feature Selection (Mutual Information)
![Numeric Correlation Heatmap](report_figures/fig4_correlation_heatmap.png)
![Top 15 Features by Mutual Information](report_figures/fig6_feature_selection_mi.png)

### 5. PCA Explained Variance Evaluation
![PCA Scree and Cumulative Explained Variance](report_figures/fig7_pca_variance.png)

---

## Repository Structure

```text
.
├── README.md
├── .gitignore
├── data/
│   └── customer_churn_dataset.csv       # Raw dataset (5,000 rows × 32 columns)
├── feature_engineering_churn.ipynb      # End-to-end executable notebook (Parts A–E)
├── Feature_Engineering_Report.pdf       # Concise 5-page technical report
└── report_figures/                      # Generated EDA and feature analysis charts
```

---

## Quick Start

```bash
# Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn jupyter nbconvert

# Launch or execute the notebook
jupyter notebook feature_engineering_churn.ipynb
```
