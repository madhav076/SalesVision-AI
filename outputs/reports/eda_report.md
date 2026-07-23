# Automated Exploratory Data Analysis (EDA) Report

## Executive Dataset Overview

- **Total Records**: 20,000
- **Total Columns**: 12
- **Numerical Columns**: 5
- **Categorical Columns**: 6
- **Memory Usage**: 2.74 MB
- **Duplicate Rows Detected**: 0

## Missing Values Summary

| Column | Missing Count | Missing Percentage (%) |
|---|---|---|
| `Transaction_ID` | 0 | 0.00% |
| `Date` | 0 | 0.00% |
| `Store_ID` | 0 | 0.00% |
| `Store_Location` | 585 | 2.93% |
| `Product_ID` | 0 | 0.00% |
| `Product_Category` | 0 | 0.00% |
| `Customer_Segment` | 562 | 2.81% |
| `Unit_Price` | 596 | 2.98% |
| `Discount_Pct` | 580 | 2.90% |
| `Is_Promotion` | 0 | 0.00% |
| `Is_Holiday` | 0 | 0.00% |
| `Sales_Volume` | 0 | 0.00% |

## Target Variable Analysis (Sales Volume)

- **Mean**: 58.63
- **Median**: 48.36
- **Std Dev**: 58.29
- **Min**: 1.00
- **Max**: 1350.84
- **Skewness**: 7.92

## Key Preprocessing Recommendations

1. **Imputation**: Median imputation for numerical attributes (`Unit_Price`, `Discount_Pct`) and mode for categorical features.
2. **Encoding**: One-Hot encoding for categorical attributes (`Store_Location`, `Product_Category`, `Customer_Segment`).
3. **Scaling**: Standard scaling on continuous features to prevent distance-based modeling bias.
4. **Outliers**: Apply IQR capping on extreme sales volumes to stabilize downstream regression loss functions.