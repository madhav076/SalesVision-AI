# Data Preprocessing Specifications

This document outlines the mathematical formulas, strategies, and transformations applied in the Sales Prediction preprocessing pipeline.

## 1. Missing Value Imputation
- **Numerical Features** (`Unit_Price`, `Discount_Pct`):
  $$\text{Imputed}(x) = \text{Median}(X_{\text{train}})$$
  *Rationale*: Median is robust against skewed sales distributions and extreme outlier prices.
- **Categorical Features** (`Store_Location`, `Customer_Segment`, `Product_Category`):
  $$\text{Imputed}(x) = \text{Mode}(X_{\text{train}})$$

## 2. Outlier Capping (Interquartile Range)
For each continuous numerical feature $X$:
$$Q_1 = P_{25}(X_{\text{train}}), \quad Q_3 = P_{75}(X_{\text{train}})$$
$$\text{IQR} = Q_3 - Q_1$$
$$\text{Lower Bound} = Q_1 - 1.5 \times \text{IQR}$$
$$\text{Upper Bound} = Q_3 + 1.5 \times \text{IQR}$$
$$\tilde{x} = \min(\max(x, \text{Lower Bound}), \text{Upper Bound})$$

## 3. Categorical Encoding (One-Hot Encoding)
Categorical categories $C = \{c_1, c_2, \dots, c_k\}$ are expanded into binary indicator columns:
$$I_i(x) = \begin{cases} 1 & \text{if } x = c_i \\ 0 & \text{otherwise} \end{cases}$$
Unseen categories during evaluation/inference are assigned 0 vectors (`handle_unknown='ignore'`).

## 4. Feature Scaling (Standardization)
$$z = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$$
Where $\mu_{\text{train}}$ and $\sigma_{\text{train}}$ are computed strictly on training data split.
