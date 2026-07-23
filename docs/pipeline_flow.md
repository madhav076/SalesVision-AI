# Pipeline Execution Flow

This document details the step-by-step sequence of data transformation and artifact generation during pipeline execution.

## Execution Sequence

```
1. Master Ingestion & Generation
   └── Input: None (or raw CSV if provided)
   └── Output: data/raw/sales_data.csv & data/sample/sample_sales.csv (~20,000 rows)

2. Data Validation & Integrity Audit
   └── Input: data/raw/sales_data.csv
   └── Audit: Negative sales, invalid prices, future dates, duplicate IDs, missing ratios
   └── Output: outputs/reports/validation_summary.json & logs/validation.log

3. Interim Data Storage
   └── Action: Deduplication and basic sanity filtering
   └── Output: data/interim/sales_interim.csv

4. Train/Test Split
   └── Input: data/interim/sales_interim.csv
   └── Split: 80% Train, 20% Test (Stratified/Randomized with fixed random state 42)

5. Feature Preprocessing (Zero-Leakage Fit on Train Only)
   └── Fit: Imputer, Outlier Handler, Categorical Encoder, Scaler on X_train
   └── Transform: X_train and X_test transformed using fitted metrics
   └── Output Datasets: data/processed/X_train.csv, X_test.csv, y_train.csv, y_test.csv

6. Serialization of Reusable Preprocessing Artifacts
   └── Output Artifacts saved in saved_models/:
       ├── scaler.pkl
       ├── encoder.pkl
       ├── preprocessing_pipeline.pkl
       └── feature_names.json

7. Automated EDA & Reporting Engine
   └── Input: data/interim/sales_interim.csv
   └── Output Figures: 14 high-resolution plots (300 DPI) in outputs/figures/
   └── Output Reports: eda_report.md, eda_summary.json, feature_statistics.csv, correlation_matrix.csv in outputs/reports/
```
