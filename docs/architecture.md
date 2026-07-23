# System Architecture - Sales Prediction System

## System Overview

The Sales Prediction System is built as a production-ready, highly modular Python application following standard machine learning engineering best practices. It decouples data ingestion, data validation, feature preprocessing, pipeline orchestration, exploratory data analysis, and artifact serialization.

## Core Architectural Components

```
                   +-----------------------+
                   |  config.yaml /        |
                   |  constants.py         |
                   +-----------+-----------+
                               |
                               v
                   +-----------------------+
                   |     train.py CLI      |
                   +-----------+-----------+
                               |
        +----------------------+----------------------+
        |                      |                      |
        v                      v                      v
+---------------+      +---------------+      +---------------+
| Data Pipeline |----> | Preprocessing |----> |  EDA Engine   |
| (data_pipe.py)|      | (prep_pipe.py)|      |   (eda.py)    |
+-------+-------+      +-------+-------+      +-------+-------+
        |                      |                      |
        v                      v                      v
data/interim/          data/processed/        outputs/figures/
                       saved_models/          outputs/reports/
```

### Module Responsibilities

1. **Config & Constants Layer (`configs/config.yaml`, `src/utils/constants.py`)**
   - Centralizes project parameters, thresholds, paths, and field mappings.
   - Eliminates hardcoded values across the codebase.

2. **Data Ingestion & Validation (`src/data/`)**
   - `generator.py`: Produces realistic synthetic retail dataset (~20k rows) with real-world features (seasonality, holiday spikes, discounts).
   - `loader.py`: Handles safe CSV ingestion with date parsing.
   - `validator.py`: Executes schema, null-ratio, future-date, and negative value checks.

3. **Feature Engineering & Transformation (`src/features/`)**
   - `missing.py`: Handles numerical and categorical imputation without leakage.
   - `outliers.py`: Applies IQR outlier detection and quantile capping.
   - `encoders.py`: Scikit-Learn OneHotEncoder wrapper.
   - `scalers.py`: StandardScaler / MinMaxScaler wrappers.
   - `preprocessor.py`: Unified transformer pipeline class exported to `saved_models/`.

4. **Pipeline Orchestration (`src/pipeline/`)**
   - `data_pipeline.py`: Orchestrates Ingestion $\rightarrow$ Validation $\rightarrow$ Interim Storage.
   - `preprocessing_pipeline.py`: Orchestrates Train/Test Split $\rightarrow$ Preprocessing $\rightarrow$ Processed Storage $\rightarrow$ Artifact Serialization.

5. **Exploratory Data Analysis (`src/visualization/`)**
   - `plots.py`: Reusable Seaborn figure generators.
   - `eda.py`: Master engine exporting 14+ high-resolution plots, statistical summaries, and Markdown analytical reports.
