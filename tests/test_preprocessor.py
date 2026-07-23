"""Unit tests for MasterPreprocessor and Feature Transformers."""

import os
import pandas as pd
import pytest
from src.features.preprocessor import MasterPreprocessor
from src.utils.config import load_config

def test_master_preprocessor_fit_transform(tmp_path):
    config = load_config()
    preprocessor = MasterPreprocessor(config)

    df_train = pd.DataFrame({
        "Transaction_ID": ["TXN_001", "TXN_002", "TXN_003"],
        "Date": ["2023-01-01", "2023-01-02", "2023-01-03"],
        "Store_ID": ["STR_01", "STR_02", "STR_01"],
        "Product_ID": ["PRD_01", "PRD_02", "PRD_03"],
        "Store_Location": ["Urban", "Suburban", None],
        "Product_Category": ["Electronics", "Clothing", "Groceries"],
        "Customer_Segment": ["Casual", "Regular", "VIP"],
        "Unit_Price": [100.0, None, 50.0],
        "Discount_Pct": [0.1, 0.2, 0.0],
        "Is_Promotion": [1, 0, 1],
        "Is_Holiday": [0, 0, 1],
        "Sales_Volume": [200.0, 150.0, 300.0]
    })

    # Fit & Transform
    df_proc = preprocessor.fit_transform(df_train)
    assert preprocessor.is_fitted is True
    assert df_proc.isnull().sum().sum() == 0  # Imputation verified

    # Save artifacts
    save_dir = os.path.join(tmp_path, "saved_models")
    preprocessor.save_artifacts(save_dir)
    assert os.path.exists(os.path.join(save_dir, "scaler.pkl"))
    assert os.path.exists(os.path.join(save_dir, "encoder.pkl"))
    assert os.path.exists(os.path.join(save_dir, "preprocessing_pipeline.pkl"))
    assert os.path.exists(os.path.join(save_dir, "feature_names.json"))
