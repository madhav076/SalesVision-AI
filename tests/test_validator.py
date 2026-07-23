"""Unit tests for data validator module."""

import pandas as pd
import pytest
from src.data.validator import DataValidator
from src.utils.config import load_config

def test_data_validator_valid_dataset():
    config = load_config()
    validator = DataValidator(config)
    
    df_valid = pd.DataFrame({
        "Transaction_ID": ["TXN_001", "TXN_002"],
        "Date": pd.to_datetime(["2023-01-01", "2023-01-02"]),
        "Unit_Price": [10.0, 20.0],
        "Discount_Pct": [0.05, 0.10],
        "Store_Location": ["Urban", "Suburban"],
        "Product_Category": ["Electronics", "Clothing"],
        "Customer_Segment": ["Casual", "VIP"],
        "Sales_Volume": [100.0, 200.0]
    })
    
    is_valid, report = validator.validate(df_valid)
    assert is_valid is True
    assert len(report["issues"]) == 0

def test_data_validator_negative_sales():
    config = load_config()
    validator = DataValidator(config)
    
    df_invalid = pd.DataFrame({
        "Transaction_ID": ["TXN_001"],
        "Date": pd.to_datetime(["2023-01-01"]),
        "Unit_Price": [10.0],
        "Sales_Volume": [-50.0]  # Invalid negative sales
    })
    
    is_valid, report = validator.validate(df_invalid)
    assert is_valid is False
    assert any("negative sales" in issue.lower() for issue in report["issues"])
