"""Unit tests for data loader module."""

import os
import pandas as pd
import pytest
from src.data.loader import DataLoader

def test_load_csv_file_not_found():
    loader = DataLoader()
    with pytest.raises(FileNotFoundError):
        loader.load_csv("non_existent_directory/invalid_file.csv")

def test_load_csv_valid(tmp_path):
    # Create temporary CSV file
    file_path = os.path.join(tmp_path, "test_sales.csv")
    df_dummy = pd.DataFrame({
        "Transaction_ID": ["TXN_001", "TXN_002"],
        "Date": ["2023-01-01", "2023-01-02"],
        "Sales_Volume": [100.0, 150.0]
    })
    df_dummy.to_csv(file_path, index=False)

    loader = DataLoader()
    df_loaded = loader.load_csv(file_path)
    assert len(df_loaded) == 2
    assert "Date" in df_loaded.columns
    assert pd.api.types.is_datetime64_any_dtype(df_loaded["Date"])
