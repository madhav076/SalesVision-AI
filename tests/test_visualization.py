"""Unit tests for EDA plots and engine."""

import os
import pandas as pd
import pytest
from src.visualization.eda import EDAEngine
from src.utils.config import load_config

def test_eda_engine_run(tmp_path):
    config = load_config()
    config["paths"]["figures_dir"] = os.path.join(tmp_path, "figures")
    config["paths"]["reports_dir"] = os.path.join(tmp_path, "reports")

    df_dummy = pd.DataFrame({
        "Transaction_ID": ["TXN_001", "TXN_002", "TXN_003"],
        "Date": pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-03"]),
        "Store_Location": ["Urban", "Suburban", "Rural"],
        "Product_Category": ["Electronics", "Clothing", "Groceries"],
        "Unit_Price": [100.0, 50.0, 10.0],
        "Discount_Pct": [0.1, 0.05, 0.0],
        "Is_Promotion": [1, 0, 0],
        "Sales_Volume": [200.0, 150.0, 50.0]
    })

    eda_engine = EDAEngine(config)
    eda_engine.run(df_dummy)

    # Check exported files exist
    assert os.path.exists(os.path.join(tmp_path, "figures", "01_target_distribution.png"))
    assert os.path.exists(os.path.join(tmp_path, "figures", "08_correlation_heatmap.png"))
    assert os.path.exists(os.path.join(tmp_path, "reports", "eda_report.md"))
    assert os.path.exists(os.path.join(tmp_path, "reports", "dataset_profile.json"))
