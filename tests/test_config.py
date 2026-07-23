"""Unit tests for configuration loader and constants."""

import pytest
from src.utils.config import load_config
from src.utils.constants import COL_SALES, COL_PRICE, DEFAULT_RANDOM_SEED

def test_load_config():
    config = load_config()
    assert isinstance(config, dict)
    assert "project_name" in config
    assert "paths" in config
    assert "preprocessing" in config

def test_constants():
    assert COL_SALES == "Sales_Volume"
    assert COL_PRICE == "Unit_Price"
    assert DEFAULT_RANDOM_SEED == 42
