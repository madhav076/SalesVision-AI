"""Unit tests for SalesPredictor inference engine."""

import os
import pandas as pd
import pytest
from src.models.predictor import SalesPredictor
from src.utils.io import save_pickle

def test_sales_predictor_missing_artifacts(tmp_path):
    with pytest.raises(FileNotFoundError):
        SalesPredictor(saved_models_dir=str(tmp_path))
