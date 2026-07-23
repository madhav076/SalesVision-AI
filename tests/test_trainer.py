"""Unit tests for ModelTrainer and ModelFactory."""

import os
import pandas as pd
import pytest
from src.models.model_factory import ModelFactory
from src.models.trainer import ModelTrainer
from src.utils.config import load_config

def test_model_factory_instantiation():
    models = ModelFactory.get_models(seed=42)
    assert "Linear Regression" in models
    assert "Ridge Regression" in models
    assert "Random Forest" in models
    assert len(models) >= 9

def test_model_trainer_run(tmp_path):
    config = load_config()
    config["paths"]["saved_models_dir"] = os.path.join(tmp_path, "saved_models")
    config["paths"]["reports_dir"] = os.path.join(tmp_path, "reports")
    config["paths"]["figures_dir"] = os.path.join(tmp_path, "figures")
    config["paths"]["experiments_dir"] = os.path.join(tmp_path, "experiments")
    config["training"]["cv_folds"] = 2
    config["training"]["n_iter_random_search"] = 2

    # Simple synthetic train/test matrices
    X_train = pd.DataFrame({
        "Price": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        "Discount": [0.1, 0.2, 0.1, 0.0, 0.3, 0.1]
    })
    y_train = pd.Series([100.0, 180.0, 290.0, 410.0, 490.0, 610.0])

    X_test = pd.DataFrame({
        "Price": [25.0, 45.0],
        "Discount": [0.15, 0.05]
    })
    y_test = pd.Series([240.0, 440.0])

    trainer = ModelTrainer(config)
    winning_model, metadata, df_comp = trainer.train_and_evaluate_all(
        X_train, X_test, y_train, y_test
    )

    assert winning_model is not None
    assert "best_model_name" in metadata
    assert len(df_comp) >= 9
    assert os.path.exists(os.path.join(tmp_path, "saved_models", "best_model.pkl"))
    assert os.path.exists(os.path.join(tmp_path, "saved_models", "model_metadata.json"))
