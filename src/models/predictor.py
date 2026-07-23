"""
Production Prediction Engine for Sales Prediction System.
Provides reusable inference utilities supporting single transaction dictionary prediction,
batch DataFrame prediction, and CSV file prediction.
"""

import os
import pandas as pd
import numpy as np
from typing import Dict, Any, Union, List

from src.utils.constants import BEST_MODEL_FILE, PIPELINE_FILE
from src.utils.io import load_pickle, save_dataframe
from src.utils.logger import get_pipeline_logger

logger = get_pipeline_logger()

class SalesPredictor:
    """
    Production-ready Sales Prediction Inference Engine.
    """
    def __init__(
        self,
        saved_models_dir: str = "saved_models"
    ):
        self.saved_models_dir = saved_models_dir
        self.model_path = os.path.join(saved_models_dir, BEST_MODEL_FILE)
        self.preprocessor_path = os.path.join(saved_models_dir, PIPELINE_FILE)

        self._load_artifacts()

    def _load_artifacts(self) -> None:
        """Loads serialized best model and master preprocessor."""
        if not os.path.exists(self.model_path) or not os.path.exists(self.preprocessor_path):
            raise FileNotFoundError(
                f"Prediction artifacts missing! Ensure model is trained and saved in '{self.saved_models_dir}'."
            )
        logger.info(f"Loading prediction artifacts from '{self.saved_models_dir}'...")
        self.model = load_pickle(self.model_path)
        self.preprocessor = load_pickle(self.preprocessor_path)

    def predict_dataframe(self, df: pd.DataFrame) -> np.ndarray:
        """
        Predicts sales volumes for a raw or un-preprocessed pandas DataFrame.
        """
        logger.info(f"Transforming input DataFrame ({len(df)} rows) for prediction...")
        df_proc = self.preprocessor.transform(df)
        
        # Ensure feature alignment with fitted feature names
        if hasattr(self.preprocessor, "feature_names_"):
            cols = [c for c in self.preprocessor.feature_names_ if c in df_proc.columns]
            df_proc = df_proc[cols]

        predictions = self.model.predict(df_proc)
        return np.maximum(0.0, np.round(predictions, 2))

    def predict_single(self, input_dict: Dict[str, Any]) -> float:
        """
        Predicts sales volume for a single transaction dictionary.
        """
        df_single = pd.DataFrame([input_dict])
        preds = self.predict_dataframe(df_single)
        return float(preds[0])

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Predicts sales volume for batch DataFrame and attaches 'Predicted_Sales' column.
        """
        df_out = df.copy()
        preds = self.predict_dataframe(df)
        df_out["Predicted_Sales"] = preds
        return df_out

    def predict_csv(self, input_csv_path: str, output_csv_path: str) -> pd.DataFrame:
        """
        Reads input CSV file, executes predictions, and exports output CSV file.
        """
        if not os.path.exists(input_csv_path):
            raise FileNotFoundError(f"Input prediction CSV file not found: {input_csv_path}")

        logger.info(f"Running batch CSV prediction for '{input_csv_path}'...")
        df_in = pd.read_csv(input_csv_path)
        df_pred = self.predict_batch(df_in)

        save_dataframe(df_pred, output_csv_path)
        logger.info(f"Saved prediction results to '{output_csv_path}'.")
        return df_pred
