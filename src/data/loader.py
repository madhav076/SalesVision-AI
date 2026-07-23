"""
Data loader module for Sales Prediction System.
Handles loading raw, interim, and processed CSV datasets safely.
"""

import os
import pandas as pd
from typing import Optional

from src.utils.constants import COL_DATE
from src.utils.logger import get_pipeline_logger

logger = get_pipeline_logger()

class DataLoader:
    """
    Safely loads CSV data files into Pandas DataFrames.
    """
    def __init__(self, date_col: Optional[str] = COL_DATE):
        self.date_col = date_col

    def load_csv(self, file_path: str) -> pd.DataFrame:
        """
        Loads CSV dataset from specified path.
        
        Args:
            file_path: Absolute or relative path to CSV file.
            
        Returns:
            pd.DataFrame: Loaded dataset.
        """
        if not os.path.exists(file_path):
            logger.error(f"File not found: {file_path}")
            raise FileNotFoundError(f"Data file does not exist at {file_path}")

        logger.info(f"Loading data from: {file_path}")
        try:
            df = pd.read_csv(file_path)
            if self.date_col and self.date_col in df.columns:
                df[self.date_col] = pd.to_datetime(df[self.date_col], errors="coerce")
            logger.info(f"Successfully loaded dataset with shape: {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Failed to read CSV file {file_path}: {str(e)}")
            raise e
