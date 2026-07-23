"""
Master Preprocessor Orchestrator for Sales Prediction System.
Encapsulates temporal feature engineering, missing value imputation, outlier handling,
one-hot encoding, and feature scaling into a unified, serializable scikit-learn compatible object.
Exports artifacts to saved_models/ for zero-leakage inference reuse.
"""

import os
import pandas as pd
from typing import Dict, Any, Tuple, List

from src.utils.constants import (
    COL_DATE, COL_YEAR, COL_MONTH, COL_DAY_OF_WEEK, COL_IS_WEEKEND,
    COL_TRANSACTION_ID, COL_STORE_ID, COL_PRODUCT_ID, COL_SALES,
    CATEGORICAL_FEATURES, NUMERICAL_FEATURES,
    SCALER_FILE, ENCODER_FILE, PIPELINE_FILE, FEATURE_NAMES_FILE
)
from src.features.missing import MissingValueImputer
from src.features.outliers import OutlierHandler
from src.features.encoders import CategoricalEncoder
from src.features.scalers import FeatureScaler
from src.utils.io import save_pickle, save_json
from src.utils.logger import get_pipeline_logger

logger = get_pipeline_logger()

class MasterPreprocessor:
    """
    Unified Preprocessing pipeline for training and inference datasets.
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.prep_cfg = config.get("preprocessing", {})
        
        self.imputer = MissingValueImputer(
            num_strategy=self.prep_cfg.get("numerical_imputation", "median"),
            cat_strategy=self.prep_cfg.get("categorical_imputation", "mode")
        )
        self.outlier_handler = OutlierHandler(
            strategy=self.prep_cfg.get("outlier_strategy", "iqr_capping"),
            iqr_multiplier=self.prep_cfg.get("iqr_multiplier", 1.5)
        )
        self.encoder = CategoricalEncoder()
        self.scaler = FeatureScaler(method=self.prep_cfg.get("scaling_method", "standard"))

        self.categorical_cols = CATEGORICAL_FEATURES.copy()
        self.numerical_cols = NUMERICAL_FEATURES.copy()
        self.feature_names_: List[str] = []
        self.is_fitted = False

    def extract_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extracts temporal features from Date column if present."""
        df_out = df.copy()
        if COL_DATE in df_out.columns:
            df_out[COL_DATE] = pd.to_datetime(df_out[COL_DATE], errors="coerce")
            df_out[COL_YEAR] = df_out[COL_DATE].dt.year
            df_out[COL_MONTH] = df_out[COL_DATE].dt.month
            df_out[COL_DAY_OF_WEEK] = df_out[COL_DATE].dt.dayofweek
            df_out[COL_IS_WEEKEND] = np_is_weekend = (df_out[COL_DAY_OF_WEEK] >= 5).astype(int)
        return df_out

    def fit_transform(
        self,
        df_train: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Fits all transformers on training data and transforms training set.
        """
        logger.info("Fitting MasterPreprocessor on training split...")
        df_proc = self.extract_temporal_features(df_train)

        # 1. Missing Value Imputation
        df_proc = self.imputer.fit_transform(df_proc, self.numerical_cols, self.categorical_cols)

        # 2. Outlier Handling on Numerical Features
        df_proc = self.outlier_handler.fit_transform(df_proc, self.numerical_cols)

        # 3. Categorical One-Hot Encoding
        df_proc = self.encoder.fit_transform(df_proc, self.categorical_cols)

        # Update active numerical columns after dropping non-feature IDs
        cols_to_drop = [COL_TRANSACTION_ID, COL_STORE_ID, COL_PRODUCT_ID, COL_DATE, COL_SALES]
        active_features = [c for c in df_proc.columns if c not in cols_to_drop]

        # 4. Feature Scaling on active numerical features
        df_proc = self.scaler.fit_transform(df_proc, active_features)

        self.feature_names_ = [c for c in df_proc.columns if c not in cols_to_drop]
        self.is_fitted = True

        logger.info(f"MasterPreprocessor fitted successfully. Final feature count: {len(self.feature_names_)}")
        return df_proc

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transforms test or inference DataFrame using fitted transformers.
        """
        if not self.is_fitted:
            raise RuntimeError("MasterPreprocessor must be fitted before calling transform!")

        logger.info("Transforming evaluation/test dataset...")
        df_proc = self.extract_temporal_features(df)
        df_proc = self.imputer.transform(df_proc)
        df_proc = self.outlier_handler.transform(df_proc)
        df_proc = self.encoder.transform(df_proc)

        cols_to_drop = [COL_TRANSACTION_ID, COL_STORE_ID, COL_PRODUCT_ID, COL_DATE, COL_SALES]
        active_features = [c for c in df_proc.columns if c not in cols_to_drop]

        df_proc = self.scaler.transform(df_proc)
        return df_proc

    def save_artifacts(self, saved_models_dir: str = "saved_models") -> None:
        """
        Serializes scaler, encoder, master pipeline, and feature names list.
        """
        os.makedirs(saved_models_dir, exist_ok=True)
        logger.info(f"Saving preprocessing artifacts to '{saved_models_dir}'...")

        save_pickle(self.scaler, os.path.join(saved_models_dir, SCALER_FILE))
        save_pickle(self.encoder, os.path.join(saved_models_dir, ENCODER_FILE))
        save_pickle(self, os.path.join(saved_models_dir, PIPELINE_FILE))
        save_json(self.feature_names_, os.path.join(saved_models_dir, FEATURE_NAMES_FILE))

        logger.info("All preprocessing artifacts serialized successfully.")
