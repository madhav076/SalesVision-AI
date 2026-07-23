"""
Preprocessing Pipeline Orchestrator for Sales Prediction System.
Coordinates train/test dataset splitting, fitting scikit-learn transformers on train set,
transforming evaluation set without data leakage, exporting processed splits, and saving artifacts.
"""

import os
import pandas as pd
from typing import Dict, Any, Tuple
from sklearn.model_selection import train_test_split

from src.utils.constants import COL_SALES, COL_DATE
from src.features.preprocessor import MasterPreprocessor
from src.utils.io import save_dataframe
from src.utils.logger import get_pipeline_logger

logger = get_pipeline_logger()

class PreprocessingPipeline:
    """
    Orchestrates Feature Transformation, Dataset Splitting, and Artifact Export.
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.paths = config.get("paths", {})
        self.interim_path = self.paths.get("interim_data", "data/interim/sales_interim.csv")
        self.processed_dir = self.paths.get("processed_data_dir", "data/processed")
        self.saved_models_dir = self.paths.get("saved_models_dir", "saved_models")
        
        self.split_params = config.get("split_params", {})
        self.test_size = self.split_params.get("test_size", 0.2)
        self.random_state = self.split_params.get("random_state", 42)
        self.shuffle = self.split_params.get("shuffle", True)

        self.preprocessor = MasterPreprocessor(config)

    def run(self, df_interim: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Executes preprocessing pipeline.
        
        Args:
            df_interim: Cleaned interim dataset.
            
        Returns:
            Tuple[X_train, X_test, y_train, y_test]
        """
        logger.info("==========================================")
        logger.info("   EXECUTION STAGE 2: PREPROCESSING PIPELINE")
        logger.info("==========================================")

        if COL_SALES not in df_interim.columns:
            raise KeyError(f"Target column '{COL_SALES}' not found in interim dataset.")

        # Temporal feature extraction before split to ensure proper temporal ordering if sorting
        df_interim = self.preprocessor.extract_temporal_features(df_interim)

        # Separate Features (X) and Target (y)
        X = df_interim.drop(columns=[COL_SALES])
        y = df_interim[COL_SALES]

        logger.info(f"Splitting dataset into Train ({100-self.test_size*100:.0f}%) and Test ({self.test_size*100:.0f}%)...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            shuffle=self.shuffle
        )

        logger.info(f"Train Shape: {X_train.shape}, Test Shape: {X_test.shape}")

        # 1. Fit and transform Train set
        # We temporarily attach target to fit MasterPreprocessor
        train_with_target = X_train.copy()
        train_with_target[COL_SALES] = y_train.values

        X_train_proc = self.preprocessor.fit_transform(train_with_target)
        X_train_proc = X_train_proc.drop(columns=[COL_SALES], errors="ignore")

        # 2. Transform Test set (Zero Leakage)
        test_with_target = X_test.copy()
        test_with_target[COL_SALES] = y_test.values

        X_test_proc = self.preprocessor.transform(test_with_target)
        X_test_proc = X_test_proc.drop(columns=[COL_SALES], errors="ignore")

        # Drop leftover ID columns from final processed ML datasets
        cols_to_drop = ["Transaction_ID", "Store_ID", "Product_ID", "Date"]
        X_train_proc = X_train_proc.drop(columns=[c for c in cols_to_drop if c in X_train_proc.columns])
        X_test_proc = X_test_proc.drop(columns=[c for c in cols_to_drop if c in X_test_proc.columns])

        # 3. Save Processed Datasets
        os.makedirs(self.processed_dir, exist_ok=True)
        save_dataframe(X_train_proc, os.path.join(self.processed_dir, "X_train.csv"))
        save_dataframe(X_test_proc, os.path.join(self.processed_dir, "X_test.csv"))
        save_dataframe(pd.DataFrame({COL_SALES: y_train}), os.path.join(self.processed_dir, "y_train.csv"))
        save_dataframe(pd.DataFrame({COL_SALES: y_test}), os.path.join(self.processed_dir, "y_test.csv"))

        logger.info(f"Saved processed train and test datasets to '{self.processed_dir}'")

        # 4. Save Serialized Preprocessor Artifacts
        self.preprocessor.save_artifacts(self.saved_models_dir)

        return X_train_proc, X_test_proc, y_train, y_test
