"""
Data Pipeline Orchestrator for Sales Prediction System.
Handles raw data generation/loading, validation, deduplication, and interim storage.
"""

import os
import pandas as pd
from typing import Dict, Any, Tuple

from src.utils.constants import COL_TRANSACTION_ID
from src.data.generator import SyntheticDataGenerator
from src.data.loader import DataLoader
from src.data.validator import DataValidator
from src.utils.io import save_dataframe, save_json, save_text
from src.utils.logger import get_pipeline_logger

logger = get_pipeline_logger()

class DataPipeline:
    """
    Orchestrates Data Ingestion, Validation, and Interim Dataset saving.
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.paths = config.get("paths", {})
        self.raw_path = self.paths.get("raw_data", "data/raw/sales_data.csv")
        self.interim_path = self.paths.get("interim_data", "data/interim/sales_interim.csv")
        self.sample_path = self.paths.get("sample_data", "data/sample/sample_sales.csv")
        self.reports_dir = self.paths.get("reports_dir", "outputs/reports")

        self.loader = DataLoader()
        self.validator = DataValidator(config)

    def run(self) -> pd.DataFrame:
        """
        Executes data pipeline stage.
        """
        logger.info("==========================================")
        logger.info("   EXECUTION STAGE 1: DATA PIPELINE")
        logger.info("==========================================")

        # 1. Ingestion / Generation if raw dataset does not exist
        if not os.path.exists(self.raw_path):
            logger.info(f"Raw dataset not found at {self.raw_path}. Generating synthetic dataset...")
            gen_cfg = self.config.get("dataset_generator", {})
            generator = SyntheticDataGenerator(seed=self.config.get("random_seed", 42))
            df_raw = generator.generate(
                num_samples=gen_cfg.get("num_samples", 20000),
                missing_ratio=gen_cfg.get("missing_ratio", 0.03),
                duplicate_ratio=gen_cfg.get("duplicate_ratio", 0.01),
                outlier_ratio=gen_cfg.get("outlier_ratio", 0.015)
            )
            save_dataframe(df_raw, self.raw_path)
            # Save a sample subset for fast testing
            save_dataframe(df_raw.head(500), self.sample_path)
            logger.info(f"Saved raw dataset to {self.raw_path} and sample to {self.sample_path}")
        else:
            logger.info(f"Loading raw dataset from {self.raw_path}...")
            df_raw = self.loader.load_csv(self.raw_path)

        # 2. Data Validation
        is_valid, validation_report = self.validator.validate(df_raw)
        
        # Save Validation Reports
        val_report_path = os.path.join(self.reports_dir, "validation_summary.json")
        save_json(validation_report, val_report_path)
        logger.info(f"Saved validation summary report to {val_report_path}")

        # 3. Clean & Deduplicate for Interim Stage
        df_interim = df_raw.copy()
        if COL_TRANSACTION_ID in df_interim.columns:
            dups_count = df_interim.duplicated(subset=[COL_TRANSACTION_ID]).sum()
            if dups_count > 0:
                logger.info(f"Removing {dups_count} duplicate transaction rows for interim storage...")
                df_interim = df_interim.drop_duplicates(subset=[COL_TRANSACTION_ID]).reset_index(drop=True)

        # Remove negative sales values if present
        if "Sales_Volume" in df_interim.columns:
            neg_mask = df_interim["Sales_Volume"] < 0
            if neg_mask.sum() > 0:
                logger.info(f"Filtering out {neg_mask.sum()} negative sales rows...")
                df_interim = df_interim[~neg_mask].reset_index(drop=True)

        # Save to Interim
        save_dataframe(df_interim, self.interim_path)
        logger.info(f"Interim cleaned dataset successfully saved to: {self.interim_path}")

        return df_interim
