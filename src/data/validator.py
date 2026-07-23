"""
Data Validation Module for Sales Prediction System.
Performs production-grade schema and data integrity checks, including negative sales/price detection,
future date checks, primary key duplicates, invalid categorical enums, missing value ratios, and domain ranges.
Generates structured validation summary reports.
"""

import datetime
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple

from src.utils.constants import (
    COL_TRANSACTION_ID, COL_DATE, COL_PRICE, COL_DISCOUNT, COL_SALES,
    VALID_STORE_LOCATIONS, VALID_PRODUCT_CATEGORIES, VALID_CUSTOMER_SEGMENTS,
    COL_STORE_LOCATION, COL_CATEGORY, COL_CUSTOMER_SEGMENT
)
from src.utils.logger import get_validation_logger

logger = get_validation_logger()

class DataValidator:
    """
    Validates dataset integrity and produces comprehensive validation status reports.
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.val_cfg = config.get("validation", {})
        self.max_missing_pct = self.val_cfg.get("max_missing_pct", 0.30)
        self.price_min = self.val_cfg.get("price_min", 0.01)
        self.discount_min = self.val_cfg.get("discount_min", 0.0)
        self.discount_max = self.val_cfg.get("discount_max", 1.0)

    def validate(self, df: pd.DataFrame) -> Tuple[bool, Dict[str, Any]]:
        """
        Runs complete suite of data validation checks.
        
        Args:
            df: Input pandas DataFrame.
            
        Returns:
            Tuple[bool, Dict[str, Any]]: (is_valid, validation_report_dict)
        """
        logger.info("Starting data validation pipeline...")
        report: Dict[str, Any] = {
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "checks_passed": True,
            "issues": [],
            "warnings": [],
            "metrics": {}
        }

        # 1. Target Column Validation
        if COL_SALES not in df.columns:
            msg = f"Target column '{COL_SALES}' is missing from the dataset!"
            logger.error(msg)
            report["issues"].append(msg)
            report["checks_passed"] = False
        else:
            null_target = df[COL_SALES].isnull().sum()
            if null_target > 0:
                msg = f"Target column '{COL_SALES}' contains {null_target} missing values."
                logger.warning(msg)
                report["warnings"].append(msg)

        # 2. Duplicate Primary Identifiers Check
        if COL_TRANSACTION_ID in df.columns:
            duplicate_ids = df[COL_TRANSACTION_ID].duplicated().sum()
            report["metrics"]["duplicate_transaction_ids"] = int(duplicate_ids)
            if duplicate_ids > 0:
                msg = f"Found {duplicate_ids} duplicate '{COL_TRANSACTION_ID}' entries."
                logger.warning(msg)
                report["warnings"].append(msg)

        # 3. Negative Sales Values Check
        if COL_SALES in df.columns:
            negative_sales = (df[COL_SALES] < 0).sum()
            report["metrics"]["negative_sales_count"] = int(negative_sales)
            if negative_sales > 0:
                msg = f"Found {negative_sales} negative sales values."
                logger.error(msg)
                report["issues"].append(msg)
                report["checks_passed"] = False

        # 4. Invalid Prices Check
        if COL_PRICE in df.columns:
            invalid_prices = (df[COL_PRICE] < self.price_min).sum()
            report["metrics"]["invalid_price_count"] = int(invalid_prices)
            if invalid_prices > 0:
                msg = f"Found {invalid_prices} rows with price below threshold {self.price_min}."
                logger.error(msg)
                report["issues"].append(msg)

        # 5. Numeric Range Validation (Discounts)
        if COL_DISCOUNT in df.columns:
            invalid_discounts = ((df[COL_DISCOUNT] < self.discount_min) | (df[COL_DISCOUNT] > self.discount_max)).sum()
            report["metrics"]["invalid_discount_count"] = int(invalid_discounts)
            if invalid_discounts > 0:
                msg = f"Found {invalid_discounts} rows with discounts outside range [{self.discount_min}, {self.discount_max}]."
                logger.warning(msg)
                report["warnings"].append(msg)

        # 6. Future Dates Check
        if COL_DATE in df.columns:
            now = pd.to_datetime("now")
            future_dates = (df[COL_DATE] > now).sum()
            report["metrics"]["future_date_count"] = int(future_dates)
            if future_dates > 0:
                msg = f"Found {future_dates} future transaction dates."
                logger.warning(msg)
                report["warnings"].append(msg)

        # 7. Invalid Categorical Values Check
        cat_checks = [
            (COL_STORE_LOCATION, VALID_STORE_LOCATIONS),
            (COL_CATEGORY, VALID_PRODUCT_CATEGORIES),
            (COL_CUSTOMER_SEGMENT, VALID_CUSTOMER_SEGMENTS),
        ]
        for col, valid_enums in cat_checks:
            if col in df.columns:
                invalid_cats = df[col].dropna().apply(lambda x: x not in valid_enums).sum()
                if invalid_cats > 0:
                    msg = f"Column '{col}' has {invalid_cats} invalid categorical entries not in {valid_enums}."
                    logger.warning(msg)
                    report["warnings"].append(msg)

        # 8. Missing Value Percentage Per Column
        missing_summary = {}
        for col in df.columns:
            missing_count = int(df[col].isnull().sum())
            missing_pct = float(missing_count / len(df))
            missing_summary[col] = {
                "missing_count": missing_count,
                "missing_pct": round(missing_pct, 4)
            }
            if missing_pct > self.max_missing_pct:
                msg = f"Column '{col}' exceeds maximum missing threshold with {missing_pct*100:.1f}% nulls."
                logger.error(msg)
                report["issues"].append(msg)
                report["checks_passed"] = False

        report["missing_summary"] = missing_summary
        logger.info(f"Validation completed. Passed: {report['checks_passed']}, Issues: {len(report['issues'])}, Warnings: {len(report['warnings'])}")

        return report["checks_passed"], report
