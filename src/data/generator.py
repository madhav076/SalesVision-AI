"""
Synthetic Data Generator for Sales Prediction System.
Generates ~20,000 realistic retail transaction records with seasonality, weekend effects,
holiday spikes, promotional discounts, customer segments, missing values, duplicates, and outliers.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional

from src.utils.constants import (
    COL_TRANSACTION_ID, COL_DATE, COL_STORE_ID, COL_STORE_LOCATION,
    COL_PRODUCT_ID, COL_CATEGORY, COL_CUSTOMER_SEGMENT, COL_PRICE,
    COL_DISCOUNT, COL_PROMOTION, COL_HOLIDAY, COL_SALES,
    VALID_STORE_LOCATIONS, VALID_PRODUCT_CATEGORIES, VALID_CUSTOMER_SEGMENTS
)
from src.utils.logger import get_pipeline_logger

logger = get_pipeline_logger()

class SyntheticDataGenerator:
    """
    Generates realistic retail sales dataset for training and demonstration.
    """
    def __init__(self, seed: int = 42):
        self.seed = seed
        np.random.seed(self.seed)

    def generate(
        self,
        num_samples: int = 20000,
        missing_ratio: float = 0.03,
        duplicate_ratio: float = 0.01,
        outlier_ratio: float = 0.015
    ) -> pd.DataFrame:
        """
        Generates synthetic sales dataframe.
        """
        logger.info(f"Generating {num_samples} realistic retail sales records...")

        # 1. Dates spanning 2 years
        start_date = pd.to_datetime("2023-01-01")
        dates = start_date + pd.to_timedelta(np.random.randint(0, 730, size=num_samples), unit="D")
        dates = pd.Series(dates).sort_values().reset_index(drop=True)

        # 2. Categorical features
        categories = np.random.choice(VALID_PRODUCT_CATEGORIES, size=num_samples, p=[0.2, 0.25, 0.3, 0.15, 0.1])
        store_locations = np.random.choice(VALID_STORE_LOCATIONS, size=num_samples, p=[0.5, 0.35, 0.15])
        customer_segments = np.random.choice(VALID_CUSTOMER_SEGMENTS, size=num_samples, p=[0.55, 0.35, 0.10])
        store_ids = [f"STR_{np.random.randint(100, 120):03d}" for _ in range(num_samples)]
        product_ids = [f"PRD_{np.random.randint(1000, 1500):04d}" for _ in range(num_samples)]
        transaction_ids = [f"TXN_{i+100000:06d}" for i in range(num_samples)]

        # Base prices per category
        category_price_ranges = {
            "Electronics": (150.0, 1200.0),
            "Clothing": (20.0, 150.0),
            "Groceries": (3.0, 45.0),
            "Home & Kitchen": (35.0, 350.0),
            "Beauty & Care": (12.0, 110.0),
        }

        prices = np.array([
            np.round(np.random.uniform(*category_price_ranges[cat]), 2)
            for cat in categories
        ])

        # 3. Promotions & Discounts
        is_promotion = np.random.choice([0, 1], size=num_samples, p=[0.7, 0.3])
        discounts = np.where(
            is_promotion == 1,
            np.round(np.random.uniform(0.10, 0.40, size=num_samples), 2),
            np.round(np.random.uniform(0.00, 0.10, size=num_samples), 2)
        )

        # 4. Temporal / Holiday Signals
        day_of_week = dates.dt.dayofweek
        is_weekend = np.where(day_of_week >= 5, 1, 0)
        month = dates.dt.month

        # Holiday flags (Nov-Dec shopping season + random holidays)
        is_holiday = np.where(
            (month.isin([11, 12])) & (dates.dt.day.isin([24, 25, 26, 31]) | (np.random.rand(num_samples) < 0.05)),
            1, 0
        )

        # 5. Target Variable Generation (Sales Volume & Revenue)
        # Base demand based on price elasticity (log scale inverse)
        base_demand = np.maximum(5, np.random.normal(50, 10, size=num_samples) - (np.log1p(prices) * 4))
        
        # Multipliers
        location_mult = np.where(store_locations == "Urban", 1.3, np.where(store_locations == "Suburban", 1.1, 0.85))
        segment_mult = np.where(customer_segments == "VIP", 1.4, np.where(customer_segments == "Regular", 1.15, 0.9))
        promo_mult = 1.0 + (discounts * 1.5) + (is_promotion * 0.3)
        weekend_mult = 1.0 + (is_weekend * 0.25)
        holiday_mult = 1.0 + (is_holiday * 0.6)
        seasonality_mult = 1.0 + 0.2 * np.sin(2 * np.pi * month / 12)

        # Final calculated Sales Volume
        raw_sales = base_demand * location_mult * segment_mult * promo_mult * weekend_mult * holiday_mult * seasonality_mult
        noise = np.random.normal(0, 3.0, size=num_samples)
        sales_volume = np.maximum(1.0, np.round(raw_sales + noise, 2))

        df = pd.DataFrame({
            COL_TRANSACTION_ID: transaction_ids,
            COL_DATE: dates,
            COL_STORE_ID: store_ids,
            COL_STORE_LOCATION: store_locations,
            COL_PRODUCT_ID: product_ids,
            COL_CATEGORY: categories,
            COL_CUSTOMER_SEGMENT: customer_segments,
            COL_PRICE: prices,
            COL_DISCOUNT: discounts,
            COL_PROMOTION: is_promotion,
            COL_HOLIDAY: is_holiday,
            COL_SALES: sales_volume
        })

        # 6. Inject Realistic Missing Values
        if missing_ratio > 0:
            logger.info(f"Injecting ~{missing_ratio*100:.1f}% missing values...")
            for col in [COL_PRICE, COL_DISCOUNT, COL_STORE_LOCATION, COL_CUSTOMER_SEGMENT]:
                mask = np.random.rand(len(df)) < missing_ratio
                df.loc[mask, col] = np.nan

        # 7. Inject Deliberate Outliers
        if outlier_ratio > 0:
            logger.info(f"Injecting ~{outlier_ratio*100:.1f}% extreme outliers...")
            num_outliers = int(len(df) * outlier_ratio)
            outlier_indices = np.random.choice(df.index, size=num_outliers, replace=False)
            df.loc[outlier_indices, COL_SALES] = df.loc[outlier_indices, COL_SALES] * np.random.uniform(5.0, 10.0, size=num_outliers)

        # 8. Inject Deliberate Duplicate Rows
        if duplicate_ratio > 0:
            logger.info(f"Injecting ~{duplicate_ratio*100:.1f}% duplicate rows...")
            num_duplicates = int(len(df) * duplicate_ratio)
            duplicate_rows = df.sample(n=num_duplicates, random_state=self.seed)
            df = pd.concat([df, duplicate_rows], ignore_index=True)

        logger.info(f"Dataset generated successfully. Final Shape: {df.shape}")
        return df

if __name__ == "__main__":
    generator = SyntheticDataGenerator()
    df_sample = generator.generate(num_samples=100)
    print(df_sample.head())
