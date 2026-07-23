"""
Outlier Detection & Handling Module for Sales Prediction System.
Implements IQR (Interquartile Range) capping and removal algorithms.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

class OutlierHandler:
    """
    Detects and handles numerical outliers using IQR quantile bounds calculated on training data.
    """
    def __init__(self, strategy: str = "iqr_capping", iqr_multiplier: float = 1.5):
        self.strategy = strategy
        self.iqr_multiplier = iqr_multiplier
        self.bounds_: Dict[str, Tuple[float, float]] = {}

    def fit(self, df: pd.DataFrame, num_cols: List[str]):
        """Calculates IQR upper and lower bounds per numerical column."""
        for col in num_cols:
            if col in df.columns:
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                lower = q1 - (self.iqr_multiplier * iqr)
                upper = q3 + (self.iqr_multiplier * iqr)
                self.bounds_[col] = (float(lower), float(upper))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Applies outlier capping or removal using fitted bounds."""
        df_out = df.copy()

        if self.strategy == "none":
            return df_out

        if self.strategy == "iqr_capping":
            for col, (lower, upper) in self.bounds_.items():
                if col in df_out.columns:
                    df_out[col] = df_out[col].clip(lower=lower, upper=upper)

        elif self.strategy == "iqr_removal":
            mask = pd.Series(True, index=df_out.index)
            for col, (lower, upper) in self.bounds_.items():
                if col in df_out.columns:
                    mask &= (df_out[col] >= lower) & (df_out[col] <= upper)
            df_out = df_out[mask].reset_index(drop=True)

        return df_out

    def fit_transform(self, df: pd.DataFrame, num_cols: List[str]) -> pd.DataFrame:
        """Fits and transforms dataset in one call."""
        self.fit(df, num_cols)
        return self.transform(df)
