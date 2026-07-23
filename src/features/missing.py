"""
Missing Value Handling Module for Sales Prediction System.
Implements numerical median/mean imputation and categorical mode/constant imputation transformers.
"""

import pandas as pd
from typing import Dict, List, Any

class MissingValueImputer:
    """
    Scikit-Learn compatible missing value imputer.
    Fits imputer values on training split and transforms datasets without leakage.
    """
    def __init__(self, num_strategy: str = "median", cat_strategy: str = "mode"):
        self.num_strategy = num_strategy
        self.cat_strategy = cat_strategy
        self.num_fill_values_: Dict[str, float] = {}
        self.cat_fill_values_: Dict[str, str] = {}

    def fit(self, df: pd.DataFrame, num_cols: List[str], cat_cols: List[str]):
        """Fits imputation statistics on training data."""
        # Numerical imputation values
        for col in num_cols:
            if col in df.columns:
                if self.num_strategy == "median":
                    val = float(df[col].median())
                else:
                    val = float(df[col].mean())
                self.num_fill_values_[col] = val

        # Categorical imputation values
        for col in cat_cols:
            if col in df.columns:
                mode_series = df[col].mode()
                if not mode_series.empty:
                    val = str(mode_series.iloc[0])
                else:
                    val = "Unknown"
                self.cat_fill_values_[col] = val

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Applies fitted imputation statistics."""
        df_out = df.copy()
        for col, val in self.num_fill_values_.items():
            if col in df_out.columns:
                df_out[col] = df_out[col].fillna(val)

        for col, val in self.cat_fill_values_.items():
            if col in df_out.columns:
                df_out[col] = df_out[col].fillna(val)

        return df_out

    def fit_transform(self, df: pd.DataFrame, num_cols: List[str], cat_cols: List[str]) -> pd.DataFrame:
        """Fits and transforms dataset in one call."""
        self.fit(df, num_cols, cat_cols)
        return self.transform(df)
