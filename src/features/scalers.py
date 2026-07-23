"""
Feature Scaler Module for Sales Prediction System.
Implements StandardScaler and MinMaxScaler wrappers preserving Pandas DataFrames.
"""

import pandas as pd
from typing import List
from sklearn.preprocessing import StandardScaler, MinMaxScaler

class FeatureScaler:
    """
    StandardScaler/MinMaxScaler wrapper ensuring clean column mapping and no data leakage.
    """
    def __init__(self, method: str = "standard"):
        self.method = method
        if method == "minmax":
            self.scaler = MinMaxScaler()
        else:
            self.scaler = StandardScaler()
        self.num_cols: List[str] = []

    def fit(self, df: pd.DataFrame, num_cols: List[str]):
        """Fits scaler on training numerical columns."""
        self.num_cols = [c for c in num_cols if c in df.columns]
        if self.num_cols:
            self.scaler.fit(df[self.num_cols])
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Scales numerical columns in target DataFrame."""
        if not self.num_cols:
            return df.copy()

        df_out = df.copy()
        scaled_array = self.scaler.transform(df_out[self.num_cols])
        df_out[self.num_cols] = scaled_array
        return df_out

    def fit_transform(self, df: pd.DataFrame, num_cols: List[str]) -> pd.DataFrame:
        """Fits and transforms numerical columns."""
        self.fit(df, num_cols)
        return self.transform(df)
