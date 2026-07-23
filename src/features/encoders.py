"""
Categorical Encoder Module for Sales Prediction System.
Implements leak-free One-Hot encoding wrapper using Scikit-Learn.
"""

import pandas as pd
from typing import List, Optional
from sklearn.preprocessing import OneHotEncoder as SKOneHotEncoder

class CategoricalEncoder:
    """
    Scikit-Learn OneHotEncoder wrapper with DataFrame input/output compatibility.
    """
    def __init__(self, handle_unknown: str = "ignore", sparse_output: bool = False):
        self.encoder = SKOneHotEncoder(handle_unknown=handle_unknown, sparse_output=sparse_output)
        self.cat_cols: List[str] = []
        self.feature_names_: List[str] = []

    def fit(self, df: pd.DataFrame, cat_cols: List[str]):
        """Fits OneHotEncoder on categorical columns."""
        self.cat_cols = [c for c in cat_cols if c in df.columns]
        if self.cat_cols:
            self.encoder.fit(df[self.cat_cols])
            self.feature_names_ = list(self.encoder.get_feature_names_out(self.cat_cols))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transforms categorical columns into one-hot encoded features."""
        if not self.cat_cols:
            return df.copy()

        encoded_array = self.encoder.transform(df[self.cat_cols])
        encoded_df = pd.DataFrame(encoded_array, columns=self.feature_names_, index=df.index)

        # Drop original categorical columns and concatenate encoded
        df_remaining = df.drop(columns=self.cat_cols)
        return pd.concat([df_remaining, encoded_df], axis=1)

    def fit_transform(self, df: pd.DataFrame, cat_cols: List[str]) -> pd.DataFrame:
        """Fits and transforms dataset in one call."""
        self.fit(df, cat_cols)
        return self.transform(df)
