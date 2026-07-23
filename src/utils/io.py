"""
Input/Output utility module for Sales Prediction System.
Handles saving and loading of models, scalers, encoders, JSON reports, CSVs, and markdown files.
"""

import os
import json
import joblib
import pandas as pd
from typing import Any, Dict

def ensure_dir(dir_path: str) -> None:
    """Ensures directory exists."""
    os.makedirs(dir_path, exist_ok=True)

def save_pickle(obj: Any, file_path: str) -> None:
    """Serializes object to pickle using joblib."""
    ensure_dir(os.path.dirname(file_path))
    joblib.dump(obj, file_path)

def load_pickle(file_path: str) -> Any:
    """Loads object from pickle file."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Pickle file not found: {file_path}")
    return joblib.load(file_path)

def save_json(data: Dict[str, Any], file_path: str) -> None:
    """Saves dictionary to formatted JSON file."""
    ensure_dir(os.path.dirname(file_path))
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, default=str)

def load_json(file_path: str) -> Dict[str, Any]:
    """Loads JSON file to dictionary."""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_text(content: str, file_path: str) -> None:
    """Saves text content to file (e.g. Markdown reports)."""
    ensure_dir(os.path.dirname(file_path))
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)

def save_dataframe(df: pd.DataFrame, file_path: str, index: bool = False) -> None:
    """Saves pandas DataFrame to CSV."""
    ensure_dir(os.path.dirname(file_path))
    df.to_csv(file_path, index=index)
