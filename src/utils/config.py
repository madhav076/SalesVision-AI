"""
Configuration loader utility for Sales Prediction System.
Parses config.yaml and provides structured configuration dictionaries.
"""

import os
import yaml
from typing import Dict, Any

def load_config(config_path: str = "configs/config.yaml") -> Dict[str, Any]:
    """
    Loads YAML configuration from disk.
    
    Args:
        config_path: Path to config.yaml file.
        
    Returns:
        Dict[str, Any]: Parsed configuration dictionary.
    """
    if not os.path.exists(config_path):
        # Fallback if executing from root or subfolder
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        alt_path = os.path.join(base_dir, "configs", "config.yaml")
        if os.path.exists(alt_path):
            config_path = alt_path
        else:
            raise FileNotFoundError(f"Configuration file not found at {config_path} or {alt_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config
