"""
Experiment Tracking Module for Sales Prediction System.
Logs structured JSON experiment manifests in outputs/experiments/ containing timestamp,
model name, parameters, metrics, training time, and validation score.
"""

import os
import datetime
from typing import Dict, Any
from src.utils.io import save_json
from src.utils.logger import get_training_logger

logger = get_training_logger()

class ExperimentTracker:
    """
    Logs and tracks ML experiments.
    """
    def __init__(self, experiments_dir: str = "outputs/experiments"):
        self.experiments_dir = experiments_dir
        os.makedirs(self.experiments_dir, exist_ok=True)

    def log_experiment(
        self,
        model_name: str,
        params: Dict[str, Any],
        metrics: Dict[str, float],
        train_time_sec: float,
        cv_score: float,
        seed: int = 42
    ) -> str:
        """
        Logs individual model experiment run.
        """
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_id = f"exp_{model_name.lower().replace(' ', '_')}_{timestamp}"
        
        manifest = {
            "experiment_id": exp_id,
            "timestamp": datetime.datetime.now().isoformat(),
            "model_name": model_name,
            "hyperparameters": params,
            "metrics": metrics,
            "training_time_seconds": round(train_time_sec, 4),
            "cross_validation_score": cv_score,
            "random_seed": seed
        }

        filepath = os.path.join(self.experiments_dir, f"{exp_id}.json")
        save_json(manifest, filepath)
        logger.info(f"Experiment logged to: {filepath}")
        return filepath
