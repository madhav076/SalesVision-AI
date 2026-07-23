"""
Hyperparameter Tuning Module for Sales Prediction System.
Orchestrates GridSearchCV and RandomizedSearchCV with 5-Fold Cross Validation.
Automatically selects RandomizedSearchCV for large parameter combinations.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from src.utils.logger import get_training_logger

logger = get_training_logger()

class HyperparameterTuner:
    """
    Executes cross-validated hyperparameter search for regression models.
    """
    def __init__(
        self,
        cv: int = 5,
        scoring: str = "r2",
        n_iter: int = 10,
        random_state: int = 42
    ):
        self.cv = cv
        self.scoring = scoring
        self.n_iter = n_iter
        self.random_state = random_state

    def tune(
        self,
        model: Any,
        param_grid: Dict[str, Any],
        X_train: pd.DataFrame,
        y_train: pd.Series
    ) -> Tuple[Any, Dict[str, Any], float]:
        """
        Tunes model hyperparameters.
        
        Args:
            model: Estimator instance.
            param_grid: Dictionary of parameter ranges.
            X_train: Training feature set.
            y_train: Training target.
            
        Returns:
            Tuple[best_estimator, best_params, best_cv_score]
        """
        # Calculate total combinations in grid
        num_combinations = 1
        for v in param_grid.values():
            num_combinations *= len(v) if isinstance(v, list) else 1

        if num_combinations <= 8:
            logger.info(f"Executing GridSearchCV for {model.__class__.__name__} ({num_combinations} combinations)...")
            search = GridSearchCV(
                estimator=model,
                param_grid=param_grid,
                cv=self.cv,
                scoring=self.scoring,
                n_jobs=-1,
                error_score="raise"
            )
        else:
            logger.info(f"Executing RandomizedSearchCV for {model.__class__.__name__} ({num_combinations} combinations, {self.n_iter} samples)...")
            search = RandomizedSearchCV(
                estimator=model,
                param_distributions=param_grid,
                n_iter=min(self.n_iter, num_combinations),
                cv=self.cv,
                scoring=self.scoring,
                random_state=self.random_state,
                n_jobs=-1,
                error_score="raise"
            )

        try:
            search.fit(X_train, y_train)
            best_estimator = search.best_estimator_
            best_params = search.best_params_
            best_score = float(search.best_score_)
            logger.info(f"Tuning complete. Best CV Score ({self.scoring}): {best_score:.4f}")
            return best_estimator, best_params, best_score
        except Exception as e:
            logger.error(f"Hyperparameter tuning failed for {model.__class__.__name__}: {str(e)}")
            # Fallback to fit base model
            model.fit(X_train, y_train)
            return model, {}, 0.0
