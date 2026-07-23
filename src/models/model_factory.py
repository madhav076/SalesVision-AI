"""
Model Factory Module for Sales Prediction System.
Instantiates 12 regression models (sklearn baselines + optional gradient boosting models)
with graceful fallback if optional libraries are unavailable.
"""

from typing import Dict, Any, List, Tuple
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    AdaBoostRegressor
)

from src.utils.logger import get_training_logger

logger = get_training_logger()

# Dynamic optional imports
HAS_XGBOOST = False
try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    XGBRegressor = None

HAS_LIGHTGBM = False
try:
    from lightgbm import LGBMRegressor
    HAS_LIGHTGBM = True
except ImportError:
    LGBMRegressor = None

HAS_CATBOOST = False
try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    CatBoostRegressor = None


class ModelFactory:
    """
    Factory creating regression model instances and hyperparameter search grids.
    """
    @staticmethod
    def get_models(seed: int = 42) -> Dict[str, Tuple[Any, Dict[str, Any]]]:
        """
        Returns dictionary of model instances and default parameter search grids.
        
        Returns:
            Dict[name, (model_instance, param_grid)]
        """
        models: Dict[str, Tuple[Any, Dict[str, Any]]] = {
            "Linear Regression": (
                LinearRegression(),
                {"fit_intercept": [True, False]}
            ),
            "Ridge Regression": (
                Ridge(random_state=seed),
                {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]}
            ),
            "Lasso Regression": (
                Lasso(random_state=seed, max_iter=2000),
                {"alpha": [0.001, 0.01, 0.1, 1.0]}
            ),
            "ElasticNet": (
                ElasticNet(random_state=seed, max_iter=2000),
                {"alpha": [0.01, 0.1, 1.0], "l1_ratio": [0.2, 0.5, 0.8]}
            ),
            "Decision Tree": (
                DecisionTreeRegressor(random_state=seed),
                {"max_depth": [5, 10, 15, None], "min_samples_split": [2, 5, 10]}
            ),
            "Random Forest": (
                RandomForestRegressor(random_state=seed, n_jobs=-1),
                {"n_estimators": [50, 100], "max_depth": [10, 15, None], "min_samples_split": [2, 5]}
            ),
            "Extra Trees": (
                ExtraTreesRegressor(random_state=seed, n_jobs=-1),
                {"n_estimators": [50, 100], "max_depth": [10, 15, None]}
            ),
            "Gradient Boosting": (
                GradientBoostingRegressor(random_state=seed),
                {"n_estimators": [50, 100], "learning_rate": [0.05, 0.1], "max_depth": [3, 5]}
            ),
            "AdaBoost": (
                AdaBoostRegressor(random_state=seed),
                {"n_estimators": [30, 50, 100], "learning_rate": [0.05, 0.1, 0.5]}
            )
        }

        # Optional Gradient Boosting Libraries
        if HAS_XGBOOST:
            logger.info("XGBoost is available. Adding XGBRegressor to model suite.")
            models["XGBoost"] = (
                XGBRegressor(random_state=seed, n_jobs=-1, eval_metric="rmse"),
                {"n_estimators": [50, 100], "learning_rate": [0.05, 0.1], "max_depth": [3, 5]}
            )
        else:
            logger.info("XGBoost is not installed. Skipping XGBoost.")

        if HAS_LIGHTGBM:
            logger.info("LightGBM is available. Adding LGBMRegressor to model suite.")
            models["LightGBM"] = (
                LGBMRegressor(random_state=seed, n_jobs=-1, verbose=-1),
                {"n_estimators": [50, 100], "learning_rate": [0.05, 0.1], "num_leaves": [15, 31]}
            )
        else:
            logger.info("LightGBM is not installed. Skipping LightGBM.")

        if HAS_CATBOOST:
            logger.info("CatBoost is available. Adding CatBoostRegressor to model suite.")
            models["CatBoost"] = (
                CatBoostRegressor(random_seed=seed, verbose=0),
                {"iterations": [50, 100], "learning_rate": [0.05, 0.1], "depth": [4, 6]}
            )
        else:
            logger.info("CatBoost is not installed. Skipping CatBoost.")

        return models
