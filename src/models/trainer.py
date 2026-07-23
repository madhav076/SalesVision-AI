"""
Master Model Trainer Orchestrator for Sales Prediction System.
Coordinates model instantiation, hyperparameter tuning, evaluation, experiment tracking,
leaderboard ranking, best model selection, and artifact serialization.
"""

import time
import os
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple

from src.models.model_factory import ModelFactory
from src.models.hyperparameter import HyperparameterTuner
from src.models.metrics import compute_regression_metrics
from src.models.evaluator import ModelEvaluator
from src.models.explainability import ModelExplainability
from src.models.experiment import ExperimentTracker
from src.utils.constants import BEST_MODEL_FILE, MODEL_METADATA_FILE
from src.utils.io import save_pickle, save_json, save_text
from src.utils.logger import get_training_logger, get_model_selection_logger

logger = get_training_logger()
selection_logger = get_model_selection_logger()


class ModelTrainer:
    """
    Master orchestrator training, tuning, evaluating, and selecting regression models.
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.train_cfg = config.get("training", {})
        self.seed = config.get("random_seed", 42)
        
        self.cv_folds = self.train_cfg.get("cv_folds", 5)
        self.n_iter = self.train_cfg.get("n_iter_random_search", 10)
        self.saved_models_dir = config.get("paths", {}).get("saved_models_dir", "saved_models")
        self.reports_dir = config.get("paths", {}).get("reports_dir", "outputs/reports")
        self.figures_dir = config.get("paths", {}).get("figures_dir", "outputs/figures")

        self.tuner = HyperparameterTuner(cv=self.cv_folds, scoring="r2", n_iter=self.n_iter, random_state=self.seed)
        self.evaluator = ModelEvaluator(reports_dir=self.reports_dir, figures_dir=self.figures_dir)
        self.explainability = ModelExplainability(figures_dir=self.figures_dir)
        self.tracker = ExperimentTracker(experiments_dir=config.get("paths", {}).get("experiments_dir", "outputs/experiments"))

    def train_and_evaluate_all(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series
    ) -> Tuple[Any, Dict[str, Any], pd.DataFrame]:
        """
        Trains and tunes all available regression models, evaluates performance, select winner,
        and saves artifacts.
        """
        logger.info("==========================================")
        logger.info("   EXECUTION STAGE 4: MODEL TRAINING & TUNING")
        logger.info("==========================================")

        models_dict = ModelFactory.get_models(seed=self.seed)
        logger.info(f"Loaded {len(models_dict)} regression algorithms for training.")

        results_list: List[Dict[str, Any]] = []
        trained_models: Dict[str, Any] = {}

        for name, (base_model, param_grid) in models_dict.items():
            logger.info(f"--- Training & Tuning: {name} ---")
            t_start_train = time.time()
            
            # Hyperparameter Tuning
            best_estimator, best_params, best_cv_score = self.tuner.tune(
                base_model, param_grid, X_train, y_train
            )
            t_train_sec = time.time() - t_start_train

            # Inference & Prediction timing on Test split
            t_start_pred = time.time()
            y_pred = best_estimator.predict(X_test)
            t_pred_sec = time.time() - t_start_pred

            # Compute Evaluation Metrics
            metrics = compute_regression_metrics(y_test.values, y_pred, num_features=X_train.shape[1])
            
            # Log Experiment Manifest
            self.tracker.log_experiment(
                model_name=name,
                params=best_params,
                metrics=metrics,
                train_time_sec=t_train_sec,
                cv_score=best_cv_score,
                seed=self.seed
            )

            # Store result entry
            result_entry = {
                "model_name": name,
                "cross_validation_score": round(best_cv_score, 4),
                "training_time_sec": round(t_train_sec, 4),
                "prediction_time_sec": round(t_pred_sec, 4),
                "best_parameters": str(best_params),
                **metrics
            }
            results_list.append(result_entry)
            trained_models[name] = (best_estimator, y_pred, result_entry)

        # 2. Model Leaderboard & Comparison Table
        selection_logger.info("Ranking models and creating comparison leaderboard...")
        df_comp = self.evaluator.generate_comparison_report(results_list)

        # 3. Best Model Selection (Rank 1)
        winning_name = df_comp.iloc[0]["model_name"]
        winning_model, winning_preds, winning_metrics = trained_models[winning_name]
        selection_logger.info(f"★ WINNING BEST MODEL: '{winning_name}' (CV Score: {winning_metrics['cross_validation_score']:.4f}, RMSE: {winning_metrics['rmse']:.4f})")

        # 4. Serialize Best Model Artifacts
        os.makedirs(self.saved_models_dir, exist_ok=True)
        best_model_path = os.path.join(self.saved_models_dir, BEST_MODEL_FILE)
        metadata_path = os.path.join(self.saved_models_dir, MODEL_METADATA_FILE)

        save_pickle(winning_model, best_model_path)
        
        metadata = {
            "best_model_name": winning_name,
            "feature_count": X_train.shape[1],
            "feature_list": list(X_train.columns),
            "best_parameters": winning_metrics["best_parameters"],
            "cross_validation_score": winning_metrics["cross_validation_score"],
            "test_metrics": {
                "r2": winning_metrics["r2"],
                "adjusted_r2": winning_metrics["adjusted_r2"],
                "rmse": winning_metrics["rmse"],
                "mae": winning_metrics["mae"],
                "mape": winning_metrics["mape"]
            }
        }
        save_json(metadata, metadata_path)
        selection_logger.info(f"Saved winning model to '{best_model_path}' and metadata to '{metadata_path}'.")

        # 5. Diagnostic Plots & Explainability
        self.evaluator.plot_diagnostic_figures(winning_name, y_test.values, winning_preds, df_comp)
        
        df_imp = self.explainability.extract_feature_importance(winning_model, list(X_train.columns))
        self.explainability.plot_feature_importance(df_imp, winning_name)
        self.explainability.generate_partial_dependence_plots(winning_model, X_train, list(X_train.columns))
        self.explainability.run_shap_analysis(winning_model, X_test)

        # 6. Generate Training Summary Report Document
        self._generate_training_report(df_comp, metadata)

        return winning_model, metadata, df_comp

    def _generate_training_report(self, df_comp: pd.DataFrame, metadata: Dict[str, Any]) -> None:
        """Generates comprehensive Markdown training report."""
        report = []
        report.append("# Machine Learning Training & Evaluation Summary Report\n")
        report.append(f"## Winner Model: **{metadata['best_model_name']}**\n")
        report.append(f"- **Cross Validation Score ($R^2$)**: {metadata['cross_validation_score']:.4f}")
        report.append(f"- **Test $R^2$ Score**: {metadata['test_metrics']['r2']:.4f}")
        report.append(f"- **Test RMSE**: {metadata['test_metrics']['rmse']:.4f}")
        report.append(f"- **Test MAE**: {metadata['test_metrics']['mae']:.4f}")
        report.append(f"- **Hyperparameters**: `{metadata['best_parameters']}`\n")

        report.append("## Complete Model Leaderboard\n")
        report.append("| Rank | Model Name | CV R² | Test R² | RMSE | MAE | MAPE |")
        report.append("|---|---|---|---|---|---|---|")
        for _, r in df_comp.iterrows():
            report.append(f"| {r['Rank']} | {r['model_name']} | {r['cross_validation_score']:.4f} | {r['r2']:.4f} | {r['rmse']:.4f} | {r['mae']:.4f} | {r['mape']:.4f} |")

        report.append("\n## Production Deployment Recommendations\n")
        report.append(f"1. Deploy the serialized model instance located at `saved_models/best_model.pkl` along with `preprocessing_pipeline.pkl`.")
        report.append("2. Monitor input features for domain boundary shifts using `src/data/validator.py` before passing data to inference pipeline.")
        report.append("3. Re-tune model hyperparameters quarterly or upon significant seasonal retail volume shifts.")

        report_path = os.path.join(self.reports_dir, "training_report.md")
        save_text("\n".join(report), report_path)
        logger.info(f"Saved training report document to: {report_path}")
