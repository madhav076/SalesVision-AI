"""
Model Explainability Module for Sales Prediction System.
Extracts Feature Importances, Linear Coefficients, Permutation Importance, PDP, and optional SHAP analysis.
Generates diagnostic visualizations saved to outputs/figures/.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from sklearn.inspection import permutation_importance, PartialDependenceDisplay

from src.utils.logger import get_evaluation_logger

logger = get_evaluation_logger()

# Optional SHAP import
HAS_SHAP = False
try:
    import shap
    HAS_SHAP = True
except ImportError:
    shap = None


class ModelExplainability:
    """
    Computes feature importance, permutation importance, and explainability plots.
    """
    def __init__(self, figures_dir: str = "outputs/figures", dpi: int = 300):
        self.figures_dir = figures_dir
        self.dpi = dpi
        os.makedirs(self.figures_dir, exist_ok=True)

    def extract_feature_importance(
        self,
        model: Any,
        feature_names: List[str]
    ) -> pd.DataFrame:
        """
        Extracts native feature importance or absolute coefficients.
        """
        importances = None
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            importances = np.abs(model.coef_)

        if importances is not None and len(importances) == len(feature_names):
            df_imp = pd.DataFrame({
                "feature": feature_names,
                "importance": importances
            }).sort_values(by="importance", ascending=False).reset_index(drop=True)
            return df_imp
        
        return pd.DataFrame(columns=["feature", "importance"])

    def compute_permutation_importance(
        self,
        model: Any,
        X_test: pd.DataFrame,
        y_test: pd.Series
    ) -> pd.DataFrame:
        """
        Computes model-agnostic permutation importance on test set.
        """
        logger.info("Computing Permutation Importance on test set...")
        result = permutation_importance(
            model, X_test, y_test,
            n_repeats=5, random_state=42, n_jobs=-1
        )
        df_perm = pd.DataFrame({
            "feature": X_test.columns,
            "importance": result.importances_mean,
            "std": result.importances_std
        }).sort_values(by="importance", ascending=False).reset_index(drop=True)
        return df_perm

    def plot_feature_importance(
        self,
        df_imp: pd.DataFrame,
        model_name: str,
        output_filename: str = "18_feature_importance.png"
    ) -> None:
        """Plots feature importance bar chart."""
        if df_imp.empty:
            return
        
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(
            data=df_imp.head(15),
            x="importance",
            y="feature",
            palette="viridis",
            ax=ax
        )
        ax.set_title(f"Feature Importance ({model_name})", fontsize=14, fontweight="bold")
        ax.set_xlabel("Importance Score", fontsize=12)
        
        filepath = os.path.join(self.figures_dir, output_filename)
        fig.savefig(filepath, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved feature importance plot to {filepath}")

    def generate_partial_dependence_plots(
        self,
        model: Any,
        X_train: pd.DataFrame,
        features: List[str],
        output_filename: str = "22_partial_dependence.png"
    ) -> None:
        """Generates Partial Dependence Plots (PDP) for key features."""
        valid_features = [f for f in features if f in X_train.columns]
        if not valid_features:
            return

        logger.info("Generating Partial Dependence Plots...")
        try:
            fig, ax = plt.subplots(figsize=(12, 6))
            PartialDependenceDisplay.from_estimator(
                model, X_train, valid_features[:4],
                ax=ax, line_kw={"color": "#1f77b4", "linewidth": 2}
            )
            fig.suptitle("Partial Dependence Plots (PDP)", fontsize=14, fontweight="bold", y=1.02)
            filepath = os.path.join(self.figures_dir, output_filename)
            fig.savefig(filepath, dpi=self.dpi, bbox_inches="tight")
            plt.close(fig)
            logger.info(f"Saved PDP plot to {filepath}")
        except Exception as e:
            logger.warning(f"Could not generate Partial Dependence Plots: {str(e)}")

    def run_shap_analysis(
        self,
        model: Any,
        X_test: pd.DataFrame,
        output_filename: str = "23_shap_summary.png"
    ) -> None:
        """Executes optional SHAP explainability analysis."""
        if not HAS_SHAP:
            logger.info("SHAP library is not installed. Skipping SHAP visual analysis.")
            return

        logger.info("Executing SHAP explainability analysis...")
        try:
            explainer = shap.Explainer(model, X_test)
            shap_values = explainer(X_test.sample(min(200, len(X_test)), random_state=42))

            fig, ax = plt.subplots(figsize=(10, 6))
            shap.summary_plot(shap_values, X_test, show=False)
            filepath = os.path.join(self.figures_dir, output_filename)
            plt.savefig(filepath, dpi=self.dpi, bbox_inches="tight")
            plt.close()
            logger.info(f"Saved SHAP summary plot to {filepath}")
        except Exception as e:
            logger.warning(f"SHAP analysis failed gracefully: {str(e)}")
