"""
Model Evaluator Module for Sales Prediction System.
Evaluates models, ranks performance, generates comparison CSV/MD tables,
and plots diagnostic residual, actual vs predicted, and comparison figures.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import scipy.stats as stats
from typing import Dict, Any, List, Tuple

from src.models.metrics import compute_regression_metrics
from src.utils.io import save_dataframe, save_text, save_json
from src.utils.logger import get_evaluation_logger

logger = get_evaluation_logger()

class ModelEvaluator:
    """
    Evaluates multiple trained models, generates comparison reports, and produces diagnostic plots.
    """
    def __init__(
        self,
        reports_dir: str = "outputs/reports",
        figures_dir: str = "outputs/figures",
        dpi: int = 300
    ):
        self.reports_dir = reports_dir
        self.figures_dir = figures_dir
        self.dpi = dpi
        os.makedirs(self.reports_dir, exist_ok=True)
        os.makedirs(self.figures_dir, exist_ok=True)

    def generate_comparison_report(
        self,
        results_list: List[Dict[str, Any]]
    ) -> pd.DataFrame:
        """
        Ranks models and exports comparison CSV and Markdown tables.
        
        Args:
            results_list: List of dicts containing model evaluation results.
            
        Returns:
            pd.DataFrame: Ranked comparison dataframe.
        """
        df_comp = pd.DataFrame(results_list)
        
        # Rank by Cross Validation Score descending, then RMSE ascending
        df_comp = df_comp.sort_values(
            by=["cross_validation_score", "rmse"],
            ascending=[False, True]
        ).reset_index(drop=True)
        
        df_comp["Rank"] = df_comp.index + 1

        # Reorder columns for clean presentation
        cols_order = [
            "Rank", "model_name", "cross_validation_score", "r2", "rmse", "mae", "mape",
            "training_time_sec", "prediction_time_sec", "best_parameters"
        ]
        available_cols = [c for c in cols_order if c in df_comp.columns]
        df_comp = df_comp[available_cols]

        # Export CSV
        csv_path = os.path.join(self.reports_dir, "model_comparison.csv")
        save_dataframe(df_comp, csv_path, index=False)
        logger.info(f"Model comparison CSV saved to: {csv_path}")

        # Export Markdown
        md_content = self._format_markdown_comparison(df_comp)
        md_path = os.path.join(self.reports_dir, "model_comparison.md")
        save_text(md_content, md_path)
        logger.info(f"Model comparison Markdown saved to: {md_path}")

        return df_comp

    def plot_diagnostic_figures(
        self,
        best_model_name: str,
        y_test: np.ndarray,
        y_pred: np.ndarray,
        df_comp: pd.DataFrame
    ) -> None:
        """Generates diagnostic evaluation plots in outputs/figures/."""
        y_test = np.asarray(y_test, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        residuals = y_test - y_pred

        # 1. Prediction vs Actual Scatter Plot
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.scatter(y_test, y_pred, alpha=0.5, color="#1f77b4", edgecolors="k", linewidths=0.5)
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Ideal Fit (1:1)")
        ax.set_title(f"Prediction vs Actual Sales ({best_model_name})", fontsize=14, fontweight="bold")
        ax.set_xlabel("Actual Sales Volume", fontsize=12)
        ax.set_ylabel("Predicted Sales Volume", fontsize=12)
        ax.legend()
        fig.savefig(os.path.join(self.figures_dir, "15_prediction_vs_actual.png"), dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)

        # 2. Residual Plot (Residuals vs Predicted)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(y_pred, residuals, alpha=0.5, color="#2ca02c", edgecolors="k", linewidths=0.5)
        ax.axhline(0, color="r", linestyle="--", linewidth=2)
        ax.set_title(f"Residual Plot ({best_model_name})", fontsize=14, fontweight="bold")
        ax.set_xlabel("Predicted Sales Volume", fontsize=12)
        ax.set_ylabel("Residual Errors (Actual - Predicted)", fontsize=12)
        fig.savefig(os.path.join(self.figures_dir, "16_residual_plot.png"), dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)

        # 3. Residual Distribution (Histogram + KDE)
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.histplot(residuals, kde=True, color="#9467bd", ax=ax, bins=40)
        ax.set_title(f"Residual Error Distribution ({best_model_name})", fontsize=14, fontweight="bold")
        ax.set_xlabel("Residual Error", fontsize=12)
        fig.savefig(os.path.join(self.figures_dir, "17_residual_distribution.png"), dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)

        # 4. Model Comparison Bar Chart (R2 and RMSE across models)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        sns.barplot(data=df_comp, x="model_name", y="cross_validation_score", palette="crest", ax=ax1)
        ax1.set_title("Cross Validation R2 Score Comparison", fontsize=12, fontweight="bold")
        ax1.tick_params(axis="x", rotation=40)
        
        sns.barplot(data=df_comp, x="model_name", y="rmse", palette="flare", ax=ax2)
        ax2.set_title("Root Mean Squared Error (RMSE) Comparison", fontsize=12, fontweight="bold")
        ax2.tick_params(axis="x", rotation=40)
        
        plt.suptitle("Model Evaluation Leaderboard", fontsize=15, fontweight="bold", y=1.03)
        fig.savefig(os.path.join(self.figures_dir, "19_model_comparison_barchart.png"), dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)

        # 5. Prediction Error Plot (Absolute Error vs True Sales)
        fig, ax = plt.subplots(figsize=(10, 6))
        abs_errors = np.abs(residuals)
        ax.scatter(y_test, abs_errors, alpha=0.5, color="#ff7f0e")
        ax.set_title("Absolute Prediction Error Magnitude vs Actual Target", fontsize=14, fontweight="bold")
        ax.set_xlabel("Actual Sales Volume", fontsize=12)
        ax.set_ylabel("Absolute Error |y - y_hat|", fontsize=12)
        fig.savefig(os.path.join(self.figures_dir, "20_prediction_error_plot.png"), dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)

        # 6. Normal Q-Q Plot of Residuals
        fig, ax = plt.subplots(figsize=(8, 6))
        stats.probplot(residuals, dist="norm", plot=ax)
        ax.set_title(f"Normal Q-Q Plot of Residuals ({best_model_name})", fontsize=14, fontweight="bold")
        fig.savefig(os.path.join(self.figures_dir, "21_qq_plot.png"), dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)

        logger.info(f"Diagnostic evaluation figures successfully generated in '{self.figures_dir}'.")

    def _format_markdown_comparison(self, df_comp: pd.DataFrame) -> str:
        """Formats markdown leaderboard table."""
        lines = []
        lines.append("# Model Evaluation & Comparison Leaderboard\n")
        lines.append("| Rank | Model Name | CV R² Score | R² Score | RMSE | MAE | MAPE | Train Time (s) |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for _, r in df_comp.iterrows():
            lines.append(
                f"| {r['Rank']} | **{r['model_name']}** | {r['cross_validation_score']:.4f} | "
                f"{r['r2']:.4f} | {r['rmse']:.4f} | {r['mae']:.4f} | {r['mape']:.4f} | {r['training_time_sec']:.2f}s |"
            )
        return "\n".join(lines)
