"""
Automated EDA Pipeline Execution Engine for Sales Prediction System.
Orchestrates figure exports, dataset statistical profiling, correlation calculation,
and detailed Markdown/JSON analytical report generation.
"""

import os
import pandas as pd
import numpy as np
from typing import Dict, Any

from src.utils.constants import (
    COL_SALES, COL_DATE, COL_PRICE, COL_DISCOUNT, COL_PROMOTION,
    COL_CATEGORY, COL_STORE_LOCATION, COL_CUSTOMER_SEGMENT,
    CATEGORICAL_FEATURES, NUMERICAL_FEATURES
)
from src.visualization.plots import (
    set_style, plot_target_distribution, plot_numerical_histograms,
    plot_numerical_kde, plot_categorical_countplots, plot_boxplots,
    plot_boxenplots, plot_violin_plots, plot_correlation_heatmap,
    plot_pairplot, plot_sales_trend_time, plot_monthly_sales,
    plot_category_wise_sales, plot_store_wise_sales, plot_promotion_vs_sales
)
from src.utils.io import save_dataframe, save_json, save_text
from src.utils.logger import get_eda_logger

logger = get_eda_logger()

class EDAEngine:
    """
    Automated Exploratory Data Analysis Pipeline Engine.
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.eda_cfg = config.get("eda", {})
        self.dpi = self.eda_cfg.get("figure_dpi", 300)
        self.palette = self.eda_cfg.get("color_palette", "viridis")
        
        self.figures_dir = config.get("paths", {}).get("figures_dir", "outputs/figures")
        self.reports_dir = config.get("paths", {}).get("reports_dir", "outputs/reports")

    def run(self, df: pd.DataFrame) -> None:
        """
        Executes full EDA figure generation and report writing.
        
        Args:
            df: Input raw or interim DataFrame.
        """
        logger.info("==========================================")
        logger.info("   EXECUTION STAGE 3: AUTOMATED EDA ENGINE")
        logger.info("==========================================")

        os.makedirs(self.figures_dir, exist_ok=True)
        os.makedirs(self.reports_dir, exist_ok=True)
        set_style(self.palette)

        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

        # 1. Generate Figures
        logger.info("Generating high-resolution EDA visualization figures...")
        plot_target_distribution(df, os.path.join(self.figures_dir, "01_target_distribution.png"), self.dpi)
        plot_numerical_histograms(df, num_cols, os.path.join(self.figures_dir, "02_numerical_histograms.png"), self.dpi)
        plot_numerical_kde(df, num_cols, os.path.join(self.figures_dir, "03_numerical_kde.png"), self.dpi)
        plot_categorical_countplots(df, cat_cols, os.path.join(self.figures_dir, "04_categorical_countplots.png"), self.dpi)
        plot_boxplots(df, num_cols, os.path.join(self.figures_dir, "05_numerical_boxplots.png"), self.dpi)
        plot_boxenplots(df, num_cols, os.path.join(self.figures_dir, "06_boxenplots.png"), self.dpi)
        plot_violin_plots(df, os.path.join(self.figures_dir, "07_violin_plots.png"), self.dpi)
        plot_correlation_heatmap(df, num_cols, os.path.join(self.figures_dir, "08_correlation_heatmap.png"), self.dpi)
        
        key_pair_cols = [c for c in [COL_SALES, COL_PRICE, COL_DISCOUNT, COL_PROMOTION] if c in df.columns]
        plot_pairplot(df, key_pair_cols, os.path.join(self.figures_dir, "09_pairplot.png"), self.dpi)
        
        plot_sales_trend_time(df, os.path.join(self.figures_dir, "10_sales_trend_time.png"), self.dpi)
        plot_monthly_sales(df, os.path.join(self.figures_dir, "11_monthly_sales_analysis.png"), self.dpi)
        plot_category_wise_sales(df, os.path.join(self.figures_dir, "12_category_wise_sales.png"), self.dpi)
        plot_store_wise_sales(df, os.path.join(self.figures_dir, "13_store_wise_sales.png"), self.dpi)
        plot_promotion_vs_sales(df, os.path.join(self.figures_dir, "14_promotion_vs_sales.png"), self.dpi)

        logger.info(f"Successfully exported 14 figures to '{self.figures_dir}'.")

        # 2. Export Statistical Reports
        logger.info("Computing statistical metrics and exporting summary reports...")
        
        # Feature Statistics
        stats_df = df[num_cols].describe().T
        stats_df["skewness"] = df[num_cols].skew()
        stats_df["kurtosis"] = df[num_cols].kurtosis()
        save_dataframe(stats_df, os.path.join(self.reports_dir, "feature_statistics.csv"), index=True)

        # Correlation Matrix CSV
        corr_matrix = df[num_cols].corr()
        save_dataframe(corr_matrix, os.path.join(self.reports_dir, "correlation_matrix.csv"), index=True)

        # Missing Summary CSV
        missing_df = pd.DataFrame({
            "missing_count": df.isnull().sum(),
            "missing_percentage": (df.isnull().sum() / len(df)) * 100
        })
        save_dataframe(missing_df, os.path.join(self.reports_dir, "missing_summary.csv"), index=True)

        # Dataset Profile JSON
        profile_json = {
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "memory_usage_mb": float(df.memory_usage(deep=True).sum() / (1024 * 1024)),
            "numerical_column_count": len(num_cols),
            "categorical_column_count": len(cat_cols),
            "duplicate_rows": int(df.duplicated().sum())
        }
        save_json(profile_json, os.path.join(self.reports_dir, "dataset_profile.json"))

        # Summary JSON
        eda_summary = {
            "dataset_shape": list(df.shape),
            "target_variable": COL_SALES,
            "target_mean": float(df[COL_SALES].mean()) if COL_SALES in df.columns else None,
            "target_std": float(df[COL_SALES].std()) if COL_SALES in df.columns else None,
            "top_correlated_features": corr_matrix[COL_SALES].sort_values(ascending=False).to_dict() if COL_SALES in corr_matrix.columns else {}
        }
        save_json(eda_summary, os.path.join(self.reports_dir, "eda_summary.json"))

        # Detailed Markdown Report
        md_report = self._generate_markdown_report(df, profile_json, stats_df, missing_df)
        save_text(md_report, os.path.join(self.reports_dir, "eda_report.md"))

        logger.info(f"EDA statistical tables and Markdown report successfully exported to '{self.reports_dir}'.")

    def _generate_markdown_report(
        self,
        df: pd.DataFrame,
        profile: Dict[str, Any],
        stats: pd.DataFrame,
        missing: pd.DataFrame
    ) -> str:
        """Constructs markdown EDA summary document."""
        md = []
        md.append("# Automated Exploratory Data Analysis (EDA) Report")
        md.append("\n## Executive Dataset Overview\n")
        md.append(f"- **Total Records**: {profile['total_rows']:,}")
        md.append(f"- **Total Columns**: {profile['total_columns']}")
        md.append(f"- **Numerical Columns**: {profile['numerical_column_count']}")
        md.append(f"- **Categorical Columns**: {profile['categorical_column_count']}")
        md.append(f"- **Memory Usage**: {profile['memory_usage_mb']:.2f} MB")
        md.append(f"- **Duplicate Rows Detected**: {profile['duplicate_rows']}")

        md.append("\n## Missing Values Summary\n")
        md.append("| Column | Missing Count | Missing Percentage (%) |")
        md.append("|---|---|---|")
        for idx, row in missing.iterrows():
            md.append(f"| `{idx}` | {int(row['missing_count'])} | {row['missing_percentage']:.2f}% |")

        md.append("\n## Target Variable Analysis (Sales Volume)\n")
        if COL_SALES in df.columns:
            s = df[COL_SALES]
            md.append(f"- **Mean**: {s.mean():.2f}")
            md.append(f"- **Median**: {s.median():.2f}")
            md.append(f"- **Std Dev**: {s.std():.2f}")
            md.append(f"- **Min**: {s.min():.2f}")
            md.append(f"- **Max**: {s.max():.2f}")
            md.append(f"- **Skewness**: {s.skew():.2f}")

        md.append("\n## Key Preprocessing Recommendations\n")
        md.append("1. **Imputation**: Median imputation for numerical attributes (`Unit_Price`, `Discount_Pct`) and mode for categorical features.")
        md.append("2. **Encoding**: One-Hot encoding for categorical attributes (`Store_Location`, `Product_Category`, `Customer_Segment`).")
        md.append("3. **Scaling**: Standard scaling on continuous features to prevent distance-based modeling bias.")
        md.append("4. **Outliers**: Apply IQR capping on extreme sales volumes to stabilize downstream regression loss functions.")

        return "\n".join(md)
