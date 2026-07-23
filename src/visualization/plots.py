"""
Plotting module for Sales Prediction System.
Generates publication-quality, high-resolution (300 DPI) Seaborn & Matplotlib visual charts.
"""

import os
import matplotlib
matplotlib.use("Agg")  # Non-interactive background backend
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import List, Optional

from src.utils.constants import (
    COL_SALES, COL_DATE, COL_CATEGORY, COL_STORE_LOCATION,
    COL_PROMOTION, COL_CUSTOMER_SEGMENT, COL_PRICE, COL_DISCOUNT
)

def set_style(palette: str = "viridis"):
    """Sets global aesthetic style."""
    sns.set_theme(style="whitegrid")
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.edgecolor"] = "#cccccc"
    plt.rcParams["axes.linewidth"] = 1.0

def save_fig(fig: plt.Figure, filepath: str, dpi: int = 300):
    """Saves figure with clean tight layout."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

def plot_target_distribution(df: pd.DataFrame, output_path: str, dpi: int = 300):
    """1. Target Variable Distribution (Histogram + KDE)."""
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(df[COL_SALES], kde=True, color="#2b5c8f", bins=50, ax=ax)
    ax.set_title("Target Variable Distribution (Sales Volume)", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Sales Volume", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    save_fig(fig, output_path, dpi)

def plot_numerical_histograms(df: pd.DataFrame, num_cols: List[str], output_path: str, dpi: int = 300):
    """2. Histograms grid for numerical features."""
    cols = [c for c in num_cols if c in df.columns]
    if not cols:
        return
    n_cols = 3
    n_rows = (len(cols) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = np.array(axes).reshape(-1)
    
    for i, col in enumerate(cols):
        sns.histplot(df[col].dropna(), bins=30, color="#1f77b4", ax=axes[i])
        axes[i].set_title(f"Histogram: {col}", fontsize=11, fontweight="bold")
    
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
        
    plt.suptitle("Numerical Features Histograms", fontsize=16, fontweight="bold", y=1.02)
    save_fig(fig, output_path, dpi)

def plot_numerical_kde(df: pd.DataFrame, num_cols: List[str], output_path: str, dpi: int = 300):
    """3. KDE overlay plot for numerical features."""
    cols = [c for c in num_cols if c in df.columns and c not in [COL_SALES]]
    if not cols:
        return
    fig, ax = plt.subplots(figsize=(12, 6))
    for col in cols[:4]:  # Select key continuous features
        sns.kdeplot(df[col].dropna(), label=col, ax=ax, fill=True, alpha=0.2)
    ax.set_title("KDE Density Curves for Numerical Features", fontsize=14, fontweight="bold")
    ax.set_xlabel("Normalized Scale", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.legend()
    save_fig(fig, output_path, dpi)

def plot_categorical_countplots(df: pd.DataFrame, cat_cols: List[str], output_path: str, dpi: int = 300):
    """4. Count plots for categorical features."""
    cols = [c for c in cat_cols if c in df.columns]
    if not cols:
        return
    fig, axes = plt.subplots(1, len(cols), figsize=(5 * len(cols), 5))
    if len(cols) == 1:
        axes = [axes]
    
    for i, col in enumerate(cols):
        sns.countplot(data=df, x=col, palette="Blues_r", ax=axes[i])
        axes[i].set_title(f"Frequency Count: {col}", fontsize=12, fontweight="bold")
        axes[i].tick_params(axis="x", rotation=30)
        
    plt.suptitle("Categorical Feature Count Distributions", fontsize=15, fontweight="bold", y=1.03)
    save_fig(fig, output_path, dpi)

def plot_boxplots(df: pd.DataFrame, num_cols: List[str], output_path: str, dpi: int = 300):
    """5. Boxplots for numerical outlier detection."""
    cols = [c for c in num_cols if c in df.columns]
    if not cols:
        return
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.boxplot(data=df[cols], palette="Set2", ax=ax)
    ax.set_title("Numerical Features Boxplots (Outlier Inspection)", fontsize=14, fontweight="bold")
    ax.tick_params(axis="x", rotation=30)
    save_fig(fig, output_path, dpi)

def plot_boxenplots(df: pd.DataFrame, num_cols: List[str], output_path: str, dpi: int = 300):
    """6. Boxenplots for quantile inspection."""
    cols = [c for c in num_cols if c in df.columns and c in [COL_PRICE, COL_SALES]]
    if not cols:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxenplot(data=df[cols], palette="Spectral", ax=ax)
    ax.set_title("Enhanced Boxenplots (Quantile Distribution)", fontsize=14, fontweight="bold")
    save_fig(fig, output_path, dpi)

def plot_violin_plots(df: pd.DataFrame, output_path: str, dpi: int = 300):
    """7. Violin plots (Sales per Category)."""
    if COL_CATEGORY not in df.columns or COL_SALES not in df.columns:
        return
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.violinplot(data=df, x=COL_CATEGORY, y=COL_SALES, palette="muted", inner="quartile", ax=ax)
    ax.set_title("Sales Volume Distribution across Product Categories", fontsize=14, fontweight="bold")
    ax.tick_params(axis="x", rotation=25)
    save_fig(fig, output_path, dpi)

def plot_correlation_heatmap(df: pd.DataFrame, num_cols: List[str], output_path: str, dpi: int = 300):
    """8. Pearson Correlation Heatmap."""
    cols = [c for c in num_cols if c in df.columns]
    if len(cols) < 2:
        return
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, linewidths=0.5, ax=ax)
    ax.set_title("Pearson Correlation Heatmap", fontsize=15, fontweight="bold", pad=15)
    save_fig(fig, output_path, dpi)

def plot_pairplot(df: pd.DataFrame, key_cols: List[str], output_path: str, dpi: int = 300):
    """9. Pairplot matrix of key features."""
    cols = [c for c in key_cols if c in df.columns]
    if len(cols) < 2:
        return
    g = sns.pairplot(df[cols].dropna().sample(min(1000, len(df))), corner=True, diag_kind="kde", plot_kws={"alpha": 0.5})
    g.fig.suptitle("Pairwise Feature Relationships", fontsize=16, fontweight="bold", y=1.02)
    save_fig(g.fig, output_path, dpi)

def plot_sales_trend_time(df: pd.DataFrame, output_path: str, dpi: int = 300):
    """10. Sales Volume Trend over Time."""
    if COL_DATE not in df.columns or COL_SALES not in df.columns:
        return
    df_temp = df.copy()
    df_temp[COL_DATE] = pd.to_datetime(df_temp[COL_DATE])
    daily_sales = df_temp.groupby(COL_DATE)[COL_SALES].sum().reset_index()
    
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(daily_sales[COL_DATE], daily_sales[COL_SALES], color="#008080", linewidth=1.5)
    ax.set_title("Aggregated Daily Sales Trend over Time", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Total Sales Volume", fontsize=12)
    save_fig(fig, output_path, dpi)

def plot_monthly_sales(df: pd.DataFrame, output_path: str, dpi: int = 300):
    """11. Monthly Sales Seasonality Analysis."""
    if COL_DATE not in df.columns or COL_SALES not in df.columns:
        return
    df_temp = df.copy()
    df_temp["Month"] = pd.to_datetime(df_temp[COL_DATE]).dt.month
    monthly = df_temp.groupby("Month")[COL_SALES].mean().reset_index()
    
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=monthly, x="Month", y=COL_SALES, palette="crest", ax=ax)
    ax.set_title("Average Sales Volume by Month (Seasonality)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Month of Year", fontsize=12)
    save_fig(fig, output_path, dpi)

def plot_category_wise_sales(df: pd.DataFrame, output_path: str, dpi: int = 300):
    """12. Category-wise Total & Average Sales."""
    if COL_CATEGORY not in df.columns or COL_SALES not in df.columns:
        return
    cat_sales = df.groupby(COL_CATEGORY)[COL_SALES].agg(["sum", "mean"]).reset_index()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=cat_sales, x=COL_CATEGORY, y="sum", palette="magma", ax=ax)
    ax.set_title("Total Revenue / Volume by Category", fontsize=14, fontweight="bold")
    ax.tick_params(axis="x", rotation=20)
    save_fig(fig, output_path, dpi)

def plot_store_wise_sales(df: pd.DataFrame, output_path: str, dpi: int = 300):
    """13. Store Location-wise Sales Analysis."""
    if COL_STORE_LOCATION not in df.columns or COL_SALES not in df.columns:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=df, x=COL_STORE_LOCATION, y=COL_SALES, palette="Set3", ax=ax)
    ax.set_title("Sales Distribution by Store Location Type", fontsize=14, fontweight="bold")
    save_fig(fig, output_path, dpi)

def plot_promotion_vs_sales(df: pd.DataFrame, output_path: str, dpi: int = 300):
    """14. Promotional Campaign vs Sales Lift."""
    if COL_PROMOTION not in df.columns or COL_SALES not in df.columns:
        return
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(data=df, x=COL_PROMOTION, y=COL_SALES, palette="viridis", ax=ax)
    ax.set_title("Sales Volume Lift: Non-Promotional (0) vs Promotional (1)", fontsize=14, fontweight="bold")
    ax.set_xticklabels(["Standard Pricing", "Promotional Campaign"])
    save_fig(fig, output_path, dpi)
