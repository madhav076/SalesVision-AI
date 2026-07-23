"""
Standard Setup script for Sales Prediction package.
"""

from setuptools import setup, find_packages

setup(
    name="sales_prediction",
    version="2.0.0",
    description="Enterprise Sales Prediction System using Machine Learning",
    author="MLOps Team",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "scikit-learn>=1.2.0",
        "pyyaml>=6.0",
        "joblib>=1.2.0",
        "fastapi>=0.100.0",
        "pydantic>=2.0.0",
        "uvicorn>=0.22.0"
    ],
)
