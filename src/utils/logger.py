"""
Logger utility module for Sales Prediction System.
Provides centralized logging configuration supporting console and dedicated file logs:
- logs/pipeline.log
- logs/validation.log
- logs/eda.log
- logs/training.log
- logs/model_selection.log
- logs/evaluation.log
"""

import os
import logging
from typing import Optional

def setup_logger(
    name: str,
    log_file: Optional[str] = None,
    level: int = logging.INFO
) -> logging.Logger:
    """
    Creates and configures a logger instance with console and file handlers.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    if logger.hasHandlers():
        return logger

    formatter = logging.Formatter(
        "[%(asctime)s] [%(name)s] [%(levelname)s]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(level)
    logger.addHandler(console_handler)

    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.setLevel(level)
        logger.addHandler(file_handler)

    return logger

def get_pipeline_logger(log_dir: str = "logs") -> logging.Logger:
    return setup_logger("PipelineLogger", os.path.join(log_dir, "pipeline.log"))

def get_validation_logger(log_dir: str = "logs") -> logging.Logger:
    return setup_logger("ValidationLogger", os.path.join(log_dir, "validation.log"))

def get_eda_logger(log_dir: str = "logs") -> logging.Logger:
    return setup_logger("EDALogger", os.path.join(log_dir, "eda.log"))

def get_training_logger(log_dir: str = "logs") -> logging.Logger:
    return setup_logger("TrainingLogger", os.path.join(log_dir, "training.log"))

def get_model_selection_logger(log_dir: str = "logs") -> logging.Logger:
    return setup_logger("ModelSelectionLogger", os.path.join(log_dir, "model_selection.log"))

def get_evaluation_logger(log_dir: str = "logs") -> logging.Logger:
    return setup_logger("EvaluationLogger", os.path.join(log_dir, "evaluation.log"))
