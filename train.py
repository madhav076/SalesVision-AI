"""
Master Orchestration Entry Point Script for Sales Prediction System.
Runs End-to-End Pipeline:
1. Data Ingestion & Validation
2. Feature Transformation & Preprocessing
3. Automated Exploratory Data Analysis (EDA)
4. Model Training, Tuning, Evaluation & Selection
5. Batch Prediction Pipeline Verification
"""

import sys
import os
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.utils.config import load_config
from src.utils.logger import get_pipeline_logger
from src.pipeline.data_pipeline import DataPipeline
from src.pipeline.preprocessing_pipeline import PreprocessingPipeline
from src.visualization.eda import EDAEngine
from src.models.trainer import ModelTrainer
from src.models.predictor import SalesPredictor
from src.utils.io import ensure_dir, save_dataframe

logger = get_pipeline_logger()

def main():
    """
    Executes end-to-end sales prediction pipeline.
    """
    logger.info("=================================================================")
    logger.info("   STARTING END-TO-END SALES PREDICTION SYSTEM PIPELINE          ")
    logger.info("=================================================================")

    # 1. Load Configuration
    config_path = os.path.join(PROJECT_ROOT, "configs", "config.yaml")
    logger.info(f"Loading system configuration from: {config_path}")
    config = load_config(config_path)

    # Ensure output directories exist
    ensure_dir(config["paths"]["outputs_dir"])
    ensure_dir(config["paths"]["figures_dir"])
    ensure_dir(config["paths"]["reports_dir"])
    ensure_dir(config["paths"]["predictions_dir"])
    ensure_dir(config["paths"]["experiments_dir"])
    ensure_dir(config["paths"]["saved_models_dir"])

    # 2. Stage 1: Data Ingestion, Validation & Interim Clean Storage
    data_pipeline = DataPipeline(config)
    df_interim = data_pipeline.run()

    # 3. Stage 2: Preprocessing, Feature Transformation & Split
    prep_pipeline = PreprocessingPipeline(config)
    X_train, X_test, y_train, y_test = prep_pipeline.run(df_interim)

    # 4. Stage 3: Automated EDA Engine
    eda_engine = EDAEngine(config)
    eda_engine.run(df_interim)

    # 5. Stage 4: Machine Learning Model Training, Tuning & Evaluation
    trainer = ModelTrainer(config)
    best_model, metadata, df_comp = trainer.train_and_evaluate_all(
        X_train, X_test, y_train, y_test
    )

    # 6. Stage 5: Inference Prediction Pipeline Verification
    logger.info("==========================================")
    logger.info("   EXECUTION STAGE 5: PREDICTION PIPELINE")
    logger.info("==========================================")
    
    predictor = SalesPredictor(saved_models_dir=config["paths"]["saved_models_dir"])
    sample_df = df_interim.head(5).copy()
    if "Sales_Volume" in sample_df.columns:
        sample_df = sample_df.drop(columns=["Sales_Volume"])
        
    df_predicted = predictor.predict_batch(sample_df)
    
    pred_output_path = os.path.join(config["paths"]["predictions_dir"], "sample_predictions.csv")
    save_dataframe(df_predicted, pred_output_path)
    logger.info(f"Verified prediction engine. Sample predictions saved to: '{pred_output_path}'")

    logger.info("=================================================================")
    logger.info("   PIPELINE EXECUTION SUMMARY                                    ")
    logger.info("=================================================================")
    logger.info(f" -> Winning Model Selected : '{metadata['best_model_name']}'")
    logger.info(f" -> Best Cross-Val Score  : {metadata['cross_validation_score']:.4f}")
    logger.info(f" -> Test R2 Score         : {metadata['test_metrics']['r2']:.4f}")
    logger.info(f" -> Test RMSE             : {metadata['test_metrics']['rmse']:.4f}")
    logger.info(f" -> Serialized Models     : '{config['paths']['saved_models_dir']}'")
    logger.info(f" -> Figures Exported      : '{config['paths']['figures_dir']}'")
    logger.info(f" -> Reports & Leaderboard : '{config['paths']['reports_dir']}'")
    logger.info("=================================================================")
    logger.info("   SUCCESSFULLY COMPLETED ALL PIPELINE STAGES                    ")
    logger.info("=================================================================")

if __name__ == "__main__":
    main()
