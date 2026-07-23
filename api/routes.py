"""
API Routes Module for Sales Prediction FastAPI Microservice.
Implements endpoints: GET /, GET /health, POST /predict, POST /predict-batch,
POST /upload-csv, GET /model-info, GET /metrics, GET /version.
"""

import os
import json
import io
import time
import pandas as pd
from typing import Dict, Any
from fastapi import APIRouter, HTTPException, UploadFile, File, Depends

from api.schemas import (
    SalesPredictionRequest, BatchPredictionRequest,
    SalesPredictionResponse, BatchPredictionResponse,
    HealthResponse, ModelInfoResponse
)
from src.models.predictor import SalesPredictor

router = APIRouter()

# Global predictor instance
_PREDICTOR = None
_START_TIME = time.time()
_REQUEST_COUNT = 0

def get_predictor() -> SalesPredictor:
    """Dependency injection retrieving cached predictor instance."""
    global _PREDICTOR
    if _PREDICTOR is None:
        saved_models_dir = os.environ.get("SAVED_MODELS_DIR", "saved_models")
        if not os.path.exists(os.path.join(saved_models_dir, "best_model.pkl")):
            # Fallback relative path check
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            alt_dir = os.path.join(base_dir, "saved_models")
            if os.path.exists(os.path.join(alt_dir, "best_model.pkl")):
                saved_models_dir = alt_dir
        
        try:
            _PREDICTOR = SalesPredictor(saved_models_dir=saved_models_dir)
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"ML Prediction Engine unavailable: {str(e)}")

    return _PREDICTOR


@router.get("/", summary="Root Welcome Banner")
async def root():
    return {
        "title": "SalesVision AI REST API Microservice",
        "version": "2.0.0",
        "status": "online",
        "docs_url": "/docs"
    }


@router.get("/health", response_model=HealthResponse, summary="Liveness & Readiness Health Probe")
async def health_check():
    try:
        predictor = get_predictor()
        model_name = getattr(predictor.model, "__class__", {}).get("__name__", "Best Model")
        return HealthResponse(
            status="healthy",
            model_loaded=True,
            model_name=model_name,
            version="2.0.0"
        )
    except Exception:
        return HealthResponse(
            status="degraded",
            model_loaded=False,
            model_name="None",
            version="2.0.0"
        )


@router.post("/predict", response_model=SalesPredictionResponse, summary="Predict Single Sales Volume")
async def predict_single(
    request: SalesPredictionRequest,
    predictor: SalesPredictor = Depends(get_predictor)
):
    global _REQUEST_COUNT
    _REQUEST_COUNT += 1

    input_dict = request.model_dump()
    try:
        pred = predictor.predict_single(input_dict)
        return SalesPredictionResponse(
            status="success",
            transaction_id=request.Transaction_ID,
            predicted_sales_volume=pred,
            message="Single transaction prediction generated successfully"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference execution failed: {str(e)}")


@router.post("/predict-batch", response_model=BatchPredictionResponse, summary="Predict Batch JSON Records")
async def predict_batch(
    request: BatchPredictionRequest,
    predictor: SalesPredictor = Depends(get_predictor)
):
    global _REQUEST_COUNT
    _REQUEST_COUNT += len(request.records)

    records_list = [r.model_dump() for r in request.records]
    df_in = pd.DataFrame(records_list)

    try:
        df_pred = predictor.predict_batch(df_in)
        predictions_out = df_pred.to_dict(orient="records")
        return BatchPredictionResponse(
            status="success",
            total_records=len(df_pred),
            predictions=predictions_out
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch inference failed: {str(e)}")


@router.post("/upload-csv", response_model=BatchPredictionResponse, summary="Predict Batch from Uploaded CSV")
async def upload_csv(
    file: UploadFile = File(...),
    predictor: SalesPredictor = Depends(get_predictor)
):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported!")

    try:
        content = await file.read()
        df_in = pd.read_csv(io.BytesIO(content))
        df_pred = predictor.predict_batch(df_in)
        predictions_out = df_pred.to_dict(orient="records")
        return BatchPredictionResponse(
            status="success",
            total_records=len(df_pred),
            predictions=predictions_out
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"CSV processing failed: {str(e)}")


@router.get("/model-info", response_model=ModelInfoResponse, summary="Get Serialized Model Metadata")
async def get_model_info():
    meta_path = os.path.join("saved_models", "model_metadata.json")
    if not os.path.exists(meta_path):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        meta_path = os.path.join(base_dir, "saved_models", "model_metadata.json")

    if not os.path.exists(meta_path):
        raise HTTPException(status_code=404, detail="Model metadata file not found.")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    return ModelInfoResponse(
        model_name=meta.get("best_model_name", "Unknown"),
        cross_validation_score=meta.get("cross_validation_score", 0.0),
        feature_count=meta.get("feature_count", 0),
        best_parameters=str(meta.get("best_parameters", {})),
        metrics=meta.get("test_metrics", {})
    )


@router.get("/metrics", summary="Get Microservice System Metrics")
async def get_metrics():
    uptime_sec = time.time() - _START_TIME
    return {
        "uptime_seconds": round(uptime_sec, 2),
        "total_requests_processed": _REQUEST_COUNT,
        "api_status": "healthy"
    }


@router.get("/version", summary="Get Release Version")
async def get_version():
    return {"version": "2.0.0", "release_date": "2026-07-22"}
