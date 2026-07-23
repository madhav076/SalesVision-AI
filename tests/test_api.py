"""Integration unit tests for FastAPI REST API endpoints."""

import os
import pytest
from fastapi.testclient import TestClient
from api.app import app

client = TestClient(app)

def test_api_root():
    response = client.get("/")
    assert response.status_code == 200
    json_data = response.json()
    assert json_data["status"] == "online"

def test_api_health():
    response = client.get("/health")
    assert response.status_code == 200
    json_data = response.json()
    assert "status" in json_data

def test_api_predict_single_invalid_category():
    invalid_payload = {
        "Store_Location": "Urban",
        "Product_Category": "INVALID_CATEGORY",  # Fails Pydantic enum validation
        "Customer_Segment": "Casual",
        "Unit_Price": 100.0,
        "Discount_Pct": 0.1
    }
    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422  # Unprocessable Entity
