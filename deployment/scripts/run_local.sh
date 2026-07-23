#!/usr/bin/env bash
# Local execution script for Sales Prediction System
set -e

echo "=== 🚀 Starting Sales Prediction System Locally ==="
echo "1. Training ML Pipeline..."
python train.py

echo "2. Launching FastAPI microservice in background..."
uvicorn api.app:app --host 0.0.0.0 --port 8000 &

echo "3. Launching Streamlit Dashboard..."
streamlit run app/Home.py
