#!/usr/bin/env bash
# Automated Docker deployment script
set -e

echo "=== 🐳 Building & Launching Production Containers ==="
docker-compose -f deployment/docker-compose.yml build
docker-compose -f deployment/docker-compose.yml up -d

echo "=== ✅ Deployment Complete ==="
echo "FastAPI API: http://localhost:8000/docs"
echo "Streamlit UI: http://localhost:8501"
echo "Nginx Proxy: http://localhost:80"
