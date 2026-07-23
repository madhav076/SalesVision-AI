# Enterprise Deployment Guide

This guide outlines deployment procedures for local execution, Docker containers, and Kubernetes production clusters.

## Option 1: Local Development Execution

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run master ML pipeline
python train.py

# 3. Launch FastAPI microservice (Port 8000)
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload

# 4. Launch Streamlit Web Application (Port 8501)
streamlit run app/Home.py
```

## Option 2: Docker Compose Deployment

```bash
# Build and run containers in detached mode
docker-compose -f deployment/docker-compose.yml up --build -d
```

- **API Endpoint**: `http://localhost:8000/docs`
- **Streamlit App**: `http://localhost:8501`
- **Nginx Reverse Proxy**: `http://localhost:80`

## Option 3: Kubernetes Production Cluster

```bash
# Apply ConfigMaps and Secrets
kubectl apply -f deployment/kubernetes/configmap.yaml
kubectl apply -f deployment/kubernetes/secret.yaml

# Apply Deployment & Service
kubectl apply -f deployment/kubernetes/deployment.yaml
kubectl apply -f deployment/kubernetes/service.yaml

# Apply HPA & Ingress
kubectl apply -f deployment/kubernetes/hpa.yaml
kubectl apply -f deployment/kubernetes/ingress.yaml
```
