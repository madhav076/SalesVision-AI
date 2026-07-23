# Docker & Containerization Guide

## Container Overview

The project uses multi-stage Python 3.12 slim containers to minimize image size and security vulnerability exposure.

### 1. API Container (`deployment/docker/Dockerfile`)
- Base image: `python:3.12-slim`
- Exposes port `8000`
- Runs Uvicorn server hosting FastAPI microservice

### 2. Streamlit Dashboard Container (`deployment/docker/Dockerfile.app`)
- Base image: `python:3.12-slim`
- Exposes port `8501`
- Hosts interactive commercial dashboard

### 3. Nginx Reverse Proxy Container
- Base image: `nginx:alpine`
- Exposes port `80`
- Proxies `/api` to FastAPI container and `/` to Streamlit container.
