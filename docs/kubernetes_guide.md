# Kubernetes Orchestration & Autoscaling Guide

## Cluster Architecture

The Kubernetes deployment architecture uses the following resources defined in `deployment/kubernetes/`:

1. **Deployment (`deployment.yaml`)**:
   - 2 initial replicas
   - Readiness probe on `/health` (initial delay 10s)
   - Liveness probe on `/health` (initial delay 15s)
   - Resource limits: `512Mi` RAM, `500m` CPU

2. **Horizontal Pod Autoscaler (`hpa.yaml`)**:
   - Scales pod replicas from 2 to 10 automatically when average CPU usage exceeds 70%.

3. **Ingress (`ingress.yaml`)**:
   - Configures Nginx Ingress Controller routing.
