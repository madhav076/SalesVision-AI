# MLOps Monitoring & Data Drift Guide

## Overview

The `monitoring/` package provides statistical drift analysis and system health monitoring.

### 1. Kolmogorov-Smirnov & Wasserstein Drift Detection (`monitoring/drift_detection.py`)
Compares incoming inference feature distributions against baseline training feature distributions.
Triggers drift alert if $p$-value $< 0.05$.

### 2. System Resource Monitor (`monitoring/monitor.py`)
Monitors CPU percentage, memory footprint (RSS MB), process thread counts, and system metrics.

### 3. Log Rotation
All logs are stored in `logs/`:
- `application.log`
- `api.log`
- `training.log`
- `validation.log`
- `eda.log`
