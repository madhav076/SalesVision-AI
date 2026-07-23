"""Unit tests for system resource monitoring module."""

import pytest
from monitoring.monitor import get_system_metrics

def test_get_system_metrics():
    metrics = get_system_metrics()
    assert "cpu_percent" in metrics
    assert "memory_usage_mb" in metrics
    assert metrics["memory_usage_mb"] > 0
