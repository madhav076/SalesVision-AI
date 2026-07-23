"""
System Resource & Health Monitor for Sales Prediction System.
Tracks CPU utilization, memory footprint, request latency, and model availability.
"""

import os
import sys
import psutil
from typing import Dict, Any

def get_system_metrics() -> Dict[str, Any]:
    """Retrieves current system resource metrics."""
    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()
    
    return {
        "cpu_percent": psutil.cpu_percent(interval=None),
        "memory_usage_mb": round(memory_info.rss / (1024 * 1024), 2),
        "memory_percent": round(process.memory_percent(), 2),
        "system_cpu_count": psutil.cpu_count(logical=True)
    }
