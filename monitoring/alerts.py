"""
Alerts module for trigger notifications upon drift or performance degradation.
"""

from src.utils.logger import get_pipeline_logger

logger = get_pipeline_logger()

def trigger_drift_alert(drifted_features: list) -> None:
    """Logs and dispatches drift warning alert."""
    msg = f"⚠️ ALERT: Feature Data Drift detected in columns: {drifted_features}"
    logger.warning(msg)
