"""Unit tests for DataDriftDetector monitoring module."""

import pandas as pd
import pytest
from monitoring.drift_detection import DataDriftDetector

def test_drift_detector_no_drift():
    df1 = pd.DataFrame({"Price": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]})
    df2 = pd.DataFrame({"Price": [11.0, 19.0, 31.0, 39.0, 51.0, 59.0]})

    detector = DataDriftDetector()
    report = detector.calculate_drift(df1, df2, num_features=["Price"])
    assert report["drifted_feature_count"] == 0
    assert report["drift_detected"] is False

def test_drift_detector_significant_drift():
    df1 = pd.DataFrame({"Price": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]})
    df2 = pd.DataFrame({"Price": [1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0]})

    detector = DataDriftDetector()
    report = detector.calculate_drift(df1, df2, num_features=["Price"])
    assert report["drifted_feature_count"] == 1
    assert report["drift_detected"] is True
