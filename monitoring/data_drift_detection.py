"""
Data drift detection utilities.

This module contains a placeholder function for detecting drift between
two datasets.  In a production system you might integrate with
libraries such as delta-s park or custom statistical tests.
"""

from pyspark.sql import DataFrame

from src.utils.logger import get_logger

logger = get_logger(__name__)


def detect_drift(baseline: DataFrame, current: DataFrame, feature: str) -> float:
    """Compute a simple drift metric for a numeric feature.

    Args:
        baseline: Historical data used as reference.
        current: New data to compare against the baseline.
        feature: Name of the feature to compute drift on.

    Returns:
        Absolute difference in mean values as a naive drift measure.
    """
    baseline_mean = baseline.selectExpr(f"avg({feature}) as mean").first()["mean"]
    current_mean = current.selectExpr(f"avg({feature}) as mean").first()["mean"]
    drift = abs((baseline_mean or 0) - (current_mean or 0))
    logger.info("Computed drift for %s: %f", feature, drift)
    return drift