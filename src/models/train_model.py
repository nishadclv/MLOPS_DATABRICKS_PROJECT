"""
Training utilities for machine‑learning models.

This module provides a ``ModelTrainer`` class that can train a variety of
classifiers on a Spark DataFrame.  Models are logged to MLflow for easy
tracking and retrieval.  Only a handful of algorithms are implemented
initially; others can be added as needed.
"""

from typing import Dict, Optional

import mlflow
import mlflow.spark
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.sql import DataFrame

from src.utils.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ModelTrainer:
    """Train classification models and log them with MLflow."""

    def __init__(self, label_col: str = "label", features_col: str = "features") -> None:
        self.label_col = label_col
        self.features_col = features_col

    def _get_estimator(self, model_type: str, params: Optional[Dict] = None):
        """Return a configured estimator based on the requested type."""
        params = params or {}
        if model_type == "logistic_regression":
            return LogisticRegression(labelCol=self.label_col, featuresCol=self.features_col, **params)
        if model_type == "random_forest":
            return RandomForestClassifier(labelCol=self.label_col, featuresCol=self.features_col, **params)
        raise ValueError(f"Unsupported model type: {model_type}")

    def train(self, df: DataFrame, model_type: str = "logistic_regression", params: Optional[Dict] = None) -> mlflow.spark.MLflowSparkModel:
        """Train a model on the given DataFrame and log it to MLflow.

        Args:
            df: The training data, which must contain the feature and label columns.
            model_type: The type of algorithm to train (``logistic_regression`` or ``random_forest``).
            params: Optional model hyper‑parameters.

        Returns:
            The fitted Spark model instance.
        """
        estimator = self._get_estimator(model_type, params)
        # Configure MLflow to use the specified tracking URI
        mlflow.set_tracking_uri(Config.mlflow_tracking_uri)
        with mlflow.start_run(run_name=f"train_{model_type}"):
            logger.info("Training %s model", model_type)
            model = estimator.fit(df)
            logger.debug("Model trained; logging model to MLflow")
            mlflow.spark.log_model(model, artifact_path="model")
        logger.info("Model training complete and logged")
        return model
