"""
Prediction utilities for Spark models logged to MLflow.

This module defines a ``ModelPredictor`` class that can load a model
from MLflow or a local path and apply it to a DataFrame to generate
predictions.
"""

from typing import Optional

import mlflow
import mlflow.spark
from pyspark.sql import DataFrame

from src.utils.logger import get_logger

logger = get_logger(__name__)


class ModelPredictor:
    """Wrapper for loading and applying a logged Spark model."""

    def __init__(self, model_uri: Optional[str] = None) -> None:
        """Initialise the predictor.

        Args:
            model_uri: URI of the model to load.  If ``None`` you must call
                ``load_model`` before predicting.
        """
        self.model_uri = model_uri
        self.model = None
        if model_uri:
            self.load_model(model_uri)

    def load_model(self, model_uri: str) -> None:
        """Load a model from an MLflow URI.

        Args:
            model_uri: The MLflow model URI or local path, e.g.
                ``runs:/<run_id>/model`` or ``/dbfs/mnt/models/my_model``.
        """
        logger.info("Loading model from %s", model_uri)
        self.model = mlflow.spark.load_model(model_uri)
        self.model_uri = model_uri
        logger.debug("Model loaded: %s", self.model)

    def predict(self, df: DataFrame) -> DataFrame:
        """Generate predictions using the loaded model.

        Args:
            df: DataFrame containing a ``features`` column.

        Returns:
            DataFrame with additional prediction columns.
        """
        if not self.model:
            raise RuntimeError("Model not loaded; call load_model first or provide model_uri at initialisation")
        logger.info("Generating predictions on DataFrame with %d rows", df.count())
        result = self.model.transform(df)
        logger.debug("Predictions added to DataFrame")
        return result
