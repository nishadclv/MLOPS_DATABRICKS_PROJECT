"""
Model evaluation utilities.

This module provides a ``ModelEvaluator`` class with methods for computing
common classification metrics on prediction DataFrames.  Additional metrics
can easily be added as needed.
"""

from typing import Dict

from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.sql import DataFrame

from src.utils.logger import get_logger

logger = get_logger(__name__)


class ModelEvaluator:
    """Evaluate prediction results using Spark ML evaluators."""

    def __init__(self, label_col: str = "label", prediction_col: str = "prediction") -> None:
        self.label_col = label_col
        self.prediction_col = prediction_col

    def evaluate_binary(self, df: DataFrame) -> Dict[str, float]:
        """Compute area under ROC for binary classification.

        Args:
            df: DataFrame containing at least ``label`` and ``rawPrediction`` columns.

        Returns:
            Dictionary of evaluation metrics.
        """
        evaluator = BinaryClassificationEvaluator(labelCol=self.label_col, rawPredictionCol="rawPrediction")
        auc = evaluator.evaluate(df)
        logger.info("Computed binary classification AUC=%f", auc)
        return {"auc": auc}

    def evaluate_multiclass(self, df: DataFrame) -> Dict[str, float]:
        """Compute accuracy for multiclass classification.

        Args:
            df: DataFrame containing ``label`` and ``prediction`` columns.

        Returns:
            Dictionary of evaluation metrics.
        """
        evaluator = MulticlassClassificationEvaluator(labelCol=self.label_col, predictionCol=self.prediction_col, metricName="accuracy")
        acc = evaluator.evaluate(df)
        logger.info("Computed multiclass classification accuracy=%f", acc)
        return {"accuracy": acc}
