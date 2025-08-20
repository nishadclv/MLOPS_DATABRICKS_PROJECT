"""
Tests for model evaluation using ModelEvaluator.
"""

import pytest
from pyspark.sql import SparkSession
from pyspark.ml.linalg import Vectors

from pyspark.sql import Row
from src.models.evaluate_model import ModelEvaluator


@pytest.fixture(scope="session")
def spark():
    return SparkSession.builder.master("local[1]").appName("test-eval").getOrCreate()


def test_evaluate_binary(spark):
    # Create a small prediction DataFrame with rawPrediction and label
    data = [
        Row(label=0.0, rawPrediction=Vectors.dense([10.0, -10.0]), prediction=0.0),
        Row(label=1.0, rawPrediction=Vectors.dense([-10.0, 10.0]), prediction=1.0),
    ]
    df = spark.createDataFrame(data)
    evaluator = ModelEvaluator(label_col="label", prediction_col="prediction")
    metrics = evaluator.evaluate_binary(df)
    assert metrics["auc"] >= 0.5


def test_evaluate_multiclass(spark):
    # Create a DataFrame with predictions for multiclass evaluation
    data = [
        Row(label=0.0, prediction=0.0),
        Row(label=1.0, prediction=1.0),
        Row(label=2.0, prediction=2.0),
    ]
    df = spark.createDataFrame(data)
    evaluator = ModelEvaluator(label_col="label", prediction_col="prediction")
    metrics = evaluator.evaluate_multiclass(df)
    assert metrics["accuracy"] == 1.0