"""
Tests for model training using ModelTrainer.
"""

import os

import pytest
from pyspark.sql import SparkSession
from pyspark.ml.linalg import Vectors

from src.models.train_model import ModelTrainer
from src.utils.config import Config


@pytest.fixture(scope="session")
def spark():
    return SparkSession.builder.master("local[1]").appName("test-train").getOrCreate()


def test_train_logistic_regression(tmp_path, spark, monkeypatch):
    # Override MLflow tracking URI to a temporary directory for the test
    monkeypatch.setattr(Config, "mlflow_tracking_uri", f"file:{tmp_path / 'mlruns'}")
    # Create a simple dataset with features and labels
    data = [
        (0.0, Vectors.dense([0.0])),
        (0.0, Vectors.dense([1.0])),
        (1.0, Vectors.dense([3.0])),
        (1.0, Vectors.dense([4.0])),
    ]
    df = spark.createDataFrame(data, ["label", "features"])
    trainer = ModelTrainer(label_col="label", features_col="features")
    model = trainer.train(df, model_type="logistic_regression", params={"maxIter": 5})
    # Ensure a model is returned and has coefficients
    assert model is not None
    assert hasattr(model, "coefficients")