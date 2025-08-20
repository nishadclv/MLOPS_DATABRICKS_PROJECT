"""
Unit tests for FeatureEngineer.

These tests ensure that the feature engineering pipeline correctly
produces a features column and can handle both numeric and categorical
inputs.
"""

import pytest
from pyspark.sql import SparkSession

from src.data.feature_engineer import FeatureEngineer


@pytest.fixture(scope="session")
def spark():
    return SparkSession.builder.master("local[1]").appName("test-fe").getOrCreate()


def test_fit_transform(spark):
    data = [
        (0, 1.0, "A"),
        (1, 2.0, "B"),
        (0, 3.0, "A"),
    ]
    df = spark.createDataFrame(data, ["label", "num_feature", "cat_feature"])
    fe = FeatureEngineer(numeric_cols=["num_feature"], categorical_cols=["cat_feature"], label_col="label")
    transformed, model = fe.fit_transform(df)
    # Expect a new column called 'features' to exist
    assert "features" in transformed.columns
    # Check the resulting vector has the expected size (numeric + one‑hot categories)
    first_row = transformed.select("features").first()
    # Numeric + categories: 1 + number of distinct categories
    assert len(first_row.features) == 1 + 2