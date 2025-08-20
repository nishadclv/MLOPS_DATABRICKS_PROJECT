"""
Unit tests for DataPreprocessor.

These tests verify that dropping nulls and duplicates behaves as expected.
"""

import pytest
from pyspark.sql import SparkSession

from src.data.data_preprocessor import DataPreprocessor


@pytest.fixture(scope="session")
def spark():
    return SparkSession.builder.master("local[1]").appName("test-preprocessor").getOrCreate()


def test_drop_nulls(spark):
    pre = DataPreprocessor()
    data = [(1, "a"), (2, None), (3, "b"), (4, None)]
    df = spark.createDataFrame(data, ["id", "value"])
    cleaned = pre.drop_nulls(df, subset=["value"])
    assert cleaned.count() == 2


def test_drop_duplicates(spark):
    pre = DataPreprocessor()
    data = [(1, "a"), (1, "a"), (2, "b")]
    df = spark.createDataFrame(data, ["id", "value"])
    cleaned = pre.drop_duplicates(df)
    assert cleaned.count() == 2