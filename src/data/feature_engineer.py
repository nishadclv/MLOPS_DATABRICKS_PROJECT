"""
Feature engineering utilities.

This module defines a ``FeatureEngineer`` class that encapsulates the
logic for transforming raw features into a single feature vector using
Spark's machine‑learning transformers.  It supports both numeric and
categorical inputs and returns the transformed DataFrame along with
the fitted pipeline model for reuse on future data.
"""

from typing import Iterable, List, Tuple

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.sql import DataFrame

from src.utils.logger import get_logger

logger = get_logger(__name__)


class FeatureEngineer:
    """Create a feature vector from numeric and categorical columns."""

    def __init__(self, numeric_cols: Iterable[str], categorical_cols: Iterable[str], label_col: str) -> None:
        self.numeric_cols = list(numeric_cols)
        self.categorical_cols = list(categorical_cols)
        self.label_col = label_col

    def build_pipeline(self) -> Pipeline:
        """Construct a Spark Pipeline for feature engineering."""
        stages: List = []
        # Convert categorical string columns to indices then to one‑hot vectors
        for col_name in self.categorical_cols:
            indexer = StringIndexer(
                inputCol=col_name,
                outputCol=f"{col_name}_idx",
                handleInvalid="keep",
            )
            encoder = OneHotEncoder(
                inputCol=f"{col_name}_idx",
                outputCol=f"{col_name}_ohe",
                handleInvalid="keep",
            )
            stages.append(indexer)
            stages.append(encoder)

        # Assemble all numeric and one‑hot columns into a single features vector
        assembler_inputs = self.numeric_cols + [f"{c}_ohe" for c in self.categorical_cols]
        assembler = VectorAssembler(inputCols=assembler_inputs, outputCol="features")
        stages.append(assembler)
        return Pipeline(stages=stages)

    def fit_transform(self, df: DataFrame) -> Tuple[DataFrame, PipelineModel]:
        """Fit the feature engineering pipeline and transform the DataFrame.

        Args:
            df: Input DataFrame containing raw features and the label column.

        Returns:
            A tuple of (transformed DataFrame, fitted PipelineModel).
        """
        logger.info(
            "Fitting feature engineering pipeline (numeric=%s, categorical=%s)",
            self.numeric_cols,
            self.categorical_cols,
        )
        pipeline = self.build_pipeline()
        model = pipeline.fit(df)
        transformed = model.transform(df)
        logger.debug("Feature engineering produced %d rows with features column", transformed.count())
        return transformed, model
