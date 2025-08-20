"""
Data cleaning and preprocessing functions.

This module contains simple wrappers around common Spark DataFrame
operations used to prepare raw data for modelling.  Additional
transformations specific to your domain can be added here.
"""

from typing import Iterable, Optional

from pyspark.sql import DataFrame

from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataPreprocessor:
    """Simple helper for common DataFrame cleaning operations."""

    def drop_nulls(self, df: DataFrame, subset: Optional[Iterable[str]] = None) -> DataFrame:
        """Remove rows with null values.

        Args:
            df: Input DataFrame.
            subset: Optional list of columns to consider.  If ``None`` then
                any row containing a null in any column is dropped.

        Returns:
            Cleaned DataFrame with null rows removed.
        """
        logger.info("Dropping nulls; subset=%s", subset)
        cleaned = df.dropna(subset=subset)
        logger.debug("Dropped %d rows", df.count() - cleaned.count())
        return cleaned

    def drop_duplicates(self, df: DataFrame, subset: Optional[Iterable[str]] = None) -> DataFrame:
        """Remove duplicate rows.

        Args:
            df: Input DataFrame.
            subset: Optional list of columns to consider duplicates on.  If ``None`` then
                entire rows must match to be considered duplicates.

        Returns:
            DataFrame with duplicates removed.
        """
        logger.info("Dropping duplicates; subset=%s", subset)
        cleaned = df.dropDuplicates(subset)
        logger.debug("Dropped %d duplicate rows", df.count() - cleaned.count())
        return cleaned
