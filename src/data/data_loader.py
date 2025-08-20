"""
Functions for reading and writing data in the Databricks environment.

Data is typically stored in Delta format under the paths defined in
``Config``.  This module wraps common file operations to simplify
loading raw data, saving processed data and reading external datasets.
"""

from pathlib import Path
from typing import Optional

from pyspark.sql import DataFrame, SparkSession

from src.utils.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataLoader:
    """Class providing data loading and saving utilities for Spark DataFrames."""

    def __init__(self, spark: Optional[SparkSession] = None) -> None:
        # Use an existing Spark session or create a new one.  When running
        # within Databricks a session is usually already active.
        self.spark = spark or SparkSession.builder.getOrCreate()
        logger.debug("DataLoader initialised with SparkSession %s", self.spark)

    def load_raw(self, filename: str, file_format: str = "csv", **options) -> DataFrame:
        """Load a raw dataset from the configured raw data directory.

        Args:
            filename: Name of the file within ``Config.raw_data_path``.  May
                include subdirectories.
            file_format: Format of the file (e.g. ``csv``, ``parquet``, ``json``).
            **options: Additional reader options (e.g. inferSchema=True, header=True).

        Returns:
            A Spark DataFrame containing the loaded data.
        """
        path = Path(Config.raw_data_path) / filename
        logger.info("Loading raw data from %s", path)
        reader = self.spark.read.format(file_format)
        # Convert booleans to lowercase strings for Spark options when provided
        for key, value in options.items():
            reader = reader.option(key, str(value).lower() if isinstance(value, bool) else value)
        df = reader.load(str(path))
        logger.debug("Loaded %d rows from %s", df.count(), path)
        return df

    def load_external(self, filename: str, file_format: str = "parquet", **options) -> DataFrame:
        """Load a dataset from the external data directory.

        This is useful for reference data or lookup tables stored separately
        from the raw ingestion area.
        """
        path = Path(Config.external_data_path) / filename
        logger.info("Loading external data from %s", path)
        reader = self.spark.read.format(file_format)
        for key, value in options.items():
            reader = reader.option(key, str(value).lower() if isinstance(value, bool) else value)
        df = reader.load(str(path))
        logger.debug("Loaded %d rows from %s", df.count(), path)
        return df

    def save_processed(self, df: DataFrame, name: str, file_format: str = "delta", mode: str = "overwrite") -> None:
        """Write a DataFrame to the processed data directory.

        Args:
            df: The DataFrame to save.
            name: Folder name under ``Config.processed_data_path`` where the data
                will be stored.
            file_format: File format for saving (e.g. ``delta``, ``parquet``, ``csv``).
            mode: Write mode.  Use ``overwrite`` for idempotent pipelines.
        """
        path = Path(Config.processed_data_path) / name
        logger.info("Saving processed data to %s (format=%s, mode=%s)", path, file_format, mode)
        df.write.format(file_format).mode(mode).save(str(path))
        logger.debug("Saved processed data with %d rows to %s", df.count(), path)