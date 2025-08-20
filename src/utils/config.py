"""
Global configuration for the MLOps project.

The variables defined here specify default locations for raw and processed data,
models and other runtime parameters.  These defaults can be overridden by
environment variables when running in Databricks or locally.
"""

import os


class Config:
    """Centralised configuration values.

    Attributes defined on this class fall back to sane defaults but can be
    overridden via environment variables.  This makes it simple to point the
    pipeline at different storage locations without modifying the code.
    """

    # Base locations for different data stages.  In Databricks these paths
    # should correspond to DBFS mount points or external object stores.
    raw_data_path: str = os.environ.get("RAW_DATA_PATH", "/dbfs/mnt/data/raw")
    processed_data_path: str = os.environ.get(
        "PROCESSED_DATA_PATH", "/dbfs/mnt/data/processed"
    )
    external_data_path: str = os.environ.get(
        "EXTERNAL_DATA_PATH", "/dbfs/mnt/data/external"
    )
    model_path: str = os.environ.get("MODEL_PATH", "/dbfs/mnt/models")
    log_level: str = os.environ.get("LOG_LEVEL", "INFO")

    # MLflow tracking URI.  When running in Databricks this should be set to
    # "databricks" so that runs are logged to the workspace.  Locally you may
    # specify a file or HTTP URI.
    mlflow_tracking_uri: str = os.environ.get("MLFLOW_TRACKING_URI", "databricks")


__all__ = ["Config"]