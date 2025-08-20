"""
A lightweight logger setup for the MLOps project.

Python's built‑in logging module is configured per module via
``get_logger``.  When called with a name, a logger is returned with a
StreamHandler attached to stdout.  The logging level falls back to the
value provided in ``Config.log_level`` unless overridden explicitly.

Example:

    from src.utils.logger import get_logger
    logger = get_logger(__name__)
    logger.info("Starting data loading")
"""

import logging
import sys
from typing import Optional

from .config import Config


def get_logger(name: str = __name__, level: Optional[str] = None) -> logging.Logger:
    """Create or retrieve a module‑specific logger.

    The returned logger writes to standard output with a consistent
    format and level.  Repeated calls with the same name return the
    existing logger.

    Args:
        name: The name of the logger, typically ``__name__`` of the caller.
        level: Optional override for the log level.  If ``None`` the level
            from ``Config.log_level`` is used.

    Returns:
        A configured :class:`logging.Logger` instance.
    """

    logger = logging.getLogger(name)
    if level is None:
        level = Config.log_level
    # Only add handlers if none exist to avoid duplicate messages when
    # imported multiple times.
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger


__all__ = ["get_logger"]