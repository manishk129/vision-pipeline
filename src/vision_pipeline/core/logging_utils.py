"""Central logging setup: one file per run plus console.

Usage in ``cli.main()`` (once, before any worker threads start)::

    log_file = configure_logging(data_dir, console_level="INFO")
    logger = logging.getLogger(__name__)
    logger.info("...")

Console shows INFO and above (so the terminal stays quiet). The per-run
log file captures everything (DEBUG and above). Every module just does
``logger = logging.getLogger(__name__)`` and logs at the appropriate
level — no ``print()`` calls.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path

from ..constants import (
    LOG_DATEFMT,
    LOG_DIRNAME,
    LOG_FILENAME_PREFIX,
    LOG_FILENAME_SUFFIX,
    LOG_FORMAT,
)


def get_logger(name: str) -> logging.Logger:
    """Alias for ``logging.getLogger`` with this package's root name."""
    return logging.getLogger(name)


def configure_logging(
    data_dir: str,
    console_level: str = "INFO",
    log_dir: str | None = None,
) -> Path | None:
    """Configure root logging: console (INFO+) and per-run file (DEBUG+).

    ``console_level`` controls the terminal threshold (default INFO);
    the log file always records DEBUG and above so full detail is kept.
    Returns the log file path, or None if the file handler could not be
    created (e.g. read-only filesystem). Safe to call once per process.
    """
    console_numeric = getattr(logging, str(console_level).upper(), logging.INFO)
    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATEFMT)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)  # let handlers decide what to emit
    root_logger.handlers.clear()

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_numeric)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    log_file: Path | None = None
    try:
        resolved_log_dir = Path(log_dir) if log_dir else Path(data_dir) / LOG_DIRNAME
        resolved_log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        log_file = resolved_log_dir / f"{LOG_FILENAME_PREFIX}-{stamp}{LOG_FILENAME_SUFFIX}"
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)  # file gets everything
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    except OSError:
        pass

    logging.getLogger("ultralytics").setLevel(logging.WARNING)
    return log_file
