from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path


def setup_logger(name: str, log_dir: str, level: str = "INFO") -> logging.Logger:
    """Create a logger that logs both to console and to a timestamped file.

    If a logger with the same name already exists, returns the existing logger.
    Log files are named: {name}_{YYYYMMDD}_{HHMMSS}.log

    Args:
        name: Logger name (used as prefix for log filename).
        log_dir: Directory where log files will be written.
        level: Logging level (e.g., "INFO", "DEBUG", "WARNING").

    Returns:
        Configured logger instance with console and file handlers.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    Path(log_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = Path(log_dir) / f"{name}_{ts}.log"

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console
    sh = logging.StreamHandler()
    sh.setLevel(logger.level)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    # File
    fh = logging.FileHandler(file_path, encoding="utf-8")
    fh.setLevel(logger.level)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    logger.debug("Logger initialized. pid=%s file=%s", os.getpid(), file_path)
    return logger

