"""Structured rotating file logger for Banot."""

from __future__ import annotations

import logging
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Optional

from banot import logs_path


def init_logging(
    bot_name: str = "banot",
    level: str = "INFO",
    silence_console: bool = False,
    log_dir: Optional[Path] = None,
) -> Path:
    """Configure root logging with daily-rotating log file logs/logs_<bot_name>.log."""
    target_dir = log_dir or logs_path()
    target_dir.mkdir(parents=True, exist_ok=True)
    log_file = target_dir / f"logs_{bot_name}.log"

    root_logger = logging.getLogger()
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root_logger.setLevel(numeric_level)

    fmt = logging.Formatter(
        fmt="%(asctime)s - %(process)d - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = TimedRotatingFileHandler(
        filename=str(log_file),
        when="D",
        interval=1,
        backupCount=7,
        encoding="utf-8",
    )
    file_handler.setFormatter(fmt)
    file_handler.setLevel(numeric_level)
    root_logger.addHandler(file_handler)

    if not silence_console:
        console = logging.StreamHandler()
        console.setFormatter(fmt)
        console.setLevel(numeric_level)
        root_logger.addHandler(console)

    # Quiet noisy third-party loggers
    logging.getLogger("aiohttp").setLevel(logging.WARNING)
    logging.getLogger("sqlalchemy").setLevel(logging.WARNING)
    return log_file
