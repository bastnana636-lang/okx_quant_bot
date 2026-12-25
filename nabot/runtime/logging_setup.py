"""Structured rotating file logger for Nabot."""

from __future__ import annotations

import logging
import os
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Optional

from nabot import logs_path

DEFAULT_LOG_RETENTION_DAYS = 30
MAX_CHILD_LOG_BYTES = 10 * 1024 * 1024
CHILD_LOG_BACKUPS = 3


def rotate_child_log_if_needed(
    path: Path,
    *,
    max_bytes: int = MAX_CHILD_LOG_BYTES,
    backups: int = CHILD_LOG_BACKUPS,
) -> None:
    """Keep detached child stdout/stderr capture (data/bot/bot.log) bounded in size."""
    try:
        if not path.is_file() or path.stat().st_size < max_bytes:
            return
    except OSError:
        return
    for idx in range(backups, 0, -1):
        src = path if idx == 1 else path.with_name(f"{path.name}.{idx - 1}")
        dst = path.with_name(f"{path.name}.{idx}")
        if src.exists():
            try:
                os.replace(src, dst)
            except OSError:
                pass


def init_logging(
    bot_name: str = "nabot",
    level: str = "INFO",
    silence_console: bool = False,
    log_dir: Optional[Path] = None,
    backup_count: Optional[int] = None,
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

    retention = (
        backup_count
        if backup_count is not None
        else max(1, int(os.environ.get("NABOT_LOG_RETENTION_DAYS", str(DEFAULT_LOG_RETENTION_DAYS))))
    )
    file_handler = TimedRotatingFileHandler(
        filename=str(log_file),
        when="D",
        interval=1,
        backupCount=retention,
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
