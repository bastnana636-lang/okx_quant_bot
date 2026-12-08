"""Banot — lightweight pure-Python OKX perpetual quantitative trading engine."""

from __future__ import annotations

import os
from pathlib import Path

__version__ = "2.0.0"

_ROOT_OVERRIDE: Path | None = None


def set_root_path(path: str | Path | None) -> None:
    """Override the workspace root directory (primarily for tests or custom installs)."""
    global _ROOT_OVERRIDE
    _ROOT_OVERRIDE = Path(path).expanduser().resolve() if path is not None else None


def root_path() -> Path:
    """Resolve the active banot workspace root (OKX_TRADER_ROOT > override > repo root)."""
    if _ROOT_OVERRIDE is not None:
        return _ROOT_OVERRIDE
    env_root = os.environ.get("OKX_TRADER_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parent.parent


def conf_path() -> Path:
    return root_path() / "conf"


def data_path() -> Path:
    return root_path() / "data"


def logs_path() -> Path:
    return root_path() / "logs"
