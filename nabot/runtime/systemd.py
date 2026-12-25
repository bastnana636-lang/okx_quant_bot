"""Minimal pure-Python systemd ``sd_notify`` & Watchdog helper (zero external dependencies).

Supports Linux ``NOTIFY_SOCKET`` (filesystem and abstract ``@`` sockets) and degrades cleanly
to a no-op when running outside systemd (macOS, Windows, foreground CLI, or tests).
"""

from __future__ import annotations

import os
import socket
from typing import Optional


def sd_notify(state: str) -> bool:
    """Send a single ``sd_notify`` datagram to systemd; returns True if delivered."""
    addr = (os.environ.get("NOTIFY_SOCKET") or "").strip()
    if not addr or not hasattr(socket, "AF_UNIX"):
        return False
    if addr.startswith("@"):
        addr = "\0" + addr[1:]
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.settimeout(1.0)
            sock.sendto(state.encode("utf-8"), addr)
        return True
    except OSError:
        return False


def watchdog_interval_s() -> Optional[float]:
    """Return half of ``WATCHDOG_USEC`` (in seconds, clamped >= 1.0), or None if disabled."""
    wd_pid = (os.environ.get("WATCHDOG_PID") or "").strip()
    if wd_pid and wd_pid != str(os.getpid()):
        return None
    raw_usec = (os.environ.get("WATCHDOG_USEC") or "").strip()
    if not raw_usec:
        return None
    try:
        usec = int(raw_usec)
    except ValueError:
        return None
    if usec <= 0:
        return None
    return max(1.0, (usec / 1_000_000.0) / 2.0)


def notify_ready(status: str = "") -> bool:
    payload = f"READY=1\nSTATUS={status}" if status else "READY=1"
    return sd_notify(payload)


def notify_watchdog() -> bool:
    return sd_notify("WATCHDOG=1")


def notify_stopping() -> bool:
    return sd_notify("STOPPING=1")


def notify_status(status: str) -> bool:
    return sd_notify(f"STATUS={status}")
