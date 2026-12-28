"""Single-bot runtime state files under data/bot/.

Lifted directly from hummingbot/cli/bot.py to preserve the exact meta.json / bot.pid /
status.json / bot.log daemon contract used by CLI, readiness checks, and native launchers.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from nabot import data_path, logs_path

ENGINE_MODULE_MARKERS = ("nabot.runtime.engine", "nabot.cli.main", "nabot.cli.engine")


def bot_dir() -> Path:
    return data_path() / "bot"


def _meta_file() -> Path:
    return bot_dir() / "meta.json"


def _pid_file() -> Path:
    return bot_dir() / "bot.pid"


def _status_file() -> Path:
    return bot_dir() / "status.json"


def _loaded_file() -> Path:
    return bot_dir() / "loaded.json"


def stop_request_file() -> Path:
    """Cross-platform graceful stop sentinel (especially for Windows where SIGTERM hard-kills)."""
    return bot_dir() / "stop.req"


def request_stop_file(pid: Optional[int] = None) -> None:
    _atomic_write(stop_request_file(), str(pid or ""))


def has_stop_request() -> bool:
    return stop_request_file().exists()


def clear_stop_request() -> None:
    try:
        stop_request_file().unlink(missing_ok=True)
    except OSError:
        pass


def pause_request_file() -> Path:
    """Cross-platform pause sentinel (close-only mode: no new entries)."""
    return bot_dir() / "pause.req"


def set_paused(reason: str = "") -> None:
    _atomic_write(pause_request_file(), (reason or "manual").strip())


def clear_paused() -> None:
    try:
        pause_request_file().unlink(missing_ok=True)
    except OSError:
        pass


def is_paused() -> bool:
    return pause_request_file().exists()


def read_pause_reason() -> str:
    p = pause_request_file()
    if not p.exists():
        return ""
    try:
        return p.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def flatten_request_file() -> Path:
    """Cross-platform emergency flatten sentinel (cancel all + close all + stop)."""
    return bot_dir() / "flatten.req"


def request_flatten(reason: str = "") -> None:
    _atomic_write(flatten_request_file(), (reason or "manual").strip())


def has_flatten_request() -> bool:
    return flatten_request_file().exists()


def clear_flatten_request() -> None:
    try:
        flatten_request_file().unlink(missing_ok=True)
    except OSError:
        pass


def read_flatten_reason() -> str:
    p = flatten_request_file()
    if not p.exists():
        return ""
    try:
        return p.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def log_file() -> Path:
    """Child stdout/stderr capture (startup + uncaught)."""
    return bot_dir() / "bot.log"


def structured_log_file() -> Path:
    name = (read_meta() or {}).get("name") or "nabot"
    return logs_path() / f"logs_{name}.log"


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        import psutil

        if not psutil.pid_exists(pid):
            return False
        proc = psutil.Process(pid)
        return proc.status() != psutil.STATUS_ZOMBIE
    except Exception:
        if os.name == "nt":
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def is_engine_pid(pid: int, *, exclude_self: bool = False) -> bool:
    """True if pid is alive AND matches our detached engine process."""
    if exclude_self and pid == os.getpid():
        return False
    if not pid_alive(pid):
        return False
    try:
        import psutil

        cmdline = psutil.Process(pid).cmdline()
    except Exception:
        return True
    return any(any(marker in part for marker in ENGINE_MODULE_MARKERS) for part in cmdline)


def tail_lines(path: Path, n: int) -> List[str]:
    if n <= 0 or not path.exists():
        return []
    with open(path, "rb") as fh:
        fh.seek(0, 2)
        remaining = fh.tell()
        block = 8192
        data = b""
        while remaining > 0 and data.count(b"\n") <= n:
            step = min(block, remaining)
            remaining -= step
            fh.seek(remaining)
            data = fh.read(step) + data
    return data.decode("utf-8", errors="replace").splitlines()[-n:]


def exists() -> bool:
    return _meta_file().exists()


def read_meta() -> Optional[Dict[str, Any]]:
    if not _meta_file().exists():
        return None
    try:
        return json.loads(_meta_file().read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def write_meta(meta: Dict[str, Any]) -> None:
    _atomic_write(_meta_file(), json.dumps(meta, indent=2, default=str))


def update_meta(**fields: Any) -> Dict[str, Any]:
    meta = read_meta() or {}
    meta.update(fields)
    write_meta(meta)
    return meta


def read_pid() -> Optional[int]:
    if not _pid_file().exists():
        return None
    try:
        return int(_pid_file().read_text(encoding="utf-8").strip())
    except (ValueError, OSError):
        return None


def write_pid(pid: int) -> None:
    _atomic_write(_pid_file(), str(pid))


def clear_pid() -> None:
    if _pid_file().exists():
        _pid_file().unlink()


def running(*, exclude_self: bool = False) -> bool:
    pid = read_pid()
    return pid is not None and is_engine_pid(pid, exclude_self=exclude_self)


def read_status() -> Optional[Dict[str, Any]]:
    if not _status_file().exists():
        return None
    try:
        return json.loads(_status_file().read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def write_status(status: Dict[str, Any]) -> None:
    _atomic_write(_status_file(), json.dumps(status, indent=2, default=str))


def db_path() -> Optional[str]:
    return (read_meta() or {}).get("db_path")


def config_file_path() -> Optional[str]:
    return (read_meta() or {}).get("config_file_path")


def read_loaded() -> Optional[Dict[str, Any]]:
    if not _loaded_file().exists():
        return None
    try:
        return json.loads(_loaded_file().read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def write_loaded(file: str, stype: str = "v2-script") -> None:
    _atomic_write(_loaded_file(), json.dumps({"file": file, "type": stype}, indent=2))


def clear_loaded() -> None:
    if _loaded_file().exists():
        _loaded_file().unlink()


def resolve_db_path() -> Optional[str]:
    p = db_path()
    if p and Path(p).exists():
        return p
    name = (read_meta() or {}).get("name")
    return db_path_for(name) if name else None


def db_path_for(name: str) -> Optional[str]:
    for n in (name, name.replace(".", "_")):
        p = data_path() / f"{n}.sqlite"
        if p.exists():
            return str(p)
    return None


def structured_log_for(name: str) -> Optional[Path]:
    for n in (name, name.replace(".", "_")):
        p = logs_path() / f"logs_{n}.log"
        if p.exists():
            return p
    return None


def list_bots() -> List[str]:
    names = set()
    dd = data_path()
    if dd.exists():
        names |= {p.stem for p in dd.glob("*.sqlite")}
    ld = logs_path()
    if ld.exists():
        names |= {p.name[len("logs_"):-len(".log")] for p in ld.glob("logs_*.log")}
    return sorted(names)
