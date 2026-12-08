#!/usr/bin/env python3
"""Cross-platform native launcher for banot (Docker-free)."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

APP_NAME = "banot"
RELEASE_VERSION = "2.0.0"
CONFIG = "conf_okx_multi.yml"
READY_TIMEOUT = 120
RUNTIME_DIRS = {"certs", "data", "logs"}


class LauncherError(RuntimeError):
    """A user-facing launcher failure."""


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def payload_root() -> Path:
    override = os.environ.get("OKX_TRADER_PAYLOAD")
    if override:
        return Path(override).expanduser().resolve()
    if not is_frozen():
        return Path(__file__).resolve().parents[1]
    executable = Path(sys.executable).resolve()
    if sys.platform == "darwin":
        return executable.parents[1] / "payload"
    return executable.parent / "payload"


def workspace_root() -> Path:
    override = os.environ.get("OKX_TRADER_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    if not is_frozen():
        return payload_root()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA", Path.home())) / APP_NAME
    return Path.home() / ".local" / "share" / APP_NAME


def _is_protected(relative: Path) -> bool:
    parts = relative.parts
    if not parts:
        return False
    if parts[0] in RUNTIME_DIRS or parts[0] == ".venv" or relative.as_posix() == ".compose.env":
        return True
    if parts[:2] in (("conf", "connectors"), ("conf", "controllers")):
        return True
    return relative.as_posix() == "conf/.password_verification"


def sync_payload(source: Path, destination: Path, version: str = RELEASE_VERSION) -> Path:
    """Install/update packaged files while preserving credentials and runtime data."""
    source = source.resolve()
    destination = destination.resolve()
    if source == destination:
        return destination
    if not (source / "scripts" / "v2_with_controllers.py").is_file():
        raise LauncherError(f"安装包内容不完整：找不到 {source / 'scripts' / 'v2_with_controllers.py'}")
    marker = destination / ".native-version"
    if marker.is_file() and marker.read_text(encoding="utf-8").strip() == version:
        return destination
    destination.mkdir(parents=True, exist_ok=True)
    for item in source.rglob("*"):
        relative = item.relative_to(source)
        if "__pycache__" in relative.parts or relative.parts[0] == ".venv":
            continue
        target = destination / relative
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        if _is_protected(relative) and target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, target)
    marker.write_text(version + "\n", encoding="utf-8")
    return destination


def python_executable(root: Path) -> str:
    candidates = (
        root / ".venv" / "bin" / "python",
        root / ".venv" / "Scripts" / "python.exe",
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    if not is_frozen():
        return sys.executable
    for name in ("python3", "python"):
        found = shutil.which(name)
        if found:
            return found
    raise LauncherError("未找到本地 Python 运行环境（.venv）。请先运行 make install 初始化环境。")


def _build_env(root: Path, env: dict[str, str] | None = None) -> dict[str, str]:
    from scripts.ensure_setup import proxy_env_vars

    proc_env = dict(os.environ)
    proc_env["OKX_TRADER_ROOT"] = str(root)
    existing_py_path = proc_env.get("PYTHONPATH", "")
    proc_env["PYTHONPATH"] = f"{root}{os.pathsep}{existing_py_path}" if existing_py_path else str(root)
    if env:
        if env.get("HBOT_PASSWORD"):
            proc_env["HBOT_PASSWORD"] = env["HBOT_PASSWORD"]
        proc_env.update(proxy_env_vars(env.get("OKX_HTTP_PROXY", "")))
    return proc_env


def run(command: list[str], root: Path, *, env: dict[str, str] | None = None,
        check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(command, cwd=root, env=env, check=check)


def prepare() -> Path:
    root = sync_payload(payload_root(), workspace_root())
    os.environ["OKX_TRADER_ROOT"] = str(root)
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def load_environment(root: Path) -> dict[str, str]:
    from scripts.ensure_setup import ensure
    return ensure()


def start_bot() -> int:
    root = prepare()
    py = python_executable(root)
    env = load_environment(root)
    password = env.get("HBOT_PASSWORD", "")
    if not password:
        raise LauncherError("本机配置缺少 HBOT_PASSWORD")
    proc_env = _build_env(root, env)
    run([py, "-m", "scripts.validate_mean_reversion", "--config", CONFIG], root, env=proc_env)
    run([py, "-m", "hummingbot.cli.main", "start", CONFIG, "--v2-script", "--replace"], root, env=proc_env)
    run([py, "-m", "scripts.wait_for_bot_ready", "--config", CONFIG, "--timeout", str(READY_TIMEOUT)],
        root, env=proc_env)
    print(f"{APP_NAME} 已启动。", flush=True)
    return 0


def stop_bot() -> int:
    root = prepare()
    py = python_executable(root)
    proc_env = _build_env(root)
    stopped = run([py, "-m", "hummingbot.cli.main", "stop"], root, env=proc_env, check=False)
    if stopped.returncode not in (0, 2, 3):
        raise LauncherError("机器人停止失败，请检查本地进程状态。")
    print(f"{APP_NAME} 已停止。", flush=True)
    return 0


def status_bot() -> int:
    root = prepare()
    py = python_executable(root)
    proc_env = _build_env(root)
    return run([py, "-m", "hummingbot.cli.main", "status"], root, env=proc_env, check=False).returncode


def logs_bot() -> int:
    root = prepare()
    py = python_executable(root)
    proc_env = _build_env(root)
    return run([py, "-m", "hummingbot.cli.main", "logs", "-f"], root, env=proc_env, check=False).returncode


def replace_keys() -> int:
    prepare()
    from scripts.ensure_setup import ensure
    ensure(replace_keys=True)
    print("OKX API 凭据已更新。", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=APP_NAME)
    parser.add_argument("command", nargs="?", default="start",
                        choices=("start", "stop", "status", "logs", "replace-keys"))
    args = parser.parse_args(argv)
    commands = {
        "start": start_bot,
        "stop": stop_bot,
        "status": status_bot,
        "logs": logs_bot,
        "replace-keys": replace_keys,
    }
    try:
        return commands[args.command]()
    except LauncherError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as exc:
        print(f"命令执行失败（退出码 {exc.returncode}）：{' '.join(exc.cmd)}", file=sys.stderr)
        return exc.returncode or 1
    except KeyboardInterrupt:
        print("\n已取消。", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
