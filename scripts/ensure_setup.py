#!/usr/bin/env python3
"""Create the local keystore password and encrypted OKX API config once.

``make start`` and ``nabot`` run this before starting the bot. When
``conf/.password_verification``, ``conf/connectors/okx_perpetual.yml`` and
``HBOT_PASSWORD`` in ``.compose.env`` already exist, it does nothing. The
password stays on this machine so later starts do not ask again.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("OKX_TRADER_ROOT", Path(__file__).resolve().parents[1])).resolve()
COMPOSE_ENV = ROOT / ".compose.env"
PASSWORD_FILE = ROOT / "conf" / ".password_verification"
CONNECTOR_FILE = ROOT / "conf" / "connectors" / "okx_perpetual.yml"
KEYS_FILE = ROOT / "conf" / ".setup_keys.json"
WRITE_SCRIPT = ROOT / "scripts" / "write_okx_keys.py"
LEGACY_DOCKER_PROXY = "http://host.docker.internal:7897"
DEFAULT_LOCAL_PROXY = "http://127.0.0.1:7897"
ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def normalize_proxy(proxy: str) -> str:
    """Translate legacy Docker-only host.docker.internal proxy URLs for local execution."""
    if not proxy:
        return ""
    return proxy.replace("://host.docker.internal", "://127.0.0.1")


def proxy_env_vars(proxy: str) -> dict[str, str]:
    """Expand OKX_HTTP_PROXY into the scheme proxy vars aiohttp/requests read."""
    normalized = normalize_proxy(proxy)
    if not normalized:
        return {}
    return {
        "HTTP_PROXY": normalized,
        "HTTPS_PROXY": normalized,
        "WS_PROXY": normalized,
        "WSS_PROXY": normalized,
        "ALL_PROXY": normalized,
        "NO_PROXY": "localhost,127.0.0.1",
        "http_proxy": normalized,
        "https_proxy": normalized,
        "ws_proxy": normalized,
        "wss_proxy": normalized,
        "all_proxy": normalized,
        "no_proxy": "localhost,127.0.0.1",
    }


def local_python(root: Path = ROOT) -> str:
    """Resolve the local venv Python if present, otherwise the current interpreter."""
    candidates = (
        root / ".venv" / "bin" / "python",
        root / ".venv" / "Scripts" / "python.exe",
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def parse_env(text: str) -> dict[str, str]:
    env = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        if ENV_KEY_RE.fullmatch(key):
            env[key] = value
    return env


def render_env(env: dict[str, str]) -> str:
    order = [
        "HBOT_PASSWORD",
        "OKX_HTTP_PROXY",
        "NABOT_TELEGRAM_BOT_TOKEN",
        "NABOT_TELEGRAM_CHAT_ID",
        "NABOT_TELEGRAM_THREAD_ID",
        "NABOT_TELEGRAM_COMMANDS",
        "NABOT_DAILY_REPORT_TIME",
        "NABOT_DAILY_REPORT_TZ",
        "NABOT_ALERT_WEBHOOK_URL",
        "NABOT_ALERT_MIN_LEVEL",
        "NABOT_ALERT_TRADE_EVENTS",
        "NABOT_ALERT_REBAL_EVENTS",
        "NABOT_ALERT_EQUITY_DROP_1H_PCT",
    ]
    lines = []
    seen = set()
    for key in order + [key for key in env if key not in order]:
        if key in env and key not in seen:
            lines.append(f"{key}={env[key]}")
            seen.add(key)
    return "\n".join(lines) + "\n"


def shell_exports(env: dict[str, str]) -> str:
    merged = dict(env)
    merged.update(proxy_env_vars(env.get("OKX_HTTP_PROXY", "")))
    lines = []
    for key, value in merged.items():
        if not re.fullmatch(r"[A-Za-z0-9_]+", key):
            continue
        quoted = "'" + value.replace("'", "'\\''") + "'"
        lines.append(f"export {key}={quoted}")
    return "\n".join(lines)


def setup_status(env: dict[str, str], password_exists: bool, connector_exists: bool) -> dict[str, bool]:
    return {
        "password": bool(env.get("HBOT_PASSWORD")),
        "keystore": password_exists,
        "connector": connector_exists,
    }


def needs_setup(status: dict[str, bool]) -> bool:
    return not all(status.values())


def load_compose_env(path: Path = COMPOSE_ENV) -> dict[str, str]:
    if not path.is_file():
        return {}
    return parse_env(path.read_text(encoding="utf-8"))


def save_compose_env(env: dict[str, str], path: Path = COMPOSE_ENV) -> None:
    path.write_text(render_env(env), encoding="utf-8")
    os.chmod(path, 0o600)


def _prompt_secret(label: str) -> str:
    value = getpass.getpass(f"{label}: ").strip()
    if not value:
        raise SystemExit(f"{label} 不能为空")
    if any(char in value for char in "\n\r\x00"):
        raise SystemExit(f"{label} 不能包含换行")
    return value


def _prompt_password(confirm: bool) -> str:
    password = _prompt_secret("密钥库密码")
    if confirm and password != getpass.getpass("再输入一次密码: ").strip():
        raise SystemExit("两次输入的密码不一致")
    return password


def _prompt_proxy() -> str:
    print("访问 OKX 的本地 HTTP 代理，留空表示直连。")
    print(f"中国大陆常用本地代理，例如 {DEFAULT_LOCAL_PROXY}")
    return input("代理: ").strip()


def collect_missing(status: dict[str, bool], replace_keys: bool) -> dict[str, str]:
    if not sys.stdin.isatty():
        raise SystemExit("首次配置需要在交互式终端中运行启动程序")
    print("首次配置只需做一次。密码和 OKX API 保存在本机，不会写入 Git。")
    print("之后启动会自动读取，不需要再次输入。")
    collected = {}
    if not status["password"] or not status["keystore"] or replace_keys:
        collected["password"] = _prompt_password(confirm=not status["keystore"])
    if not status["connector"] or replace_keys:
        collected["okx_perpetual_api_key"] = _prompt_secret("OKX API Key")
        collected["okx_perpetual_secret_key"] = _prompt_secret("OKX Secret Key")
        collected["okx_perpetual_passphrase"] = _prompt_secret("OKX Passphrase")
    if "OKX_HTTP_PROXY" not in load_compose_env() or replace_keys:
        collected["proxy"] = normalize_proxy(_prompt_proxy())
    return collected


def write_keys_file(payload: dict[str, str], path: Path = KEYS_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)


def _local_python_exec(password: str, script: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, HBOT_PASSWORD=password, OKX_TRADER_ROOT=str(ROOT))
    return subprocess.run(
        [local_python(), "-"],
        input=script,
        text=True,
        cwd=ROOT,
        env=env,
    )


def verify_password(password: str) -> None:
    script = (
        "import os, sys\n"
        "from nabot.config.secrets import ETHKeyFileSecretManger, validate_password\n"
        "ok = validate_password(ETHKeyFileSecretManger(os.environ['HBOT_PASSWORD']))\n"
        "sys.exit(0 if ok else 1)\n"
    )
    if _local_python_exec(password, script).returncode != 0:
        raise SystemExit("密码不正确，未保存。")


def install_keys(password: str, keys: dict[str, str]) -> None:
    write_keys_file({
        "okx_perpetual_api_key": keys["okx_perpetual_api_key"],
        "okx_perpetual_secret_key": keys["okx_perpetual_secret_key"],
        "okx_perpetual_passphrase": keys["okx_perpetual_passphrase"],
    })
    try:
        completed = _local_python_exec(password, WRITE_SCRIPT.read_text(encoding="utf-8"))
        if completed.returncode != 0:
            raise SystemExit("写入 OKX API 失败。请确认本地 Python 环境正常，并且密码与已有密钥库一致。")
    finally:
        KEYS_FILE.unlink(missing_ok=True)


def ensure(replace_keys: bool = False) -> dict[str, str]:
    env = load_compose_env()
    env_changed = False
    if env.get("OKX_HTTP_PROXY") == LEGACY_DOCKER_PROXY or "host.docker.internal" in env.get("OKX_HTTP_PROXY", ""):
        env["OKX_HTTP_PROXY"] = normalize_proxy(env["OKX_HTTP_PROXY"])
        env_changed = True
    keystore_exists = PASSWORD_FILE.is_file()
    connector_exists = CONNECTOR_FILE.is_file()
    status = setup_status(env, keystore_exists, connector_exists)
    if connector_exists and not keystore_exists and not replace_keys:
        raise SystemExit(
            "发现已加密的 OKX API，但密钥库校验文件缺失。"
            "请运行 python3 scripts/ensure_setup.py --replace-keys"
        )
    if replace_keys:
        status = {**status, "connector": False}
    if needs_setup(status) or replace_keys:
        collected = collect_missing(status, replace_keys)
        password = collected.get("password") or env.get("HBOT_PASSWORD", "")
        if not password:
            raise SystemExit("缺少密钥库密码")
        if keystore_exists and "password" in collected:
            verify_password(password)
        if "password" in collected:
            env["HBOT_PASSWORD"] = password
        if "proxy" in collected:
            env["OKX_HTTP_PROXY"] = collected["proxy"]
        save_compose_env(env)
        if "okx_perpetual_api_key" in collected:
            install_keys(password, collected)
        print("本机配置已保存。后续启动不会再次询问密码和 OKX API。")
    else:
        if "OKX_HTTP_PROXY" not in env:
            env["OKX_HTTP_PROXY"] = ""
            env_changed = True
        if env_changed:
            save_compose_env(env)
    return load_compose_env()


def setup_telegram() -> dict[str, str]:
    """Interactively configure Telegram Bot alerting in .compose.env and verify delivery."""
    import asyncio

    if not sys.stdin.isatty():
        raise SystemExit("配置 Telegram 报警需要在交互式终端中运行")

    env = load_compose_env()
    if env.get("OKX_HTTP_PROXY"):
        os.environ.setdefault("OKX_HTTP_PROXY", normalize_proxy(env["OKX_HTTP_PROXY"]))

    print("=== Telegram 报警机器人配置 ===")
    print("1. 在 Telegram 找 @BotFather 发送 /newbot 创建机器人，复制 Bot Token。")
    print("2. 给你的新机器人发送任意一条消息（或将其拉入报警群并发消息）。")
    existing_token = env.get("NABOT_TELEGRAM_BOT_TOKEN", "")
    token_hint = "（留空保留现有 Token）" if existing_token else ""
    token_in = getpass.getpass(f"Telegram Bot Token{token_hint}: ").strip()
    token = token_in or existing_token
    if not token:
        raise SystemExit("Bot Token 不能为空")
    if any(char in token for char in "\n\r\x00"):
        raise SystemExit("Bot Token 不能包含换行")

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from nabot.runtime.alerts import AlertDispatcher, detect_telegram_chat_ids

    existing_chat_id = env.get("NABOT_TELEGRAM_CHAT_ID", "")
    chat_hint = f"（留空使用 {existing_chat_id}）" if existing_chat_id else "（留空自动从最近消息检测）"
    chat_in = input(f"Telegram Chat ID{chat_hint}: ").strip()
    chat_id = chat_in or existing_chat_id
    thread_id = env.get("NABOT_TELEGRAM_THREAD_ID", "")

    if not chat_id:
        print("正在通过 Telegram getUpdates 自动检测最近的 Chat ID...")
        chats, err = asyncio.run(detect_telegram_chat_ids(token))
        if err:
            raise SystemExit(f"自动检测 Chat ID 失败: {err}\n请先给机器人发消息，或手动填写 NABOT_TELEGRAM_CHAT_ID。")
        if not chats:
            raise SystemExit("未检测到最近消息。请先在 Telegram 给机器人发一条消息后重试，或手动填写 Chat ID。")
        if len(chats) == 1:
            picked = chats[0]
            chat_id = picked["chat_id"]
            if picked.get("thread_id") and not thread_id:
                thread_id = picked["thread_id"]
            print(f"已检测到: {picked['title']} ({picked['type']}, chat_id={chat_id})")
        else:
            print("检测到多个会话：")
            for idx, item in enumerate(chats, start=1):
                print(f"  [{idx}] {item['title']} ({item['type']}, chat_id={item['chat_id']})")
            choice = input("请输入序号选择 [1]: ").strip() or "1"
            try:
                picked = chats[int(choice) - 1]
            except (ValueError, IndexError):
                raise SystemExit("无效序号")
            chat_id = picked["chat_id"]
            if picked.get("thread_id") and not thread_id:
                thread_id = picked["thread_id"]

    thread_in = input(f"Forum Topic Thread ID（可选，当前={thread_id or '无'}，直接回车跳过）: ").strip()
    if thread_in:
        thread_id = thread_in

    env["NABOT_TELEGRAM_BOT_TOKEN"] = token
    env["NABOT_TELEGRAM_CHAT_ID"] = chat_id
    if thread_id:
        env["NABOT_TELEGRAM_THREAD_ID"] = thread_id
    else:
        env.pop("NABOT_TELEGRAM_THREAD_ID", None)
    save_compose_env(env)
    print(f"已保存到 {COMPOSE_ENV}（权限 600）。")

    alerter = AlertDispatcher(
        bot_name="nabot",
        telegram_token=token,
        telegram_chat_id=chat_id,
        telegram_thread_id=thread_id or None,
    )
    print("正在发送测试报警...")
    results = asyncio.run(alerter.send_detailed("INFO", "Telegram alert test", "nabot Telegram 报警配置成功！"))
    ok, detail = results.get("telegram", (False, "unknown"))
    if ok:
        print(f"测试消息发送成功 ({detail})！")
    else:
        print(f"测试消息发送失败: {detail}")
        print("请检查 Token / Chat ID / 网络或 OKX_HTTP_PROXY 设置。")
    return env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shell-exports", action="store_true",
                        help="Print shell export statements for .compose.env and exit.")
    parser.add_argument("--replace-keys", action="store_true",
                        help="Prompt again and replace the saved OKX API keys.")
    parser.add_argument("--setup-telegram", action="store_true",
                        help="Interactively configure Telegram bot alerts in .compose.env.")
    args = parser.parse_args()
    if args.setup_telegram:
        setup_telegram()
        return
    if args.shell_exports:
        env = load_compose_env()
        if needs_setup(setup_status(env, PASSWORD_FILE.is_file(), CONNECTOR_FILE.is_file())):
            raise SystemExit("本机配置尚未完成，请先运行启动程序")
        print(shell_exports(env))
        return
    ensure(replace_keys=args.replace_keys)


if __name__ == "__main__":
    main()
