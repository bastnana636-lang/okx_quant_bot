"""Lightweight async alert dispatcher (Telegram, Feishu/Lark, Slack/Discord, generic webhook) with dedup cooldown."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import aiohttp

from nabot import root_path
from nabot.okx.ws import resolve_http_proxy

logger = logging.getLogger(__name__)

TELEGRAM_MAX_LEN = 4096
TELEGRAM_SAFE_CHUNK_LEN = 3900
TELEGRAM_MAX_CHUNKS = 3

ALERT_ENV_KEYS = (
    "NABOT_TELEGRAM_BOT_TOKEN",
    "NABOT_TELEGRAM_CHAT_ID",
    "NABOT_TELEGRAM_READONLY_CHAT_IDS",
    "NABOT_TELEGRAM_THREAD_ID",
    "NABOT_TELEGRAM_COMMANDS",
    "NABOT_DAILY_REPORT_TIME",
    "NABOT_DAILY_REPORT_TZ",
    "NABOT_ALERT_WEBHOOK_URL",
    "NABOT_ALERT_MIN_LEVEL",
    "NABOT_ALERT_TRADE_EVENTS",
    "NABOT_ALERT_REBAL_EVENTS",
    "NABOT_ALERT_EQUITY_DROP_1H_PCT",
    "OKX_HTTP_PROXY",
)

_LEVEL_RANK = {
    "DEBUG": 10,
    "INFO": 20,
    "RESOLVED": 20,
    "OK": 20,
    "WARNING": 30,
    "WARN": 30,
    "ERROR": 40,
    "CRITICAL": 50,
}

_LEVEL_EMOJI = {
    "DEBUG": "🔎",
    "INFO": "ℹ️",
    "RESOLVED": "✅",
    "OK": "✅",
    "WARNING": "⚠️",
    "WARN": "⚠️",
    "ERROR": "❌",
    "CRITICAL": "🚨",
}


def load_compose_env_defaults(env_file: Optional[Path] = None) -> Dict[str, str]:
    """Load missing alert/proxy variables from ``.compose.env`` without overriding existing ``os.environ``."""
    path = env_file if env_file is not None else (root_path() / ".compose.env")
    loaded: Dict[str, str] = {}
    if not path.is_file():
        return loaded
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return loaded
    allowed = set(ALERT_ENV_KEYS)
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        if key not in allowed:
            continue
        val = value.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key not in os.environ and val != "":
            os.environ[key] = val
            loaded[key] = val
    return loaded


def mask_secret(value: str, *, head: int = 4, tail: int = 4) -> str:
    if not value:
        return ""
    if len(value) <= head + tail:
        return "***"
    return f"{value[:head]}...{value[-tail:]}"


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _parse_float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return max(0.0, float(raw.strip()))
    except ValueError:
        logger.warning("Invalid %s=%r; using default %s", name, raw, default)
        return default


def _parse_thread_id(raw: Optional[str]) -> Optional[int]:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        val = int(s)
        return val if val > 0 else None
    except ValueError:
        logger.warning("Invalid NABOT_TELEGRAM_THREAD_ID %r; ignoring", s)
        return None


def chunk_telegram_text(text: str, *, max_len: int = TELEGRAM_SAFE_CHUNK_LEN, max_chunks: int = TELEGRAM_MAX_CHUNKS) -> List[str]:
    """Split text to fit Telegram's 4096-character limit while bounding chunk count."""
    if len(text) <= TELEGRAM_MAX_LEN:
        return [text]
    chunks: List[str] = []
    remaining = text
    while remaining and len(chunks) < max_chunks:
        if len(remaining) <= max_len:
            chunks.append(remaining)
            remaining = ""
            break
        split_at = remaining.rfind("\n", 0, max_len)
        if split_at < max_len // 2:
            split_at = max_len
        chunks.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip("\n")
    if remaining and chunks:
        suffix = "\n...(truncated)"
        last = chunks[-1]
        if len(last) + len(suffix) > TELEGRAM_MAX_LEN:
            last = last[: TELEGRAM_MAX_LEN - len(suffix)]
        chunks[-1] = last + suffix
    return chunks


async def detect_telegram_chat_ids(token: str, *, timeout_s: float = 10.0) -> Tuple[List[Dict[str, str]], Optional[str]]:
    """Query Telegram ``getUpdates`` to discover recent chats that messaged the bot.

    Returns ``(chats, error)``. Never leaks ``token`` in error text.
    """
    clean_token = token.strip()
    if not clean_token:
        return [], "missing bot token"
    url = f"https://api.telegram.org/bot{clean_token}/getUpdates"
    proxy = resolve_http_proxy()
    timeout = aiohttp.ClientTimeout(total=timeout_s)
    try:
        async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
            async with session.get(url, proxy=proxy) as resp:
                body = await resp.text()
                if resp.status >= 400:
                    return [], f"HTTP {resp.status}: {body[:200]}".replace(clean_token, "***")
                data = json.loads(body)
    except Exception as exc:
        return [], str(exc).replace(clean_token, "***")

    if not isinstance(data, dict) or not data.get("ok"):
        desc = str((data or {}).get("description", "unknown error")).replace(clean_token, "***")
        return [], f"Telegram API error: {desc}"

    seen: Dict[str, Dict[str, str]] = {}
    for item in data.get("result") or []:
        if not isinstance(item, dict):
            continue
        msg = item.get("message") or item.get("channel_post") or item.get("edited_message") or {}
        chat = msg.get("chat") if isinstance(msg, dict) else None
        if not isinstance(chat, dict) or "id" not in chat:
            continue
        cid = str(chat["id"])
        title = chat.get("title") or chat.get("username") or " ".join(
            x for x in (chat.get("first_name"), chat.get("last_name")) if x
        )
        entry = {
            "chat_id": cid,
            "type": str(chat.get("type") or ""),
            "title": str(title or cid),
        }
        thread_id = msg.get("message_thread_id")
        if thread_id is not None:
            entry["thread_id"] = str(thread_id)
        seen[cid] = entry
    return list(seen.values()), None


class AlertDispatcher:
    """Fire-and-forget operational alerting with per-key rate limiting.

    Configured via environment variables (no-op when unset):
      - ``NABOT_ALERT_WEBHOOK_URL``: Feishu/Lark, Slack/Discord, or generic JSON webhook URL
      - ``NABOT_TELEGRAM_BOT_TOKEN`` + ``NABOT_TELEGRAM_CHAT_ID``: Telegram Bot API
      - ``NABOT_TELEGRAM_THREAD_ID``: optional forum/topic ``message_thread_id``
      - ``NABOT_ALERT_MIN_LEVEL``: minimum level to send (default ``INFO``)
      - ``NABOT_ALERT_TRADE_EVENTS``: ``1`` (default) to emit position-close alerts, ``0`` to suppress
    """

    def __init__(
        self,
        *,
        bot_name: str = "nabot",
        webhook_url: Optional[str] = None,
        telegram_token: Optional[str] = None,
        telegram_chat_id: Optional[str] = None,
        telegram_thread_id: Optional[int | str] = None,
        min_level: Optional[str] = None,
        trade_events_enabled: Optional[bool] = None,
        rebal_events_enabled: Optional[bool] = None,
        equity_drop_1h_pct: Optional[float] = None,
        default_cooldown_s: float = 300.0,
    ):
        self.bot_name = bot_name
        self.webhook_url = (webhook_url if webhook_url is not None else os.environ.get("NABOT_ALERT_WEBHOOK_URL", "")).strip()
        self.telegram_token = (
            telegram_token if telegram_token is not None else os.environ.get("NABOT_TELEGRAM_BOT_TOKEN", "")
        ).strip()
        self.telegram_chat_id = (
            telegram_chat_id if telegram_chat_id is not None else os.environ.get("NABOT_TELEGRAM_CHAT_ID", "")
        ).strip()
        self.telegram_thread_id = _parse_thread_id(
            telegram_thread_id if telegram_thread_id is not None else os.environ.get("NABOT_TELEGRAM_THREAD_ID")
        )
        raw_min = (min_level if min_level is not None else os.environ.get("NABOT_ALERT_MIN_LEVEL", "INFO")).strip().upper()
        self.min_level = raw_min if raw_min in _LEVEL_RANK else "INFO"
        self.trade_events_enabled = (
            trade_events_enabled
            if trade_events_enabled is not None
            else _parse_bool_env("NABOT_ALERT_TRADE_EVENTS", True)
        )
        self.rebal_events_enabled = (
            rebal_events_enabled
            if rebal_events_enabled is not None
            else _parse_bool_env("NABOT_ALERT_REBAL_EVENTS", True)
        )
        self.equity_drop_1h_pct = (
            max(0.0, float(equity_drop_1h_pct))
            if equity_drop_1h_pct is not None
            else _parse_float_env("NABOT_ALERT_EQUITY_DROP_1H_PCT", 5.0)
        )
        self.default_cooldown_s = default_cooldown_s
        self._last_sent: Dict[str, float] = {}
        self._tasks: set[asyncio.Task[None]] = set()

    @property
    def telegram_enabled(self) -> bool:
        return bool(self.telegram_token and self.telegram_chat_id)

    @property
    def telegram_partial(self) -> bool:
        return bool(self.telegram_token) ^ bool(self.telegram_chat_id)

    @property
    def webhook_enabled(self) -> bool:
        return bool(self.webhook_url)

    @property
    def enabled(self) -> bool:
        return self.webhook_enabled or self.telegram_enabled

    def describe_channels(self) -> str:
        parts: List[str] = []
        if self.telegram_enabled:
            tg = f"telegram (chat={mask_secret(self.telegram_chat_id, head=3, tail=3)}"
            if self.telegram_thread_id is not None:
                tg += f", thread={self.telegram_thread_id}"
            tg += ")"
            parts.append(tg)
        elif self.telegram_partial:
            missing = "NABOT_TELEGRAM_CHAT_ID" if self.telegram_token else "NABOT_TELEGRAM_BOT_TOKEN"
            parts.append(f"telegram incomplete (missing {missing})")
        if self.webhook_enabled:
            parts.append("webhook")
        return ", ".join(parts) if parts else "none"

    def _redact(self, text: str) -> str:
        if self.telegram_token and self.telegram_token in text:
            return text.replace(self.telegram_token, "***")
        return text

    def _level_allowed(self, level: str) -> bool:
        rank = _LEVEL_RANK.get(level.upper(), _LEVEL_RANK["INFO"])
        min_rank = _LEVEL_RANK.get(self.min_level, _LEVEL_RANK["INFO"])
        return rank >= min_rank

    def format_text(self, level: str, title: str, message: str, *, include_timestamp: bool = True) -> str:
        lv = level.upper()
        emoji = _LEVEL_EMOJI.get(lv, "ℹ️")
        header = f"{emoji} [{self.bot_name}] [{lv}] {title}"
        lines = [header]
        if message:
            lines.append(message)
        if include_timestamp:
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            lines.append(f"time: {ts}")
        return "\n".join(lines)

    def notify(
        self,
        level: str,
        title: str,
        message: str,
        *,
        dedup_key: Optional[str] = None,
        cooldown_s: Optional[float] = None,
    ) -> bool:
        """Schedule an alert if configured, above min_level, and not suppressed by cooldown."""
        if not self.enabled:
            return False
        if not self._level_allowed(level):
            return False
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False
        now = time.monotonic()
        if dedup_key is not None:
            cd = self.default_cooldown_s if cooldown_s is None else cooldown_s
            last = self._last_sent.get(dedup_key)
            if last is not None and (now - last) < cd:
                return False
            self._last_sent[dedup_key] = now
        task = loop.create_task(self.send(level, title, message))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return True

    async def send(self, level: str, title: str, message: str) -> None:
        await self.send_detailed(level, title, message)

    async def send_detailed(self, level: str, title: str, message: str) -> Dict[str, Tuple[bool, str]]:
        """Deliver alert to all configured channels and return ``{channel: (ok, detail)}``."""
        results: Dict[str, Tuple[bool, str]] = {}
        if not self.enabled:
            return results
        full_text = self.format_text(level, title, message)
        proxy = resolve_http_proxy()
        timeout = aiohttp.ClientTimeout(total=10.0)
        try:
            async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
                if self.webhook_enabled:
                    results["webhook"] = await self._send_webhook(session, level, title, message, full_text, proxy)
                if self.telegram_enabled:
                    results["telegram"] = await self._send_telegram(session, full_text, proxy, title=title)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            err = self._redact(str(exc))
            logger.warning("Failed to deliver alert (%s): %s", title, err)
            if self.webhook_enabled and "webhook" not in results:
                results["webhook"] = (False, err)
            if self.telegram_enabled and "telegram" not in results:
                results["telegram"] = (False, err)
        return results

    async def _send_webhook(
        self,
        session: aiohttp.ClientSession,
        level: str,
        title: str,
        message: str,
        full_text: str,
        proxy: Optional[str],
    ) -> Tuple[bool, str]:
        try:
            payload = self._build_webhook_payload(level, title, message, full_text)
            async with session.post(self.webhook_url, json=payload, proxy=proxy) as resp:
                if resp.status >= 400:
                    body = (await resp.text())[:200]
                    detail = f"HTTP {resp.status}: {body}"
                    logger.warning("Alert webhook returned %s", detail)
                    return False, detail
                return True, f"HTTP {resp.status}"
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            detail = self._redact(str(exc))
            logger.warning("Failed to deliver webhook alert (%s): %s", title, detail)
            return False, detail

    async def _send_telegram(
        self,
        session: aiohttp.ClientSession,
        full_text: str,
        proxy: Optional[str],
        *,
        title: str,
    ) -> Tuple[bool, str]:
        tg_url = f"https://api.telegram.org/bot{self.telegram_token}/sendMessage"
        chunks = chunk_telegram_text(full_text)
        last_status = 0
        for idx, chunk in enumerate(chunks, start=1):
            payload: Dict[str, object] = {
                "chat_id": self.telegram_chat_id,
                "text": chunk,
                "disable_web_page_preview": True,
            }
            if self.telegram_thread_id is not None:
                payload["message_thread_id"] = self.telegram_thread_id
            try:
                async with session.post(tg_url, json=payload, proxy=proxy) as resp:
                    last_status = resp.status
                    if resp.status >= 400:
                        raw_body = await resp.text()
                        desc = self._redact(raw_body[:200])
                        try:
                            data = json.loads(raw_body)
                            if isinstance(data, dict) and data.get("description"):
                                desc = self._redact(str(data["description"]))
                        except Exception:
                            pass
                        detail = f"HTTP {resp.status}: {desc}"
                        logger.warning("Telegram alert returned %s (part %d/%d, title=%s)", detail, idx, len(chunks), title)
                        return False, detail
                    try:
                        data = await resp.json(content_type=None)
                    except Exception:
                        data = None
                    if isinstance(data, dict) and data.get("ok") is False:
                        desc = self._redact(str(data.get("description") or "unknown error"))
                        detail = f"API error: {desc}"
                        logger.warning("Telegram alert failed: %s (title=%s)", detail, title)
                        return False, detail
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                detail = self._redact(str(exc))
                logger.warning("Failed to deliver Telegram alert (%s): %s", title, detail)
                return False, detail
        return True, f"HTTP {last_status} ({len(chunks)} part(s))"

    def _build_webhook_payload(self, level: str, title: str, message: str, full_text: str) -> dict:
        lower = self.webhook_url.lower()
        if "feishu" in lower or "larksuite" in lower:
            return {"msg_type": "text", "content": {"text": full_text}}
        if "discord.com/api/webhooks" in lower:
            return {"content": full_text}
        if "hooks.slack.com" in lower:
            return {"text": full_text}
        return {
            "bot": self.bot_name,
            "level": level.upper(),
            "title": title,
            "message": message,
            "text": full_text,
            "timestamp": time.time(),
        }

    async def flush(self, timeout: float = 5.0) -> None:
        if not self._tasks:
            return
        pending = list(self._tasks)
        try:
            await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), timeout=timeout)
        except asyncio.TimeoutError:
            pass
