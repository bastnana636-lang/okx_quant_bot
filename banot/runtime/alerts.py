"""Lightweight async alert dispatcher (Feishu/Lark, Telegram, or generic webhook) with dedup cooldown."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Dict, Optional

import aiohttp

from banot.okx.ws import resolve_http_proxy

logger = logging.getLogger(__name__)


class AlertDispatcher:
    """Fire-and-forget operational alerting with per-key rate limiting.

    Configured via environment variables (no-op when unset):
      - ``BANOT_ALERT_WEBHOOK_URL``: Feishu/Lark, Slack/Discord, or generic JSON webhook URL
      - ``BANOT_TELEGRAM_BOT_TOKEN`` + ``BANOT_TELEGRAM_CHAT_ID``: Telegram Bot API
    """

    def __init__(
        self,
        *,
        bot_name: str = "banot",
        webhook_url: Optional[str] = None,
        telegram_token: Optional[str] = None,
        telegram_chat_id: Optional[str] = None,
        default_cooldown_s: float = 300.0,
    ):
        self.bot_name = bot_name
        self.webhook_url = (webhook_url if webhook_url is not None else os.environ.get("BANOT_ALERT_WEBHOOK_URL", "")).strip()
        self.telegram_token = (
            telegram_token if telegram_token is not None else os.environ.get("BANOT_TELEGRAM_BOT_TOKEN", "")
        ).strip()
        self.telegram_chat_id = (
            telegram_chat_id if telegram_chat_id is not None else os.environ.get("BANOT_TELEGRAM_CHAT_ID", "")
        ).strip()
        self.default_cooldown_s = default_cooldown_s
        self._last_sent: Dict[str, float] = {}
        self._tasks: set[asyncio.Task[None]] = set()

    @property
    def enabled(self) -> bool:
        return bool(self.webhook_url or (self.telegram_token and self.telegram_chat_id))

    def notify(
        self,
        level: str,
        title: str,
        message: str,
        *,
        dedup_key: Optional[str] = None,
        cooldown_s: Optional[float] = None,
    ) -> bool:
        """Schedule an alert if configured and not suppressed by cooldown. Returns True if scheduled."""
        if not self.enabled:
            return False
        now = time.monotonic()
        if dedup_key is not None:
            cd = self.default_cooldown_s if cooldown_s is None else cooldown_s
            last = self._last_sent.get(dedup_key)
            if last is not None and (now - last) < cd:
                return False
            self._last_sent[dedup_key] = now
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False
        task = loop.create_task(self.send(level, title, message))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return True

    async def send(self, level: str, title: str, message: str) -> None:
        if not self.enabled:
            return
        full_text = f"[{self.bot_name}] [{level.upper()}] {title}\n{message}"
        proxy = resolve_http_proxy()
        timeout = aiohttp.ClientTimeout(total=10.0)
        try:
            async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
                if self.webhook_url:
                    payload = self._build_webhook_payload(level, title, message, full_text)
                    async with session.post(self.webhook_url, json=payload, proxy=proxy) as resp:
                        if resp.status >= 400:
                            logger.warning("Alert webhook returned HTTP %d", resp.status)
                if self.telegram_token and self.telegram_chat_id:
                    tg_url = f"https://api.telegram.org/bot{self.telegram_token}/sendMessage"
                    async with session.post(
                        tg_url,
                        json={"chat_id": self.telegram_chat_id, "text": full_text},
                        proxy=proxy,
                    ) as resp:
                        if resp.status >= 400:
                            logger.warning("Telegram alert returned HTTP %d", resp.status)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Failed to deliver alert (%s): %s", title, exc)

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
