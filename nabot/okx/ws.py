"""Resilient OKX v5 WebSocket client with 25s ping/pong, notice skipping, and auto-reconnect."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional

import aiohttp

from nabot.okx import constants as C
from nabot.okx.auth import OKXAuth

logger = logging.getLogger(__name__)

MessageCallback = Callable[[Dict[str, Any]], Awaitable[None]]
ReconnectCallback = Callable[[], Awaitable[None]]


def resolve_http_proxy() -> Optional[str]:
    for key in ("OKX_HTTP_PROXY", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        val = (os.environ.get(key) or "").strip()
        if val:
            return val.replace("://host.docker.internal", "://127.0.0.1")
    return None


class OKXWebSocketStream:
    """Manages one persistent OKX WebSocket connection (public, business, or private)."""

    def __init__(
        self,
        name: str,
        url: str,
        *,
        subscriptions: List[Dict[str, Any]],
        on_message: MessageCallback,
        auth: Optional[OKXAuth] = None,
        on_reconnect: Optional[ReconnectCallback] = None,
        before_auth: Optional[ReconnectCallback] = None,
        ping_interval_s: float = C.WS_PING_INTERVAL_S,
        session: Optional[aiohttp.ClientSession] = None,
    ):
        self.name = name
        self.url = url
        self.subscriptions = list(subscriptions)
        self.on_message = on_message
        self.auth = auth
        self.on_reconnect = on_reconnect
        self.before_auth = before_auth
        self.ping_interval_s = ping_interval_s
        self._external_session = session

        self._task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()
        self._connected_event = asyncio.Event()
        self._ws: Optional[aiohttp.ClientWebSocketResponse] = None
        self.last_recv_time: float = 0.0
        self.connected_count: int = 0

    @property
    def is_connected(self) -> bool:
        return self._connected_event.is_set() and self._ws is not None and not self._ws.closed

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._stop_event.clear()
            self._task = asyncio.create_task(self._run_loop(), name=f"okx-ws-{self.name}")

    async def stop(self) -> None:
        self._stop_event.set()
        self._connected_event.clear()
        if self._ws is not None and not self._ws.closed:
            try:
                await self._ws.close()
            except Exception:
                pass
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None

    async def wait_connected(self, timeout: float = 15.0) -> bool:
        try:
            await asyncio.wait_for(self._connected_event.wait(), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            return False

    async def _authenticate(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        assert self.auth is not None
        await asyncio.wait_for(ws.send_json({"op": "login", "args": self.auth.ws_login_args()}), timeout=10.0)
        # Skip OKX advisory notice frames before the login ACK.
        for _ in range(5):
            raw = await asyncio.wait_for(ws.receive(), timeout=15.0)
            if raw.type != aiohttp.WSMsgType.TEXT:
                raise IOError(f"[{self.name}] Unexpected WS frame during login: {raw.type}")
            if raw.data == C.WS_PONG_TEXT:
                continue
            msg = json.loads(raw.data)
            if isinstance(msg, dict) and msg.get("event") == "notice":
                logger.info("[%s] OKX notice (%s): %s", self.name, msg.get("code"), msg.get("msg"))
                continue
            if isinstance(msg, dict) and msg.get("event") == "login" and str(msg.get("code", "0")) == "0":
                return
            raise IOError(f"[{self.name}] Private WS login failed: {msg}")
        raise IOError(f"[{self.name}] Private WS login timed out waiting for ACK")

    async def _subscribe_all(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        if not self.subscriptions:
            return
        # Chunk subscriptions (max 30 per frame) to stay safely under OKX frame limits.
        chunk_size = 30
        for idx in range(0, len(self.subscriptions), chunk_size):
            batch = self.subscriptions[idx : idx + chunk_size]
            await asyncio.wait_for(ws.send_json({"op": "subscribe", "args": batch}), timeout=10.0)
            if idx + chunk_size < len(self.subscriptions):
                await asyncio.sleep(0.1)

    async def _run_loop(self) -> None:
        backoff = 1.0
        owned_session: Optional[aiohttp.ClientSession] = None
        try:
            session = self._external_session
            if session is None:
                owned_session = aiohttp.ClientSession(trust_env=True)
                session = owned_session

            while not self._stop_event.is_set():
                proxy = resolve_http_proxy()
                try:
                    async with session.ws_connect(
                        self.url,
                        proxy=proxy,
                        heartbeat=None,  # OKX uses text "ping"/"pong"
                        autoping=True,
                        timeout=15.0,
                        max_msg_size=8 * 1024 * 1024,
                    ) as ws:
                        self._ws = ws
                        if self.auth is not None:
                            if self.connected_count >= 1 and self.before_auth is not None:
                                try:
                                    await self.before_auth()
                                except Exception as exc:
                                    logger.warning("[%s] before_auth hook failed: %s", self.name, exc)
                            try:
                                await self._authenticate(ws)
                            except IOError as auth_exc:
                                # Self-heal host clock drift (>30s) before next retry.
                                if self.before_auth is not None:
                                    try:
                                        await self.before_auth()
                                    except Exception:
                                        pass
                                raise auth_exc
                        await self._subscribe_all(ws)
                        self.last_recv_time = time.time()
                        self.connected_count += 1
                        self._connected_event.set()
                        backoff = 1.0
                        logger.info(
                            "[%s] Connected to %s (%d subscriptions)",
                            self.name,
                            self.url,
                            len(self.subscriptions),
                        )
                        if self.connected_count > 1 and self.on_reconnect is not None:
                            asyncio.create_task(self._safe_reconnect_hook())

                        await self._read_messages(ws)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if self._stop_event.is_set():
                        break
                    logger.warning("[%s] WS disconnected (%s); reconnecting in %.1fs", self.name, exc, backoff)
                finally:
                    self._connected_event.clear()
                    self._ws = None

                if not self._stop_event.is_set():
                    try:
                        await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
                    except asyncio.TimeoutError:
                        pass
                    backoff = min(backoff * 2.0, 30.0)
        finally:
            if owned_session is not None and not owned_session.closed:
                await owned_session.close()

    async def _safe_reconnect_hook(self) -> None:
        try:
            assert self.on_reconnect is not None
            await self.on_reconnect()
        except Exception:
            logger.exception("[%s] on_reconnect callback failed", self.name)

    async def _read_messages(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        awaiting_pong = False
        while not self._stop_event.is_set():
            timeout = 10.0 if awaiting_pong else self.ping_interval_s
            try:
                msg = await asyncio.wait_for(ws.receive(), timeout=timeout)
            except asyncio.TimeoutError:
                if awaiting_pong:
                    raise IOError("Pong timeout")
                await asyncio.wait_for(ws.send_str(C.WS_PING_TEXT), timeout=10.0)
                awaiting_pong = True
                continue

            self.last_recv_time = time.time()
            if msg.type == aiohttp.WSMsgType.TEXT:
                text = msg.data
                if text == C.WS_PONG_TEXT:
                    awaiting_pong = False
                    continue
                if text == C.WS_PING_TEXT:
                    await asyncio.wait_for(ws.send_str(C.WS_PONG_TEXT), timeout=10.0)
                    continue
                awaiting_pong = False
                try:
                    payload = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict):
                    if payload.get("event") in ("subscribe", "unsubscribe"):
                        continue
                    if payload.get("event") == "error":
                        code = str(payload.get("code") or "")
                        logger.error("[%s] OKX WS error frame (code=%s): %s", self.name, code, payload)
                        if self.auth is not None and code in ("60004", "60006", "60009", "60011", "60012", "60018", "60024"):
                            raise IOError(f"[{self.name}] Fatal private WS error ({code}): {payload.get('msg')}")
                        continue
                    await self.on_message(payload)
            elif msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSING, aiohttp.WSMsgType.CLOSED):
                raise IOError(f"WS closed by remote (code={ws.close_code})")
            elif msg.type == aiohttp.WSMsgType.ERROR:
                raise IOError(f"WS error: {ws.exception()}")
