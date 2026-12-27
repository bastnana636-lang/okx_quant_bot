"""Lightweight read-only Telegram command listener (``/pos``, ``/status``, ``/help``).

Uses ``getUpdates`` long-polling restricted strictly to the configured
``NABOT_TELEGRAM_CHAT_ID``. Reads in-memory engine snapshots directly —
zero extra OKX API calls and zero trading mutations.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import aiohttp

from nabot.okx.ws import resolve_http_proxy
from nabot.runtime.alerts import TELEGRAM_MAX_LEN, chunk_telegram_text

logger = logging.getLogger(__name__)

POLL_TIMEOUT_S = 25
REQUEST_TIMEOUT_S = 35.0
BACKOFF_SCHEDULE_S = (2.0, 5.0, 15.0, 30.0, 60.0)


def _fmt_price(value: Any) -> str:
    if value is None:
        return "-"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "-"
    abs_n = abs(num)
    if abs_n == 0:
        return "0"
    if abs_n >= 1000:
        return f"{num:,.2f}"
    if abs_n >= 1:
        return f"{num:.4f}".rstrip("0").rstrip(".")
    return f"{num:.6f}".rstrip("0").rstrip(".")


def _fmt_qty(value: Any) -> str:
    if value is None:
        return "0"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "0"
    abs_n = abs(num)
    if abs_n >= 100:
        return f"{num:,.2f}".rstrip("0").rstrip(".")
    if abs_n >= 1:
        return f"{num:.4f}".rstrip("0").rstrip(".")
    return f"{num:.6f}".rstrip("0").rstrip(".")


def _fmt_uptime(seconds: Optional[float]) -> str:
    if seconds is None or seconds < 0:
        return "-"
    total = int(seconds)
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    if days > 0:
        return f"{days}d {hours:02d}h {minutes:02d}m"
    if hours > 0:
        return f"{hours}h {minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def _short_pair(pair: str) -> str:
    return pair.replace("-USDT", "") if pair.endswith("-USDT") else pair


def _collect_positions(snapshot: Dict[str, Any]) -> List[Dict[str, Any]]:
    acct_pos = snapshot.get("account_positions") or {}
    out: List[Dict[str, Any]] = []
    if isinstance(acct_pos, dict):
        for items in acct_pos.values():
            if isinstance(items, list):
                for p in items:
                    if isinstance(p, dict):
                        out.append(p)
    return out


def format_positions_message(snapshot: Dict[str, Any], *, bot_name: str) -> str:
    """Format current exchange net positions, spot carry legs, and virtual sub-books."""
    acct = snapshot.get("account_summary") or {}
    equity = acct.get("total_equity_usd")
    avail = acct.get("available_usdt")
    positions = _collect_positions(snapshot)
    v31 = snapshot.get("v31_portfolio") if isinstance(snapshot.get("v31_portfolio"), dict) else None

    header_parts = [f"📊 [{bot_name}] 持仓概览"]
    demo = bool((snapshot.get("engine") or {}).get("demo"))
    if demo:
        header_parts[0] += " (DEMO)"
    lines = header_parts

    summary_bits: List[str] = []
    if equity is not None:
        summary_bits.append(f"权益 {float(equity):,.2f} USDT")
    if avail is not None:
        summary_bits.append(f"可用 {float(avail):,.2f}")
    if v31 and isinstance(v31.get("vol_target"), dict):
        eff = v31["vol_target"].get("eff_gross_lev")
        if eff is not None:
            summary_bits.append(f"总杠杆 {float(eff):.2f}x")
    if summary_bits:
        lines.append(" | ".join(summary_bits))

    if not positions:
        lines.append("\n当前无永续净持仓。")
    else:
        def _notional(p: Dict[str, Any]) -> float:
            px = p.get("mark_price") or p.get("entry_price") or 0.0
            return abs(float(p.get("amount") or 0.0) * float(px))

        positions_sorted = sorted(positions, key=_notional, reverse=True)
        total_upnl = sum(float(p.get("unrealized_pnl") or 0.0) for p in positions_sorted)
        total_notional = sum(_notional(p) for p in positions_sorted)
        lines.append(f"\n净持仓 ({len(positions_sorted)} 个 | 名义 {total_notional:,.1f} | 浮盈亏 {total_upnl:+.2f} USDT):")
        for p in positions_sorted:
            pair = _short_pair(str(p.get("trading_pair") or "?"))
            side = str(p.get("side") or "").upper()
            side_tag = "🟢多" if "LONG" in side or side == "BUY" else "🔴空"
            amt = _fmt_qty(p.get("amount"))
            entry = _fmt_price(p.get("entry_price"))
            mark = _fmt_price(p.get("mark_price"))
            upnl = float(p.get("unrealized_pnl") or 0.0)
            lev = p.get("leverage")
            lev_str = f" {int(round(float(lev)))}x" if lev else ""
            notional = _notional(p)
            lines.append(
                f"• {side_tag} {pair}{lev_str}: {amt} (~${notional:,.0f})\n"
                f"  均价 {entry} → 标记 {mark} | uPnL {upnl:+.2f}"
            )

    if v31:
        spot_usd = v31.get("managed_spot_usd") or {}
        if isinstance(spot_usd, dict) and spot_usd:
            spot_items = ", ".join(f"{_short_pair(k)} ${float(v):,.0f}" for k, v in sorted(spot_usd.items()))
            lines.append(f"\nCarry 现货: {spot_items}")

        vbooks = v31.get("virtual_books_detail") or []
        if isinstance(vbooks, list) and vbooks:
            lines.append(f"\n虚拟子账本 ({len(vbooks)} 笔):")
            for vb in vbooks:
                pair = _short_pair(str(vb.get("pair") or "?"))
                book = str(vb.get("book") or vb.get("mode") or "")
                side = "多" if str(vb.get("side") or "").upper() == "BUY" else "空"
                upnl = float(vb.get("upnl") or 0.0)
                flags: List[str] = []
                if vb.get("tp1"):
                    flags.append("TP1")
                if vb.get("tp2"):
                    flags.append("TP2")
                if vb.get("soft_be"):
                    flags.append("BE")
                flag_str = f" [{'/'.join(flags)}]" if flags else ""
                lines.append(
                    f"• {pair} {book} {side}: qty={_fmt_qty(vb.get('qty'))} "
                    f"entry={_fmt_price(vb.get('entry'))} uPnL={upnl:+.2f}{flag_str}"
                )

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines.append(f"\ntime: {ts}")
    return "\n".join(lines)


def format_status_message(
    snapshot: Dict[str, Any],
    *,
    bot_name: str,
    started_at: Optional[float] = None,
) -> str:
    """Format compact runtime, balance, health, and portfolio status."""
    running = bool(snapshot.get("running"))
    demo = bool((snapshot.get("engine") or {}).get("demo"))
    mode_tag = "DEMO" if demo else "LIVE"
    state_icon = "✅ RUNNING" if running else "⏹ STOPPED"
    lines = [f"{state_icon} [{bot_name}] ({mode_tag})"]

    if started_at is not None and running:
        lines.append(f"运行时间: {_fmt_uptime(time.time() - started_at)}")

    acct = snapshot.get("account_summary") or {}
    positions = _collect_positions(snapshot)
    total_upnl = sum(float(p.get("unrealized_pnl") or 0.0) for p in positions)
    if acct.get("total_equity_usd") is not None:
        lines.append(
            f"权益: {float(acct['total_equity_usd']):,.2f} USDT | "
            f"可用: {float(acct.get('available_usdt') or 0.0):,.2f} USDT"
        )
    lines.append(f"净持仓: {len(positions)} 个 | 总浮盈亏: {total_upnl:+.2f} USDT")

    health = snapshot.get("health") or {}
    ws_map = health.get("ws") or {}
    ws_parts: List[str] = []
    for name in ("private", "public", "candles"):
        info = ws_map.get(name)
        if not isinstance(info, dict):
            continue
        ok = bool(info.get("connected"))
        age = info.get("last_recv_age_s")
        age_str = f"({age}s)" if age is not None else ""
        ws_parts.append(f"{name}:{'OK' if ok else 'DOWN'}{age_str}")
    if ws_parts:
        lines.append("WS: " + " | ".join(ws_parts))

    rec_ok = health.get("reconcile_ok")
    rec_str = "OK" if rec_ok is not False else f"FAIL ({health.get('last_reconcile_error') or 'err'})"
    lag_ms = health.get("loop_lag_ms")
    ord_fail = health.get("order_failures_1h", 0)
    lines.append(f"对账: {rec_str} | tick: {lag_ms}ms | 下单失败(1h): {ord_fail}")
    if health.get("drawdown_halted"):
        lines.append("🚨 回撤熔断已触发 (drawdown_halted=true)")

    v31 = snapshot.get("v31_portfolio") if isinstance(snapshot.get("v31_portfolio"), dict) else None
    if v31:
        vt = v31.get("vol_target") or {}
        lines.append(
            f"\n组合 {v31.get('version', 'V3.1')} | "
            f"子账本 {v31.get('virtual_open_count', 0)} | "
            f"XSEC {v31.get('xsec_legs', 0)} ({v31.get('xsec_long_count', 0)}L/{v31.get('xsec_short_count', 0)}S) | "
            f"Carry {'ON' if v31.get('carry_active') else 'OFF'}({len(v31.get('carry_pairs') or [])})"
        )
        if vt:
            est = vt.get("est_ann_vol")
            est_str = f"{float(est):.2f}" if est is not None else "warmup"
            lines.append(
                f"波动率目标 {float(vt.get('target_vol', 0)):.2f} (est {est_str}, scale {float(vt.get('scale', 1)):.2f}) | "
                f"总杠杆 {float(vt.get('eff_gross_lev', 0)):.2f}x / {float(vt.get('max_gross_lev', 0)):.1f}x"
            )

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines.append(f"\ntime: {ts}")
    return "\n".join(lines)


def format_help_message(bot_name: str) -> str:
    return (
        f"🤖 [{bot_name}] 可用命令（只读）:\n"
        "/pos - 查看当前持仓、名义敞口、浮盈亏与虚拟子账本\n"
        "/status - 查看权益、运行时间、WS/对账健康状态与组合概览\n"
        "/help - 显示此帮助"
    )


def parse_command(text: str) -> Optional[str]:
    """Extract normalized slash command without ``@botname`` suffix or arguments."""
    if not text:
        return None
    first = text.strip().split(None, 1)[0]
    if not first.startswith("/"):
        return None
    cmd = first.split("@", 1)[0].lower()
    return cmd


class TelegramCommandListener:
    """Async long-polling handler for read-only Telegram commands."""

    def __init__(
        self,
        *,
        bot_name: str,
        token: str,
        allowed_chat_id: str,
        snapshot_provider: Callable[[], Dict[str, Any]],
        thread_id: Optional[int] = None,
        started_at: Optional[float] = None,
    ):
        self.bot_name = bot_name
        self.token = token.strip()
        self.allowed_chat_id = str(allowed_chat_id).strip()
        self.thread_id = thread_id
        self.snapshot_provider = snapshot_provider
        self.started_at = started_at
        self._offset: Optional[int] = None
        self._stop_event = asyncio.Event()
        self._task: Optional[asyncio.Task[None]] = None

    @staticmethod
    def commands_enabled_from_env() -> bool:
        raw = os.environ.get("NABOT_TELEGRAM_COMMANDS")
        if raw is None or raw.strip() == "":
            return True
        return raw.strip().lower() in ("1", "true", "yes", "on")

    def _redact(self, text: str) -> str:
        if self.token and self.token in text:
            return text.replace(self.token, "***")
        return text

    def start(self) -> None:
        if not (self.token and self.allowed_chat_id):
            return
        if self._task is None or self._task.done():
            self._stop_event.clear()
            self._task = asyncio.create_task(self._run_loop(), name="nabot-tg-commands")
            logger.info("Started Telegram read-only command listener (/pos, /status, /help)")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        self._task = None

    async def _skip_backlog(self, session: aiohttp.ClientSession, proxy: Optional[str]) -> None:
        url = f"https://api.telegram.org/bot{self.token}/getUpdates"
        params = {"offset": -1, "timeout": 0}
        try:
            async with session.get(url, params=params, proxy=proxy) as resp:
                if resp.status != 200:
                    return
                data = json.loads(await resp.text())
                results = data.get("result") if isinstance(data, dict) else None
                if isinstance(results, list) and results:
                    last_id = results[-1].get("update_id")
                    if isinstance(last_id, int):
                        self._offset = last_id + 1
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Telegram backlog skip skipped: %s", self._redact(str(exc)))

    async def _run_loop(self) -> None:
        proxy = resolve_http_proxy()
        timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_S)
        err_streak = 0
        try:
            async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
                await self._skip_backlog(session, proxy)
                while not self._stop_event.is_set():
                    ok, wait_s = await self._poll_once(session, proxy)
                    if ok:
                        err_streak = 0
                        continue
                    delay = wait_s if wait_s is not None else BACKOFF_SCHEDULE_S[min(err_streak, len(BACKOFF_SCHEDULE_S) - 1)]
                    err_streak += 1
                    try:
                        await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
                    except asyncio.TimeoutError:
                        pass
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Telegram command listener exited unexpectedly: %s", self._redact(str(exc)))

    async def _poll_once(
        self,
        session: aiohttp.ClientSession,
        proxy: Optional[str],
    ) -> Tuple[bool, Optional[float]]:
        url = f"https://api.telegram.org/bot{self.token}/getUpdates"
        params: Dict[str, Any] = {
            "timeout": POLL_TIMEOUT_S,
            "allowed_updates": json.dumps(["message", "channel_post"]),
        }
        if self._offset is not None:
            params["offset"] = self._offset
        try:
            async with session.get(url, params=params, proxy=proxy) as resp:
                raw = await resp.text()
                if resp.status == 409:
                    logger.warning("Telegram getUpdates conflict (HTTP 409): another process is polling this bot token")
                    return False, 60.0
                if resp.status >= 400:
                    logger.warning("Telegram getUpdates returned HTTP %d: %s", resp.status, self._redact(raw[:200]))
                    return False, None
                data = json.loads(raw)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Telegram getUpdates error: %s", self._redact(str(exc)))
            return False, None

        if not isinstance(data, dict) or not data.get("ok"):
            logger.warning("Telegram getUpdates API error: %s", self._redact(str((data or {}).get("description", ""))))
            return False, None

        for update in data.get("result") or []:
            if not isinstance(update, dict):
                continue
            uid = update.get("update_id")
            if isinstance(uid, int):
                self._offset = uid + 1
            await self.handle_update(update, session=session, proxy=proxy)
        return True, None

    def build_reply(self, command: str) -> Optional[str]:
        if command in ("/pos", "/positions"):
            return format_positions_message(self.snapshot_provider(), bot_name=self.bot_name)
        if command == "/status":
            return format_status_message(
                self.snapshot_provider(),
                bot_name=self.bot_name,
                started_at=self.started_at,
            )
        if command in ("/help", "/start"):
            return format_help_message(self.bot_name)
        return None

    async def handle_update(
        self,
        update: Dict[str, Any],
        *,
        session: aiohttp.ClientSession,
        proxy: Optional[str] = None,
    ) -> bool:
        msg = update.get("message") or update.get("channel_post")
        if not isinstance(msg, dict):
            return False
        chat = msg.get("chat")
        if not isinstance(chat, dict) or "id" not in chat:
            return False
        chat_id = str(chat["id"])
        if chat_id != self.allowed_chat_id:
            logger.debug("Ignoring Telegram command from unauthorized chat_id=%s", chat_id)
            return False
        cmd = parse_command(str(msg.get("text") or ""))
        if cmd is None:
            return False
        reply = self.build_reply(cmd)
        if not reply:
            return False
        msg_thread_id = msg.get("message_thread_id") or self.thread_id
        await self._send_reply(session, chat_id, reply, proxy=proxy, thread_id=msg_thread_id)
        return True

    async def _send_reply(
        self,
        session: aiohttp.ClientSession,
        chat_id: str,
        text: str,
        *,
        proxy: Optional[str],
        thread_id: Optional[int] = None,
    ) -> None:
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        for chunk in chunk_telegram_text(text):
            if len(chunk) > TELEGRAM_MAX_LEN:
                chunk = chunk[:TELEGRAM_MAX_LEN]
            payload: Dict[str, Any] = {
                "chat_id": chat_id,
                "text": chunk,
                "disable_web_page_preview": True,
            }
            if thread_id is not None:
                payload["message_thread_id"] = thread_id
            try:
                async with session.post(url, json=payload, proxy=proxy) as resp:
                    if resp.status >= 400:
                        raw = await resp.text()
                        logger.warning("Telegram command reply failed HTTP %d: %s", resp.status, self._redact(raw[:200]))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Telegram command reply error: %s", self._redact(str(exc)))
