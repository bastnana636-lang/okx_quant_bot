"""Scheduled daily position report (default: 23:00 Asia/Shanghai / UTC+8)."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from datetime import datetime, timedelta, timezone, tzinfo
from decimal import Decimal
from typing import Any, Callable, Dict, List, Optional, Tuple

from nabot.runtime.alerts import AlertDispatcher
from nabot.runtime.tg_bot import format_positions_message

logger = logging.getLogger(__name__)

DAILY_REPORT_STATE_KEY = "daily_report_state"
DEFAULT_DAILY_REPORT_TIME = "23:00"
DEFAULT_DAILY_REPORT_TZ = "Asia/Shanghai"
_DISABLED_VALUES = {"", "0", "off", "false", "no", "none", "disabled"}
_BEIJING_FALLBACK_TZ = timezone(timedelta(hours=8), name="UTC+8")


def parse_report_time(raw: Optional[str] = None) -> Optional[Tuple[int, int]]:
    """Parse ``HH:MM`` from arg or ``NABOT_DAILY_REPORT_TIME`` (default ``23:00``).

    Returns ``None`` when explicitly disabled (e.g. ``0``, ``off``, ``false``).
    """
    val = (raw if raw is not None else os.environ.get("NABOT_DAILY_REPORT_TIME", DEFAULT_DAILY_REPORT_TIME)).strip()
    if val.lower() in _DISABLED_VALUES:
        return None
    parts = val.split(":", 1)
    if len(parts) != 2:
        logger.warning("Invalid NABOT_DAILY_REPORT_TIME %r (expected HH:MM); falling back to %s", val, DEFAULT_DAILY_REPORT_TIME)
        return (23, 0)
    try:
        hour, minute = int(parts[0]), int(parts[1])
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            return (hour, minute)
    except ValueError:
        pass
    logger.warning("Invalid NABOT_DAILY_REPORT_TIME %r (out of range); falling back to %s", val, DEFAULT_DAILY_REPORT_TIME)
    return (23, 0)


def resolve_report_tz(tz_name: Optional[str] = None) -> tzinfo:
    """Resolve configured timezone (default ``Asia/Shanghai``), falling back to fixed UTC+8."""
    name = (tz_name if tz_name is not None else os.environ.get("NABOT_DAILY_REPORT_TZ", DEFAULT_DAILY_REPORT_TZ)).strip()
    if not name or name.lower() in ("asia/shanghai", "cst", "beijing", "utc+8", "+08:00"):
        try:
            from zoneinfo import ZoneInfo

            return ZoneInfo("Asia/Shanghai")
        except Exception:
            return _BEIJING_FALLBACK_TZ
    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo(name)
    except Exception:
        logger.warning("Unknown NABOT_DAILY_REPORT_TZ %r; falling back to UTC+8", name)
        return _BEIJING_FALLBACK_TZ


def seconds_until_next_report(
    hour: int,
    minute: int,
    *,
    tz: Optional[tzinfo] = None,
    now: Optional[datetime] = None,
) -> Tuple[float, datetime]:
    """Return ``(sleep_seconds, next_target_datetime)`` for the next ``HH:MM`` in ``tz``."""
    active_tz = tz or resolve_report_tz()
    cur = now.astimezone(active_tz) if now is not None else datetime.now(active_tz)
    target = cur.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= cur:
        target = target + timedelta(days=1)
    delay = max(0.0, (target - cur).total_seconds())
    return delay, target


def collect_24h_stats(ledger: Any) -> Dict[str, Any]:
    """Query past-24h fills, volume, fees, and funding payments from LedgerDB safely."""
    stats: Dict[str, Any] = {
        "trades": 0,
        "volume_usd": 0.0,
        "fees_usd": 0.0,
        "funding_usd": 0.0,
    }
    if ledger is None:
        return stats
    try:
        fills = ledger.get_trades(days=1.0)
        stats["trades"] = len(fills)
        stats["volume_usd"] = float(
            sum(Decimal(str(f.amount)) * Decimal(str(f.price)) for f in fills)
        ) if fills else 0.0
        stats["fees_usd"] = float(
            sum(Decimal(str(f.trade_fee_in_quote or 0)) for f in fills)
        ) if fills else 0.0
    except Exception:
        logger.debug("Failed to query 24h fills for daily report", exc_info=True)
    if hasattr(ledger, "get_funding_payments"):
        try:
            fundings = ledger.get_funding_payments(days=1.0)
            stats["funding_usd"] = float(
                sum(Decimal(str(fp.amount or 0)) for fp in fundings)
            ) if fundings else 0.0
        except Exception:
            logger.debug("Failed to query 24h funding for daily report", exc_info=True)
    if hasattr(ledger, "get_execution_tca_summary"):
        try:
            tca = ledger.get_execution_tca_summary(days=1.0)
            if isinstance(tca, dict) and int(tca.get("total_orders") or 0) > 0:
                stats["tca"] = tca
        except Exception:
            logger.debug("Failed to query 24h TCA for daily report", exc_info=True)
    if hasattr(ledger, "get_sleeve_attribution"):
        try:
            attr = ledger.get_sleeve_attribution(days=1.0)
            if isinstance(attr, dict) and attr:
                stats["sleeve_attribution"] = attr
        except Exception:
            logger.debug("Failed to query 24h sleeve attribution for daily report", exc_info=True)
    return stats


def format_daily_report(
    snapshot: Dict[str, Any],
    *,
    bot_name: str,
    report_dt: Optional[datetime] = None,
    stats_24h: Optional[Dict[str, Any]] = None,
    prev_equity_usd: Optional[float] = None,
) -> str:
    """Build the Telegram-ready daily position report body."""
    tz = resolve_report_tz()
    dt = report_dt.astimezone(tz) if report_dt is not None else datetime.now(tz)
    offset = dt.strftime("%z")
    tz_label = f"UTC{offset[:3]}:{offset[3:]}" if len(offset) == 5 else (dt.tzname() or "UTC+8")
    if tz_label == "UTC+08:00":
        tz_label = "北京时间"

    body = format_positions_message(snapshot, bot_name=bot_name, html=False)
    # Strip trailing UTC timestamp line so the report ends cleanly with local Beijing time.
    lines = body.splitlines()
    if lines and lines[-1].startswith("time: "):
        lines.pop()
        if lines and lines[-1] == "":
            lines.pop()

    # Day-over-day equity delta
    acct = snapshot.get("account_summary") or {}
    cur_eq = acct.get("total_equity_usd")
    if cur_eq is not None and prev_equity_usd is not None and prev_equity_usd > 0:
        diff = float(cur_eq) - float(prev_equity_usd)
        pct = diff / float(prev_equity_usd) * 100.0
        lines.append(f"\n较昨日权益变化: {diff:+.2f} USDT ({pct:+.2f}%)")

    # 24h trade & funding summary
    if stats_24h:
        trades = int(stats_24h.get("trades") or 0)
        vol = float(stats_24h.get("volume_usd") or 0.0)
        fees = float(stats_24h.get("fees_usd") or 0.0)
        funding = float(stats_24h.get("funding_usd") or 0.0)
        lines.append(
            f"\n近24h成交: {trades} 笔 | 额 {vol:,.1f} | 手续费 {fees:.2f} | 资金费 {funding:+.2f} USDT"
        )
        tca = stats_24h.get("tca")
        if isinstance(tca, dict) and int(tca.get("total_orders") or 0) > 0:
            mf_rate = tca.get("maker_fill_rate")
            ws_bps = tca.get("weighted_slippage_bps")
            mf_s = f"{float(mf_rate) * 100:.1f}%" if mf_rate is not None else "n/a"
            ws_s = f"{float(ws_bps):+.2f}bps" if ws_bps is not None else "n/a"
            lines.append(f"近24h执行TCA: Maker率 {mf_s} | 加权滑点 {ws_s} | 订单 {int(tca['total_orders'])}")
        attr = stats_24h.get("sleeve_attribution")
        if isinstance(attr, dict) and attr:
            parts = [
                f"{k} {float(v.get('pnl_usd', 0.0)):+.2f}"
                for k, v in sorted(attr.items())
                if abs(float(v.get("pnl_usd", 0.0))) >= 0.01 or k == "erc_shadow"
            ]
            if parts:
                lines.append("近24h Sleeve归因: " + " | ".join(parts[:8]))

    # Compact health summary
    health = snapshot.get("health") or {}
    ws_map = health.get("ws") or {}
    ws_down = [k for k, v in ws_map.items() if isinstance(v, dict) and not v.get("connected")]
    ws_status = "全部正常" if not ws_down else f"断连({','.join(ws_down)})"
    rec_status = "正常" if health.get("reconcile_ok") is not False else "异常"
    ord_fail = int(health.get("order_failures_1h") or 0)
    lines.append(f"运行健康: WS {ws_status} | 对账 {rec_status} | 下单失败(1h) {ord_fail}")
    if health.get("drawdown_halted"):
        lines.append("🚨 回撤熔断已触发")

    lines.append(f"\n报告时间: {dt.strftime('%Y-%m-%d %H:%M:%S')} ({tz_label})")
    return "\n".join(lines)


class DailyReportScheduler:
    """Async scheduler sending one daily position report at ``HH:MM`` in the configured timezone."""

    def __init__(
        self,
        *,
        bot_name: str,
        alerts: AlertDispatcher,
        snapshot_provider: Callable[[], Dict[str, Any]],
        ledger: Any = None,
        report_time: Optional[Tuple[int, int]] = None,
        tz: Optional[tzinfo] = None,
    ):
        self.bot_name = bot_name
        self.alerts = alerts
        self.snapshot_provider = snapshot_provider
        self.ledger = ledger
        self.report_time = report_time if report_time is not None else parse_report_time()
        self.tz = tz or resolve_report_tz()
        self._last_date: Optional[str] = None
        self._last_equity_usd: Optional[float] = None
        self._stop_event = asyncio.Event()
        self._task: Optional[asyncio.Task[None]] = None

    def _load_state(self) -> None:
        if self.ledger is None or not hasattr(self.ledger, "get_runtime_state"):
            return
        try:
            saved = self.ledger.get_runtime_state(DAILY_REPORT_STATE_KEY)
            if isinstance(saved, dict):
                if saved.get("last_date"):
                    self._last_date = str(saved["last_date"])
                if saved.get("last_equity_usd") is not None:
                    self._last_equity_usd = float(saved["last_equity_usd"])
        except Exception:
            logger.debug("Failed to load daily report state", exc_info=True)

    def _save_state(self, date_str: str, equity_usd: Optional[float]) -> None:
        self._last_date = date_str
        if equity_usd is not None and equity_usd > 0:
            self._last_equity_usd = float(equity_usd)
        if self.ledger is None or not hasattr(self.ledger, "set_runtime_state"):
            return
        try:
            self.ledger.set_runtime_state(
                DAILY_REPORT_STATE_KEY,
                {
                    "last_date": self._last_date,
                    "last_equity_usd": self._last_equity_usd,
                },
            )
        except Exception:
            logger.debug("Failed to save daily report state", exc_info=True)

    def start(self) -> None:
        if not self.alerts.enabled or self.report_time is None:
            return
        self._load_state()
        if self._task is None or self._task.done():
            self._stop_event.clear()
            self._task = asyncio.create_task(self._run_loop(), name="nabot-daily-report")
            hour, minute = self.report_time
            delay, target = seconds_until_next_report(hour, minute, tz=self.tz)
            logger.info(
                "Scheduled daily position report at %02d:%02d (%s); next in %.0fs (%s)",
                hour,
                minute,
                self.tz,
                delay,
                target.strftime("%Y-%m-%d %H:%M:%S %z"),
            )

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        self._task = None

    async def send_report_now(self, *, report_dt: Optional[datetime] = None, force: bool = False) -> bool:
        """Build and send the daily report once, returning True if delivered."""
        if not self.alerts.enabled:
            return False
        dt = report_dt.astimezone(self.tz) if report_dt is not None else datetime.now(self.tz)
        date_str = dt.strftime("%Y-%m-%d")
        if not force and self._last_date == date_str:
            logger.debug("Daily report for %s already sent; skipping duplicate", date_str)
            return False
        snap = self.snapshot_provider()
        stats = collect_24h_stats(self.ledger)
        body = format_daily_report(
            snap,
            bot_name=self.bot_name,
            report_dt=dt,
            stats_24h=stats,
            prev_equity_usd=self._last_equity_usd,
        )
        title = f"📅 每日持仓日报 ({date_str})"
        results = await self.alerts.send_detailed("INFO", title, body)
        ok = any(success for success, _ in results.values())
        if ok:
            cur_eq = (snap.get("account_summary") or {}).get("total_equity_usd")
            self._save_state(date_str, float(cur_eq) if cur_eq is not None else None)
        return ok

    async def _run_loop(self) -> None:
        assert self.report_time is not None
        hour, minute = self.report_time
        try:
            while not self._stop_event.is_set():
                delay, target = seconds_until_next_report(hour, minute, tz=self.tz)
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
                    return
                except asyncio.TimeoutError:
                    pass
                try:
                    sent = await self.send_report_now(report_dt=target)
                    if sent:
                        logger.info("Sent daily position report for %s", target.strftime("%Y-%m-%d"))
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception("Failed to send scheduled daily position report")
                # Small guard sleep so we never double-fire inside the same second
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=5.0)
                    return
                except asyncio.TimeoutError:
                    pass
        except asyncio.CancelledError:
            raise
