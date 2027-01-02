"""Detached pure-Python asyncio TradingEngine (1s loop, 2s status.json snapshots, graceful shutdown).

Replaces HummingbotApplication + TradingCore + ConnectorManager + Clock.pyx + StrategyV2Base +
V2WithControllers with one flat, readable asyncio engine.

Invoked as:
    python -m nabot.runtime.engine --name <name> --config <conf_okx_multi.yml> [--demo]
Password is read from HBOT_PASSWORD / CONFIG_PASSWORD env var and immediately scrubbed.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
import sys
import time
from collections import deque
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional

from nabot.config.secrets import load_okx_credentials
from nabot.config.settings import BotConfig, load_bot_config
from nabot.execution.position_manager import OKXPositionManager
from nabot.execution.virtual_router import V31PortfolioRouter
from nabot.market.crowd_feed import CrowdMetricsFeed
from nabot.market.onchain_feed import OnChainDataFeed
from nabot.market.store import MarketDataStore
from nabot.market.wide_feed import Wide1HDataFeed
from nabot.okx import constants as C
from nabot.okx.client import OKXPerpClient
from nabot.runtime import state as bot_state
from nabot.runtime.alerts import AlertDispatcher, load_compose_env_defaults
from nabot.runtime.daily_report import DailyReportScheduler
from nabot.runtime.logging_setup import init_logging
from nabot.runtime.systemd import notify_ready, notify_stopping, notify_watchdog, watchdog_interval_s
from nabot.runtime.tg_bot import TelegramCommandListener
from nabot.storage.db import LedgerDB
from nabot.strategy.coordinator import StrategyCoordinator, required_candles_configs
from nabot.types import CloseType, OrderState, PositionMode, TrackedOrder, TradeFillEvent

logger = logging.getLogger(__name__)

TICK_INTERVAL_S = 1.0
SNAPSHOT_INTERVAL_S = 2.0
RECONCILE_INTERVAL_S = 30.0
FUNDING_SYNC_INTERVAL_S = 300.0
CANDLE_HEALTH_INTERVAL_S = 300.0
TICK_LAG_WARN_S = 2.0
WS_DISCONNECT_ALERT_S = 60.0
SL_GUARD_MISMATCH_ALERT_S = 60.0
CROWD_DEGRADED_ALERT_S = 6 * 3600.0
EQUITY_SAMPLE_INTERVAL_S = 30.0
RECONCILE_FAIL_ALERT_STREAK = 3
DRAWDOWN_STATE_KEY = "drawdown_state"
COOLDOWN_STATE_KEY = "cooldown_state"
EXIT_DRAWDOWN_HALT = 10


def read_password_from_credential_dir() -> str:
    """Read keystore password from systemd LoadCredential (``$CREDENTIALS_DIRECTORY/hbot_password``)."""
    cred_dir = os.environ.get("CREDENTIALS_DIRECTORY")
    if not cred_dir:
        return ""
    for fname in ("hbot_password", "nabot_password"):
        p = Path(cred_dir) / fname
        if p.is_file():
            try:
                val = p.read_text(encoding="utf-8").strip()
                if val:
                    return val
            except OSError:
                pass
    return ""


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            (k.name if hasattr(k, "name") else str(k)) if not isinstance(k, (str, int, float, bool)) and k is not None else k: _sanitize_json(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    if isinstance(value, Decimal):
        return float(value)
    return value


class TradingEngine:
    """Single-process asyncio runtime orchestrating OKXClient, MarketDataStore, PositionManager, and StrategyCoordinator."""

    def __init__(
        self,
        bot_config: BotConfig,
        *,
        password: str,
        demo: bool = False,
        ledger: Optional[LedgerDB] = None,
        alerts: Optional[AlertDispatcher] = None,
    ):
        self.bot_config = bot_config
        self.name = bot_config.name
        self.demo = demo
        self.domain = C.DEMO_DOMAIN if demo else C.DEFAULT_DOMAIN

        creds = load_okx_credentials(password)
        self.ledger = ledger or LedgerDB(db_name=self.name)
        self.alerts = alerts or AlertDispatcher(bot_name=self.name)
        self._order_failure_ts: deque[float] = deque()

        def _on_order(order: TrackedOrder) -> None:
            if order.state == OrderState.FAILED:
                now_ts = time.time()
                self._order_failure_ts.append(now_ts)
                self._prune_order_failures(now_ts)
                if len(self._order_failure_ts) >= 3:
                    self.alerts.notify(
                        "ERROR",
                        f"Repeated order failures ({len(self._order_failure_ts)} in 1h)",
                        f"Latest: {order.trading_pair} {order.client_order_id} err={order.last_error}",
                        dedup_key="order_failures",
                        cooldown_s=300.0,
                    )
            try:
                self.ledger.record_order(
                    order,
                    config_file_path=bot_config.config_file_name,
                    strategy="nabot",
                    market=C.EXCHANGE_NAME,
                )
            except Exception:
                logger.exception("Failed to record order %s", order.client_order_id)

        def _on_fill(order: TrackedOrder, fill: TradeFillEvent) -> None:
            try:
                self.ledger.record_fill(
                    fill,
                    config_file_path=bot_config.config_file_name,
                    strategy="nabot",
                    market=C.EXCHANGE_NAME,
                    leverage=order.leverage,
                )
            except Exception:
                logger.exception("Failed to record fill %s", fill.trade_id)

        def _on_funding(pair: str, rate: Decimal, amount: Decimal, ts_s: float) -> None:
            try:
                self.ledger.record_funding_payment(
                    trading_pair=pair,
                    rate=float(rate),
                    amount=float(amount),
                    timestamp_s=ts_s,
                    config_file_path=bot_config.config_file_name,
                    market=C.EXCHANGE_NAME,
                )
            except Exception:
                logger.exception("Failed to record funding payment for %s", pair)

        first_mode = bot_config.pairs[0].position_mode if bot_config.pairs else PositionMode.ONEWAY
        self.okx = OKXPerpClient(
            api_key=creds.api_key,
            secret_key=creds.secret_key,
            passphrase=creds.passphrase,
            trading_pairs=bot_config.trading_pairs,
            domain=self.domain,
            position_mode=first_mode,
            on_order_update=_on_order,
            on_trade_fill=_on_fill,
            on_funding_payment=_on_funding,
        )
        candles_cfgs = required_candles_configs(bot_config.pairs)
        self.market_data = MarketDataStore(self.okx, candles_cfgs)
        self.position_manager = OKXPositionManager(
            self.okx,
            self.market_data,
            ledger=self.ledger,
            disaster_stop_multiplier=Decimal(str(bot_config.disaster_stop_multiplier)),
            disaster_stop_fallback_pct=Decimal(str(bot_config.disaster_stop_fallback_pct)),
        )
        self.v31_feed: Optional[Wide1HDataFeed] = None
        self.v31_router: Optional[V31PortfolioRouter] = None
        self.onchain_feed: Optional[OnChainDataFeed] = None
        self.crowd_feed: Optional[CrowdMetricsFeed] = None
        v31_cfg = bot_config.portfolio_v31
        virtual_pm = None
        if v31_cfg is not None and v31_cfg.enabled:
            if v31_cfg.onchain_enabled:
                self.onchain_feed = OnChainDataFeed()
            if v31_cfg.crowd_enabled:
                self.crowd_feed = CrowdMetricsFeed(v31_cfg.wide_universe)
            self.v31_feed = Wide1HDataFeed(self.okx, v31_cfg.wide_universe)
            self.v31_router = V31PortfolioRouter(
                v31_cfg,
                self.okx,
                self.market_data,
                self.v31_feed,
                ledger=self.ledger,
                alerts=self.alerts,
                on_virtual_closed=lambda vp: self._on_virtual_closed(vp),
                onchain_feed=self.onchain_feed,
                crowd_feed=self.crowd_feed,
            )
            if v31_cfg.virtual_books:
                virtual_pm = self.v31_router.virtual_pm

        self.coordinator = StrategyCoordinator(
            bot_config.pairs,
            self.okx,
            self.market_data,
            self.position_manager,
            virtual_pm=virtual_pm,
            onchain_feed=self.onchain_feed,
            onchain_cex_veto_enabled=bool(v31_cfg.onchain_cex_veto_enabled) if (v31_cfg is not None and v31_cfg.enabled) else False,
        )
        def _on_pos_closed(pos) -> None:
            self.coordinator.notify_position_closed(pos)
            self._save_cooldown_state()
            self._notify_position_closed(pos, virtual=False)

        self.position_manager._on_position_closed = _on_pos_closed
        self._v31_preload_task: Optional[asyncio.Task[None]] = None
        self._onchain_refresh_task: Optional[asyncio.Task[None]] = None
        self._crowd_refresh_task: Optional[asyncio.Task[None]] = None
        self._last_v31_refresh: float = 0.0
        self._next_v31_refresh_at: float = 0.0
        self._last_onchain_refresh: float = 0.0
        self._last_crowd_refresh: float = 0.0
        self._next_crowd_refresh_at: float = 0.0
        self._last_transfer_sync_at: float = 0.0

        self._stop_event = asyncio.Event()
        self._write_lock = asyncio.Lock()
        self._running = False
        self._paused: bool = bot_state.is_paused()
        self._pause_reason: str = bot_state.read_pause_reason()
        if self.v31_router is not None:
            self.v31_router.paused = self._paused
        self._crowd_degraded_alerted: bool = False
        self._exit_code: int = 0
        self._drawdown_halted: bool = False
        self._max_global_pnl = Decimal("0")
        self._max_global_equity_usd: Decimal = Decimal("0")
        self._base_realized_pnl: Dict[str, Decimal] = {}
        self._equity_history: deque[tuple[float, float]] = deque()
        self._last_equity_sample_at: float = 0.0
        self._sl_mismatch_since: Optional[float] = None
        self._sl_mismatch_alerted: bool = False
        self._last_reconcile = 0.0
        self._last_funding_sync = 0.0
        self._last_candle_health = 0.0
        self._reconcile_task: Optional[asyncio.Task[None]] = None
        self._funding_task: Optional[asyncio.Task[None]] = None
        self._candle_health_task: Optional[asyncio.Task[None]] = None
        self._seen_external_positions: set[str] = set()
        self._last_reconcile_ok: bool = True
        self._last_reconcile_at: float = 0.0
        self._last_reconcile_error: Optional[str] = None
        self._last_tick_ms: float = 0.0
        self._max_tick_ms: float = 0.0
        self._ws_disconnected_since: Dict[str, Optional[float]] = {}
        self._ws_alerted_down: set[str] = set()
        self._reconcile_fail_streak: int = 0
        self._reconcile_alerted: bool = False
        self._crash_error: Optional[str] = None
        self._started_at: float = 0.0
        self._tg_listener: Optional[TelegramCommandListener] = None
        self._daily_report: Optional[DailyReportScheduler] = None

    def _prune_order_failures(self, now: float) -> None:
        cutoff = now - 3600.0
        while self._order_failure_ts and self._order_failure_ts[0] < cutoff:
            self._order_failure_ts.popleft()

    def _load_drawdown_state(self) -> None:
        saved = self.ledger.get_runtime_state(DRAWDOWN_STATE_KEY)
        if not saved:
            return
        try:
            if saved.get("max_global_pnl") is not None:
                self._max_global_pnl = Decimal(str(saved["max_global_pnl"]))
            if saved.get("max_global_equity_usd") is not None:
                self._max_global_equity_usd = Decimal(str(saved["max_global_equity_usd"]))
            self._drawdown_halted = bool(saved.get("global_halted", False))
            ctrl_map = saved.get("controllers") or {}
            for ctrl in self.coordinator.controllers.values():
                entry = ctrl_map.get(ctrl.config.id)
                if not isinstance(entry, dict):
                    continue
                if entry.get("max_pnl_quote") is not None:
                    ctrl.max_pnl_quote = Decimal(str(entry["max_pnl_quote"]))
                if entry.get("base_realized_pnl") is not None:
                    self._base_realized_pnl[ctrl.config.id] = Decimal(str(entry["base_realized_pnl"]))
                if entry.get("halted"):
                    ctrl.halted = True
            logger.info(
                "Restored drawdown state from SQLite (max_global_pnl=%s, global_halted=%s)",
                self._max_global_pnl,
                self._drawdown_halted,
            )
        except Exception:
            logger.exception("Failed to restore persisted drawdown state")

    def _save_drawdown_state(self, session_realized: Optional[Dict[str, Decimal]] = None) -> None:
        ctrl_payload: Dict[str, Any] = {}
        for ctrl in self.coordinator.controllers.values():
            cid = ctrl.config.id
            base = self._base_realized_pnl.get(cid, Decimal("0"))
            sess = (session_realized or {}).get(cid, Decimal("0"))
            ctrl_payload[cid] = {
                "max_pnl_quote": str(ctrl.max_pnl_quote),
                "base_realized_pnl": str(base + sess),
                "halted": ctrl.halted,
            }
        payload = {
            "max_global_pnl": str(self._max_global_pnl),
            "max_global_equity_usd": str(self._max_global_equity_usd),
            "global_halted": self._drawdown_halted,
            "controllers": ctrl_payload,
        }
        try:
            self.ledger.set_runtime_state(DRAWDOWN_STATE_KEY, payload)
        except Exception:
            logger.exception("Failed to persist drawdown state")

    def _load_cooldown_state(self) -> None:
        saved = self.ledger.get_runtime_state(COOLDOWN_STATE_KEY)
        if not saved:
            return
        try:
            restored = self.coordinator.import_cooldowns(saved)
            if restored:
                logger.info("Restored %d active cooldown(s) from SQLite", restored)
        except Exception:
            logger.exception("Failed to restore persisted cooldown state")

    def _on_virtual_closed(self, vp: Any) -> None:
        self.coordinator.notify_position_closed(vp)
        self._save_cooldown_state()
        self._notify_position_closed(vp, virtual=True)

    def _notify_position_closed(self, pos: Any, *, virtual: bool = False) -> None:
        if not getattr(self.alerts, "trade_events_enabled", True):
            return
        try:
            spec = getattr(pos, "spec", None)
            pair = getattr(pos, "trading_pair", None) or getattr(spec, "trading_pair", "UNKNOWN")
            side = getattr(spec, "side", None)
            side_str = side.name if hasattr(side, "name") else str(side or "")
            close_type = getattr(pos, "close_type", None)
            close_str = close_type.name if hasattr(close_type, "name") else str(close_type or "CLOSED")
            pnl_raw = pos.realized_pnl_quote() if callable(getattr(pos, "realized_pnl_quote", None)) else getattr(pos, "realized_quote", 0)
            pnl = float(pnl_raw)
            fees = float(getattr(pos, "total_fees_quote", 0) or 0)
            book = getattr(pos, "book_key", None) or getattr(spec, "mode", "")
            prefix = "Virtual position closed" if virtual else "Position closed"
            is_stop = close_str in ("STOP_LOSS", "DISASTER_STOP", "EARLY_STOP")
            level = "WARNING" if is_stop else "INFO"
            lines = [
                f"pair={pair} side={side_str} reason={close_str}",
                f"realized_pnl={pnl:+.2f} USDT" + (f" fees={fees:.2f} USDT" if fees else ""),
            ]
            if book:
                lines.append(f"book={book}")
            self.alerts.notify(level, f"{prefix}: {pair}", "\n".join(lines))
        except Exception:
            logger.debug("Failed to emit position-closed alert", exc_info=True)

    def _save_cooldown_state(self) -> None:
        try:
            payload = self.coordinator.export_cooldowns()
            self.ledger.set_runtime_state(COOLDOWN_STATE_KEY, payload)
        except Exception:
            logger.exception("Failed to persist cooldown state")

    def request_stop(self) -> None:
        self._stop_event.set()

    async def start(self) -> None:
        logger.info("Starting Nabot TradingEngine (%s, %d pairs, demo=%s)", self.name, len(self.bot_config.pairs), self.demo)
        bot_state.clear_stop_request()
        await self.okx.start(start_private_ws=True)
        await self._apply_initial_exchange_settings()
        await self.market_data.start()
        if self.v31_router is not None and self.v31_feed is not None:
            await self.v31_router.initialize_account_mode()
            self.v31_router.load_state()
            if self.v31_router.carry_active:
                await self.okx.fetch_balances(include_all_ccys=True)
            self._v31_preload_task = asyncio.create_task(
                self.v31_feed.preload(include_spot_tickers=self.v31_router.carry_active),
                name="nabot-v31-preload",
            )
            now_init = time.time()
            self._last_v31_refresh = now_init
            self._next_v31_refresh_at = ((int(now_init) // 3600) + 1) * 3600 + 15.0
        if self.onchain_feed is not None:
            self._onchain_refresh_task = asyncio.create_task(
                self.onchain_feed.refresh(),
                name="nabot-onchain-refresh",
            )
            self._last_onchain_refresh = time.time()
        if self.crowd_feed is not None:
            self._crowd_refresh_task = asyncio.create_task(
                self.crowd_feed.refresh(),
                name="nabot-crowd-refresh",
            )
            now_c = time.time()
            self._last_crowd_refresh = now_c
            self._next_crowd_refresh_at = ((int(now_c) // 3600) + 1) * 3600 + 25.0
        self._load_drawdown_state()
        self._load_cooldown_state()
        if self.v31_router is None or not self.v31_router.cfg.virtual_books:
            recovered = self.position_manager.recover_from_db()
            if recovered:
                logger.info("Recovered %d active position(s) from SQLite", recovered)
                self.alerts.notify(
                    "WARNING",
                    f"Recovered {recovered} active position(s) on startup",
                    f"Pairs: {', '.join(sorted(self.position_manager.active_positions.keys()))}",
                    dedup_key="startup_recovery",
                    cooldown_s=60.0,
                )
            await self.position_manager.sync_disaster_stops()
        else:
            recovered = len(self.v31_router.virtual_pm.books)
        if hasattr(self.position_manager, "reconcile_startup_orders"):
            try:
                cleaned = await self.position_manager.reconcile_startup_orders()
                if cleaned:
                    logger.info("Cancelled %d orphan Nabot open order(s) on startup", cleaned)
            except Exception as exc:
                logger.warning("Startup open-order reconciliation warning: %s", exc)
        self._running = True
        self._started_at = time.time()
        self._last_reconcile = self._started_at
        self._last_reconcile_at = self._last_reconcile
        self._last_funding_sync = self._started_at
        self._last_candle_health = self._started_at
        if self.alerts.telegram_enabled and TelegramCommandListener.commands_enabled_from_env():
            self._tg_listener = TelegramCommandListener(
                bot_name=self.name,
                token=self.alerts.telegram_token,
                allowed_chat_id=self.alerts.telegram_chat_id,
                thread_id=self.alerts.telegram_thread_id,
                readonly_chat_ids=TelegramCommandListener.readonly_chat_ids_from_env(),
                admin_user_ids=TelegramCommandListener.admin_user_ids_from_env(),
                snapshot_provider=lambda: self.build_snapshot(running=self._running),
                ledger=self.ledger,
                started_at=self._started_at,
                on_pause=lambda reason: self.set_paused(True, reason=reason),
                on_resume=lambda: self.set_paused(False),
                on_flatten=self.emergency_flatten,
            )
            self._tg_listener.start()
        if self.alerts.enabled:
            self._daily_report = DailyReportScheduler(
                bot_name=self.name,
                alerts=self.alerts,
                snapshot_provider=lambda: self.build_snapshot(running=self._running),
                ledger=self.ledger,
            )
            self._daily_report.start()
        self.alerts.notify(
            "INFO",
            "Nabot engine started",
            f"name={self.name} pairs={len(self.bot_config.pairs)} demo={self.demo} recovered={recovered}",
            dedup_key="engine_start",
            cooldown_s=10.0,
        )

    async def _apply_initial_exchange_settings(self) -> None:
        modes = {cfg.position_mode for cfg in self.bot_config.pairs}
        for mode in modes:
            ok, msg = await self.okx.set_position_mode(mode)
            if not ok:
                logger.warning("set_position_mode(%s) returned warning: %s", mode.value, msg)
        for cfg in self.bot_config.pairs:
            ok, msg = await self.okx.set_leverage(cfg.trading_pair, cfg.leverage)
            if not ok:
                logger.warning("set_leverage(%s, %dx) failed: %s", cfg.trading_pair, cfg.leverage, msg)

    async def stop(self) -> None:
        logger.info("Stopping Nabot TradingEngine (%s)...", self.name)
        self._running = False
        for task in (
            self._reconcile_task,
            self._funding_task,
            self._candle_health_task,
            self._v31_preload_task,
            self._onchain_refresh_task,
            self._crowd_refresh_task,
        ):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
        self._reconcile_task = None
        self._funding_task = None
        self._candle_health_task = None
        self._v31_preload_task = None
        self._onchain_refresh_task = None
        self._crowd_refresh_task = None
        if self._tg_listener is not None:
            try:
                await self._tg_listener.stop()
            except Exception:
                logger.exception("Error stopping TelegramCommandListener")
            self._tg_listener = None
        if self._daily_report is not None:
            try:
                await self._daily_report.stop()
            except Exception:
                logger.exception("Error stopping DailyReportScheduler")
            self._daily_report = None
        self._save_cooldown_state()
        try:
            structured = self.coordinator.get_structured_status()["controllers"]
            sess_realized = {
                ctrl.config.id: Decimal(str(structured.get(ctrl.config.id, {}).get("performance", {}).get("realized_pnl_quote", 0.0)))
                for ctrl in self.coordinator.controllers.values()
            }
            self._save_drawdown_state(session_realized=sess_realized)
        except Exception:
            logger.exception("Error persisting final drawdown state during shutdown")
        try:
            cancelled = await self.position_manager.cancel_all_unfilled_entries()
            if cancelled:
                logger.info("Cancelled %d unfilled entry order(s) during shutdown", cancelled)
        except Exception:
            logger.exception("Error cancelling entry orders during shutdown")
        if self.v31_router is not None:
            try:
                cancelled_v31 = await self.v31_router.cancel_all_pending_orders()
                if cancelled_v31:
                    logger.info("Cancelled %d in-flight V3.1 router order(s) during shutdown", cancelled_v31)
            except Exception:
                logger.exception("Error cancelling V3.1 router pending orders during shutdown")
            try:
                self.v31_router.save_state()
            except Exception:
                logger.exception("Error persisting final V3.1 router state during shutdown")
        try:
            await self.market_data.stop()
        except Exception:
            logger.exception("Error stopping MarketDataStore")
        try:
            await self.okx.stop()
        except Exception:
            logger.exception("Error stopping OKXPerpClient")
        try:
            if self._crash_error:
                self.alerts.notify(
                    "CRITICAL",
                    "Nabot engine crashed",
                    f"name={self.name} error={self._crash_error[:400]}",
                    dedup_key="engine_crash",
                    cooldown_s=5.0,
                )
            else:
                self.alerts.notify(
                    "WARNING" if self._exit_code != 0 else "INFO",
                    f"Nabot engine stopped (code={self._exit_code})",
                    f"name={self.name} drawdown_halted={self._drawdown_halted}",
                    dedup_key="engine_stop",
                    cooldown_s=5.0,
                )
            await self.alerts.flush(timeout=3.0)
        except Exception:
            pass
        try:
            self.ledger.close()
        except Exception:
            logger.exception("Error closing LedgerDB")
        bot_state.clear_stop_request()

    def set_paused(self, paused: bool, reason: str = "") -> None:
        self._paused = bool(paused)
        if self._paused:
            self._pause_reason = (reason or "manual").strip()
            bot_state.set_paused(self._pause_reason)
            if self.v31_router is not None and hasattr(self.v31_router, "paused"):
                self.v31_router.paused = True
            self.alerts.notify(
                "WARNING",
                "Nabot entered PAUSED mode (close-only)",
                f"reason={self._pause_reason}",
                dedup_key="engine_paused",
                cooldown_s=10.0,
            )
            logger.warning("Engine paused (close-only): %s", self._pause_reason)
        else:
            self._pause_reason = ""
            bot_state.clear_paused()
            if self.v31_router is not None and hasattr(self.v31_router, "paused"):
                self.v31_router.paused = False
            self.alerts.notify(
                "INFO",
                "Nabot resumed normal trading",
                f"name={self.name}",
                dedup_key="engine_resumed",
                cooldown_s=10.0,
            )
            logger.info("Engine resumed normal trading")

    async def emergency_flatten(self, reason: str = "") -> Dict[str, Any]:
        """Pause, cancel all pending orders, close all managed positions, alert, and stop."""
        self.set_paused(True, reason=reason or "flatten")
        bot_state.clear_flatten_request()
        summary: Dict[str, Any] = {
            "cancelled_orders": 0,
            "closed_swaps": [],
            "closed_spots": [],
            "errors": [],
        }
        if self.v31_router is not None:
            if hasattr(self.v31_router, "emergency_flatten"):
                summary = await self.v31_router.emergency_flatten(reason=reason)
        else:
            for pair in list(self.position_manager.active_positions.keys()):
                try:
                    await self.position_manager.stop_position(pair, close_type=CloseType.EARLY_STOP)
                    summary["closed_swaps"].append(pair)
                except Exception as exc:
                    summary["errors"].append(f"{pair}: {exc}")
        residual_pairs: List[str] = []
        okx_pos = getattr(getattr(self, "okx", None), "account_positions", None)
        if isinstance(okx_pos, dict):
            is_managed = getattr(self.v31_router, "is_managed_pair", None) if self.v31_router is not None else None
            for ex_pos in okx_pos.values():
                amt = getattr(ex_pos, "amount", 0)
                pair = getattr(ex_pos, "trading_pair", "")
                if amt != 0 and (is_managed is None or is_managed(pair)):
                    residual_pairs.append(pair)
        summary["residual_swaps"] = residual_pairs
        res_note = f" residual={len(residual_pairs)}" if residual_pairs else ""
        self.alerts.notify(
            "CRITICAL",
            f"Emergency flatten executed ({reason or 'manual'})",
            f"cancelled={summary.get('cancelled_orders', 0)} swaps={len(summary.get('closed_swaps') or [])} "
            f"spots={len(summary.get('closed_spots') or [])} errors={len(summary.get('errors') or [])}{res_note}",
            dedup_key="emergency_flatten",
            cooldown_s=5.0,
        )
        self.request_stop()
        return summary

    def _build_health(self, now: float) -> Dict[str, Any]:
        self._prune_order_failures(now)
        streams = {
            "private": getattr(self.okx, "_private_ws", None),
            "public": getattr(self.market_data, "_public_ws", None),
            "candles": getattr(getattr(self.market_data, "candles", None), "_ws", None),
        }
        ws_health: Dict[str, Any] = {}
        for name, ws in streams.items():
            if ws is None:
                ws_health[name] = {"connected": False, "last_recv_age_s": None, "reconnects": 0}
                continue
            age = round(max(0.0, now - ws.last_recv_time), 2) if ws.last_recv_time > 0 else None
            ws_health[name] = {
                "connected": ws.is_connected,
                "last_recv_age_s": age,
                "reconnects": max(0, ws.connected_count - 1),
            }

        candles_max_age_s: Optional[float] = None
        candles_store = getattr(self.market_data, "candles", None)
        if candles_store is not None and hasattr(candles_store, "series"):
            for ser in candles_store.series.values():
                last_ts = getattr(ser, "last_timestamp", None)
                if last_ts is None:
                    continue
                age = max(0.0, now - float(last_ts) - ser.interval_s)
                if candles_max_age_s is None or age > candles_max_age_s:
                    candles_max_age_s = round(age, 1)

        open_pairs = {
            p.trading_pair
            for p in self.okx.account_positions.values()
            if p.amount != 0
            and (
                (self.v31_router is not None and self.v31_router.is_managed_pair(p.trading_pair))
                or p.trading_pair in self.coordinator.controllers
            )
        }
        if self.v31_router is not None:
            guarded_pairs = set(self.v31_router.disaster_algos.keys())
        else:
            guarded_pairs = {
                pair
                for pair, pos in self.position_manager.active_positions.items()
                if getattr(pos, "disaster_stop_algo_id", None)
            }
        return {
            "uptime_s": round(max(0.0, now - self._started_at), 1) if self._started_at > 0 else 0.0,
            "loop_lag_ms": round(self._last_tick_ms, 2),
            "max_loop_lag_ms": round(self._max_tick_ms, 2),
            "ws": ws_health,
            "candles_max_age_s": candles_max_age_s,
            "reconcile_ok": self._last_reconcile_ok,
            "last_reconcile_at": self._last_reconcile_at,
            "last_reconcile_error": self._last_reconcile_error,
            "order_failures_1h": len(self._order_failure_ts),
            "server_time_offset_s": round(self.okx.auth.time_offset_s, 3),
            "drawdown_halted": self._drawdown_halted,
            "paused": self._paused,
            "pause_reason": self._pause_reason,
            "sl_guards": {"guarded": len(open_pairs & guarded_pairs), "total": len(open_pairs)},
            "peak_equity_usd": float(self._max_global_equity_usd) if self._max_global_equity_usd > 0 else None,
            "max_global_drawdown_quote": getattr(self.bot_config, "max_global_drawdown_quote", None),
            "max_global_drawdown_pct": getattr(self.bot_config, "max_global_drawdown_pct", None),
        }

    def build_snapshot(self, *, running: bool) -> Dict[str, Any]:
        now = time.time()
        balances = {
            self.okx.name: {asset: float(amt) for asset, amt in self.okx.get_all_balances().items() if amt}
        }
        positions: List[Dict[str, Any]] = []
        for pos in self.okx.account_positions.values():
            if pos.amount != 0:
                positions.append(
                    {
                        "connector": self.okx.name,
                        "trading_pair": pos.trading_pair,
                        "side": pos.position_side.name,
                        "amount": abs(float(pos.amount)),
                        "entry_price": float(pos.entry_price),
                        "mark_price": float(pos.mark_price) if pos.mark_price > 0 else None,
                        "unrealized_pnl": float(pos.unrealized_pnl),
                        "leverage": float(pos.leverage),
                    }
                )
        snapshot: Dict[str, Any] = {
            "name": self.name,
            "pid": os.getpid(),
            "running": running,
            "updated_at": now,
            "engine": {
                "strategy_running": running and self._running,
                "clock_running": running and self._running,
                "demo": self.demo,
                "connectors": {
                    self.okx.name: {
                        "ready": self.okx.ready,
                        "status": self.okx.status_dict,
                        "trading_pairs": list(self.okx.trading_pairs),
                    }
                },
            },
            "health": self._build_health(now),
            "format_status": self.coordinator.format_status(),
        }
        if running:
            snapshot["balances"] = balances
            snapshot["account_summary"] = {
                "total_equity_usd": float(self.okx.get_total_equity_usd()),
                "available_usdt": float(self.okx.get_available_balance("USDT")),
            }
            snapshot["account_positions"] = {self.okx.name: positions}
            snapshot["strategy_data"] = self.coordinator.get_structured_status()
            if self.v31_router is not None:
                snapshot["v31_portfolio"] = self.v31_router.get_status_summary()
        return _sanitize_json(snapshot)

    async def write_snapshot(self, *, running: bool) -> None:
        async with self._write_lock:
            bot_state.write_status(self.build_snapshot(running=running))

    async def _check_drawdown_limits(self) -> None:
        max_ctrl_dd = getattr(self.bot_config, "max_controller_drawdown_quote", None)
        max_glob_dd = getattr(self.bot_config, "max_global_drawdown_quote", None)
        max_glob_dd_pct = getattr(self.bot_config, "max_global_drawdown_pct", None)
        if not max_ctrl_dd and not max_glob_dd and not max_glob_dd_pct:
            return
        if self._drawdown_halted:
            self._exit_code = EXIT_DRAWDOWN_HALT
            self.request_stop()
            return
        structured = self.coordinator.get_structured_status()["controllers"]
        session_realized: Dict[str, Decimal] = {}
        global_pnl = Decimal("0")
        state_dirty = False
        for ctrl in self.coordinator.controllers.values():
            cid = ctrl.config.id
            perf = structured.get(cid, {}).get("performance", {})
            realized_sess = Decimal(str(perf.get("realized_pnl_quote", 0.0)))
            unrealized = Decimal(str(perf.get("unrealized_pnl_quote", 0.0)))
            session_realized[cid] = realized_sess
            pnl = self._base_realized_pnl.get(cid, Decimal("0")) + realized_sess + unrealized
            global_pnl += pnl
            if max_ctrl_dd and not ctrl.halted:
                if pnl > ctrl.max_pnl_quote:
                    ctrl.max_pnl_quote = pnl
                    state_dirty = True
                elif (ctrl.max_pnl_quote - pnl) > Decimal(str(max_ctrl_dd)):
                    logger.warning("Controller %s hit max drawdown (%.2f); halting", cid, max_ctrl_dd)
                    ctrl.halted = True
                    state_dirty = True
                    self.alerts.notify(
                        "ERROR",
                        f"Controller {cid} halted on drawdown",
                        f"peak={ctrl.max_pnl_quote} pnl={pnl} limit={max_ctrl_dd}",
                        dedup_key=f"ctrl_dd_{cid}",
                    )
                    if self.v31_router is not None and self.v31_router.cfg.virtual_books:
                        now_dd = time.time()
                        for vp in list(self.v31_router.virtual_pm.get_active_for_pair(ctrl.config.trading_pair)):
                            self.v31_router.virtual_pm.stop_position(
                                ctrl.config.trading_pair, vp.book_key, close_type=CloseType.EARLY_STOP, now=now_dd
                            )
                    else:
                        active = self.position_manager.get_active(ctrl.config.trading_pair)
                        if active is not None:
                            await self.position_manager.stop_position(ctrl.config.trading_pair, close_type=CloseType.EARLY_STOP)

        if max_glob_dd or max_glob_dd_pct:
            # Adjust peak equity & vol-target baseline for external deposits/withdrawals so transfers
            # never falsely trigger a global drawdown halt or poison volatility targeting.
            now_cf = time.time()
            if (now_cf - getattr(self, "_last_transfer_sync_at", 0.0)) >= 60.0 and hasattr(self.okx, "sync_transfer_flows"):
                self._last_transfer_sync_at = now_cf
                try:
                    net_flow = await self.okx.sync_transfer_flows()
                    if isinstance(net_flow, Decimal) and net_flow != Decimal("0"):
                        if self._max_global_equity_usd > Decimal("0"):
                            self._max_global_equity_usd = max(Decimal("0"), self._max_global_equity_usd + net_flow)
                            state_dirty = True
                        if self.v31_router is not None:
                            self.v31_router.vol_target.adjust_for_cashflow(float(net_flow))
                        logger.info(
                            "Adjusted drawdown & vol-target equity baseline for external transfer flow: %+.2f USDT (new peak=%s)",
                            float(net_flow),
                            self._max_global_equity_usd,
                        )
                except Exception:
                    logger.debug("External transfer cashflow sync skipped", exc_info=True)
            cur_equity = self.okx.get_total_equity_usd() if hasattr(self.okx, "get_total_equity_usd") else Decimal("0")
            if self.v31_router is not None and cur_equity > 0:
                if cur_equity > self._max_global_equity_usd:
                    self._max_global_equity_usd = cur_equity
                    state_dirty = True
                else:
                    dd_quote = self._max_global_equity_usd - cur_equity
                    dd_pct = float(dd_quote / self._max_global_equity_usd) if self._max_global_equity_usd > 0 else 0.0
                    hit_quote = bool(max_glob_dd) and dd_quote > Decimal(str(max_glob_dd))
                    hit_pct = bool(max_glob_dd_pct) and dd_pct > float(max_glob_dd_pct)
                    if hit_quote or hit_pct:
                        logger.warning(
                            "Global max equity drawdown reached (peak=%.2f cur=%.2f dd=%.2f/%.2f%% limit_q=%s limit_pct=%s); flattening and stopping engine",
                            float(self._max_global_equity_usd),
                            float(cur_equity),
                            float(dd_quote),
                            dd_pct * 100.0,
                            max_glob_dd,
                            max_glob_dd_pct,
                        )
                        self._drawdown_halted = True
                        self._exit_code = EXIT_DRAWDOWN_HALT
                        self._save_drawdown_state(session_realized=session_realized)
                        self.alerts.notify(
                            "CRITICAL",
                            "Global max drawdown reached; flattening and halting engine",
                            f"peak_eq={self._max_global_equity_usd:.2f} eq={cur_equity:.2f} dd_pct={dd_pct*100:.2f}% limit_q={max_glob_dd} limit_pct={max_glob_dd_pct}",
                            dedup_key="global_drawdown",
                            cooldown_s=60.0,
                        )
                        try:
                            await self.emergency_flatten(reason="global_drawdown")
                        except Exception:
                            logger.exception("Emergency flatten failed during global equity drawdown halt")
                            self.request_stop()
                        return
            elif max_glob_dd:
                if global_pnl > self._max_global_pnl:
                    self._max_global_pnl = global_pnl
                    state_dirty = True
                elif (self._max_global_pnl - global_pnl) > Decimal(str(max_glob_dd)):
                    logger.warning("Global max drawdown reached (%.2f); flattening and stopping engine", max_glob_dd)
                    self._drawdown_halted = True
                    self._exit_code = EXIT_DRAWDOWN_HALT
                    self._save_drawdown_state(session_realized=session_realized)
                    self.alerts.notify(
                        "CRITICAL",
                        "Global max drawdown reached; flattening and halting engine",
                        f"peak={self._max_global_pnl} pnl={global_pnl} limit={max_glob_dd}",
                        dedup_key="global_drawdown",
                        cooldown_s=60.0,
                    )
                    try:
                        await self.emergency_flatten(reason="global_drawdown")
                    except Exception:
                        logger.exception("Emergency flatten failed during global drawdown halt")
                        self.request_stop()
                    return

        if state_dirty:
            self._save_drawdown_state(session_realized=session_realized)

    def _check_equity_drop_alert(self, now: float) -> None:
        thresh_pct = float(getattr(self.alerts, "equity_drop_1h_pct", 0.0) or 0.0)
        if thresh_pct <= 0.0:
            return
        if now - self._last_equity_sample_at < EQUITY_SAMPLE_INTERVAL_S:
            return
        self._last_equity_sample_at = now
        try:
            eq = float(self.okx.get_total_equity_usd())
        except Exception:
            return
        if eq <= 0.0:
            return
        self._equity_history.append((now, eq))
        cutoff = now - 3600.0
        while self._equity_history and self._equity_history[0][0] < cutoff:
            self._equity_history.popleft()
        peak_eq = max(v for _, v in self._equity_history)
        if peak_eq <= 0.0:
            return
        drop_pct = (peak_eq - eq) / peak_eq * 100.0
        if drop_pct >= thresh_pct:
            self.alerts.notify(
                "ERROR",
                f"1h equity drawdown {drop_pct:.2f}% (≥ {thresh_pct:.1f}%)",
                f"peak_1h={peak_eq:.2f} USDT current={eq:.2f} USDT delta={eq - peak_eq:+.2f} USDT",
                dedup_key="equity_drop_1h",
                cooldown_s=1800.0,
            )

    def _check_crowd_feed_alert(self, now: float) -> None:
        cf = getattr(self, "crowd_feed", None)
        if cf is None or not hasattr(cf, "get_status"):
            return
        st = cf.get_status(now)
        if st.get("ready"):
            if getattr(self, "_crowd_degraded_alerted", False):
                self._crowd_degraded_alerted = False
                self.alerts.notify(
                    "RESOLVED",
                    f"CrowdMetricsFeed recovered ({st.get('source_mode', 'ok')})",
                    f"glob={st.get('glob_coins', 0)} top_acc={st.get('top_acc_coins', 0)}",
                    dedup_key="crowd_feed_ok",
                    cooldown_s=60.0,
                )
            return
        degraded_s = float(st.get("degraded_s") or 0.0)
        if degraded_s >= CROWD_DEGRADED_ALERT_S:
            self._crowd_degraded_alerted = True
            self.alerts.notify(
                "WARNING",
                f"CrowdMetricsFeed degraded for {degraded_s / 3600.0:.1f}h",
                f"source={st.get('source_mode')} glob={st.get('glob_coins', 0)} top_acc={st.get('top_acc_coins', 0)} err={st.get('last_error')}",
                dedup_key="crowd_feed_degraded",
                cooldown_s=CROWD_DEGRADED_ALERT_S,
            )

    def _check_sl_guard_mismatch_alert(self, now: float) -> None:
        open_pairs = {
            p.trading_pair
            for p in self.okx.account_positions.values()
            if p.amount != 0
            and (
                (self.v31_router is not None and self.v31_router.is_managed_pair(p.trading_pair))
                or p.trading_pair in self.coordinator.controllers
            )
        }
        if self.v31_router is not None:
            guarded_pairs = set(self.v31_router.disaster_algos.keys())
        else:
            guarded_pairs = {
                pair
                for pair, pos in self.position_manager.active_positions.items()
                if getattr(pos, "disaster_stop_algo_id", None)
            }
        missing = sorted(open_pairs - guarded_pairs)
        if not missing:
            if self._sl_mismatch_alerted:
                self._sl_mismatch_alerted = False
                self.alerts.notify(
                    "RESOLVED",
                    f"SL Guards restored ({len(open_pairs)}/{len(open_pairs)})",
                    "All managed swap positions now have exchange disaster stops.",
                    dedup_key="sl_guard_ok",
                    cooldown_s=60.0,
                )
            self._sl_mismatch_since = None
            return
        if self._sl_mismatch_since is None:
            self._sl_mismatch_since = now
        elif (now - self._sl_mismatch_since) >= SL_GUARD_MISMATCH_ALERT_S:
            self._sl_mismatch_alerted = True
            self.alerts.notify(
                "WARNING",
                f"SL Guard mismatch ({len(open_pairs & guarded_pairs)}/{len(open_pairs)})",
                f"Unprotected pairs: {', '.join(missing[:10])}",
                dedup_key="sl_guard_mismatch",
                cooldown_s=600.0,
            )

    def _check_ws_health_alerts(self, now: float) -> None:
        streams = {
            "private": getattr(self.okx, "_private_ws", None),
            "public": getattr(self.market_data, "_public_ws", None),
            "candles": getattr(getattr(self.market_data, "candles", None), "_ws", None),
        }
        for name, ws in streams.items():
            if ws is None:
                continue
            if ws.is_connected:
                since = self._ws_disconnected_since.get(name)
                self._ws_disconnected_since[name] = None
                if name in self._ws_alerted_down:
                    self._ws_alerted_down.discard(name)
                    dur = f" after {int(now - since)}s" if since is not None else ""
                    self.alerts.notify(
                        "RESOLVED",
                        f"WebSocket '{name}' reconnected{dur}",
                        f"url={ws.url} reconnects={max(0, ws.connected_count - 1)}",
                        dedup_key=f"ws_up_{name}",
                        cooldown_s=60.0,
                    )
            else:
                since = self._ws_disconnected_since.get(name)
                if since is None:
                    self._ws_disconnected_since[name] = now
                elif now - since >= WS_DISCONNECT_ALERT_S:
                    self._ws_alerted_down.add(name)
                    self.alerts.notify(
                        "ERROR",
                        f"WebSocket '{name}' disconnected for {int(now - since)}s",
                        f"url={ws.url} reconnects={max(0, ws.connected_count - 1)}",
                        dedup_key=f"ws_down_{name}",
                        cooldown_s=300.0,
                    )

    async def _run_reconcile_job(self) -> None:
        try:
            await self.okx.reconcile_state()
            # Ensure any leverage that failed initially is retried
            for cfg in self.bot_config.pairs:
                if self.okx.get_leverage(cfg.trading_pair) != cfg.leverage:
                    await self.okx.set_leverage(cfg.trading_pair, cfg.leverage)
            self._last_reconcile_ok = True
            self._last_reconcile_at = time.time()
            self._last_reconcile_error = None
            if self._reconcile_alerted:
                self._reconcile_alerted = False
                self.alerts.notify(
                    "RESOLVED",
                    "REST reconcile recovered",
                    f"After {self._reconcile_fail_streak} consecutive failure(s)",
                    dedup_key="reconcile_ok",
                    cooldown_s=60.0,
                )
            self._reconcile_fail_streak = 0
            # Alert on unmanaged exchange positions on configured pairs; log external manual pairs once at INFO
            for ex_pos in self.okx.account_positions.values():
                is_v31_pair = self.v31_router is not None and self.v31_router.is_managed_pair(ex_pos.trading_pair)
                if ex_pos.amount != 0 and not is_v31_pair and self.position_manager.get_active(ex_pos.trading_pair) is None:
                    if ex_pos.trading_pair in self.coordinator.controllers:
                        self.alerts.notify(
                            "WARNING",
                            f"Unmanaged exchange position on {ex_pos.trading_pair}",
                            f"side={ex_pos.position_side.name} amount={ex_pos.amount} entry={ex_pos.entry_price}",
                            dedup_key=f"unmanaged_pos_{ex_pos.trading_pair}",
                            cooldown_s=600.0,
                        )
                    elif ex_pos.trading_pair not in self._seen_external_positions:
                        self._seen_external_positions.add(ex_pos.trading_pair)
                        logger.info(
                            "Ignoring external non-configured position on %s (side=%s amount=%s entry=%s)",
                            ex_pos.trading_pair,
                            ex_pos.position_side.name,
                            ex_pos.amount,
                            ex_pos.entry_price,
                        )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._last_reconcile_ok = False
            self._last_reconcile_error = str(exc)
            self._reconcile_fail_streak += 1
            logger.warning("Periodic REST reconcile warning: %s", exc)
            if self._reconcile_fail_streak >= RECONCILE_FAIL_ALERT_STREAK:
                self._reconcile_alerted = True
                self.alerts.notify(
                    "ERROR",
                    f"REST reconcile failing ({self._reconcile_fail_streak}x in a row)",
                    f"error={str(exc)[:300]}",
                    dedup_key="reconcile_fail",
                    cooldown_s=600.0,
                )

    async def _run_funding_sync_job(self) -> None:
        try:
            await self.okx.sync_funding_payments()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Periodic funding sync warning: %s", exc)

    async def _run_candle_health_job(self) -> None:
        candles_store = getattr(self.market_data, "candles", None)
        if candles_store is None or not hasattr(candles_store, "backfill_stale_or_incomplete"):
            return
        try:
            healed = await candles_store.backfill_stale_or_incomplete(time.time())
            if healed:
                logger.info("Candle health check backfilled %d stale/incomplete series", healed)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Periodic candle health backfill warning: %s", exc)

    async def _maybe_reconcile(self, now: float) -> None:
        # Run REST reconcile, funding sync & candle health in background tasks so slow network calls never stall ticks.
        if now - self._last_reconcile >= RECONCILE_INTERVAL_S:
            if self._reconcile_task is None or self._reconcile_task.done():
                self._last_reconcile = now
                self._reconcile_task = asyncio.create_task(self._run_reconcile_job(), name="nabot-reconcile")

        if now - self._last_funding_sync >= FUNDING_SYNC_INTERVAL_S:
            if self._funding_task is None or self._funding_task.done():
                self._last_funding_sync = now
                self._funding_task = asyncio.create_task(self._run_funding_sync_job(), name="nabot-funding-sync")

        if now - self._last_candle_health >= CANDLE_HEALTH_INTERVAL_S:
            if self._candle_health_task is None or self._candle_health_task.done():
                self._last_candle_health = now
                self._candle_health_task = asyncio.create_task(self._run_candle_health_job(), name="nabot-candle-health")

    async def run_forever(self) -> int:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, self.request_stop)
            except (NotImplementedError, RuntimeError):
                pass
        if hasattr(signal, "SIGUSR1"):
            try:
                loop.add_signal_handler(
                    signal.SIGUSR1,
                    lambda: asyncio.create_task(self.write_snapshot(running=True)),
                )
            except (NotImplementedError, RuntimeError):
                pass

        wd_interval = watchdog_interval_s()
        last_wd_pet = 0.0

        await self.start()
        bot_state.update_meta(
            db_path=self.ledger.db_path,
            config_file_path=self.bot_config.config_file_name,
            strategy_name="nabot",
            demo=self.demo,
        )
        await self.write_snapshot(running=True)
        notify_ready(f"running {self.name} ({len(self.bot_config.pairs)} pairs)")
        if wd_interval is not None:
            notify_watchdog()
            last_wd_pet = time.monotonic()

        last_snap = time.monotonic()
        try:
            while not self._stop_event.is_set():
                if bot_state.has_flatten_request():
                    reason = bot_state.read_flatten_reason()
                    logger.warning("Flatten request sentinel detected (reason=%r); executing emergency flatten", reason)
                    await self.emergency_flatten(reason=reason)
                    break
                if bot_state.has_stop_request():
                    logger.info("Stop request sentinel detected; shutting down gracefully")
                    self.request_stop()
                    break
                file_paused = bot_state.is_paused()
                if file_paused != self._paused:
                    self._paused = file_paused
                    self._pause_reason = bot_state.read_pause_reason() if file_paused else ""
                    if self.v31_router is not None:
                        self.v31_router.paused = self._paused
                t0 = time.monotonic()
                now = time.time()
                try:
                    if self.v31_router is None or not self.v31_router.cfg.virtual_books:
                        await self.position_manager.on_tick(now)
                    if not self._paused:
                        await self.coordinator.on_tick(now)
                    if self.v31_router is not None:
                        await self.v31_router.on_tick(now)
                        if self.v31_feed is not None:
                            if not self.v31_feed.ready:
                                # If initial preload partially failed, retry full preload every 5m instead of
                                # calling refresh_latest(limit=5) which can never make wide_feed ready.
                                if (now - self._last_v31_refresh) >= 300.0 and (
                                    self._v31_preload_task is None or self._v31_preload_task.done()
                                ):
                                    self._last_v31_refresh = now
                                    logger.warning("Wide1HDataFeed still not ready; retrying preload()")
                                    self._v31_preload_task = asyncio.create_task(
                                        self.v31_feed.preload(include_spot_tickers=self.v31_router.carry_active),
                                        name="nabot-v31-preload-retry",
                                    )
                            elif now >= self._next_v31_refresh_at and (
                                self._v31_preload_task is None or self._v31_preload_task.done()
                            ):
                                self._last_v31_refresh = now
                                self._next_v31_refresh_at = ((int(now) // 3600) + 1) * 3600 + 15.0
                                self._v31_preload_task = asyncio.create_task(
                                    self.v31_feed.refresh_latest(include_spot_tickers=self.v31_router.carry_active),
                                    name="nabot-v31-refresh",
                                )
                    if self.onchain_feed is not None and self.v31_router is not None:
                        refresh_s = float(self.v31_router.cfg.onchain_refresh_hours) * 3600.0
                        if (now - self._last_onchain_refresh) >= refresh_s:
                            if self._onchain_refresh_task is None or self._onchain_refresh_task.done():
                                self._last_onchain_refresh = now
                                self._onchain_refresh_task = asyncio.create_task(
                                    self.onchain_feed.refresh(),
                                    name="nabot-onchain-refresh",
                                )
                    if self.crowd_feed is not None and self.v31_router is not None:
                        c_refresh_h = max(1, int(self.v31_router.cfg.crowd_refresh_hours))
                        if now >= self._next_crowd_refresh_at:
                            if self._crowd_refresh_task is None or self._crowd_refresh_task.done():
                                self._last_crowd_refresh = now
                                self._next_crowd_refresh_at = ((int(now) // 3600) + c_refresh_h) * 3600 + 25.0
                                self._crowd_refresh_task = asyncio.create_task(
                                    self.crowd_feed.refresh(),
                                    name="nabot-crowd-refresh",
                                )
                    await self._check_drawdown_limits()
                    await self._maybe_reconcile(now)
                    self._check_ws_health_alerts(now)
                    self._check_equity_drop_alert(now)
                    self._check_sl_guard_mismatch_alert(now)
                    self._check_crowd_feed_alert(now)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception("Unhandled error in TradingEngine tick")

                elapsed = time.monotonic() - t0
                elapsed_ms = elapsed * 1000.0
                self._last_tick_ms = elapsed_ms
                if elapsed_ms > self._max_tick_ms:
                    self._max_tick_ms = elapsed_ms
                if elapsed >= TICK_LAG_WARN_S:
                    logger.warning("TradingEngine tick lag %.2fs (>= %.1fs)", elapsed, TICK_LAG_WARN_S)

                if time.monotonic() - last_snap >= SNAPSHOT_INTERVAL_S:
                    last_snap = time.monotonic()
                    try:
                        await self.write_snapshot(running=True)
                    except Exception:
                        logger.exception("Status snapshot write failed")

                if wd_interval is not None and (time.monotonic() - last_wd_pet) >= wd_interval:
                    notify_watchdog()
                    last_wd_pet = time.monotonic()

                sleep_s = max(0.05, TICK_INTERVAL_S - elapsed)
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=sleep_s)
                except asyncio.TimeoutError:
                    pass
        except Exception as exc:
            self._exit_code = 1
            self._crash_error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            notify_stopping()
            await self.stop()
            await self.write_snapshot(running=False)
            bot_state.clear_pid()
        return self._exit_code


def main() -> None:
    parser = argparse.ArgumentParser(description="nabot detached trading engine (internal).")
    parser.add_argument("--name", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--demo", action="store_true", default=False)
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--password-stdin", action="store_true", default=False)
    parser.add_argument("--foreground", action="store_true", default=False)
    args = parser.parse_args()

    password = ""
    if args.password_stdin:
        password = sys.stdin.readline().rstrip("\r\n")
    if not password:
        password = read_password_from_credential_dir()
    if not password:
        password = os.environ.get("HBOT_PASSWORD") or os.environ.get("CONFIG_PASSWORD") or ""
    os.environ.pop("HBOT_PASSWORD", None)
    os.environ.pop("CONFIG_PASSWORD", None)
    if not password:
        sys.stderr.write("HBOT_PASSWORD is not set; the engine cannot unlock the keystore.\n")
        sys.exit(4)

    init_logging(bot_name=args.name, level=args.log_level, silence_console=not args.foreground)
    load_compose_env_defaults()
    try:
        bot_cfg = load_bot_config(args.config)
        engine = TradingEngine(bot_cfg, password=password, demo=bool(args.demo or os.environ.get("OKX_DEMO") == "1"))
        rc = asyncio.run(engine.run_forever())
    except ValueError as exc:
        if "Invalid keystore password" in str(exc):
            sys.stderr.write(f"{exc}\n")
            sys.exit(4)
        logger.exception("Engine failed with ValueError")
        sys.exit(1)
    except Exception:
        logger.exception("Engine crashed")
        sys.exit(1)
    sys.exit(rc)


if __name__ == "__main__":
    main()
