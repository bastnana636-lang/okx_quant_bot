"""Detached pure-Python asyncio TradingEngine (1s loop, 2s status.json snapshots, graceful shutdown).

Replaces HummingbotApplication + TradingCore + ConnectorManager + Clock.pyx + StrategyV2Base +
V2WithControllers with one flat, readable asyncio engine.

Invoked as:
    python -m banot.runtime.engine --name <name> --config <conf_okx_multi.yml> [--demo]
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
from decimal import Decimal
from typing import Any, Dict, List, Optional

from banot.config.secrets import load_okx_credentials
from banot.config.settings import BotConfig, load_bot_config
from banot.execution.position_manager import OKXPositionManager
from banot.market.store import MarketDataStore
from banot.okx import constants as C
from banot.okx.client import OKXPerpClient
from banot.runtime import state as bot_state
from banot.runtime.logging_setup import init_logging
from banot.storage.db import LedgerDB
from banot.strategy.coordinator import StrategyCoordinator, required_candles_configs
from banot.types import CloseType, PositionMode, TrackedOrder, TradeFillEvent

logger = logging.getLogger(__name__)

TICK_INTERVAL_S = 1.0
SNAPSHOT_INTERVAL_S = 2.0
RECONCILE_INTERVAL_S = 30.0
FUNDING_SYNC_INTERVAL_S = 300.0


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
    ):
        self.bot_config = bot_config
        self.name = bot_config.name
        self.demo = demo
        self.domain = C.DEMO_DOMAIN if demo else C.DEFAULT_DOMAIN

        creds = load_okx_credentials(password)
        self.ledger = ledger or LedgerDB(db_name=self.name)

        def _on_order(order: TrackedOrder) -> None:
            try:
                self.ledger.record_order(
                    order,
                    config_file_path=bot_config.config_file_name,
                    strategy="banot",
                    market=C.EXCHANGE_NAME,
                )
            except Exception:
                logger.exception("Failed to record order %s", order.client_order_id)

        def _on_fill(order: TrackedOrder, fill: TradeFillEvent) -> None:
            try:
                self.ledger.record_fill(
                    fill,
                    config_file_path=bot_config.config_file_name,
                    strategy="banot",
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
        self.position_manager = OKXPositionManager(self.okx, self.market_data, ledger=self.ledger)
        self.coordinator = StrategyCoordinator(
            bot_config.pairs,
            self.okx,
            self.market_data,
            self.position_manager,
        )
        self.position_manager._on_position_closed = self.coordinator.notify_position_closed

        self._stop_event = asyncio.Event()
        self._write_lock = asyncio.Lock()
        self._running = False
        self._max_global_pnl = Decimal("0")
        self._last_reconcile = 0.0
        self._last_funding_sync = 0.0

    def request_stop(self) -> None:
        self._stop_event.set()

    async def start(self) -> None:
        logger.info("Starting Banot TradingEngine (%s, %d pairs, demo=%s)", self.name, len(self.bot_config.pairs), self.demo)
        await self.okx.start(start_private_ws=True)
        await self._apply_initial_exchange_settings()
        await self.market_data.start()
        recovered = self.position_manager.recover_from_db()
        if recovered:
            logger.info("Recovered %d active position(s) from SQLite", recovered)
        self._running = True
        self._last_reconcile = time.time()
        self._last_funding_sync = time.time()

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
        logger.info("Stopping Banot TradingEngine (%s)...", self.name)
        self._running = False
        try:
            cancelled = await self.position_manager.cancel_all_unfilled_entries()
            if cancelled:
                logger.info("Cancelled %d unfilled entry order(s) during shutdown", cancelled)
        except Exception:
            logger.exception("Error cancelling entry orders during shutdown")
        try:
            await self.market_data.stop()
        except Exception:
            logger.exception("Error stopping MarketDataStore")
        try:
            await self.okx.stop()
        except Exception:
            logger.exception("Error stopping OKXPerpClient")
        try:
            self.ledger.close()
        except Exception:
            logger.exception("Error closing LedgerDB")

    def build_snapshot(self, *, running: bool) -> Dict[str, Any]:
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
                        "unrealized_pnl": float(pos.unrealized_pnl),
                        "leverage": float(pos.leverage),
                    }
                )
        snapshot: Dict[str, Any] = {
            "name": self.name,
            "pid": os.getpid(),
            "running": running,
            "updated_at": time.time(),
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
            "format_status": self.coordinator.format_status(),
        }
        if running:
            snapshot["balances"] = balances
            snapshot["account_positions"] = {self.okx.name: positions}
            snapshot["strategy_data"] = self.coordinator.get_structured_status()
        return _sanitize_json(snapshot)

    async def write_snapshot(self, *, running: bool) -> None:
        async with self._write_lock:
            bot_state.write_status(self.build_snapshot(running=running))

    async def _check_drawdown_limits(self) -> None:
        max_ctrl_dd = self.bot_config.max_controller_drawdown_quote
        max_glob_dd = self.bot_config.max_global_drawdown_quote
        if not max_ctrl_dd and not max_glob_dd:
            return
        structured = self.coordinator.get_structured_status()["controllers"]
        global_pnl = Decimal("0")
        for ctrl in self.coordinator.controllers.values():
            perf = structured.get(ctrl.config.id, {}).get("performance", {})
            pnl = Decimal(str(perf.get("global_pnl_quote", 0.0)))
            global_pnl += pnl
            if max_ctrl_dd and not ctrl.halted:
                if pnl > ctrl.max_pnl_quote:
                    ctrl.max_pnl_quote = pnl
                elif (ctrl.max_pnl_quote - pnl) > Decimal(str(max_ctrl_dd)):
                    logger.warning("Controller %s hit max drawdown (%.2f); halting", ctrl.config.id, max_ctrl_dd)
                    ctrl.halted = True
                    active = self.position_manager.get_active(ctrl.config.trading_pair)
                    if active is not None and not active.is_trading:
                        await self.position_manager.stop_position(ctrl.config.trading_pair, close_type=CloseType.EARLY_STOP)

        if max_glob_dd:
            if global_pnl > self._max_global_pnl:
                self._max_global_pnl = global_pnl
            elif (self._max_global_pnl - global_pnl) > Decimal(str(max_glob_dd)):
                logger.warning("Global max drawdown reached (%.2f); stopping engine", max_glob_dd)
                self.request_stop()

    async def _maybe_reconcile(self, now: float) -> None:
        if now - self._last_reconcile >= RECONCILE_INTERVAL_S:
            self._last_reconcile = now
            try:
                await self.okx.reconcile_state()
                # Ensure any leverage that failed initially is retried
                for cfg in self.bot_config.pairs:
                    if self.okx.get_leverage(cfg.trading_pair) != cfg.leverage:
                        await self.okx.set_leverage(cfg.trading_pair, cfg.leverage)
            except Exception as exc:
                logger.warning("Periodic REST reconcile warning: %s", exc)

        if now - self._last_funding_sync >= FUNDING_SYNC_INTERVAL_S:
            self._last_funding_sync = now
            try:
                await self.okx.sync_funding_payments()
            except Exception as exc:
                logger.debug("Periodic funding sync warning: %s", exc)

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

        await self.start()
        bot_state.update_meta(
            db_path=self.ledger.db_path,
            config_file_path=self.bot_config.config_file_name,
            strategy_name="banot",
            demo=self.demo,
        )
        await self.write_snapshot(running=True)

        last_snap = time.monotonic()
        try:
            while not self._stop_event.is_set():
                t0 = time.monotonic()
                now = time.time()
                try:
                    await self.position_manager.on_tick(now)
                    await self.coordinator.on_tick(now)
                    await self._check_drawdown_limits()
                    await self._maybe_reconcile(now)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception("Unhandled error in TradingEngine tick")

                if time.monotonic() - last_snap >= SNAPSHOT_INTERVAL_S:
                    last_snap = time.monotonic()
                    try:
                        await self.write_snapshot(running=True)
                    except Exception:
                        logger.exception("Status snapshot write failed")

                elapsed = time.monotonic() - t0
                sleep_s = max(0.05, TICK_INTERVAL_S - elapsed)
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=sleep_s)
                except asyncio.TimeoutError:
                    pass
        finally:
            await self.stop()
            await self.write_snapshot(running=False)
            bot_state.clear_pid()
        return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="banot detached trading engine (internal).")
    parser.add_argument("--name", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--demo", action="store_true", default=False)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    password = os.environ.get("HBOT_PASSWORD") or os.environ.get("CONFIG_PASSWORD")
    os.environ.pop("HBOT_PASSWORD", None)
    os.environ.pop("CONFIG_PASSWORD", None)
    if not password:
        sys.stderr.write("HBOT_PASSWORD is not set; the engine cannot unlock the keystore.\n")
        sys.exit(4)

    init_logging(bot_name=args.name, level=args.log_level, silence_console=True)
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
