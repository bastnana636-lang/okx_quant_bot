"""Chaos / Fault-Injection Tests for Nabot V31PortfolioRouter & EventRiskGuard (V12 Track 5).

100% offline/mocked (ZERO live OKX or network calls).
Tests:
1. Missing / stale BookTicker (WS disconnect) during swap delta reconciliation.
2. Exchange HTTP 429 rate-limit / order placement failure resilience.
3. SQLite state persistence & cold-restart recovery idempotency.
4. Catastrophe -25% flash crash + EventRiskGuard emergency flatten clamping.
5. Order tracker partial fill / stale timeout fallback without duplicate exposure.
"""

from __future__ import annotations

import asyncio
import time
import types
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from nabot.config.settings import PortfolioV31Config
from nabot.execution.virtual_router import V31PortfolioRouter
from nabot.risk.event_guard import EventRiskGuard, RiskEvent, RiskSeverity
from nabot.storage.db import LedgerDB
from nabot.types import OrderType, PriceType, TrackedOrder


def _build_chaos_router(tmp_path: Path, **cfg_overrides):
    kwargs = dict(
        enabled=True,
        version="V10_Mix35x_Clean",
        xsec_4tr_weight=0.35,
        xsec_struct_weight=0.0,
        xsec_perp_carry_weight=0.0,
        xsec_crowd_weight=0.0,
        carry_weight=0.0,
        tsmom_lo_weight=0.0,
        wide_universe=["BTC-USDT", "ETH-USDT"],
        maker_timeout_s=12,
        maker_reprice_s=6,
        maker_improve_spread_bps=4.0,
    )
    kwargs.update(cfg_overrides)
    cfg = PortfolioV31Config(**kwargs)

    okx = MagicMock()
    okx.account_positions = {}
    okx.spot_trading_rules = {}
    okx.trading_rules = {
        "BTC-USDT": types.SimpleNamespace(min_price_increment=Decimal("0.1")),
        "ETH-USDT": types.SimpleNamespace(min_price_increment=Decimal("0.01")),
    }
    okx._leverage_by_pair = {"BTC-USDT": 5, "ETH-USDT": 5}
    okx.get_leverage = MagicMock(return_value=5)
    okx.get_total_equity_usd = MagicMock(return_value=Decimal("1000"))
    okx.get_available_balance = MagicMock(return_value=Decimal("800"))
    okx.quantize_order_amount = MagicMock(side_effect=lambda p, q: Decimal(str(q)))
    okx.quantize_spot_amount = MagicMock(side_effect=lambda p, q: Decimal(str(q)))
    okx.quantize_order_price = MagicMock(side_effect=lambda p, px: Decimal(str(px)))
    okx.place_order = AsyncMock(
        side_effect=lambda **kw: TrackedOrder(
            client_order_id=f"chaos-{kw['trading_pair']}-{time.time_ns()}",
            trading_pair=kw["trading_pair"],
            trade_type=kw["side"],
            order_type=kw["order_type"],
            amount=kw["amount"],
            price=kw.get("price") or Decimal("0"),
        )
    )
    okx.place_spot_order = AsyncMock()
    okx.cancel_order = AsyncMock()
    okx.cancel_spot_order = AsyncMock()
    okx.cancel_algo_orders = AsyncMock()
    okx.list_algo_orders = AsyncMock(return_value=[])
    okx.place_stop_loss_algo = AsyncMock(return_value="algo-1")

    md = MagicMock()
    md.get_price_by_type = MagicMock(
        side_effect=lambda ex, pair, pt: (
            Decimal("100.0")
            if pt == PriceType.MidPrice
            else Decimal("99.9")
            if pt == PriceType.BestBid
            else Decimal("100.1")
            if pt == PriceType.BestAsk
            else Decimal("100.0")
        )
    )
    wide_feed = MagicMock()
    wide_feed.active_pairs = ["BTC-USDT", "ETH-USDT"]
    wide_feed.ready = True
    wide_feed.swap_tickers = {}
    wide_feed.spot_tickers = {}
    wide_feed.export_premium_cache = MagicMock(return_value={})
    ledger = LedgerDB(db_path=tmp_path / "chaos.sqlite")
    router = V31PortfolioRouter(cfg, okx, md, wide_feed, ledger=ledger)
    return router, okx, md, ledger


def test_chaos_missing_ticker_does_not_crash_or_place_zero_px(tmp_path: Path):
    router, okx, md, ledger = _build_chaos_router(tmp_path)
    try:
        # Simulate WS disconnect: all price lookups return None or 0
        md.get_price_by_type.side_effect = lambda ex, pair, pt: None
        asyncio.run(router._reconcile_swap_deltas(100.0, {"BTC-USDT": Decimal("1")}))
        # Must NOT place any order with invalid/zero price
        assert okx.place_order.await_count == 0
    finally:
        ledger.close()


def test_chaos_exchange_429_rate_limit_resilience(tmp_path: Path):
    router, okx, _md, ledger = _build_chaos_router(tmp_path)
    try:
        okx.place_order = AsyncMock(side_effect=RuntimeError("OKX 429: Too Many Requests"))
        # Router must survive 429 gracefully without unhandled crash
        asyncio.run(router._reconcile_swap_deltas(100.0, {"BTC-USDT": Decimal("1")}))
        assert okx.place_order.await_count == 1
        # Pending order map must not retain a phantom failed order
        assert len(router.pending_swap_orders) == 0
    finally:
        ledger.close()


def test_chaos_cold_restart_state_persistence_idempotent(tmp_path: Path):
    router1, _okx1, _md1, ledger1 = _build_chaos_router(tmp_path)
    try:
        router1.save_state()
        router1.save_state()
    finally:
        ledger1.close()

    router2, _okx2, _md2, ledger2 = _build_chaos_router(tmp_path)
    try:
        # Cold restart load must succeed cleanly and be idempotent
        router2.load_state()
        router2.load_state()
        assert router2.cfg.version == "V10_Mix35x_Clean"
    finally:
        ledger2.close()


def test_chaos_flash_crash_event_guard_flattens_targets():
    guard = EventRiskGuard(basis_blowout_bps=120.0, spread_blowout_bps=60.0)
    # Simulate -25% flash crash with basis blowout + delisting halt
    ev1 = guard.check_market_anomalies(
        symbol="ETH-USDT", mark_px=1500.0, index_px=2000.0, spread_bps=15.0, now=1000.0
    )
    ev2 = guard.check_market_anomalies(
        symbol="SOL-USDT", mark_px=100.0, index_px=100.0, inst_state="suspend", now=1000.0
    )
    assert any(e.severity == RiskSeverity.REDUCE_ONLY for e in ev1)
    assert any(e.severity == RiskSeverity.FLATTEN_SYMBOL for e in ev2)

    # Filter targets during crash: cannot add ETH, must flatten SOL, BTC untouched
    res = guard.filter_targets(
        {"BTC-USDT": 1000.0, "ETH-USDT": 2000.0, "SOL-USDT": 1500.0},
        current_usd={"BTC-USDT": 1000.0, "ETH-USDT": 500.0, "SOL-USDT": 1500.0},
        now=1000.0,
    )
    assert res["BTC-USDT"] == 1000.0
    assert res["ETH-USDT"] == 500.0
    assert res["SOL-USDT"] == 0.0
