"""Unit tests for long-term ~110U live fixes:
1. ExecutionTca records real fee_usd from TrackedOrder.cumulative_fee_paid_quote.
2. Global drawdown halt triggers emergency_flatten() and persists drawdown state.
3. Small-capital discretization & dollar-neutrality allocator handles OKX min/step rules.
4. Router status summary exposes both target (eff_gross_lev) and actual (actual_gross_lev).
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
from nabot.execution.virtual_router import PendingNetOrder, V31PortfolioRouter
from nabot.market.store import MarketDataStore
from nabot.runtime.engine import EXIT_DRAWDOWN_HALT, TradingEngine
from nabot.storage.db import LedgerDB
from nabot.types import (
    ExchangePosition,
    OrderState,
    OrderType,
    PositionAction,
    PositionSide,
    TrackedOrder,
    TradeType,
)


def _make_rule(min_sz: str, step_sz: str) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        min_order_size=Decimal(min_sz),
        min_base_amount_increment=Decimal(step_sz),
    )


def _quantize_from_rules(rules: dict[str, types.SimpleNamespace]):
    def _q(pair: str, amt: Decimal) -> Decimal:
        rule = rules.get(pair)
        if rule is None or amt <= Decimal("0"):
            return Decimal("0")
        step = rule.min_base_amount_increment
        min_sz = rule.min_order_size
        q = (amt // step) * step
        return q if q >= min_sz else Decimal("0")

    return _q


def test_tca_records_cumulative_fee_paid_quote(tmp_path: Path):
    ledger = LedgerDB(db_path=str(tmp_path / "tca.sqlite"))
    try:
        cfg = PortfolioV31Config(enabled=True, wide_universe=["BTC-USDT"])
        okx = MagicMock()
        okx.account_positions = {}
        okx.trading_rules = {}
        okx.spot_trading_rules = {}
        md = MagicMock(spec=MarketDataStore)
        wf = MagicMock()
        wf.active_pairs = ["BTC-USDT"]
        wf.ready = True
        router = V31PortfolioRouter(cfg, okx, md, wf, ledger=ledger)

        ord_ = TrackedOrder(
            client_order_id="bnt-fee-test-1",
            trading_pair="BTC-USDT",
            trade_type=TradeType.BUY,
            order_type=OrderType.LIMIT_MAKER,
            amount=Decimal("0.01"),
            price=Decimal("50000"),
            position_action=PositionAction.OPEN,
            state=OrderState.FILLED,
            executed_amount_base=Decimal("0.01"),
            executed_amount_quote=Decimal("500"),
            cumulative_fee_paid_quote=Decimal("0.10"),
        )
        pno = PendingNetOrder(
            order=ord_,
            trading_pair="BTC-USDT",
            target_qty_signed=Decimal("0.01"),
            is_spot=False,
            placed_at=time.time() - 1.5,
            timeout_s=12,
            signal_mid_price=Decimal("50000"),
            intended_order_type=OrderType.LIMIT_MAKER,
        )
        router._record_order_tca(pno, time.time())

        import sqlite3
        con = sqlite3.connect(str(tmp_path / "tca.sqlite"))
        try:
            rows = con.execute(
                'SELECT fee_usd, notional_usd, maker_filled FROM "ExecutionTca" WHERE client_order_id = ?',
                ("bnt-fee-test-1",),
            ).fetchall()
        finally:
            con.close()
        assert len(rows) == 1
        assert rows[0][0] == pytest.approx(0.10)
        assert rows[0][1] == pytest.approx(500.0)
        assert rows[0][2] == 1
    finally:
        ledger.close()


def test_global_drawdown_halt_calls_emergency_flatten(monkeypatch):
    from nabot.runtime import state as bot_state

    monkeypatch.setattr(bot_state, "set_paused", lambda _reason: None)
    monkeypatch.setattr(bot_state, "clear_flatten_request", lambda: None)

    engine = object.__new__(TradingEngine)
    engine.bot_config = types.SimpleNamespace(
        max_controller_drawdown_quote=None,
        max_global_drawdown_quote=None,
        max_global_drawdown_pct=0.15,
    )
    flatten_mock = AsyncMock(return_value={"cancelled_orders": 1, "closed_swaps": ["BTC-USDT"], "closed_spots": [], "errors": []})
    engine.v31_router = types.SimpleNamespace(
        paused=False,
        emergency_flatten=flatten_mock,
        is_managed_pair=lambda _p: True,
    )
    engine._drawdown_halted = False
    engine._max_global_equity_usd = Decimal("115.00")
    engine._max_global_pnl = Decimal("0")
    engine._base_realized_pnl = {}
    engine._exit_code = 0
    engine._paused = False
    engine._pause_reason = ""
    engine.okx = types.SimpleNamespace(
        get_total_equity_usd=lambda: Decimal("95.00"),
        account_positions={},
    )
    engine.coordinator = types.SimpleNamespace(
        controllers={},
        get_structured_status=lambda: {"controllers": {}},
    )
    engine.alerts = MagicMock()
    engine._save_drawdown_state = MagicMock()
    stopped = {"v": False}
    engine.request_stop = lambda: stopped.__setitem__("v", True)

    asyncio.run(engine._check_drawdown_limits())

    assert engine._drawdown_halted is True
    assert engine._exit_code == EXIT_DRAWDOWN_HALT
    engine._save_drawdown_state.assert_called_once()
    flatten_mock.assert_awaited_once_with(reason="global_drawdown")
    assert stopped["v"] is True


def test_small_cap_allocator_redistributes_and_balances_neutrality():
    prices = {
        "ZEC-USDT": Decimal("900"),   # 1 contract = $9.00 (unexecutable for $6.5 target)
        "BTC-USDT": Decimal("47000"), # 1 contract = $4.70
        "ETH-USDT": Decimal("1500"),  # 1 contract = $1.50
        "ATOM-USDT": Decimal("1.0"),  # 1 contract = $1.00
        "DOT-USDT": Decimal("0.5"),   # 1 contract = $0.50
        "OP-USDT": Decimal("0.06"),   # 1 contract = $0.06
        "BNB-USDT": Decimal("450"),   # 1 contract = $4.50 (unexecutable for $3.5 target)
        "LINK-USDT": Decimal("7.0"),  # 1 contract = $0.70
        "ARB-USDT": Decimal("0.10"),  # 1 contract = $0.10
        "SOL-USDT": Decimal("57.0"),  # 1 contract = $0.57
        "ADA-USDT": Decimal("0.12"),  # 1 contract = $0.12
    }
    rules = {
        "ZEC-USDT": _make_rule("0.01", "0.01"),
        "BTC-USDT": _make_rule("0.0001", "0.0001"),
        "ETH-USDT": _make_rule("0.001", "0.001"),
        "ATOM-USDT": _make_rule("1", "1"),
        "DOT-USDT": _make_rule("1", "1"),
        "OP-USDT": _make_rule("1", "1"),
        "BNB-USDT": _make_rule("0.01", "0.01"),
        "LINK-USDT": _make_rule("0.1", "0.1"),
        "ARB-USDT": _make_rule("1", "1"),
        "SOL-USDT": _make_rule("0.01", "0.01"),
        "ADA-USDT": _make_rule("10", "10"),
    }

    cfg = PortfolioV31Config(
        enabled=True,
        wide_universe=list(prices.keys()),
        min_rebal_notional_usd=2.0,
        small_cap_allocator_enabled=True,
        max_gross_lev=3.0,
    )
    okx = MagicMock()
    okx.trading_rules = rules
    okx.spot_trading_rules = {}
    okx.account_positions = {}
    okx.quantize_order_amount.side_effect = _quantize_from_rules(rules)
    md = MagicMock(spec=MarketDataStore)
    md.get_price_by_type.side_effect = lambda _ex, pair, _pt: prices[pair]
    wf = MagicMock()
    wf.active_pairs = list(prices.keys())
    wf.ready = True
    wf.swap_tickers = {}
    wf.spot_tickers = {}

    router = V31PortfolioRouter(cfg, okx, md, wf)
    raw_targets = {
        # Longs sum = 45.0
        "ZEC-USDT": 6.5,   # < $9.00 min -> dropped & redistributed
        "BTC-USDT": 15.0,
        "ATOM-USDT": 14.0,
        "ETH-USDT": 4.0,
        "DOT-USDT": 3.8,
        "OP-USDT": 1.7,    # < $2.00 min_rebal -> dropped & redistributed
        # Shorts sum = -45.0
        "BNB-USDT": -3.5,  # < $4.50 min -> dropped & redistributed
        "LINK-USDT": -18.0,
        "ARB-USDT": -12.0,
        "SOL-USDT": -9.7,
        "ADA-USDT": -1.8,  # < $2.00 min_rebal -> dropped & redistributed
    }
    orig_gross = sum(abs(v) for v in raw_targets.values())

    alloc = router._allocate_executable_swap_targets(raw_targets, equity_usd=110.0)

    # Unexecutable legs must be excluded
    assert "ZEC-USDT" not in alloc
    assert "BNB-USDT" not in alloc
    # Redistributed gross execution ratio should stay high (> 85%)
    alloc_gross = sum(abs(v) for v in alloc.values())
    assert alloc_gross / orig_gross > 0.85
    # Dollar net exposure should stay tightly balanced
    alloc_net = sum(alloc.values())
    assert abs(alloc_net) <= 2.0


def test_status_summary_exposes_target_and_actual_gross_lev():
    cfg = PortfolioV31Config(enabled=True, wide_universe=["BTC-USDT", "ETH-USDT"], max_gross_lev=3.0)
    okx = MagicMock()
    okx.trading_rules = {}
    okx.spot_trading_rules = {}
    okx.account_positions = {
        "BTC-USDT": ExchangePosition(
            trading_pair="BTC-USDT",
            position_side=PositionSide.LONG,
            amount=Decimal("0.001"),
            entry_price=Decimal("50000"),
            mark_price=Decimal("50000"),
        )
    }
    md = MagicMock(spec=MarketDataStore)
    md.get_price_by_type.return_value = Decimal("50000")
    wf = MagicMock()
    wf.active_pairs = ["BTC-USDT", "ETH-USDT"]
    wf.ready = True
    wf.swap_tickers = {}
    wf.spot_tickers = {}

    router = V31PortfolioRouter(cfg, okx, md, wf)
    router._last_equity_usd = 100.0
    router._last_eff_gross_lev = 0.88

    summary = router.get_status_summary()
    vt = summary["vol_target"]
    assert vt["eff_gross_lev"] == pytest.approx(0.88)
    assert vt["actual_gross_lev"] == pytest.approx(0.50)

    lines = router.format_status_lines()
    assert "tgt=0.88x act=0.50x" in lines[-1]
