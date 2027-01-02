"""Regression tests for P0/P1/P2 live-strategy, execution, and ops audit fixes."""

from __future__ import annotations

import asyncio
import time
import types
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pandas as pd
import pytest

from nabot.cli.main import _snapshot_health_issues
from nabot.config.settings import PortfolioV31Config
from nabot.execution.models import PositionSpec, TripleBarrierConfig
from nabot.execution.virtual_router import PendingNetOrder, V31PortfolioRouter
from nabot.market.crowd_feed import CrowdMetricsFeed
from nabot.market.onchain_feed import OnChainDataFeed
from nabot.okx.client import OKXPerpClient
from nabot.okx.errors import OKXRequestError
from nabot.runtime.engine import TradingEngine
from nabot.runtime.tg_bot import TelegramCommandListener
from nabot.storage.db import LedgerDB
from nabot.strategy.v31_overlays import EwmaVolTargetController
from nabot.types import (
    BookTicker,
    ExchangePosition,
    OrderState,
    OrderType,
    PositionMode,
    PositionSide,
    TrackedOrder,
    TradeType,
    TradingRule,
)
from nabot.web.dashboard import build_dashboard_app


def _make_router(tmp_path: Path, **cfg_overrides):
    cfg = PortfolioV31Config(
        enabled=True,
        virtual_books=True,
        small_cap_allocator_enabled=cfg_overrides.pop("small_cap_allocator_enabled", True),
        xsec_top_k=cfg_overrides.pop("xsec_top_k", 3),
        xsec_tranche_phases=cfg_overrides.pop("xsec_tranche_phases", [0, 12]),
        min_rebal_notional_usd=cfg_overrides.pop("min_rebal_notional_usd", 2.0),
        wide_universe=["BTC-USDT", "ETH-USDT", "SOL-USDT", "DOGE-USDT", "AAVE-USDT"],
        **cfg_overrides,
    )
    okx = MagicMock()
    okx.name = "okx_perpetual"
    okx.account_positions = {}
    okx._ws_pos_update_ts = {}
    okx._leverage_by_pair = {}
    okx.trading_rules = {
        "BTC-USDT": TradingRule("BTC-USDT", "BTC-USDT-SWAP", Decimal("0.01"), Decimal("0.01"), Decimal("0.1"), Decimal("0.01")),
        "ETH-USDT": TradingRule("ETH-USDT", "ETH-USDT-SWAP", Decimal("0.1"), Decimal("0.1"), Decimal("0.01"), Decimal("0.1")),
        "SOL-USDT": TradingRule("SOL-USDT", "SOL-USDT-SWAP", Decimal("0.01"), Decimal("0.01"), Decimal("0.01"), Decimal("0.01")),
        "DOGE-USDT": TradingRule("DOGE-USDT", "DOGE-USDT-SWAP", Decimal("10"), Decimal("10"), Decimal("0.0001"), Decimal("10")),
        "AAVE-USDT": TradingRule("AAVE-USDT", "AAVE-USDT-SWAP", Decimal("0.01"), Decimal("0.01"), Decimal("0.01"), Decimal("0.01")),
    }
    okx.spot_trading_rules = {}
    okx.get_total_equity_usd = MagicMock(return_value=Decimal("110"))
    okx.get_available_balance = MagicMock(return_value=Decimal("100"))
    okx.get_leverage = MagicMock(return_value=5)

    def _quant_amt(pair, amt):
        rule = okx.trading_rules[pair]
        step = rule.min_base_amount_increment
        q = (Decimal(str(amt)) / step).to_integral_value(rounding="ROUND_DOWN") * step
        return q if q >= rule.min_order_size else Decimal("0")

    def _quant_px(pair, px):
        rule = okx.trading_rules[pair]
        step = rule.min_price_increment
        return (Decimal(str(px)) / step).to_integral_value(rounding="ROUND_DOWN") * step

    okx.quantize_order_amount = MagicMock(side_effect=_quant_amt)
    okx.quantize_order_price = MagicMock(side_effect=_quant_px)
    okx.set_leverage = AsyncMock(return_value=(True, ""))
    okx.place_order = AsyncMock(
        side_effect=lambda **kw: TrackedOrder(
            client_order_id=f"bnt_{kw['trading_pair']}",
            trading_pair=kw["trading_pair"],
            trade_type=kw["side"],
            order_type=kw["order_type"],
            amount=kw["amount"],
            price=kw.get("price") or Decimal("0"),
            state=OrderState.OPEN,
        )
    )
    okx.cancel_order = AsyncMock(return_value=True)
    okx.cancel_algo_orders = AsyncMock(side_effect=lambda items: {aid for _, aid in items})
    okx.place_disaster_stop = AsyncMock(return_value="algo-new")
    okx.fetch_pending_disaster_stops = AsyncMock(return_value=[])
    okx.fetch_algo_history = AsyncMock(return_value=[])

    md = MagicMock()
    prices = {
        "BTC-USDT": Decimal("100000"),
        "ETH-USDT": Decimal("3000"),
        "SOL-USDT": Decimal("150"),
        "DOGE-USDT": Decimal("0.15"),
        "AAVE-USDT": Decimal("200"),
    }
    md.get_price_by_type = MagicMock(side_effect=lambda _ex, p, _pt: prices.get(p, Decimal("NaN")))

    wf = MagicMock()
    wf.ready = True
    wf.active_pairs = list(prices.keys())
    wf.swap_tickers = {
        p: BookTicker(p, px * Decimal("0.999"), px * Decimal("1.001"), mark_price=px, last_price=px)
        for p, px in prices.items()
    }
    wf.spot_tickers = {}
    wf.export_premium_cache = MagicMock(return_value={})

    ledger = LedgerDB(db_path=tmp_path / "audit.sqlite")
    alerts = MagicMock()
    alerts.rebal_events_enabled = False
    router = V31PortfolioRouter(cfg, okx, md, wf, ledger=ledger, alerts=alerts)
    return router, okx, md, wf, ledger, alerts


# ---------------------------------------------------------------------------
# P0 Tests: Catastrophe Stop Re-Entry, Emergency Flatten, Cancel/WS Races, Leverage
# ---------------------------------------------------------------------------


def test_catastrophe_stop_trigger_clears_vbooks_and_blocks_reopen(tmp_path: Path):
    router, okx, _md, _wf, ledger, alerts = _make_router(tmp_path)
    now = time.time()

    # Open virtual book + exchange position + disaster guard on SOL-USDT
    spec = PositionSpec(
        controller_id="sol",
        trading_pair="SOL-USDT",
        side=TradeType.BUY,
        amount=Decimal("0.5"),
        entry_price=Decimal("150"),
        leverage=5,
        mode="SWING",
        exit_plan=TripleBarrierConfig(stop_loss=Decimal("0.05")),
    )
    router.virtual_pm.open_position(spec)
    router.xsec_engine._avg_weights = {"SOL-USDT": 0.40}
    router._prev_open_swap_pairs = {"SOL-USDT"}
    router.disaster_algos["SOL-USDT"] = ("algo-sol-1", Decimal("120"))
    router._disaster_sides["SOL-USDT"] = 1

    # Exchange position suddenly drops to 0 (catastrophe stop triggered during crash)
    okx.account_positions = {}
    okx.fetch_algo_history = AsyncMock(
        return_value=[{"algo_id": "algo-sol-1", "trading_pair": "SOL-USDT", "state": "effective", "actual_px": Decimal("119.5")}]
    )

    triggered = asyncio.run(router._detect_catastrophe_triggers(now))
    assert triggered is True
    assert ("SOL-USDT", "SWING") not in router.virtual_pm.books
    assert "SOL-USDT" in router._catastrophe_cooldown_until
    alerts.notify.assert_called()
    assert alerts.notify.call_args.args[0] == "CRITICAL"

    # Subsequent compute_scaled_targets MUST NOT re-open SOL-USDT during cooldown
    targets, _ = router.compute_scaled_targets(now + 5.0, Decimal("110"))
    assert "SOL-USDT" not in targets
    ledger.close()


def test_emergency_flatten_preserves_disaster_stop_on_close_failure(tmp_path: Path):
    router, okx, _md, _wf, ledger, _alerts = _make_router(tmp_path)
    okx.account_positions = {
        "BTC-USDT:LONG": ExchangePosition("BTC-USDT", PositionSide.LONG, Decimal("0.01"), Decimal("100000"), leverage=Decimal("5")),
        "ETH-USDT:SHORT": ExchangePosition("ETH-USDT", PositionSide.SHORT, Decimal("-0.2"), Decimal("3000"), leverage=Decimal("5")),
    }
    router.disaster_algos = {
        "BTC-USDT": ("algo-btc", Decimal("80000")),
        "ETH-USDT": ("algo-eth", Decimal("3600")),
    }
    router._disaster_sides = {"BTC-USDT": 1, "ETH-USDT": -1}

    async def _flaky_place(**kw):
        if kw["trading_pair"] == "BTC-USDT":
            raise RuntimeError("OKX 500 temporary error")
        return TrackedOrder("c1", kw["trading_pair"], kw["side"], kw["order_type"], kw["amount"], Decimal("0"), state=OrderState.FILLED)

    okx.place_order = AsyncMock(side_effect=_flaky_place)

    res = asyncio.run(router.emergency_flatten("global_drawdown"))
    assert "BTC-USDT" in res["failed_swaps"]
    assert len(res["closed_swaps"]) == 1
    # ETH stop cancelled; BTC stop MUST remain intact because BTC failed to flatten!
    okx.cancel_algo_orders.assert_awaited_once_with([("ETH-USDT", "algo-eth")])
    assert "BTC-USDT" in router.disaster_algos
    assert "ETH-USDT" not in router.disaster_algos
    ledger.close()


def test_cancel_order_keeps_pending_cancel_until_confirmed():
    client = OKXPerpClient(api_key="k", secret_key="s", passphrase="p", trading_pairs=["BTC-USDT"], position_mode=PositionMode.ONEWAY)
    ord_ = TrackedOrder("bnt_1", "BTC-USDT", TradeType.BUY, OrderType.LIMIT_MAKER, Decimal("0.01"), Decimal("99000"), state=OrderState.OPEN)
    client.order_tracker.start_tracking(ord_)
    client.rest_request = AsyncMock(return_value={"code": "0", "data": [{"sCode": "0", "clOrdId": "bnt_1"}]})

    ok = asyncio.run(client.cancel_order("BTC-USDT", "bnt_1"))
    assert ok is True
    # Must stay PENDING_CANCEL (not CANCELED) so no duplicate order fires before WS/REST confirms
    assert ord_.state == OrderState.PENDING_CANCEL
    assert not ord_.is_done


def test_fetch_positions_preserves_fresher_ws_position():
    client = OKXPerpClient(api_key="k", secret_key="s", passphrase="p", trading_pairs=["SOL-USDT"], position_mode=PositionMode.ONEWAY)
    client._contract_sizes["SOL-USDT"] = Decimal("0.01")

    async def _slow_rest(*_args, **_kwargs):
        # Simulate a WS position update landing while REST GET /positions is in flight
        client._apply_position_payload(
            {"instId": "SOL-USDT-SWAP", "posSide": "net", "pos": "10", "avgPx": "150", "lever": "5", "markPx": "151"},
            from_ws=True,
        )
        return {"code": "0", "data": []}  # stale REST snapshot before the fill

    client.rest_request = AsyncMock(side_effect=_slow_rest)
    asyncio.run(client.fetch_positions())
    pos = client.get_position("SOL-USDT")
    assert pos is not None
    assert pos.amount == Decimal("0.10")


def test_set_leverage_error_does_not_abort_rebalance_or_block_close(tmp_path: Path):
    router, okx, _md, _wf, ledger, _alerts = _make_router(tmp_path)
    okx.account_positions = {
        "AAVE-USDT:LONG": ExchangePosition("AAVE-USDT", PositionSide.LONG, Decimal("0.05"), Decimal("200"), leverage=Decimal("5")),
    }
    okx._leverage_by_pair = {}  # neither pair cached

    async def _lev_fail_aave(pair, lev):
        if pair == "AAVE-USDT":
            raise OKXRequestError("margin tier error", code="51000")
        okx._leverage_by_pair[pair] = lev
        return True, ""

    okx.set_leverage = AsyncMock(side_effect=_lev_fail_aave)

    # Close AAVE-USDT (flat target) AND open SOL-USDT in the same pass
    targets = {"AAVE-USDT": Decimal("0"), "SOL-USDT": Decimal("0.05")}
    asyncio.run(router._reconcile_swap_deltas(time.time(), targets))

    placed_pairs = {call.kwargs["trading_pair"] for call in okx.place_order.call_args_list}
    # AAVE close skipped set_leverage and still placed reduceOnly close; SOL also succeeded!
    assert "AAVE-USDT" in placed_pairs
    assert "SOL-USDT" in placed_pairs
    ledger.close()


def test_urgent_stop_loss_cancels_resting_maker_immediately(tmp_path: Path):
    router, okx, _md, _wf, ledger, _alerts = _make_router(tmp_path)
    now = time.time()
    ord_ = TrackedOrder("bnt_m1", "SOL-USDT", TradeType.BUY, OrderType.LIMIT_MAKER, Decimal("0.1"), Decimal("149"), state=OrderState.OPEN)
    router.pending_swap_orders["SOL-USDT"] = PendingNetOrder(
        order=ord_, placed_at=now, is_spot=False, trading_pair="SOL-USDT", target_qty_signed=Decimal("0.1"), timeout_s=12
    )
    router.virtual_pm.urgent_pairs.add("SOL-USDT")

    asyncio.run(router._step_pending_orders(now + 1.0))
    okx.cancel_order.assert_awaited_once_with("SOL-USDT", "bnt_m1")
    ledger.close()


def test_sync_funding_payments_records_all_bills_chronologically():
    client = OKXPerpClient(api_key="k", secret_key="s", passphrase="p", trading_pairs=["BTC-USDT"], position_mode=PositionMode.ONEWAY)
    recorded = []
    client._on_funding_payment = lambda pair, rate, pnl, ts: recorded.append((pair, pnl, ts))
    # OKX returns newest-first
    client.rest_request = AsyncMock(
        return_value={
            "code": "0",
            "data": [
                {"type": "8", "instId": "BTC-USDT-SWAP", "ts": "2000000", "pnl": "-0.5"},
                {"type": "8", "instId": "BTC-USDT-SWAP", "ts": "1000000", "pnl": "-0.3"},
            ],
        }
    )
    count = asyncio.run(client.sync_funding_payments())
    assert count == 2
    assert [r[1] for r in recorded] == [Decimal("-0.3"), Decimal("-0.5")]


def test_disaster_stop_reanchors_on_entry_drift_and_handles_mark_breach(tmp_path: Path):
    router, okx, _md, _wf, ledger, _alerts = _make_router(tmp_path)
    router._disaster_synced = True
    router._last_disaster_audit_ts = time.time()

    # Existing stop anchored at 126 (entry was ~150), now entry shifted to 165 -> >3% drift -> should re-anchor
    okx.account_positions = {
        "SOL-USDT:LONG": ExchangePosition(
            "SOL-USDT", PositionSide.LONG, Decimal("0.1"), Decimal("165"), leverage=Decimal("5"), mark_price=Decimal("164")
        )
    }
    router.disaster_algos["SOL-USDT"] = ("algo-old", Decimal("126.00"))
    router._disaster_sides["SOL-USDT"] = 1

    asyncio.run(router._sync_catastrophe_stops())
    okx.cancel_algo_orders.assert_awaited_once_with([("SOL-USDT", "algo-old")])
    okx.place_disaster_stop.assert_awaited_once()
    assert router.disaster_algos["SOL-USDT"][0] == "algo-new"

    # Now test mark price already breached trigger -> must NOT call place_disaster_stop, must flag urgent close
    okx.place_disaster_stop.reset_mock()
    router.disaster_algos.clear()
    okx.account_positions["SOL-USDT:LONG"] = ExchangePosition(
        "SOL-USDT", PositionSide.LONG, Decimal("0.1"), Decimal("150"), leverage=Decimal("5"), mark_price=Decimal("100")
    )
    asyncio.run(router._sync_catastrophe_stops())
    okx.place_disaster_stop.assert_not_awaited()
    assert "SOL-USDT" in router.virtual_pm.urgent_pairs
    assert "SOL-USDT" in router._catastrophe_cooldown_until
    ledger.close()


# ---------------------------------------------------------------------------
# P1 Tests: Small-Cap Propagation/Hysteresis/No-Float-Drop, Crowd/OnChain, Cashflow
# ---------------------------------------------------------------------------


def test_small_cap_mode_propagates_top_n_hysteresis_and_exact_decimal(tmp_path: Path):
    router, okx, _md, _wf, ledger, _alerts = _make_router(tmp_path, small_cap_allocator_enabled=True, xsec_top_k=3)
    assert router.xsec_struct_engine.top_n == 3
    assert router.xsec_perp_carry_engine.top_n == 3
    assert router.xsec_crowd_engine.top_n == 3
    assert router.xsec_struct_engine.phases == (0, 24)
    assert router.xsec_perp_carry_engine.phases == (0, 12)

    # Hysteresis: DOGE already open at 1 lot (1.50U) with raw target 1.60U (below 2.0U enter floor, above 1.30U keep floor)
    okx.account_positions["DOGE-USDT:LONG"] = ExchangePosition("DOGE-USDT", PositionSide.LONG, Decimal("10"), Decimal("0.15"), leverage=Decimal("5"))
    # Exact 1-lot SOL position (0.01 * 150 = 1.50U? Use 0.02 = 3.00U) + DOGE kept by hysteresis
    alloc = router._allocate_executable_swap_targets({"DOGE-USDT": 1.60, "SOL-USDT": -3.00}, equity_usd=110.0)
    assert "DOGE-USDT" in alloc
    assert router._last_allocated_swap_qty["DOGE-USDT"] == Decimal("10")
    # Verify exact Decimal quantity is preserved without float round-trip drop
    assert router._last_allocated_swap_qty["SOL-USDT"] == Decimal("-0.02")
    ledger.close()


def test_crowd_feed_okx_fallback_ready_and_stale_clears_weights(tmp_path: Path):
    coins = [f"COIN{i}-USDT" for i in range(10)]
    feed = CrowdMetricsFeed(coins, cache_path=tmp_path / "crowd.json", concurrency=4)
    now_h = (int(time.time()) // 3600) * 3600
    feed._fetch_series = AsyncMock(side_effect=RuntimeError("HTTP 451"))
    feed._fetch_okx_ls_series = AsyncMock(side_effect=lambda _s, c: (c, {now_h: 1.25}))
    asyncio.run(feed.refresh())
    # OKX Rubik fallback must keep crowd_feed.ready == True!
    assert feed.ready is True

    # When crowd_feed becomes truly stale, update_overlays MUST clear xsec_crowd_engine weights
    router, _okx, _md, wf, ledger, _alerts = _make_router(tmp_path)
    idx = pd.date_range("2026-10-01", periods=730, freq="1h", tz="UTC")
    cols = ["BTC-USDT", "ETH-USDT", "SOL-USDT", "DOGE-USDT", "AAVE-USDT"]
    wf.build_panel = MagicMock(
        return_value={
            "index": idx,
            "close": pd.DataFrame(100.0, index=idx, columns=cols),
            "high": pd.DataFrame(101.0, index=idx, columns=cols),
            "low": pd.DataFrame(99.0, index=idx, columns=cols),
            "ret": pd.DataFrame(0.001, index=idx, columns=cols),
            "qvol": pd.DataFrame(1e7, index=idx, columns=cols),
            "fund_rate": pd.DataFrame(0.0001, index=idx, columns=cols),
            "prem": pd.DataFrame(0.0, index=idx, columns=cols),
        }
    )
    stale_feed = MagicMock()
    stale_feed.ready = False
    router.crowd_feed = stale_feed
    router.xsec_crowd_engine._avg_weights = {"SOL-USDT": 0.5, "DOGE-USDT": -0.5}
    router.update_overlays(time.time())
    assert router.xsec_crowd_engine.current_weights == {}
    ledger.close()


def test_onchain_feed_merges_partial_refresh_preserving_btc_eth(tmp_path: Path):
    feed = OnChainDataFeed(cache_path=tmp_path / "oc.json")
    dates = pd.date_range("2026-11-01", periods=40, freq="1D", tz="UTC")
    btc_recs = [{"time": d.isoformat(), "FlowInExUSD": 100.0, "FlowOutExUSD": 90.0, "SplyExNtv": 1000.0, "AdrActCnt": 500000.0} for d in dates]
    eth_recs = [{"time": d.isoformat(), "FlowInExUSD": 80.0, "FlowOutExUSD": 75.0, "SplyExNtv": 2000.0, "AdrActCnt": 400000.0} for d in dates]
    feed.load_records({"BTC": btc_recs, "ETH": eth_recs})
    assert "BTC" in feed._raw_assets and "ETH" in feed._raw_assets

    # Partial refresh returns only AAVE (BTC/ETH hit HTTP 429) -> merge=True must keep BTC & ETH!
    aave_recs = [{"time": d.isoformat(), "AdrActCnt": 12000.0} for d in dates]
    feed.load_records({"AAVE": aave_recs}, merge=True)
    assert "BTC" in feed._raw_assets
    assert "ETH" in feed._raw_assets
    assert "AAVE" in feed._raw_assets


def test_transfer_withdrawal_adjusts_drawdown_peak_and_vol_target():
    engine = object.__new__(TradingEngine)
    engine.bot_config = types.SimpleNamespace(
        max_controller_drawdown_quote=None,
        max_global_drawdown_quote=25,
        max_global_drawdown_pct=0.15,
    )
    vt = EwmaVolTargetController(mode="downside_ewma", target_vol=0.32, min_periods=5)
    for h in range(10):
        vt.record_hourly_equity(1700000000 + h * 3600, 110.0)

    engine.v31_router = types.SimpleNamespace(
        paused=False,
        vol_target=vt,
        emergency_flatten=AsyncMock(),
        is_managed_pair=lambda _p: True,
    )
    engine._drawdown_halted = False
    engine._max_global_equity_usd = Decimal("110.00")
    engine._max_global_pnl = Decimal("0")
    engine._base_realized_pnl = {}
    engine._exit_code = 0
    engine._last_transfer_sync_at = 0.0
    # User withdraws 30 USDT: equity drops 110 -> 80, sync_transfer_flows reports -30
    engine.okx = types.SimpleNamespace(
        get_total_equity_usd=lambda: Decimal("80.00"),
        sync_transfer_flows=AsyncMock(return_value=Decimal("-30.00")),
        account_positions={},
    )
    engine.coordinator = types.SimpleNamespace(controllers={}, get_structured_status=lambda: {"controllers": {}})
    engine.alerts = MagicMock()
    engine._save_drawdown_state = MagicMock()
    engine.request_stop = MagicMock()

    asyncio.run(engine._check_drawdown_limits())
    assert engine._drawdown_halted is False
    assert engine._max_global_equity_usd == Decimal("80.00")
    engine.v31_router.emergency_flatten.assert_not_awaited()
    # VolTarget history shifted so post-withdrawal 80U sample yields 0% fake return
    vt.record_hourly_equity(1700000000 + 10 * 3600, 80.0)
    est_vol = vt.estimate_annualized_vol()
    assert est_vol is not None and est_vol < 0.05


# ---------------------------------------------------------------------------
# P2 Tests: Batch SQLite, Readonly Dashboard, TG Admin Sender, Health Checks
# ---------------------------------------------------------------------------


def test_db_batch_runtime_state_and_readonly_dashboard(tmp_path: Path):
    db_path = tmp_path / "ledger.sqlite"
    db = LedgerDB(db_path=db_path)
    db.set_runtime_states_batch({"k1": {"a": 1}, "k2": {"b": 2}})
    assert db.get_runtime_state("k1") == {"a": 1}
    assert db.get_runtime_state("k2") == {"b": 2}
    db.close()

    ro = LedgerDB(db_path=db_path, readonly=True)
    assert ro.get_runtime_state("k1") == {"a": 1}
    ro.close()

    app = build_dashboard_app(str(db_path))
    assert app is not None


def test_tg_admin_user_ids_blocks_unauthorized_sender():
    paused = []
    listener = TelegramCommandListener(
        bot_name="bot",
        token="tok",
        allowed_chat_id="-100999",
        admin_user_ids={"42"},
        snapshot_provider=lambda: {},
        on_pause=lambda r: paused.append(r),
    )
    listener._send_reply = AsyncMock()

    # Non-admin member in group chat cannot run /pause
    ok_bad = asyncio.run(
        listener.handle_update(
            {"message": {"chat": {"id": -100999}, "from": {"id": 999}, "text": "/pause hijack"}},
            session=MagicMock(),
        )
    )
    assert ok_bad is False
    assert paused == []

    # Authorized admin user_id=42 CAN run /pause
    ok_good = asyncio.run(
        listener.handle_update(
            {"message": {"chat": {"id": -100999}, "from": {"id": 42}, "text": "/pause legit"}},
            session=MagicMock(),
        )
    )
    assert ok_good is True
    assert paused == ["legit"]


def test_health_issues_flags_unprotected_sl_guards_and_unready_wide_feed():
    now = time.time()
    snap = {
        "updated_at": now,
        "health": {
            "uptime_s": 600.0,
            "ws": {"private": {"connected": True, "last_recv_age_s": 1.0}},
            "reconcile_ok": True,
            "drawdown_halted": False,
            "sl_guards": {"guarded": 1, "total": 3},
        },
        "v31_portfolio": {"enabled": True, "wide_ready": False},
    }
    issues = _snapshot_health_issues(snap, now=now)
    assert any("sl_guards unprotected (1/3)" in i for i in issues)
    assert any("wide_feed not ready" in i for i in issues)


def test_controller_drawdown_halt_closes_virtual_books(tmp_path: Path):
    router, _okx, _md, _wf, ledger, _alerts = _make_router(tmp_path)
    spec = PositionSpec(
        controller_id="ctrl_sol",
        trading_pair="SOL-USDT",
        side=TradeType.BUY,
        amount=Decimal("0.2"),
        entry_price=Decimal("150"),
        leverage=5,
        mode="SWING",
        exit_plan=TripleBarrierConfig(stop_loss=Decimal("0.05")),
    )
    router.virtual_pm.open_position(spec)
    assert len(router.virtual_pm.get_active_for_pair("SOL-USDT")) == 1

    engine = object.__new__(TradingEngine)
    engine.bot_config = types.SimpleNamespace(
        max_controller_drawdown_quote=15,
        max_global_drawdown_quote=None,
        max_global_drawdown_pct=None,
    )
    engine.v31_router = router
    engine._drawdown_halted = False
    engine._max_global_pnl = Decimal("0")
    engine._max_global_equity_usd = Decimal("0")
    engine._base_realized_pnl = {}
    engine._exit_code = 0
    ctrl = types.SimpleNamespace(
        config=types.SimpleNamespace(id="ctrl_sol", trading_pair="SOL-USDT"),
        halted=False,
        max_pnl_quote=Decimal("2.0"),
    )
    engine.coordinator = types.SimpleNamespace(
        controllers={"ctrl_sol": ctrl},
        get_structured_status=lambda: {"controllers": {"ctrl_sol": {"performance": {"realized_pnl_quote": -20.0, "unrealized_pnl_quote": 0.0}}}},
    )
    engine.alerts = MagicMock()
    engine._save_drawdown_state = MagicMock()
    engine.position_manager = MagicMock()

    asyncio.run(engine._check_drawdown_limits())
    assert ctrl.halted is True
    assert len(router.virtual_pm.get_active_for_pair("SOL-USDT")) == 0
    ledger.close()
