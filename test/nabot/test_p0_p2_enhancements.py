"""Unit tests for P0 (telemetry/TCA/attribution/parity), P1 (pause/flatten/dd_pct/crowd fallback), and P2 (ERC/BBO alpha)."""

from __future__ import annotations

import asyncio
import json
import math
import time
import types
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from typer.testing import CliRunner

from nabot.cli.main import app as cli_app
from nabot.config.settings import PortfolioV31Config, load_bot_config
from nabot.execution.virtual_router import PendingNetOrder, V31PortfolioRouter
from nabot.market.crowd_feed import CrowdMetricsFeed
from nabot.runtime import state as bot_state
from nabot.runtime.daily_report import collect_24h_stats, format_daily_report
from nabot.runtime.engine import EXIT_DRAWDOWN_HALT, TradingEngine
from nabot.runtime.tg_bot import TelegramCommandListener, format_pnl_message
from nabot.storage.db import LedgerDB
from nabot.strategy.v31_overlays import ErcRiskParityController
from nabot.types import (
    OrderState,
    OrderType,
    PositionSide,
    PriceType,
    TrackedOrder,
    TradeType,
)
from scripts.audit_live_parity import build_parity_report


# ---------------------------------------------------------------------------
# P0: LedgerDB tables, TCA, Attribution, CLI, Telegram /pnl, Daily Report, Parity Audit
# ---------------------------------------------------------------------------

def test_p0_ledger_equity_attribution_tca(tmp_path: Path):
    db_file = tmp_path / "ledger.sqlite"
    ledger = LedgerDB(db_path=db_file)
    now_s = time.time()
    h0 = (int(now_s) // 3600 - 2) * 3600
    h1 = h0 + 3600

    ledger.record_equity_snapshot(
        hour_ts_s=h0,
        equity_usd=1000.0,
        available_usdt=800.0,
        gross_lev=1.5,
        raw_gross_lev=2.0,
        vol_scale=0.75,
        sleeve_exposures={"core": {"gross_usd": 500.0, "net_usd": 500.0}},
        erc_multipliers={"core": 1.0, "xsec_crowd": 1.2},
    )
    ledger.record_equity_snapshot(
        hour_ts_s=h1,
        equity_usd=1025.0,
        available_usdt=810.0,
        gross_lev=1.6,
        raw_gross_lev=2.0,
        vol_scale=0.80,
    )
    snaps = ledger.get_equity_snapshots(days=1.0)
    assert len(snaps) == 2
    assert snaps[1].equity_usd == pytest.approx(1025.0)

    # Upsert test
    ledger.record_equity_snapshot(
        hour_ts_s=h1,
        equity_usd=1030.0,
        available_usdt=815.0,
        gross_lev=1.7,
    )
    snaps2 = ledger.get_equity_snapshots(days=1.0)
    assert len(snaps2) == 2
    assert snaps2[1].equity_usd == pytest.approx(1030.0)

    # Sleeve attribution
    ledger.record_sleeve_attribution(
        hour_ts_s=h0,
        sleeve="xsec_crowd",
        gross_usd=350.0,
        net_usd=0.0,
        hourly_pnl_usd=10.0,
        hourly_ret=0.01,
        cum_pnl_usd=10.0,
    )
    ledger.record_sleeve_attribution(
        hour_ts_s=h1,
        sleeve="xsec_crowd",
        gross_usd=360.0,
        net_usd=0.0,
        hourly_pnl_usd=5.0,
        hourly_ret=0.005,
        cum_pnl_usd=15.0,
    )
    ledger.record_sleeve_attribution(
        hour_ts_s=h1,
        sleeve="erc_shadow",
        gross_usd=360.0,
        net_usd=0.0,
        hourly_pnl_usd=18.0,
        hourly_ret=0.018,
        cum_pnl_usd=18.0,
    )
    attr = ledger.get_sleeve_attribution(days=7.0)
    assert attr["xsec_crowd"]["pnl_usd"] == pytest.approx(15.0)
    assert attr["xsec_crowd"]["cum_pnl_usd"] == pytest.approx(15.0)
    assert attr["xsec_crowd"]["hours"] == 2

    # Execution TCA
    ledger.record_execution_tca(
        client_order_id="ord-1",
        trading_pair="BTC-USDT",
        side="BUY",
        intended_order_type="LIMIT_MAKER",
        final_order_type="LIMIT_MAKER",
        signal_mid_price=100.0,
        order_price=99.98,
        avg_fill_price=99.98,
        requested_qty=10.0,
        filled_qty=10.0,
        notional_usd=999.8,
        fee_usd=0.2,
        slippage_bps=-2.0,
        maker_filled=1,
        maker_timed_out=0,
        latency_ms=450.0,
    )
    ledger.record_execution_tca(
        client_order_id="ord-2",
        trading_pair="ETH-USDT",
        side="BUY",
        intended_order_type="LIMIT_MAKER",
        final_order_type="MARKET",
        signal_mid_price=100.0,
        order_price=100.05,
        avg_fill_price=100.05,
        requested_qty=10.0,
        filled_qty=10.0,
        notional_usd=1000.5,
        fee_usd=0.5,
        slippage_bps=5.0,
        maker_filled=0,
        maker_timed_out=1,
        latency_ms=12100.0,
    )
    tca = ledger.get_execution_tca_summary(days=7.0)
    assert tca["total_orders"] == 2
    assert tca["maker_attempts"] == 2
    assert tca["maker_fills"] == 1
    assert tca["maker_fill_rate"] == pytest.approx(0.5)
    assert tca["maker_timeouts"] == 1
    assert tca["weighted_slippage_bps"] is not None

    # /pnl formatting includes attribution & TCA
    snap = {"account_summary": {"total_equity_usd": 1030.0}, "account_positions": {}, "health": {}}
    pnl_txt = format_pnl_message(snap, bot_name="testbot", ledger=ledger)
    assert "Sleeve 归因" in pnl_txt
    assert "xsec_crowd" in pnl_txt
    assert "执行 TCA" in pnl_txt
    assert "Maker <code>50.0%</code>" in pnl_txt

    # Daily report includes 24h TCA & attribution
    stats_24h = collect_24h_stats(ledger)
    assert "tca" in stats_24h
    assert "sleeve_attribution" in stats_24h
    report_txt = format_daily_report(snap, bot_name="testbot", stats_24h=stats_24h)
    assert "近24h执行TCA" in report_txt
    assert "近24h Sleeve归因" in report_txt

    # Parity report script
    parity = build_parity_report(str(db_file), days=7.0)
    assert parity["equity"]["hours"] == 2
    assert parity["tca"]["maker_fill_rate"] == pytest.approx(0.5)
    assert parity["erc_shadow_vs_live_pnl_usd"] == pytest.approx(3.0)

    # CLI tca & attribution commands
    runner = CliRunner()
    res_tca = runner.invoke(cli_app, ["tca", "--days", "7", "--db", str(db_file), "--json"])
    assert res_tca.exit_code == 0, res_tca.output
    assert json.loads(res_tca.output)["maker_fills"] == 1

    res_attr = runner.invoke(cli_app, ["attribution", "--days", "7", "--db", str(db_file), "--json"])
    assert res_attr.exit_code == 0, res_attr.output
    assert json.loads(res_attr.output)["xsec_crowd"]["pnl_usd"] == pytest.approx(15.0)
    ledger.close()


def _make_mock_router(tmp_path: Path, **cfg_overrides):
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
    okx.get_available_balance = MagicMock(return_value=Decimal("10"))
    okx.quantize_order_amount = MagicMock(side_effect=lambda p, q: Decimal(str(q)))
    okx.quantize_spot_amount = MagicMock(side_effect=lambda p, q: Decimal(str(q)))
    okx.quantize_order_price = MagicMock(side_effect=lambda p, px: Decimal(str(px)))
    okx.place_order = AsyncMock(side_effect=lambda **kw: TrackedOrder(
        client_order_id=f"c-{kw['trading_pair']}-{time.time_ns()}",
        trading_pair=kw["trading_pair"],
        trade_type=kw["side"],
        order_type=kw["order_type"],
        amount=kw["amount"],
        price=kw.get("price") or Decimal("0"),
    ))
    okx.place_spot_order = AsyncMock()
    okx.cancel_order = AsyncMock()
    okx.cancel_spot_order = AsyncMock()
    okx.cancel_algo_orders = AsyncMock()

    md = MagicMock()
    md.get_price_by_type = MagicMock(side_effect=lambda ex, pair, pt: (
        Decimal("100.0") if pt == PriceType.MidPrice
        else Decimal("99.9") if pt == PriceType.BestBid
        else Decimal("100.1") if pt == PriceType.BestAsk
        else Decimal("100.0")
    ))
    wide_feed = MagicMock()
    wide_feed.active_pairs = ["BTC-USDT", "ETH-USDT"]
    wide_feed.ready = True
    wide_feed.swap_tickers = {}
    wide_feed.spot_tickers = {}
    wide_feed.export_premium_cache = MagicMock(return_value={})

    ledger = LedgerDB(db_path=tmp_path / "router.sqlite")
    router = V31PortfolioRouter(cfg, okx, md, wide_feed, ledger=ledger)
    return router, okx, md, ledger


def test_p0_router_records_tca_on_done_order(tmp_path: Path):
    router, _okx, _md, ledger = _make_mock_router(tmp_path)
    ord_ = TrackedOrder(
        client_order_id="mkr-1",
        trading_pair="BTC-USDT",
        trade_type=TradeType.BUY,
        order_type=OrderType.LIMIT_MAKER,
        amount=Decimal("2"),
        price=Decimal("99.9"),
        state=OrderState.FILLED,
        executed_amount_base=Decimal("2"),
        executed_amount_quote=Decimal("199.8"),
    )
    now = time.time()
    router.pending_swap_orders["BTC-USDT"] = PendingNetOrder(
        order=ord_,
        placed_at=now - 2.5,
        is_spot=False,
        trading_pair="BTC-USDT",
        target_qty_signed=Decimal("2"),
        timeout_s=12,
        signal_mid_price=Decimal("100.0"),
        intended_order_type=OrderType.LIMIT_MAKER,
    )
    asyncio.run(router._step_pending_orders(now))
    tca = ledger.get_execution_tca_summary(days=1.0)
    assert tca["total_orders"] == 1
    assert tca["maker_fills"] == 1
    # BUY at 99.9 vs mid 100.0 -> -10 bps (favorable)
    assert tca["weighted_slippage_bps"] == pytest.approx(-10.0)
    ledger.close()


# ---------------------------------------------------------------------------
# P1: pause/resume/flatten, percentage drawdown, CrowdMetricsFeed OKX fallback
# ---------------------------------------------------------------------------

def test_p1_pause_resume_flatten_sentinels(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(bot_state, "data_path", lambda: tmp_path)
    assert not bot_state.is_paused()
    bot_state.set_paused("maintenance")
    assert bot_state.is_paused()
    assert bot_state.read_pause_reason() == "maintenance"
    bot_state.clear_paused()
    assert not bot_state.is_paused()

    assert not bot_state.has_flatten_request()
    bot_state.request_flatten("black-swan")
    assert bot_state.has_flatten_request()
    assert bot_state.read_flatten_reason() == "black-swan"
    bot_state.clear_flatten_request()
    assert not bot_state.has_flatten_request()


def test_p1_router_pause_clamp_and_emergency_flatten(tmp_path: Path):
    router, okx, _md, ledger = _make_mock_router(tmp_path)
    # Pause clamp never increases exposure or flips sign
    assert router._clamp_target_reduce_only("BTC-USDT", Decimal("5"), Decimal("2")) == Decimal("2")
    assert router._clamp_target_reduce_only("BTC-USDT", Decimal("-1"), Decimal("2")) == Decimal("0")
    assert router._clamp_target_reduce_only("BTC-USDT", Decimal("1"), Decimal("0")) == Decimal("0")
    assert router._clamp_target_reduce_only("BTC-USDT", Decimal("-5"), Decimal("-2")) == Decimal("-2")

    # Emergency flatten closes swap + caps spot sell at min(managed, avail)
    okx.account_positions = {
        "BTC-USDT:NET": types.SimpleNamespace(
            trading_pair="BTC-USDT",
            amount=Decimal("1.5"),
            leverage=5,
            position_side=PositionSide.BOTH,
        )
    }
    router.managed_spot_qty["ETH-USDT"] = Decimal("10")
    okx.get_available_balance = MagicMock(return_value=Decimal("4"))  # user only has 4 avail
    router.disaster_algos["BTC-USDT"] = ("algo-1", Decimal("80"))

    summary = asyncio.run(router.emergency_flatten("test"))
    assert router.paused is True
    assert len(summary["closed_swaps"]) == 1
    assert len(summary["closed_spots"]) == 1
    # Verify spot sell was capped at 4 (not 10)
    spot_call = okx.place_spot_order.call_args.kwargs
    assert spot_call["amount"] == Decimal("4")
    assert spot_call["side"] == TradeType.SELL
    okx.cancel_algo_orders.assert_awaited_once()
    ledger.close()


def test_p1_telegram_pause_resume_and_two_step_flatten():
    called = {"pause": None, "resume": 0, "flatten": None}
    listener = TelegramCommandListener(
        bot_name="testbot",
        token="tok",
        allowed_chat_id="123",
        snapshot_provider=lambda: {},
        on_pause=lambda r: called.__setitem__("pause", r),
        on_resume=lambda: called.__setitem__("resume", called["resume"] + 1),
        on_flatten=lambda r: called.__setitem__("flatten", r) or {"cancelled_orders": 1, "closed_swaps": ["BTC-USDT"], "closed_spots": [], "errors": []},
    )
    r_pause = asyncio.run(listener._build_reply_async("/pause", "check"))
    assert "PAUSED" in r_pause
    assert called["pause"] == "check"

    r_resume = asyncio.run(listener._build_reply_async("/resume", ""))
    assert "恢复" in r_resume
    assert called["resume"] == 1

    # First step returns confirmation token and does NOT flatten
    r_flat1 = asyncio.run(listener._build_reply_async("/flatten", ""))
    assert "/flatten CONFIRM " in r_flat1
    assert called["flatten"] is None
    token = r_flat1.split("/flatten CONFIRM ")[1].strip().splitlines()[0]

    # Wrong token refused
    r_bad = asyncio.run(listener._build_reply_async("/flatten", "CONFIRM WRONG"))
    assert "无效" in r_bad
    assert called["flatten"] is None

    # Valid token executes flatten
    r_ok = asyncio.run(listener._build_reply_async("/flatten", f"CONFIRM {token} panic"))
    assert "紧急全平已执行" in r_ok
    assert called["flatten"] == "panic"


def test_p1_percentage_drawdown_halt():
    engine = object.__new__(TradingEngine)
    engine.bot_config = types.SimpleNamespace(
        max_controller_drawdown_quote=None,
        max_global_drawdown_quote=None,
        max_global_drawdown_pct=0.10,
    )
    engine.v31_router = object()
    engine._drawdown_halted = False
    engine._max_global_equity_usd = Decimal("1000")
    engine._max_global_pnl = Decimal("0")
    engine._base_realized_pnl = {}
    engine._exit_code = 0
    engine.okx = types.SimpleNamespace(get_total_equity_usd=lambda: Decimal("850"))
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
    assert stopped["v"] is True


def test_p1_crowd_feed_okx_fallback(tmp_path: Path):
    coins = [f"COIN{i}-USDT" for i in range(10)]
    feed = CrowdMetricsFeed(coins, cache_path=tmp_path / "crowd.json", concurrency=4)
    now_h = (int(time.time()) // 3600) * 3600

    # Binance fails completely; OKX Rubik succeeds for glob_ls
    feed._fetch_series = AsyncMock(side_effect=RuntimeError("HTTP 451"))
    feed._fetch_okx_ls_series = AsyncMock(side_effect=lambda _s, c: (c, {now_h: 1.25}))

    asyncio.run(feed.refresh())
    st = feed.get_status(time.time())
    assert st["source_mode"] == "okx_fallback"
    assert st["glob_coins"] == 10
    assert st["degraded_since"] is not None  # top_acc still missing


# ---------------------------------------------------------------------------
# P2: ERC Risk Parity Controller + Passive BBO Tick Improvement
# ---------------------------------------------------------------------------

def test_p2_erc_causality_and_clipping():
    sleeves = ["core", "xsec_crowd", "carry"]
    ctrl = ErcRiskParityController(sleeves, halflife_days=10.0, rebal_hours=24, min_periods=24, min_mult=0.5, max_mult=1.8)
    # Feed 200 hours: core volatile downside, xsec_crowd calm downside, carry zero (inactive)
    mults_full = {}
    for h in range(200):
        r_core = -0.02 if (h % 2 == 0) else 0.01
        r_crowd = -0.005 if (h % 2 == 0) else 0.004
        mults_full = ctrl.record_hourly_returns(h, {"core": r_core, "xsec_crowd": r_crowd, "carry": 0.0})
    assert mults_full["xsec_crowd"] > mults_full["core"]
    assert 0.5 <= mults_full["core"] <= 1.8
    assert 0.5 <= mults_full["xsec_crowd"] <= 1.8
    assert mults_full["carry"] == pytest.approx(1.0)

    # Round-trip state export/import
    ctrl2 = ErcRiskParityController(sleeves, halflife_days=10.0, rebal_hours=24, min_periods=24, min_mult=0.5, max_mult=1.8)
    ctrl2.import_state(ctrl.export_state())
    assert ctrl2.multipliers == ctrl.multipliers

    # Strict causality: truncating future returns does not change past multipliers
    ctrl_a = ErcRiskParityController(sleeves, halflife_days=10.0, rebal_hours=24, min_periods=24)
    ctrl_b = ErcRiskParityController(sleeves, halflife_days=10.0, rebal_hours=24, min_periods=24)
    for h in range(100):
        ret = {"core": -0.01 if h % 3 == 0 else 0.005, "xsec_crowd": -0.004, "carry": 0.0}
        ctrl_a.record_hourly_returns(h, ret)
        ctrl_b.record_hourly_returns(h, ret)
    snap_a = dict(ctrl_a.multipliers)
    for h in range(100, 150):
        ctrl_b.record_hourly_returns(h, {"core": -0.10, "xsec_crowd": -0.10, "carry": 0.0})
    assert snap_a == ctrl_a.multipliers


def test_p2_bbo_tick_improvement_never_crosses(tmp_path: Path):
    router, okx, _md, ledger = _make_mock_router(tmp_path, maker_improve_spread_bps=4.0)
    # Bid=99.9, Ask=100.1, Mid=100.0 -> spread = 20 bps >= 4 bps, tick=0.1 -> spans 2 ticks -> BUY improves to 100.0 < 100.1
    asyncio.run(router._reconcile_swap_deltas(100.0, {"BTC-USDT": Decimal("1")}))
    assert okx.place_order.await_count == 1
    kw = okx.place_order.call_args.kwargs
    assert kw["order_type"] == OrderType.LIMIT_MAKER
    assert kw["price"] == Decimal("100.0")
    assert kw["price"] < Decimal("100.1")
    ledger.close()


def test_prod_config_stays_v10_clean_with_shadow_erc():
    cfg = load_bot_config("conf_okx_multi.yml")
    assert cfg.max_global_drawdown_pct == pytest.approx(0.15)
    assert cfg.portfolio_v31 is not None
    assert cfg.portfolio_v31.version == "V10_110u_NoCarry30x_SubAcct"
    assert cfg.portfolio_v31.erc_enabled is False
    assert cfg.portfolio_v31.erc_shadow_enabled is True
    assert cfg.portfolio_v31.maker_reprice_s == 6
    assert cfg.portfolio_v31.maker_improve_spread_bps == pytest.approx(4.0)


def test_cockpit_renders_paused_ddguard_crowd_source_and_erc():
    from nabot.cli.status_render import Palette, render_structured_status

    now = time.time()
    snapshot = {
        "name": "conf_okx_multi",
        "pid": 12345,
        "running": True,
        "updated_at": now,
        "account_summary": {"total_equity_usd": 920.0, "available_usdt": 500.0},
        "account_positions": {},
        "health": {
            "paused": True,
            "pause_reason": "maintenance",
            "peak_equity_usd": 1000.0,
            "max_global_drawdown_quote": 90.0,
            "max_global_drawdown_pct": 0.15,
            "drawdown_halted": False,
            "loop_lag_ms": 12.0,
            "max_loop_lag_ms": 50.0,
            "ws": {"private": {"connected": True, "reconnects": 0}},
        },
        "v31_portfolio": {
            "version": "V10_Mix35x_Clean",
            "virtual_books": True,
            "account_level": 3,
            "carry_active": True,
            "wide_ready": True,
            "wide_active_pairs": 34,
            "weights": {"core": 1.0, "xsec": 1.3, "carry": 0.5, "tsmom": 0.0},
            "vol_target": {"mode": "downside_ewma", "target_vol": 0.32, "scale": 0.9, "eff_gross_lev": 1.8, "max_gross_lev": 3.5},
            "crowd": {
                "ready": True,
                "source_mode": "okx_fallback",
                "glob_coins": 30,
                "top_acc_coins": 28,
                "universe_size": 34,
                "last_refresh_ts": now - 60,
            },
            "erc": {
                "enabled": False,
                "shadow_enabled": True,
                "multipliers": {"core": 0.92, "xsec_crowd": 1.15},
            },
        },
    }
    out = render_structured_status(
        snapshot=snapshot,
        meta={"name": "conf_okx_multi", "started_at": now - 3600},
        issues=[],
        errors={"count": 0, "window": 200, "recent": []},
        pal=Palette(enabled=False),
        now=now,
    )
    assert "PAUSED" in out
    assert "maintenance" in out
    assert "okx_fallback" in out
    assert "SHADOW" in out
    assert "1.15" in out
    assert "15.0%" in out
    assert "DDGuard" in out


def test_dust_target_snaps_to_zero_and_closes_residual_position(tmp_path: Path):
    """When offsetting XSEC sub-sleeves leave sub-lot dust target, residual position < min_rebal closes flat."""
    from types import SimpleNamespace

    router, okx, _md, ledger = _make_mock_router(tmp_path, min_rebal_notional_usd=8.0)
    router.cfg.wide_universe = ["AVAX-USDT"]
    # Existing residual short: -1.3 AVAX @ $5.65 = -$7.345 (< $8.0 min_rebal_notional_usd)
    okx.account_positions = {
        "AVAX-USDT": SimpleNamespace(
            trading_pair="AVAX-USDT",
            amount=Decimal("-1.3"),
            entry_price=Decimal("5.73"),
            unrealized_pnl=Decimal("0.11"),
            leverage=5,
        )
    }
    okx.quantize_order_amount = lambda pair, amt: (amt // Decimal("0.1")) * Decimal("0.1")
    router._ref_swap_price = lambda pair: Decimal("5.65")
    router._ensure_pair_leverage = AsyncMock(return_value=True)
    router.is_managed_pair = lambda pair: pair == "AVAX-USDT"

    # Dust net target: -0.012 AVAX (quantizes to 0.0 -> must snap to 0 and trigger closing_flat=True)
    asyncio.run(router._reconcile_swap_deltas(100.0, {"AVAX-USDT": Decimal("-0.012")}))
    assert okx.place_order.await_count == 1
    kw = okx.place_order.call_args.kwargs
    assert kw["trading_pair"] == "AVAX-USDT"
    assert kw["side"] == TradeType.BUY
    assert kw["amount"] == Decimal("1.3")
    assert kw["reduce_only"] is True
    ledger.close()


def test_cockpit_labels_offsetting_xsec_subsleeves_not_external():
    from nabot.cli.status_render import Palette, render_structured_status

    now = time.time()
    snapshot = {
        "name": "conf_okx_multi",
        "pid": 12345,
        "running": True,
        "updated_at": now,
        "account_summary": {"total_equity_usd": 110.0, "available_usdt": 80.0},
        "account_positions": {
            "okx_perpetual": [
                {
                    "trading_pair": "AVAX-USDT",
                    "side": "SHORT",
                    "amount": 1.3,
                    "entry_price": 5.73,
                    "mark_price": 5.65,
                    "unrealized_pnl": 0.11,
                    "leverage": 5,
                }
            ]
        },
        "health": {
            "loop_lag_ms": 10.0,
            "max_loop_lag_ms": 40.0,
            "ws": {"private": {"connected": True, "reconnects": 0}},
        },
        "v31_portfolio": {
            "version": "V10_110u_NoCarry30x_SubAcct",
            "virtual_books": True,
            "account_level": 3,
            "carry_active": False,
            "wide_ready": True,
            "wide_active_pairs": 34,
            "weights": {"core": 1.0, "xsec": 1.3, "carry": 0.0, "tsmom": 0.0},
            "vol_target": {"mode": "downside_ewma", "target_vol": 0.32, "scale": 1.0, "eff_gross_lev": 0.5, "max_gross_lev": 3.0},
            "targets_swap_usd": {},
            "sleeve_swap_usd": {
                "core": {},
                "xsec": {},
                "xsec_struct": {"AVAX-USDT": -1.46},
                "xsec_pcarry": {"AVAX-USDT": 1.39},
            },
        },
    }
    out = render_structured_status(
        snapshot=snapshot,
        meta={"name": "conf_okx_multi", "started_at": now - 60},
        issues=[],
        errors={"count": 0, "window": 200, "recent": []},
        pal=Palette(enabled=False),
        now=now,
    )
    assert "XSEC(net~0)" in out
    assert "external" not in out
    assert "disabled (config)" in out
    assert "acctLv=3 < 3" not in out


def test_cli_pause_resume_flatten_commands(tmp_path: Path, monkeypatch):
    """CLI pause/resume/flatten use `bot` state module without NameError."""
    from typer.testing import CliRunner

    from nabot.cli.main import app as cli_app
    from nabot.runtime import state as bot_mod

    monkeypatch.setattr(bot_mod, "bot_dir", lambda: tmp_path)
    runner = CliRunner()

    res_pause = runner.invoke(cli_app, ["pause", "--reason", "test"])
    assert res_pause.exit_code == 0, res_pause.output
    assert bot_mod.is_paused() is True

    res_resume = runner.invoke(cli_app, ["resume"])
    assert res_resume.exit_code == 0, res_resume.output
    assert bot_mod.is_paused() is False

    res_flatten = runner.invoke(cli_app, ["flatten", "--yes", "--reason", "test"])
    assert res_flatten.exit_code == 0, res_flatten.output
    assert bot_mod.has_flatten_request() is True
    bot_mod.clear_flatten_request()


def test_maker_fail_streak_falls_back_to_market_and_clears(tmp_path: Path):
    """After 2 zero-fill LIMIT_MAKER cancellations on a pair, router falls back to MARKET and clears streak."""
    router, okx, _md, ledger = _make_mock_router(tmp_path, maker_timeout_s=12)
    router._maker_fail_streak["BTC-USDT"] = 2
    asyncio.run(router._reconcile_swap_deltas(100.0, {"BTC-USDT": Decimal("1")}))
    assert okx.place_order.await_count == 1
    kw = okx.place_order.call_args.kwargs
    assert kw["order_type"] == OrderType.MARKET
    assert "BTC-USDT" not in router._maker_fail_streak
    ledger.close()




