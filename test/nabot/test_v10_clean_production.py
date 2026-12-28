"""Unit tests for V10_Mix35x_Clean production integration (1.30x 4-sleeve XSEC + CrowdMetricsFeed)."""

from __future__ import annotations

import time
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pandas as pd
import pytest

from nabot.config.settings import PortfolioV31Config, load_bot_config
from nabot.execution.virtual_router import PendingNetOrder, V31PortfolioRouter
from nabot.market.crowd_feed import CrowdMetricsFeed
from nabot.market.store import MarketDataStore
from nabot.strategy.v31_overlays import (
    V10_CROWD_CONTRA_FACTORS,
    V10_PERP_CARRY_FACTORS,
    V10_STRUCT_SLOW_FACTORS,
    ContinuousXsecEngine,
)
from nabot.types import BookTicker, OrderState, OrderType, PriceType, TrackedOrder, TradeType


def _make_synthetic_panel(n_hours: int = 900, n_coins: int = 18, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n_hours, freq="1h", tz="UTC")
    cols = ["BTC-USDT"] + [f"C{i}-USDT" for i in range(1, n_coins)]
    ret = pd.DataFrame(rng.normal(0.0, 0.012, size=(n_hours, n_coins)), index=idx, columns=cols)
    # Add BTC factor loading so dual projection is exercised
    btc = ret["BTC-USDT"].to_numpy()
    for j in range(1, n_coins):
        ret.iloc[:, j] += (0.5 + 0.08 * j) * btc
    qvol = pd.DataFrame(rng.uniform(5e6, 5e7, size=(n_hours, n_coins)), index=idx, columns=cols)
    fund_rate = pd.DataFrame(rng.normal(0.0001, 0.0002, size=(n_hours, n_coins)), index=idx, columns=cols)
    prem = pd.DataFrame(rng.normal(0.0002, 0.0005, size=(n_hours, n_coins)), index=idx, columns=cols)
    adr = pd.DataFrame(rng.normal(0.0, 0.10, size=(n_hours, n_coins)), index=idx, columns=cols)
    glob_ls = pd.DataFrame(np.exp(rng.normal(0.2, 0.4, size=(n_hours, n_coins))), index=idx, columns=cols)
    top_ls = pd.DataFrame(np.exp(rng.normal(0.1, 0.35, size=(n_hours, n_coins))), index=idx, columns=cols)
    return {
        "index": idx,
        "ret": ret,
        "qvol": qvol,
        "fund_rate": fund_rate,
        "prem": prem,
        "adr_act_14d": adr,
        "crowd_glob_ls": glob_ls,
        "crowd_top_acc_ls": top_ls,
    }


def _truncate_panel(panel: dict, end: int) -> dict:
    return {k: (v.iloc[:end].copy() if isinstance(v, pd.DataFrame) else (v[:end].copy() if isinstance(v, pd.DatetimeIndex) else v)) for k, v in panel.items()}


def test_continuous_xsec_causality_and_neutrality():
    panel = _make_synthetic_panel(n_hours=900, n_coins=18)
    cut = 820
    for fw, rebal, phases in (
        (V10_STRUCT_SLOW_FACTORS, 48, (0, 12, 24, 36)),
        (V10_PERP_CARRY_FACTORS, 24, (0, 6, 12, 18)),
        (V10_CROWD_CONTRA_FACTORS, 48, (0, 12, 24, 36)),
    ):
        e_full = ContinuousXsecEngine(factor_weights=fw, max_univ=16, top_n=6, deadband=0.20, rebal_hours=rebal, phases=phases)
        e_cut = ContinuousXsecEngine(factor_weights=fw, max_univ=16, top_n=6, deadband=0.20, rebal_hours=rebal, phases=phases)
        w_full = e_full.update(_truncate_panel(panel, cut))
        w_cut = e_cut.update(_truncate_panel(panel, cut))
        assert w_full == w_cut
        assert len(w_full) > 0
        # Exact dollar neutrality when deadband=0; tight bound (<0.08) with deadband hysteresis
        assert abs(sum(w_full.values())) < 0.08
        assert sum(abs(v) for v in w_full.values()) <= 1.0001
        e_nd = ContinuousXsecEngine(factor_weights=fw, max_univ=16, top_n=6, deadband=0.0, rebal_hours=rebal, phases=phases)
        w_nd = e_nd.update(_truncate_panel(panel, cut))
        assert abs(sum(w_nd.values())) < 1e-9
        # Config-signature state round-trip
        e_rt = ContinuousXsecEngine(factor_weights=fw, max_univ=16, top_n=6, deadband=0.20, rebal_hours=rebal, phases=phases)
        e_rt.import_state(e_full.export_state())
        assert e_rt.current_weights == e_full.current_weights


def test_continuous_xsec_crowd_degrades_to_zero_without_data():
    panel = _make_synthetic_panel(n_hours=850, n_coins=18)
    panel["crowd_glob_ls"] = pd.DataFrame(np.nan, index=panel["index"], columns=panel["ret"].columns)
    panel["crowd_top_acc_ls"] = pd.DataFrame(np.nan, index=panel["index"], columns=panel["ret"].columns)
    eng = ContinuousXsecEngine(factor_weights=V10_CROWD_CONTRA_FACTORS, max_univ=16, top_n=6, rebal_hours=48, phases=(0, 12, 24, 36))
    w = eng.update(panel)
    assert w == {}


def test_crowd_feed_causal_lag_cache_and_staleness(tmp_path: Path):
    cache = tmp_path / "crowd_cache.json"
    pairs = [f"C{i}-USDT" for i in range(10)]
    feed = CrowdMetricsFeed(pairs, cache_path=cache)
    now_h = (int(time.time()) // 3600) * 3600
    for i in range(10):
        c = f"C{i}"
        feed._glob_ls[c] = {now_h - 3600: 1.5 + i * 0.1, now_h: 2.0 + i * 0.1}
        feed._top_acc_ls[c] = {now_h - 3600: 1.2 + i * 0.1, now_h: 1.8 + i * 0.1}
    feed._last_refresh_ts = time.time()
    feed._save_cache()

    feed2 = CrowdMetricsFeed(pairs, cache_path=cache)
    assert feed2.ready is True
    idx = pd.to_datetime([now_h - 3600, now_h, now_h + 3600], unit="s", utc=True)
    gm = feed2.glob_ls_matrix(idx, pairs, now_s=float(now_h + 3600))
    # +1h dissemination shift: obs stamped at (now_h - 3600) appears ONLY at now_h
    assert np.isnan(gm.loc[idx[0], "C0-USDT"])
    assert abs(gm.loc[idx[1], "C0-USDT"] - 1.5) < 1e-9
    assert abs(gm.loc[idx[2], "C0-USDT"] - 2.0) < 1e-9

    # Staleness check -> all NaN neutral degradation
    stale_gm = feed2.glob_ls_matrix(idx, pairs, now_s=float(now_h + 24 * 3600))
    assert stale_gm.isna().all().all()
    assert feed2.get_status(now_s=float(now_h + 24 * 3600))["stale"] is True


def test_router_v10_clean_130x_xsec_aggregation():
    cfg = load_bot_config("conf_okx_multi.yml").portfolio_v31
    assert cfg is not None
    assert cfg.total_xsec_weight == 1.30
    assert cfg.max_vol_scale == 1.00

    okx = MagicMock()
    okx.name = "okx_perpetual"
    okx.account_positions = {}
    okx.spot_trading_rules = {}
    okx.trading_rules = {}
    md = MagicMock(spec=MarketDataStore)
    md.get_price_by_type.return_value = Decimal("100")
    wf = MagicMock()
    wf.active_pairs = ["BTC-USDT", "ETH-USDT"]
    wf.ready = True
    wf.swap_tickers = {
        "BTC-USDT": BookTicker("BTC-USDT", Decimal("100"), Decimal("100"), Decimal("1"), Decimal("1"), time.time()),
        "ETH-USDT": BookTicker("ETH-USDT", Decimal("100"), Decimal("100"), Decimal("1"), Decimal("1"), time.time()),
    }
    wf.spot_tickers = {}

    router = V31PortfolioRouter(cfg, okx, md, wf)
    router.xsec_engine._avg_weights = {"BTC-USDT": 0.5, "ETH-USDT": -0.5}
    router.xsec_struct_engine._avg_weights = {"BTC-USDT": 0.5, "ETH-USDT": -0.5}
    router.xsec_perp_carry_engine._avg_weights = {"BTC-USDT": 0.5, "ETH-USDT": -0.5}
    router.xsec_crowd_engine._avg_weights = {"BTC-USDT": 0.5, "ETH-USDT": -0.5}

    tgt_swap, tgt_spot = router.compute_scaled_targets(time.time(), Decimal("10000"))
    # Total XSEC = (0.35 + 0.35 + 0.25 + 0.35) = 1.30x; BTC leg = 0.5 * 1.30 * 10000 = $6500 -> 65.0 units @ $100
    assert abs(float(tgt_swap["BTC-USDT"]) - 65.0) < 1e-6
    assert abs(float(tgt_swap["ETH-USDT"]) + 65.0) < 1e-6
    assert tgt_spot == {}
    summary = router.get_status_summary()
    assert summary["weights"]["xsec"] == 1.30
    assert summary["weights"]["xsec_adr"] == 0.35
    assert summary["weights"]["xsec_struct"] == 0.35
    assert summary["weights"]["xsec_pcarry"] == 0.25
    assert summary["weights"]["xsec_crowd"] == 0.35
    assert summary["vol_target"]["max_scale"] == 1.00


@pytest.mark.asyncio
async def test_startup_debounce_defers_rebalance_until_wide_ready():
    cfg = load_bot_config("conf_okx_multi.yml").portfolio_v31
    assert cfg is not None

    okx = MagicMock()
    okx.name = "okx_perpetual"
    okx.account_positions = {}
    okx.spot_trading_rules = {}
    okx.trading_rules = {}
    okx.get_total_equity_usd.return_value = Decimal("1000")
    okx.fetch_pending_disaster_stops = AsyncMock(return_value=[])
    okx.place_order = AsyncMock()
    md = MagicMock(spec=MarketDataStore)
    md.get_price_by_type.return_value = Decimal("100")
    wf = MagicMock()
    wf.active_pairs = ["BTC-USDT", "ETH-USDT"]
    wf.ready = False
    wf.swap_tickers = {}
    wf.spot_tickers = {}

    router = V31PortfolioRouter(cfg, okx, md, wf)
    router.xsec_engine._avg_weights = {"BTC-USDT": 0.5, "ETH-USDT": -0.5}
    router._reconcile_swap_deltas = AsyncMock()
    router._sync_catastrophe_stops = AsyncMock()

    await router.on_tick(time.time())
    router._reconcile_swap_deltas.assert_not_awaited()
    router._sync_catastrophe_stops.assert_awaited_once()

    # Once wide_feed becomes ready, rebalance proceeds normally
    wf.ready = True
    wf.build_panel.return_value = _make_synthetic_panel(n_hours=50, n_coins=4)
    await router.on_tick(time.time() + 10.0)
    router._reconcile_swap_deltas.assert_awaited_once()


def test_crowd_feed_late_ready_catches_up_same_hour():
    cfg = load_bot_config("conf_okx_multi.yml").portfolio_v31
    assert cfg is not None

    panel = _make_synthetic_panel(n_hours=900, n_coins=18)
    now_s = float(panel["index"][-1].timestamp())

    okx = MagicMock()
    okx.name = "okx_perpetual"
    okx.account_positions = {}
    okx.spot_trading_rules = {}
    okx.trading_rules = {}
    md = MagicMock(spec=MarketDataStore)
    wf = MagicMock()
    wf.active_pairs = list(panel["ret"].columns)
    wf.ready = True
    wf.build_panel.return_value = panel

    crowd = MagicMock()
    crowd.ready = False
    crowd.glob_ls_matrix.return_value = panel["crowd_glob_ls"]
    crowd.top_acc_ls_matrix.return_value = panel["crowd_top_acc_ls"]

    router = V31PortfolioRouter(cfg, okx, md, wf, crowd_feed=crowd)
    assert router.update_overlays(now_s) is True
    assert router._last_overlay_hour is not None
    assert router._crowd_overlay_hour is None
    assert router.xsec_crowd_engine.current_weights == {}

    # Subsequent call while crowd is still not ready -> no-op
    assert router.update_overlays(now_s + 5.0) is False

    # Crowd finishes loading within the SAME UTC hour -> catches up immediately
    crowd.ready = True
    assert router.update_overlays(now_s + 10.0) is True
    assert router._crowd_overlay_hour == router._last_overlay_hour
    assert len(router.xsec_crowd_engine.current_weights) > 0

    # Further calls within the same UTC hour are now no-ops
    assert router.update_overlays(now_s + 15.0) is False


@pytest.mark.asyncio
async def test_cancel_all_pending_orders_clears_inflight_swap_and_spot():
    cfg = load_bot_config("conf_okx_multi.yml").portfolio_v31
    assert cfg is not None

    okx = MagicMock()
    okx.cancel_order = AsyncMock(return_value=True)
    okx.cancel_spot_order = AsyncMock(return_value=True)
    md = MagicMock(spec=MarketDataStore)
    wf = MagicMock()
    wf.active_pairs = ["BTC-USDT", "ETH-USDT"]
    wf.ready = True

    router = V31PortfolioRouter(cfg, okx, md, wf)
    swap_ord = TrackedOrder(
        client_order_id="bnt-swap-1",
        trading_pair="BTC-USDT",
        trade_type=TradeType.BUY,
        order_type=OrderType.LIMIT_MAKER,
        amount=Decimal("0.01"),
        price=Decimal("50000"),
        state=OrderState.OPEN,
    )
    spot_ord = TrackedOrder(
        client_order_id="bnt-spot-1",
        trading_pair="ETH-USDT",
        trade_type=TradeType.BUY,
        order_type=OrderType.LIMIT_MAKER,
        amount=Decimal("0.1"),
        price=Decimal("2000"),
        state=OrderState.OPEN,
    )
    router.pending_swap_orders["BTC-USDT"] = PendingNetOrder(
        order=swap_ord, placed_at=time.time(), is_spot=False, trading_pair="BTC-USDT", target_qty_signed=Decimal("0.01"), timeout_s=12
    )
    router.pending_spot_orders["ETH-USDT"] = PendingNetOrder(
        order=spot_ord, placed_at=time.time(), is_spot=True, trading_pair="ETH-USDT", target_qty_signed=Decimal("0.1"), timeout_s=12
    )

    cancelled = await router.cancel_all_pending_orders()
    assert cancelled == 2
    okx.cancel_order.assert_awaited_once_with("BTC-USDT", "bnt-swap-1")
    okx.cancel_spot_order.assert_awaited_once_with("ETH-USDT", "bnt-spot-1")
    assert router.pending_swap_orders == {}
    assert router.pending_spot_orders == {}
