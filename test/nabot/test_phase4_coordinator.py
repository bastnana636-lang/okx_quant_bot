"""Phase 4 integration tests: StrategyCoordinator wiring untouched human_swing/regime/chop engines."""

from __future__ import annotations

from decimal import Decimal
from typing import Dict, Optional

import numpy as np
import pytest

from nabot.config.settings import PairConfig, load_bot_config
from nabot.execution.models import PositionSpec, TripleBarrierConfig
from nabot.execution.position_manager import OKXPositionManager
from nabot.market.candles import CandleSeries
from nabot.market.store import MarketDataStore
from nabot.okx.client import OKXPerpClient
from nabot.strategy.coordinator import StrategyCoordinator, required_candles_configs
from nabot.types import BookTicker, CloseType, OrderState, OrderType, PositionAction, PositionStatus, TrackedOrder, TradeType, TradingRule


def test_required_candles_deduplicates_45_feeds_with_btc_1d():
    bot_cfg = load_bot_config("conf_okx_multi.yml")
    configs = required_candles_configs(bot_cfg.pairs)
    # 11 pairs x 4 timeframes (5m, 15m, 1h, 4h) + 1 BTC 1d_utc macro feed = 45 unique feeds
    assert len(configs) == 45
    keys = {(c.trading_pair, c.interval) for c in configs}
    assert len(keys) == 45
    assert ("BTC-USDT", "1d_utc") in keys


@pytest.mark.asyncio
async def test_coordinator_chop_regime_recovery_early_stop_and_status():
    cfg = PairConfig(
        id="okx_pmm_btc",
        trading_pair="BTC-USDT",
        total_amount_quote=Decimal("10000"),
        leverage=15,
        signal_mode="human_swing",
        chop_mr_enabled=True,
    )
    client = OKXPerpClient(api_key="k", secret_key="s", passphrase="p", trading_pairs=["BTC-USDT"])
    client.trading_rules["BTC-USDT"] = TradingRule(
        trading_pair="BTC-USDT",
        inst_id="BTC-USDT-SWAP",
        contract_size=Decimal("0.01"),
        min_order_size=Decimal("0.01"),
        min_price_increment=Decimal("0.1"),
        min_base_amount_increment=Decimal("0.01"),
    )
    client._contract_sizes["BTC-USDT"] = Decimal("0.01")
    client._leverage_by_pair["BTC-USDT"] = 15
    client._account_balances["USDT"] = Decimal("10000")
    client._account_available_balances["USDT"] = Decimal("10000")
    client._ready_flags.update({"trading_rules": True, "balances": True, "positions": True})

    store = MarketDataStore(client, required_candles_configs([cfg]))
    store.tickers["BTC-USDT"] = BookTicker(
        trading_pair="BTC-USDT",
        best_bid=Decimal("99995"),
        best_ask=Decimal("100005"),
        updated_at=1000.0,
    )

    # Mock place_order/cancel_order on client
    async def fake_place(**kwargs):
        return TrackedOrder(
            client_order_id="bnt_mock_1",
            trading_pair=kwargs["trading_pair"],
            trade_type=kwargs["side"],
            order_type=kwargs["order_type"],
            amount=kwargs["amount"],
            price=kwargs.get("price") or Decimal("0"),
            position_action=kwargs.get("position_action", PositionAction.OPEN),
            state=OrderState.FILLED,
            executed_amount_base=kwargs["amount"],
            executed_amount_quote=kwargs["amount"] * Decimal("100000"),
        )

    async def fake_cancel(pair, cid):
        return True

    client.place_order = fake_place  # type: ignore[assignment]
    client.cancel_order = fake_cancel  # type: ignore[assignment]

    pm = OKXPositionManager(client, store)
    coord = StrategyCoordinator([cfg], client, store, pm)

    # Open a CHOP_MR position and advance to ACTIVE
    spec = PositionSpec(
        controller_id=cfg.id,
        trading_pair="BTC-USDT",
        side=TradeType.BUY,
        amount=Decimal("0.05"),
        entry_price=Decimal("100000"),
        leverage=3,
        mode="CHOP_MR",
        level_id="chop_mr_buy",
        exit_plan=TripleBarrierConfig(stop_loss=Decimal("0.02"), take_profit=Decimal("0.01"), time_limit=28800),
    )
    pos = await pm.open_position(spec)
    pos.status = PositionStatus.ACTIVE
    pos.open_order = None
    pos.cum_open_filled = Decimal("0.05")
    pos.cum_open_quote = Decimal("5000")

    # Simulate trend regime resuming (regime_dir = +1) -> coordinator must stop CHOP_MR immediately
    ctrl = coord.controllers["BTC-USDT"]
    ctrl.processed_data["regime_dir"] = 1
    stopped = await coord._evaluate_stops(ctrl, now=1050.0)
    assert stopped is True
    assert pos.close_type == CloseType.EARLY_STOP

    structured = coord.get_structured_status()
    assert "okx_pmm_btc" in structured["controllers"]


def test_c7_live_five_pillars_signals_and_core_notional():
    """Verify live causal C7 Pillar 1 (1D macro), Pillar 2 (1H climax RVOL), Pillar 4 (IDIO breakout), Pillar 5 (CORE_TREND)."""
    import pandas as pd
    from controllers.market_making.human_swing import (
        compute_btc_1d_bull,
        core_trend_notional,
        core_trend_snapshot,
        human_swing_snapshot,
    )

    now = 1800000000.0

    def _trend_df(n: int, step_s: int, base: float, slope: float) -> pd.DataFrame:
        ts = np.array([now - (n - i) * step_s for i in range(n)], dtype=np.float64)
        c = base + slope * np.arange(n, dtype=np.float64)
        o = c - slope * 0.4
        h = np.maximum(o, c) + abs(slope) * 0.5 + base * 0.001
        l = np.minimum(o, c) - abs(slope) * 0.5 - base * 0.001
        return pd.DataFrame({"timestamp": ts, "open": o, "high": h, "low": l, "close": c})

    # Pillar 1: BTC 1D bull vs bear
    btc_1d_bull_df = _trend_df(65, 86400, 50000.0, 400.0)
    btc_1d_bear_df = _trend_df(65, 86400, 80000.0, -400.0)
    assert compute_btc_1d_bull(btc_1d_bull_df, now) is True
    assert compute_btc_1d_bull(btc_1d_bear_df, now) is False

    # Construct 5m pullback setup + strong 4H bull trend (guaranteed signal == 1, RSI9 ~44.7, MACD hist > 0)
    c5 = _trend_df(310, 300, 100.0, 0.06)
    peak = float(c5.loc[287, "close"])
    for k, idx in enumerate(range(288, 303), 1):
        val = peak - 0.16 * k
        c5.loc[idx, ["open", "high", "low", "close"]] = [val + 0.03, val + 0.05, val - 0.03, val]
    bot = float(c5.loc[302, "close"])
    for k, idx in enumerate(range(303, 309), 1):
        val = bot + 0.08 * k
        c5.loc[idx, ["open", "high", "low", "close"]] = [val - 0.02, val + 0.03, val - 0.04, val]
    e12_approx = float(c5["close"].ewm(span=12, adjust=False).mean().iloc[308])
    c5.loc[309, ["open", "high", "low", "close"]] = [e12_approx - 0.02, e12_approx + 0.07, e12_approx - 0.05, e12_approx + 0.05]

    c15 = _trend_df(40, 900, 100.0, 0.15)
    c1h = _trend_df(40, 3600, 100.0, 0.50)
    c4h = _trend_df(72, 14400, 80.0, 0.80)
    mid = Decimal(str(round(float(c5["close"].iloc[-1]), 4)))

    cfg = PairConfig(
        id="okx_pmm_sol",
        trading_pair="SOL-USDT",
        total_amount_quote=Decimal("200000"),
        leverage=10,
        signal_mode="human_swing",
        long_only=False,
        risk_frac=Decimal("0.015"),
        swing_tp_pct=Decimal("0.15"),
        tp1_frac=Decimal("0.40"),
        tp1_pct=Decimal("0.020"),
        tp2_frac=Decimal("0.30"),
        tp2_pct=Decimal("0.045"),
        tp2_lock_pct=Decimal("0.015"),
        counter_macro_long_scale=Decimal("0.50"),
        max_rvol_1h=Decimal("1.60"),
        rvol_climax_scale=Decimal("0.40"),
        enable_idio_swing=True,
        idio_trigger_mode="breakout",
        idio_breakout_bars=144,
        idio_er_min=Decimal("0.35"),
        idio_rs12_min=Decimal("0.020"),
        idio_rvol_min=Decimal("1.25"),
        enable_core_trend=True,
        core_trend_risk_pct=Decimal("0.004"),
        core_trend_leverage=3,
        core_trend_atr_mult=Decimal("3.0"),
    )

    # Pillar 1 & 2 verification on primary SWING:
    snap_bull_calm = human_swing_snapshot(
        c5, c15, c1h, c4h, now, mid, cfg,
        precomputed_btc_4h=(True, False),
        precomputed_btc_1d_bull=True,
        precomputed_breadth=(0.80, 0.10, 0.02),
        rvol_1h=1.10,
    )
    snap_bear_1d = human_swing_snapshot(
        c5, c15, c1h, c4h, now, mid, cfg,
        precomputed_btc_4h=(True, False),
        precomputed_btc_1d_bull=False,
        precomputed_breadth=(0.80, 0.10, 0.02),
        rvol_1h=1.10,
    )
    snap_climax = human_swing_snapshot(
        c5, c15, c1h, c4h, now, mid, cfg,
        precomputed_btc_4h=(True, False),
        precomputed_btc_1d_bull=True,
        precomputed_breadth=(0.80, 0.10, 0.02),
        rvol_1h=2.10,
    )
    assert snap_bull_calm.signal == 1
    assert snap_bull_calm.mode == "SWING"
    assert snap_bear_1d.signal == 1
    assert snap_bear_1d.eff_risk_frac == snap_bull_calm.eff_risk_frac * Decimal("0.50")
    assert snap_climax.signal == 1
    assert snap_climax.eff_risk_frac == snap_bull_calm.eff_risk_frac * Decimal("0.40")

    # Pillar 4: IDIO 12h Donchian breakout triggers even without RSI pullback when breadth is below 60%
    c5_brk = _trend_df(310, 300, 100.0, 0.05)
    c5_brk.loc[309, "close"] = float(c5_brk["high"].iloc[165:309].max()) + 1.5
    c5_brk.loc[309, "high"] = c5_brk.loc[309, "close"] + 0.2
    mid_brk = Decimal(str(round(float(c5_brk["close"].iloc[-1]), 4)))
    snap_idio = human_swing_snapshot(
        c5_brk, c15, c1h, c4h, now, mid_brk, cfg,
        precomputed_btc_4h=(False, False),  # BTC neutral -> primary SWING off, IDIO allowed
        precomputed_btc_1d_bull=True,
        precomputed_breadth=(0.30, 0.30, 0.0),
        rvol_1h=1.50,
    )
    assert snap_idio.signal == 1
    assert snap_idio.mode == "IDIO_SWING"
    assert snap_idio.reason == "idio_breakout_long"
    assert snap_idio.eff_risk_frac == Decimal("0.007500")

    # Pillar 5: CORE_TREND 4H Donchian-20 breakout + macro scaling + 3x capped notional
    c4_brk = _trend_df(72, 14400, 80.0, 0.80)
    c4_brk.loc[71, "close"] = float(c4_brk["high"].iloc[51:71].max()) + 2.0
    c4_brk.loc[71, "high"] = c4_brk.loc[71, "close"] + 0.5
    mid_c4 = Decimal(str(round(float(c4_brk["close"].iloc[-1]), 4)))
    cs_bull = core_trend_snapshot(
        c4_brk, now, mid_c4, cfg,
        precomputed_btc_4h=(True, False),
        precomputed_btc_1d_bull=True,
    )
    cs_bear = core_trend_snapshot(
        c4_brk, now, mid_c4, cfg,
        precomputed_btc_4h=(True, False),
        precomputed_btc_1d_bull=False,
    )
    assert cs_bull.signal == 1
    assert cs_bull.reason == "core_trend_4h_donchian_long"
    assert cs_bull.eff_risk_frac == Decimal("0.004000")
    assert cs_bear.eff_risk_frac == Decimal("0.002000")
    # 3x capped notional <= 0.12 * 3 * equity = 36% equity
    nom = core_trend_notional(
        cap=Decimal("200000"),
        equity=Decimal("10000"),
        core_leverage=3,
        eff_risk_frac=cs_bull.eff_risk_frac,
        stop_pct=cs_bull.stop_pct,
    )
    assert Decimal("0") < nom <= Decimal("3600")


@pytest.mark.asyncio
async def test_c7_coordinator_core_trend_slot_isolation():
    """Verify active CORE_TREND positions do NOT consume SWING's max_positions slots, and respect core_trend_max_pos."""
    from controllers.market_making.human_swing import CoreTrendSnapshot, HumanSwingSnapshot

    cfgs = [
        PairConfig(
            id=f"okx_pmm_{p.split('-')[0].lower()}",
            trading_pair=p,
            total_amount_quote=Decimal("200000"),
            leverage=15 if p in ("BTC-USDT", "ETH-USDT") else 10,
            signal_mode="human_swing",
            long_only=False,
            max_positions=1,
            swing_tp_pct=Decimal("0.15"),
            tp1_frac=Decimal("0.40"),
            tp1_pct=Decimal("0.020"),
            tp2_frac=Decimal("0.30"),
            tp2_pct=Decimal("0.045"),
            tp2_lock_pct=Decimal("0.015"),
            enable_core_trend=True,
            core_trend_max_pos=1,
        )
        for p in ("BTC-USDT", "ETH-USDT", "SOL-USDT")
    ]
    client = OKXPerpClient(api_key="k", secret_key="s", passphrase="p", trading_pairs=["BTC-USDT", "ETH-USDT", "SOL-USDT"])
    for p, lev in [("BTC-USDT", 15), ("ETH-USDT", 15), ("SOL-USDT", 10)]:
        client.trading_rules[p] = TradingRule(
            trading_pair=p,
            inst_id=f"{p}-SWAP",
            contract_size=Decimal("0.01"),
            min_order_size=Decimal("0.01"),
            min_price_increment=Decimal("0.01"),
            min_base_amount_increment=Decimal("0.01"),
        )
        client._contract_sizes[p] = Decimal("0.01")
        client._leverage_by_pair[p] = lev
    client._account_balances["USDT"] = Decimal("10000")
    client._account_available_balances["USDT"] = Decimal("10000")
    client._ready_flags.update({"trading_rules": True, "balances": True, "positions": True})

    store = MarketDataStore(client, required_candles_configs(cfgs))
    for p, px in [("BTC-USDT", Decimal("100")), ("ETH-USDT", Decimal("100")), ("SOL-USDT", Decimal("100"))]:
        store.tickers[p] = BookTicker(trading_pair=p, best_bid=px - Decimal("0.02"), best_ask=px + Decimal("0.02"), updated_at=1000.0)

    placed = []

    async def fake_place(**kwargs):
        ord_ = TrackedOrder(
            client_order_id=f"bnt_{len(placed)+1}",
            trading_pair=kwargs["trading_pair"],
            trade_type=kwargs["side"],
            order_type=kwargs["order_type"],
            amount=kwargs["amount"],
            price=kwargs.get("price") or Decimal("100"),
            position_action=kwargs.get("position_action", PositionAction.OPEN),
            state=OrderState.OPEN,
        )
        placed.append(kwargs)
        return ord_

    client.place_order = fake_place  # type: ignore[assignment]
    pm = OKXPositionManager(client, store)
    coord = StrategyCoordinator(cfgs, client, store, pm)

    # 1. BTC opens a CORE_TREND position (core_trend_max_pos=1)
    btc_ctrl = coord.controllers["BTC-USDT"]
    btc_ctrl.snapshot = HumanSwingSnapshot(
        candle_timestamp=1000.0, signal=0, stop_pct=Decimal("0.015"), trail_trig=Decimal("0.015"),
        trail_pb=Decimal("0.005"), atr15=Decimal("0.5"), rsi9=Decimal("55"), er4h=Decimal("0.4"),
        eff_risk_frac=Decimal("0.015"), regime_dir=1, reason="outside_swing_setup",
    )
    btc_ctrl.core_snapshot = CoreTrendSnapshot(
        candle_timestamp=1000.0, signal=1, stop_pct=Decimal("0.05"), take_profit_pct=Decimal("0.50"),
        atr4h=Decimal("1.5"), eff_risk_frac=Decimal("0.004"), reason="core_trend_4h_donchian_long",
    )
    await coord._human_swing_entry(btc_ctrl, now=1050.0)
    assert pm.get_active("BTC-USDT") is not None
    assert pm.get_active("BTC-USDT").spec.mode == "CORE_TREND"

    # 2. ETH tries to open a second CORE_TREND -> blocked by core_trend_max_pos=1
    eth_ctrl = coord.controllers["ETH-USDT"]
    eth_ctrl.snapshot = btc_ctrl.snapshot
    eth_ctrl.core_snapshot = btc_ctrl.core_snapshot
    await coord._human_swing_entry(eth_ctrl, now=1050.0)
    assert pm.get_active("ETH-USDT") is None
    assert eth_ctrl.processed_data["reason"] == "max_core_trend_positions"

    # 3. SOL tries to open a primary SWING (max_positions=1) -> ALLOWED despite BTC holding CORE_TREND!
    sol_ctrl = coord.controllers["SOL-USDT"]
    sol_ctrl.snapshot = HumanSwingSnapshot(
        candle_timestamp=1000.0, signal=1, stop_pct=Decimal("0.015"), trail_trig=Decimal("0.015"),
        trail_pb=Decimal("0.005"), atr15=Decimal("0.5"), rsi9=Decimal("42"), er4h=Decimal("0.4"),
        eff_risk_frac=Decimal("0.015"), regime_dir=1, reason="human_swing_long", atr1h=Decimal("1.0"),
    )
    await coord._human_swing_entry(sol_ctrl, now=1050.0)
    sol_pos = pm.get_active("SOL-USDT")
    assert sol_pos is not None
    assert sol_pos.spec.mode == "SWING"
    assert sol_pos.spec.leverage == 10
    assert sol_pos.spec.exit_plan.tp2_take_profit == Decimal("0.045")
    assert sol_pos.spec.exit_plan.tp2_close_pct == Decimal("0.30")
    assert sol_pos.spec.exit_plan.tp2_be_stop_loss_pct == Decimal("0.015")


@pytest.mark.asyncio
async def test_c9_coordinator_b3_handoff_xsec_and_vr_candles():
    """Verify Nabot StrategyCoordinator C8+C9: CHOP_B3 handoff, XSEC_MOM lifecycle, and 4h candle depth."""
    from types import SimpleNamespace
    from controllers.market_making.human_swing import HumanSwingSnapshot
    from nabot.strategy.coordinator import required_candles_configs

    cfg_xrp = PairConfig(
        id="c9_xrp", trading_pair="XRP-USDT", leverage=10, total_amount_quote=Decimal("200000"),
        signal_mode="human_swing", long_only=False, chop_funding_enabled=True, b3_handoff_same_dir=True,
        enable_xsec_mom=True, xsec_top_k=2, xsec_rebal_hours=48, xsec_leg_margin_ratio=Decimal("0.04"),
        xsec_leverage=Decimal("1.5"), xsec_sl_pct=Decimal("0.35"), vr_low_thresh=Decimal("0.80"),
        breadth_contract_scale=Decimal("0.75"), breadth_edge_thresh=Decimal("0.75"),
    )
    req_cfgs = required_candles_configs([cfg_xrp])
    c4_req = next(c for c in req_cfgs if c.trading_pair == "XRP-USDT" and c.interval == "4h")
    assert c4_req.max_records == 210

    okx = OKXPerpClient(api_key="k", secret_key="s", passphrase="p", trading_pairs=["XRP-USDT"])
    okx.trading_rules["XRP-USDT"] = TradingRule(
        trading_pair="XRP-USDT", inst_id="XRP-USDT-SWAP",
        contract_size=Decimal("0.01"), min_order_size=Decimal("0.01"),
        min_price_increment=Decimal("0.01"), min_base_amount_increment=Decimal("0.01"),
    )
    okx._contract_sizes["XRP-USDT"] = Decimal("0.01")
    okx._leverage_by_pair["XRP-USDT"] = 10
    okx._account_balances["USDT"] = Decimal("10000")
    okx._account_available_balances["USDT"] = Decimal("10000")
    okx._ready_flags.update({"trading_rules": True, "balances": True, "positions": True})

    md = MarketDataStore(okx, req_cfgs)
    md.tickers["XRP-USDT"] = BookTicker("XRP-USDT", Decimal("99.95"), Decimal("100.05"), updated_at=1710000000.0)
    placed = []

    async def fake_place(**kwargs):
        ord_ = TrackedOrder(
            client_order_id=f"bnt_c9_{len(placed)+1}",
            trading_pair=kwargs["trading_pair"],
            trade_type=kwargs["side"],
            order_type=kwargs["order_type"],
            amount=kwargs["amount"],
            price=kwargs.get("price") or Decimal("100"),
            position_action=kwargs.get("position_action", PositionAction.OPEN),
            state=OrderState.OPEN,
        )
        placed.append(kwargs)
        return ord_

    okx.place_order = fake_place  # type: ignore[assignment]
    pm = OKXPositionManager(okx, md)
    coord = StrategyCoordinator([cfg_xrp], okx, md, pm)
    ctrl = coord.controllers["XRP-USDT"]

    # 1. CHOP_B3 enters at 3%/24h; on regime_dir == -1 promotes once via pm.update_barriers; on +1 stops
    ctrl.snapshot = HumanSwingSnapshot(
        candle_timestamp=1709999700, signal=0, stop_pct=Decimal("0.015"), trail_trig=Decimal("0.015"),
        trail_pb=Decimal("0.005"), atr15=Decimal("0.5"), rsi9=Decimal("50"), er4h=Decimal("0.2"),
        eff_risk_frac=Decimal("0.015"), regime_dir=0, reason="regime_neutral",
    )
    ctrl.chop_funding_snapshot = SimpleNamespace(
        candle_timestamp=1709999700, signal=-1, stop_pct=Decimal("0.030"),
        take_profit_pct=Decimal("0.030"), funding_rate=0.0005, funding_z=2.0, reason="chop_b3_short",
    )
    await coord._human_swing_entry(ctrl, now=1710000000.0)
    pos = pm.get_active("XRP-USDT")
    assert pos is not None and pos.spec.mode == "CHOP_B3"
    assert pos.spec.exit_plan.take_profit == Decimal("0.030")
    assert pos.spec.exit_plan.time_limit == 86400
    assert pos.spec.exit_plan.trailing_stop is None

    pos.cum_open_filled = pos.spec.amount
    pos.open_order = None
    pos.status = PositionStatus.ACTIVE
    ctrl.processed_data["regime_dir"] = -1
    stopped = await coord._evaluate_stops(ctrl, now=1710000300.0)
    assert stopped is False
    assert ctrl.processed_data.get("b3_handed_off") is True
    assert pos.b3_handed_off is True
    assert pos.spec.exit_plan.take_profit == Decimal("0.08")
    assert pos.spec.exit_plan.time_limit == 172800

    ctrl.processed_data["regime_dir"] = 1
    stopped_bull = await coord._evaluate_stops(ctrl, now=1710000600.0)
    assert stopped_bull is True
    pm.active_positions.pop("XRP-USDT", None)

    # 2. XSEC_MOM lifecycle: entry -> retained on same signal at next 48h bucket -> yields immediately to SWING
    ctrl.chop_funding_snapshot = None
    rebal_s = 48 * 3600
    t_xsec = float(1000 * rebal_s + 600)
    ctrl.xsec_signal = 1
    ctrl.xsec_ir = 2.1
    ctrl.xsec_bucket = 1000
    ctrl.last_entry_candle = None
    await coord._human_swing_entry(ctrl, now=t_xsec)
    xpos = pm.get_active("XRP-USDT")
    assert xpos is not None and xpos.spec.mode == "XSEC_MOM"
    assert xpos.spec.exit_plan.stop_loss == Decimal("0.35")
    xpos.cum_open_filled = xpos.spec.amount
    xpos.open_order = None
    xpos.status = PositionStatus.ACTIVE
    ctrl.processed_data["xsec_mom_signal"] = 1
    ctrl.processed_data["signal"] = 0
    assert await coord._evaluate_stops(ctrl, now=t_xsec + rebal_s) is False

    ctrl.processed_data["signal"] = -1
    assert await coord._evaluate_stops(ctrl, now=t_xsec + rebal_s + 60) is True
