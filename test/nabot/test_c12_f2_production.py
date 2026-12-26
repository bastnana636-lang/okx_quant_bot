"""Unit tests for Champion C12-F2 (F2_FUSED_FULL_040) and Batch 0 live parity fixes."""

from __future__ import annotations

import time
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from nabot.config.settings import PairConfig, load_bot_config
from nabot.execution.models import ManagedPosition, PositionSpec, TripleBarrierConfig
from nabot.execution.position_manager import OKXPositionManager
from nabot.market.store import MarketDataStore
from nabot.okx.client import OKXPerpClient
from nabot.strategy.coordinator import StrategyCoordinator, required_candles_configs
from nabot.types import (
    BookTicker,
    CandlesConfig,
    CloseType,
    ExchangePosition,
    OrderState,
    OrderType,
    PositionAction,
    PositionSide,
    PositionStatus,
    PriceType,
    TrackedOrder,
    TradeType,
    TradingRule,
)
from controllers.market_making.human_swing import (
    HumanSwingSnapshot,
    core_trend_snapshot,
    human_swing_snapshot,
)
from controllers.market_making.mean_reversion import MeanReversionSettings


def _make_client(pair: str = "BTC-USDT", leverage: int = 5) -> OKXPerpClient:
    client = OKXPerpClient(api_key="ak", secret_key="sk", passphrase="pp", trading_pairs=[pair])
    client._contract_sizes[pair] = Decimal("0.01")
    client._leverage_by_pair[pair] = leverage
    client._account_balances["USDT"] = Decimal("10000")
    client._account_available_balances["USDT"] = Decimal("10000")
    client._ready_flags.update({"trading_rules": True, "balances": True, "positions": True})
    client.trading_rules[pair] = TradingRule(
        trading_pair=pair,
        inst_id=f"{pair}-SWAP",
        contract_size=Decimal("0.01"),
        min_order_size=Decimal("0.01"),
        min_price_increment=Decimal("0.1"),
        min_base_amount_increment=Decimal("0.01"),
        min_notional_size=Decimal("5"),
    )
    return client


def _make_series(n: int, step_s: int, base: float, end_ts: float, drift: float = 0.0, vol: float = 100.0) -> np.ndarray:
    rows = []
    px = base
    start = end_ts - n * step_s
    for i in range(n):
        open_p = px
        close_p = max(1.0, open_p + drift)
        high_p = max(open_p, close_p) + abs(drift) * 0.2 + 0.5
        low_p = max(0.5, min(open_p, close_p) - abs(drift) * 0.2 - 0.5)
        rows.append([start + i * step_s, open_p, high_p, low_p, close_p, vol, vol * close_p, 0.0, 0.0, 0.0])
        px = close_p
    return np.array(rows, dtype=np.float64)


# --- 1. All 11 production YAMLs carry F2 settings ---


def test_all_11_f2_production_configs_load_cleanly():
    cfg = load_bot_config("conf_okx_multi.yml")
    assert len(cfg.pairs) == 11
    core_enabled_pairs = {p.trading_pair for p in cfg.pairs if p.enable_core_trend}
    assert core_enabled_pairs == {"BTC-USDT", "ETH-USDT", "SOL-USDT", "SUI-USDT", "XRP-USDT"}
    for p in cfg.pairs:
        assert p.leverage == 8
        assert p.margin_ratio == Decimal("0.30")
        assert p.swing_tp_pct == Decimal("0.50")
        assert p.core_long_only is True
        assert p.idio_full_guards is True
        assert p.idio_max_rvol_1h == Decimal("2.2")
        assert p.core_yield_to_swing is True
        assert p.non_emerg_maker_exit_timeout_s == 12
        assert p.core_trend_risk_pct == Decimal("0.008")


# --- 2. core_long_only blocks CORE_TREND shorts, allows longs ---


def test_core_long_only_blocks_short_allows_long():
    now = 1_750_000_000.0
    # Ensure completed 4h candle closes before `now`
    end_ts = (int(now) // 14400) * 14400
    c4_down = _make_series(60, 14400, 1000.0, end_ts, drift=-2.0)
    # Break below Donchian low explicitly on last completed bar
    c4_down[-1, 4] = c4_down[-22:-1, 3].min() - 10.0
    c4_down[-1, 3] = c4_down[-1, 4] - 1.0

    s_off = MeanReversionSettings(
        enable_core_trend=True, core_long_only=False, long_only=False
    )
    s_on = MeanReversionSettings(
        enable_core_trend=True, core_long_only=True, long_only=False
    )
    snap_off = core_trend_snapshot(
        c4_down,
        now,
        Decimal(str(c4_down[-1, 4])),
        s_off,
        precomputed_btc_4h=(False, True),
        precomputed_btc_1d_bull=False,
    )
    snap_on = core_trend_snapshot(
        c4_down,
        now,
        Decimal(str(c4_down[-1, 4])),
        s_on,
        precomputed_btc_4h=(False, True),
        precomputed_btc_1d_bull=False,
    )
    assert snap_off.signal == -1
    assert snap_on.signal == 0

    # Upward trend -> long still allowed with core_long_only=True
    c4_up = _make_series(60, 14400, 100.0, end_ts, drift=2.0)
    c4_up[-1, 4] = c4_up[-22:-1, 2].max() + 10.0
    c4_up[-1, 2] = c4_up[-1, 4] + 1.0
    snap_long = core_trend_snapshot(
        c4_up,
        now,
        Decimal(str(c4_up[-1, 4])),
        s_on,
        precomputed_btc_4h=(True, False),
        precomputed_btc_1d_bull=True,
    )
    assert snap_long.signal == 1


# --- 3. idio_full_guards enforces RVOL ceiling, counter-macro scale, crowded FR scale, nominal equity cap ---


def test_idio_full_guards_enforces_rvol_cap_and_risk_scales():
    now = 1_750_000_000.0
    end_5m = (int(now) // 300) * 300
    end_15m = (int(now) // 900) * 900
    end_1h = (int(now) // 3600) * 3600
    end_4h = (int(now) // 14400) * 14400

    # Strong monotonic upward altcoin series (base=1000 so ±0.5 wick is ~0.05% ATR)
    c5 = _make_series(300, 300, 1000.0, end_5m, drift=0.5, vol=100.0)
    c5[-1, 4] = c5[-150:-1, 2].max() + 5.0
    c5[-1, 2] = c5[-1, 4] + 0.5
    c5[-1, 3] = c5[-1, 1] - 0.2
    c15 = _make_series(40, 900, 1000.0, end_15m, drift=1.5, vol=100.0)
    c1h = _make_series(40, 3600, 1000.0, end_1h, drift=6.0, vol=100.0)
    c4 = _make_series(60, 14400, 1000.0, end_4h, drift=24.0, vol=100.0)

    common = dict(
        enable_idio_swing=True,
        idio_trigger_mode="breakout",
        idio_breakout_bars=144,
        idio_er_min=Decimal("0.35"),
        idio_rs12_min=Decimal("0.020"),
        idio_rvol_min=Decimal("1.25"),
        idio_risk_frac=Decimal("0.0075"),
        counter_macro_long_scale=Decimal("0.50"),
        swing_crowd_fr_thresh=Decimal("0.0001"),
        swing_crowd_fr_scale=Decimal("0.50"),
        idio_max_rvol_1h=Decimal("2.2"),
        max_rvol_1h=Decimal("0"),  # Isolate IDIO ceiling check
    )
    mid = Decimal(str(c5[-1, 4]))
    s_off = MeanReversionSettings(**common, idio_full_guards=False)
    s_on = MeanReversionSettings(**common, idio_full_guards=True)

    # Neutral BTC 4h + low breadth -> long_regime_ok=False so IDIO_SWING path runs
    kwargs_base = dict(
        precomputed_btc_4h=(False, False),
        precomputed_btc_1d_bull=False,
        precomputed_breadth=(0.0, 0.0, 0.0),
        precomputed_prev_breadth=(0.0, 0.0, 0.0),
        precomputed_vr_30d=1.0,
        funding_rate=0.0003,
    )

    # Climax RVOL = 4.0 (> 2.2) -> blocked when idio_full_guards=True
    snap_off = human_swing_snapshot(c5, c15, c1h, c4, now, mid, s_off, rvol_1h=4.0, **kwargs_base)
    snap_on = human_swing_snapshot(c5, c15, c1h, c4, now, mid, s_on, rvol_1h=4.0, **kwargs_base)
    assert snap_off.mode == "IDIO_SWING" and snap_off.signal == 1
    assert snap_on.signal == 0

    # Moderate RVOL = 1.6 (<= 2.2) -> allowed, scaled by counter-macro (0.5) * crowded FR (0.5) = 0.25x
    snap_off2 = human_swing_snapshot(c5, c15, c1h, c4, now, mid, s_off, rvol_1h=1.6, **kwargs_base)
    snap_on2 = human_swing_snapshot(c5, c15, c1h, c4, now, mid, s_on, rvol_1h=1.6, **kwargs_base)
    assert snap_off2.mode == "IDIO_SWING" and snap_off2.signal == 1
    assert snap_on2.mode == "IDIO_SWING" and snap_on2.signal == 1
    assert float(snap_on2.eff_risk_frac) == pytest.approx(float(snap_off2.eff_risk_frac) * 0.25, rel=0.05)


@pytest.mark.asyncio
async def test_idio_nominal_equity_cap_applied_when_idio_full_guards():
    cfg = PairConfig(
        id="t_idio",
        trading_pair="SOL-USDT",
        total_amount_quote=Decimal("200000"),
        leverage=5,
        signal_mode="human_swing",
        max_nominal_equity_mult=Decimal("1.5"),
        idio_full_guards=True,
        margin_ratio=Decimal("0.30"),
    )
    client = _make_client("SOL-USDT", leverage=5)
    store = MarketDataStore(client, required_candles_configs([cfg]))
    store.tickers["SOL-USDT"] = BookTicker(
        trading_pair="SOL-USDT", best_bid=Decimal("99.95"), best_ask=Decimal("100.05"), updated_at=1_800_000_000.0
    )
    captured = {}

    import nabot.strategy.coordinator as coord_mod

    orig = coord_mod.human_swing_notional

    def _spy(*args, **kwargs):
        captured["mult"] = kwargs.get("max_nominal_equity_mult")
        return Decimal("500")

    coord_mod.human_swing_notional = _spy
    try:
        pm = OKXPositionManager(client, store, disaster_stop_multiplier=Decimal("0"))
        pm.open_position = AsyncMock()
        coord = StrategyCoordinator([cfg], client, store, pm)
        ctrl = coord.controllers["SOL-USDT"]
        ctrl.snapshot = HumanSwingSnapshot(
            candle_timestamp=1_800_000_000.0,
            signal=1,
            rsi9=Decimal("30"),
            er4h=Decimal("0.45"),
            regime_dir=0,
            atr15=Decimal("0.5"),
            atr1h=Decimal("1.0"),
            atr4h=Decimal("2.0"),
            stop_pct=Decimal("0.01"),
            trail_trig=Decimal("0.02"),
            trail_pb=Decimal("0.01"),
            eff_risk_frac=Decimal("0.0075"),
            reason="idio_breakout",
            mode="IDIO_SWING",
        )
        await coord._human_swing_entry(ctrl, now=1_800_000_000.0)
        assert captured["mult"] == Decimal("1.5")
    finally:
        coord_mod.human_swing_notional = orig


# --- 4. core_yield_to_swing yields CORE_TREND cleanly only when SWING can enter ---


@pytest.mark.asyncio
async def test_core_yield_to_swing_behavior():
    cfg = PairConfig(
        id="t_core",
        trading_pair="BTC-USDT",
        total_amount_quote=Decimal("300000"),
        leverage=5,
        signal_mode="human_swing",
        core_yield_to_swing=True,
        max_positions=1,
        recycle_tp1_slots=False,
    )
    client = _make_client("BTC-USDT", leverage=5)
    md = MagicMock()
    md.ready = True
    md.regime_cache = {"pair_corrs": {"BTC-USDT": 1.0}}
    md.open_risk_meta = {}
    md.get_price_by_type.return_value = Decimal("100000")
    pm = OKXPositionManager(client, md, disaster_stop_multiplier=Decimal("0"))
    pm.stop_position = AsyncMock()
    coord = StrategyCoordinator([cfg], client, md, pm)
    ctrl = coord.controllers["BTC-USDT"]
    ctrl.snapshot = HumanSwingSnapshot(
        candle_timestamp=1_700_000_000.0,
        signal=1,
        rsi9=Decimal("30"),
        er4h=Decimal("0.40"),
        regime_dir=1,
        atr15=Decimal("500"),
        atr1h=Decimal("1000"),
        atr4h=Decimal("2000"),
        stop_pct=Decimal("0.015"),
        trail_trig=Decimal("0.02"),
        trail_pb=Decimal("0.01"),
        eff_risk_frac=Decimal("0.015"),
        reason="swing_long",
        mode="SWING",
    )
    ctrl.processed_data = {"signal": 1, "regime_dir": 1}

    now = 1_700_000_100.0
    pm.active_positions["BTC-USDT"] = ManagedPosition(
        spec=PositionSpec(
            controller_id=cfg.id,
            trading_pair="BTC-USDT",
            side=TradeType.BUY,
            amount=Decimal("0.01"),
            entry_price=Decimal("100000"),
            leverage=5,
            exit_plan=TripleBarrierConfig(stop_loss=Decimal("0.06")),
            mode="CORE_TREND",
            created_at=now - 3600.0,
        ),
        status=PositionStatus.ACTIVE,
        cum_open_filled=Decimal("0.01"),
        cum_open_quote=Decimal("1000"),
    )

    # Blocked when another SWING fills max_positions=1 -> must NOT churn CORE_TREND
    pm.active_positions["ETH-USDT"] = ManagedPosition(
        spec=PositionSpec(
            controller_id="okx_pmm_eth",
            trading_pair="ETH-USDT",
            side=TradeType.BUY,
            amount=Decimal("0.5"),
            entry_price=Decimal("3000"),
            leverage=5,
            exit_plan=TripleBarrierConfig(stop_loss=Decimal("0.02")),
            mode="SWING",
        ),
        status=PositionStatus.ACTIVE,
    )
    assert await coord._evaluate_stops(ctrl, now) is False
    pm.stop_position.assert_not_awaited()

    # Allowed when blocking position is an isolated CHOP_MR slot or clears
    pm.active_positions.pop("ETH-USDT")
    assert await coord._evaluate_stops(ctrl, now) is True
    pm.stop_position.assert_awaited_once_with("BTC-USDT", close_type=CloseType.EARLY_STOP)


# --- 5. E1 non-emergency Maker-first exit & timeout fallback to MARKET; STOP_LOSS always MARKET ---


@pytest.mark.asyncio
async def test_e1_maker_first_close_and_timeout_fallback_and_hard_sl_market():
    client = _make_client("BTC-USDT", leverage=5)
    placed: list[dict] = []
    cancelled: list[str] = []

    async def _place(**kwargs):
        placed.append(kwargs)
        ord_ = TrackedOrder(
            client_order_id=f"bnt_c_{len(placed)}",
            trading_pair=kwargs["trading_pair"],
            trade_type=kwargs["side"],
            order_type=kwargs["order_type"],
            amount=kwargs["amount"],
            price=kwargs.get("price") or Decimal("0"),
            position_action=PositionAction.CLOSE,
            state=OrderState.OPEN,
        )
        return ord_

    async def _cancel(_pair, cid):
        cancelled.append(cid)
        if pos.close_order is not None and pos.close_order.client_order_id == cid:
            pos.close_order.transition_state(OrderState.CANCELED, time.time())
        return True

    client.place_order = AsyncMock(side_effect=_place)
    client.cancel_order = AsyncMock(side_effect=_cancel)
    client.account_positions["BTC-USDT:long"] = ExchangePosition(
        trading_pair="BTC-USDT",
        position_side=PositionSide.LONG,
        amount=Decimal("0.50"),
        entry_price=Decimal("100000"),
    )
    md = MagicMock()
    md.get_price_by_type.side_effect = lambda _c, _p, pt: (
        Decimal("101990") if pt == PriceType.BestBid else Decimal("102010")
    )
    pm = OKXPositionManager(client, md, disaster_stop_multiplier=Decimal("0"))

    spec = PositionSpec(
        controller_id="okx_pmm_btc",
        trading_pair="BTC-USDT",
        side=TradeType.BUY,
        amount=Decimal("0.50"),
        entry_price=Decimal("100000"),
        leverage=5,
        mode="SWING",
        exit_plan=TripleBarrierConfig(stop_loss=Decimal("0.02"), non_emerg_maker_exit_timeout_s=12),
    )
    pos = ManagedPosition(
        spec=spec,
        status=PositionStatus.CLOSING,
        close_type=CloseType.TRAILING_STOP,
        cum_open_filled=Decimal("0.50"),
        cum_open_quote=Decimal("50000"),
        closing_started_at=1000.0,
    )
    pm.active_positions["BTC-USDT"] = pos

    # First step places passive BBO LIMIT_MAKER (sell at ask)
    await pm._step_closing(pos, now=1001.0)
    assert len(placed) == 1
    assert placed[0]["order_type"] == OrderType.LIMIT_MAKER
    assert placed[0]["price"] == Decimal("102010.0")
    assert placed[0]["reduce_only"] is True

    # Before timeout (11s < 12s): stays resting
    await pm._step_closing(pos, now=1011.0)
    assert len(cancelled) == 0
    assert len(placed) == 1

    # At timeout (12s >= 12s): cancels LIMIT_MAKER and falls back to MARKET
    await pm._step_closing(pos, now=1012.5)
    assert cancelled == ["bnt_c_1"]
    assert len(placed) == 2
    assert placed[1]["order_type"] == OrderType.MARKET

    # Hard STOP_LOSS ALWAYS skips Maker-first and submits immediate MARKET
    placed.clear()
    pos_sl = ManagedPosition(
        spec=spec,
        status=PositionStatus.CLOSING,
        close_type=CloseType.STOP_LOSS,
        cum_open_filled=Decimal("0.50"),
        cum_open_quote=Decimal("50000"),
        closing_started_at=2000.0,
    )
    await pm._step_closing(pos_sl, now=2000.1)
    assert len(placed) == 1
    assert placed[0]["order_type"] == OrderType.MARKET


# --- 6. Disaster stop capped safely inside liquidation distance ---


def test_disaster_stop_distance_capped_inside_liquidation():
    client = _make_client("BTC-USDT", leverage=10)
    pm = OKXPositionManager(client, MagicMock(), disaster_stop_multiplier=Decimal("5.0"))
    spec = PositionSpec(
        controller_id="okx_pmm_btc",
        trading_pair="BTC-USDT",
        side=TradeType.BUY,
        amount=Decimal("0.1"),
        entry_price=Decimal("100000"),
        leverage=10,
        exit_plan=TripleBarrierConfig(stop_loss=Decimal("0.05")),  # 5 * 5% = 25% raw -> must cap to 0.8*(0.1-0.005)=7.6%
    )
    pos = ManagedPosition(spec=spec, status=PositionStatus.ACTIVE, cum_open_filled=Decimal("0.1"), cum_open_quote=Decimal("10000"))
    px = pm._disaster_stop_price(pos)
    assert px == Decimal("92400.0")  # 100000 * (1 - 0.076)


# --- 7. Batch 0 parity: rs_er ordering, daily_loss_limit, total equity sizing, global CHOP isolation ---


def test_batch0_rs_er_entry_sort_key_prioritizes_leader_over_alphabetical():
    cfg_ada = PairConfig(id="ada", trading_pair="ADA-USDT", signal_mode="human_swing")
    cfg_sol = PairConfig(id="sol", trading_pair="SOL-USDT", signal_mode="human_swing")
    client = _make_client("ADA-USDT")
    md = MagicMock()
    md.regime_cache = {"pair_rs24": {"ADA-USDT": -0.02, "SOL-USDT": 0.08}}
    pm = OKXPositionManager(client, md, disaster_stop_multiplier=Decimal("0"))
    coord = StrategyCoordinator([cfg_ada, cfg_sol], client, md, pm)

    for pair, er in (("ADA-USDT", Decimal("0.30")), ("SOL-USDT", Decimal("0.45"))):
        coord.controllers[pair].snapshot = HumanSwingSnapshot(
            candle_timestamp=1_700_000_000.0,
            signal=1,
            rsi9=Decimal("30"),
            er4h=er,
            regime_dir=1,
            atr15=Decimal("1"),
            atr1h=Decimal("2"),
            atr4h=Decimal("4"),
            stop_pct=Decimal("0.01"),
            trail_trig=Decimal("0.02"),
            trail_pb=Decimal("0.01"),
            eff_risk_frac=Decimal("0.015"),
            reason="ok",
            mode="SWING",
        )
    ordered = sorted(coord.controllers.values(), key=coord._entry_sort_key)
    assert [c.config.trading_pair for c in ordered] == ["SOL-USDT", "ADA-USDT"]


@pytest.mark.asyncio
async def test_batch0_daily_loss_limit_and_global_chop_isolation():
    cfg = PairConfig(
        id="sol",
        trading_pair="SOL-USDT",
        total_amount_quote=Decimal("200000"),
        leverage=5,
        signal_mode="human_swing",
        daily_loss_limit=Decimal("0.02"),
        chop_mr_enabled=True,
    )
    client = _make_client("SOL-USDT", leverage=5)
    client._account_balances["USDT"] = Decimal("9700")
    client._account_available_balances["USDT"] = Decimal("9700")
    store = MarketDataStore(client, required_candles_configs([cfg]))
    store.tickers["SOL-USDT"] = BookTicker(
        trading_pair="SOL-USDT", best_bid=Decimal("99.95"), best_ask=Decimal("100.05"), updated_at=1_800_000_000.0
    )
    pm = OKXPositionManager(client, store, disaster_stop_multiplier=Decimal("0"))
    pm.open_position = AsyncMock()
    coord = StrategyCoordinator([cfg], client, store, pm)
    ctrl = coord.controllers["SOL-USDT"]

    # Daily loss limit -3% <= -2% halts SWING entry
    coord._daily_utc_day = "2027-01-15"
    coord._daily_start_equity = Decimal("10000")
    ctrl.snapshot = HumanSwingSnapshot(
        candle_timestamp=1_800_000_000.0,
        signal=1,
        rsi9=Decimal("30"),
        er4h=Decimal("0.40"),
        regime_dir=1,
        atr15=Decimal("1"),
        atr1h=Decimal("2"),
        atr4h=Decimal("4"),
        stop_pct=Decimal("0.015"),
        trail_trig=Decimal("0.02"),
        trail_pb=Decimal("0.01"),
        eff_risk_frac=Decimal("0.015"),
        reason="ok",
        mode="SWING",
    )
    await coord._human_swing_entry(ctrl, now=1_800_000_000.0)
    assert ctrl.processed_data["reason"] == "daily_loss_limit_reached"
    pm.open_position.assert_not_awaited()

    # Global CHOP isolation blocks CHOP_MR when any pair is in swing regime
    ctrl.snapshot = HumanSwingSnapshot(
        candle_timestamp=1_800_000_000.0,
        signal=0,
        rsi9=Decimal("35"),
        er4h=Decimal("0.15"),
        regime_dir=0,
        atr15=Decimal("1"),
        atr1h=Decimal("2"),
        atr4h=Decimal("4"),
        stop_pct=Decimal("0.015"),
        trail_trig=Decimal("0.02"),
        trail_pb=Decimal("0.01"),
        eff_risk_frac=Decimal("0.015"),
        reason="neutral",
    )
    ctrl.chop_snapshot = SimpleNamespace(
        candle_timestamp=1_800_000_000.0,
        signal=1,
        stop_pct=Decimal("0.03"),
        take_profit_pct=Decimal("0.03"),
        z_score=Decimal("-2.5"),
    )
    coord._any_swing_regime = True
    await coord._human_swing_entry(ctrl, now=1_800_000_000.0)
    pm.open_position.assert_not_awaited()
