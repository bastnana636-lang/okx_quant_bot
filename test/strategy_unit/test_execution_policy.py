"""Production execution policy unit tests running directly against nabot PairConfig, StrategyCoordinator, and OKXPositionManager."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Optional, Sequence

import pytest
import yaml
from pydantic import ValidationError

from nabot.config.settings import PairConfig
from nabot.execution.models import TripleBarrierConfig
from nabot.execution.position_manager import OKXPositionManager
from nabot.market.store import MarketDataStore
from nabot.okx.client import OKXPerpClient
from nabot.strategy.coordinator import StrategyCoordinator, required_candles_configs
from nabot.types import (
    BookTicker,
    CloseType,
    OrderState,
    OrderType,
    PositionAction,
    PositionStatus,
    TrackedOrder,
    TradeType,
    TradingRule,
)
from controllers.market_making.human_swing import ChopMRSnapshot, HumanSwingSnapshot, human_swing_notional
from controllers.market_making.mean_reversion import ReversionSnapshot
from controllers.market_making.momentum import MomentumSnapshot

ROOT = Path(__file__).resolve().parents[2]
D = Decimal


def _make_live_harness(
    cfgs: Sequence[PairConfig],
    *,
    balance: Decimal = D("10000"),
    avail: Decimal = D("10000"),
    bid: Decimal = D("99.95"),
    ask: Decimal = D("100.05"),
    min_order_size: Decimal = D("0.01"),
    min_notional: Decimal = D("1"),
    leverage_override: Optional[Dict[str, int]] = None,
):
    pairs = [c.trading_pair for c in cfgs]
    client = OKXPerpClient(api_key="k", secret_key="s", passphrase="p", trading_pairs=pairs)
    for c in cfgs:
        p = c.trading_pair
        client.trading_rules[p] = TradingRule(
            trading_pair=p,
            inst_id=f"{p}-SWAP",
            contract_size=min_order_size,
            min_order_size=min_order_size,
            min_price_increment=D("0.01"),
            min_base_amount_increment=min_order_size,
            min_notional_size=min_notional,
        )
        client._contract_sizes[p] = min_order_size
        client._leverage_by_pair[p] = (leverage_override or {}).get(p, c.leverage)
    client._account_balances["USDT"] = balance
    client._account_available_balances["USDT"] = avail
    client._ready_flags.update({"trading_rules": True, "balances": True, "positions": True})

    store = MarketDataStore(client, required_candles_configs(cfgs))
    for p in pairs:
        store.tickers[p] = BookTicker(trading_pair=p, best_bid=bid, best_ask=ask, updated_at=1800000000.0)

    counter = {"n": 0}

    async def fake_place(**kwargs):
        counter["n"] += 1
        return TrackedOrder(
            client_order_id=f"bnt_test_{counter['n']}",
            trading_pair=kwargs["trading_pair"],
            trade_type=kwargs["side"],
            order_type=kwargs["order_type"],
            amount=kwargs["amount"],
            price=kwargs.get("price") or ((bid + ask) / D("2")),
            position_action=kwargs.get("position_action", PositionAction.OPEN),
            state=OrderState.OPEN,
        )

    async def fake_cancel(pair, cid):
        return True

    client.place_order = fake_place  # type: ignore[assignment]
    client.cancel_order = fake_cancel  # type: ignore[assignment]

    pm = OKXPositionManager(client, store)
    coord = StrategyCoordinator(cfgs, client, store, pm)
    return client, store, pm, coord


def test_cash_threshold_is_not_scaled_by_volatility():
    original = TripleBarrierConfig(take_profit_quote=D(".3"), take_profit=D(".01"))
    adjusted = original.new_instance_with_adjusted_volatility(2)
    assert adjusted.take_profit_quote == D(".3")
    assert adjusted.take_profit == D(".02")


@pytest.mark.parametrize("invalid", ["0", "-1", "nan", "inf"])
def test_invalid_quote_threshold_rejected(invalid):
    with pytest.raises(ValidationError):
        TripleBarrierConfig(take_profit_quote=invalid)


def test_fixed_unrealized_tp_quote_must_be_greater_than_one():
    with pytest.raises(ValidationError):
        PairConfig(id="t", fixed_unrealized_tp_quote="1")
    with pytest.raises(ValidationError):
        PairConfig(id="t", fixed_unrealized_tp_quote="0.5")
    assert PairConfig(id="t", fixed_unrealized_tp_quote=None).fixed_unrealized_tp_quote is None
    assert PairConfig(id="t", fixed_unrealized_tp_quote="2.5").fixed_unrealized_tp_quote == D("2.5")


def test_active_configs_use_champion_c7_policy_and_15x_10x_leverage():
    script = yaml.safe_load((ROOT / "conf/scripts/conf_okx_multi.yml").read_text())
    expected = {
        "conf_okx_pmm_btc.yml": (8, D("300000")),
        "conf_okx_pmm_eth.yml": (8, D("300000")),
        "conf_okx_pmm_sol.yml": (8, D("200000")),
        "conf_okx_pmm_doge.yml": (8, D("200000")),
        "conf_okx_pmm_xrp.yml": (8, D("200000")),
        "conf_okx_pmm_ada.yml": (8, D("200000")),
        "conf_okx_pmm_sui.yml": (8, D("200000")),
        "conf_okx_pmm_link.yml": (8, D("200000")),
        "conf_okx_pmm_ltc.yml": (8, D("200000")),
        "conf_okx_pmm_avax.yml": (8, D("200000")),
        "conf_okx_pmm_zec.yml": (8, D("200000")),
    }
    assert set(script["controllers_config"]) == set(expected)
    for name, (lev, cap) in expected.items():
        runtime = PairConfig(**yaml.safe_load((ROOT / "conf/controllers" / name).read_text()))
        assert runtime.leverage == lev
        assert runtime.total_amount_quote == cap
        assert runtime.signal_mode == "human_swing"
        assert runtime.long_only is False
        assert runtime.candles_interval == "5m"
        assert runtime.atr_stop_multiplier == D("2.0")
        assert runtime.min_stop_loss == D("0.008")
        assert runtime.risk_frac == D("0.015")
        assert runtime.max_margin_cap is None
        assert runtime.max_open_risk_pct == D("0.032")
        assert runtime.corr_risk_budget is True
        assert runtime.er4h_soft_thresh == D("0.22")
        assert runtime.er4h_soft_scale == D("0.50")
        assert runtime.max_dist_e144_atr15 == D("0")
        assert runtime.dd_derisk_thresh == D("0.08")
        assert runtime.dd_derisk_scale == D("0.50")
        assert runtime.eq_ma_days == 30
        assert runtime.swing_tp_pct == D("0.50")
        assert runtime.margin_ratio == D("0.30")
        assert runtime.core_long_only is True
        assert runtime.idio_full_guards is True
        assert runtime.idio_max_rvol_1h == D("2.2")
        assert runtime.core_yield_to_swing is True
        assert runtime.non_emerg_maker_exit_timeout_s == 12
        assert runtime.soft_be_trig_pct == D("0")
        assert runtime.soft_be_lock_atr15_mult == D("-99.0")
        assert runtime.tp1_frac == D("0.40")
        assert runtime.tp1_pct == D("0.020")
        assert runtime.tp1_be_lock_pct == D("0.005")
        assert runtime.tp2_frac == D("0.30")
        assert runtime.tp2_pct == D("0.045")
        assert runtime.tp2_lock_pct == D("0.015")
        assert runtime.swing_trail_mode == "chand_1h_live"
        assert runtime.trail_arm_mode == "tp1"
        assert runtime.trail_atr_pb_mult == D("1.5")
        assert runtime.trail_floor_pct == D("0.005")
        assert runtime.adaptive_trail is True
        assert runtime.require_btc_4h is True
        assert runtime.min_breadth_frac == D("0.60")
        assert runtime.cooldown_time == 3600
        assert runtime.time_limit == 259200
        assert runtime.fixed_unrealized_tp_quote is None
        assert runtime.chop_mr_enabled is True
        assert runtime.chop_mr_max_margin_cap is None
        assert runtime.min_regime_age_hours == D("4.0")
        assert runtime.fresh_regime_breadth_exempt == D("0.85")
        assert runtime.recycle_tp1_slots is True
        assert runtime.max_total_swing_positions == 6
        assert runtime.deprioritize_btc_broad is True
        assert runtime.btc_solo_trend is True
        assert runtime.solo_min_er4h == D("0.32")
        assert runtime.solo_risk_scale == D("0.75")
        assert runtime.enable_idio_swing is True
        assert runtime.idio_er_min == D("0.35")
        assert runtime.idio_rs12_min == D("0.020")
        assert runtime.idio_rvol_min == D("1.25")
        assert runtime.idio_risk_frac == D("0.0075")
        assert runtime.counter_macro_long_scale == D("0.50")
        assert runtime.counter_macro_short_scale == D("1.0")
        assert runtime.max_rvol_1h == D("1.45")
        assert runtime.rvol_climax_scale == D("0")
        assert runtime.breadth_contract_scale == D("0.75")
        assert runtime.breadth_edge_thresh == D("0.75")
        assert runtime.eu_session_scale == D("0.50")
        assert runtime.vr_low_thresh == D("0.80")
        assert runtime.vr_low_scale == D("0.50")
        assert runtime.b3_handoff_same_dir is True
        assert runtime.enable_xsec_mom is False
        assert runtime.stop_loss_cooldown_time == 43200
        assert runtime.soft_mult_floor == D("0.30")
        assert runtime.mr_min_net_edge_bps == D("30.0")
        assert runtime.mr_est_friction_bps == D("9.0")
        assert runtime.max_nominal_equity_mult == D("1.5")
        assert runtime.swing_crowd_fr_thresh == D("0.0001")
        assert runtime.swing_crowd_fr_scale == D("0.5")
        assert runtime.long_require_er_min == D("0.25")
        assert runtime.idio_trigger_mode == "breakout"
        assert runtime.idio_breakout_bars == 144
        assert runtime.idio_max_positions == 2
        assert runtime.enable_core_trend is (
            runtime.trading_pair in {"BTC-USDT", "ETH-USDT", "SOL-USDT", "XRP-USDT", "SUI-USDT"}
        )
        assert runtime.core_trend_risk_pct == D("0.008")
        assert runtime.core_trend_leverage == 3
        assert runtime.core_trend_max_pos == 4
        assert runtime.core_trend_atr_mult == D("3.0")
        assert runtime.core_trend_time_limit == 1209600


@pytest.mark.asyncio
async def test_reversion_entry_and_available_margin_cap():
    cfg = PairConfig(id="rev_test", trading_pair="SOL-USDT", total_amount_quote=D("500"), leverage=3, signal_mode="reversion")
    _, _, pm, coord = _make_live_harness([cfg], balance=D("100"), avail=D("10"), bid=D("97.49"), ask=D("97.51"))
    ctrl = coord.controllers["SOL-USDT"]
    ctrl.snapshot = ReversionSnapshot(1799999700, D("100"), D("1"), D(".4"), D("-2.5"), D("-2.5"), 1)
    await coord._evaluate_entry(ctrl, now=1800000000.0)
    pos = pm.get_active("SOL-USDT")
    assert pos is not None
    assert pos.spec.exit_plan.open_order_type == OrderType.LIMIT_MAKER
    assert pos.spec.exit_plan.take_profit_quote == D("0.3")
    assert pos.spec.exit_plan.trailing_stop is None
    # max_avail_notional = 10 * 0.90 * 3 = 27 USDT
    assert pos.spec.amount * pos.spec.entry_price <= D("27")


@pytest.mark.asyncio
async def test_momentum_entry_is_market_buy_without_cash_target():
    cfg = PairConfig(
        id="mom_test", trading_pair="SOL-USDT", total_amount_quote=D("1000"), leverage=5,
        signal_mode="momentum", risk_frac=D("0.02"),
    )
    _, _, pm, coord = _make_live_harness([cfg], balance=D("1000"), avail=D("1000"), bid=D("99.95"), ask=D("100.05"))
    ctrl = coord.controllers["SOL-USDT"]
    ctrl.snapshot = MomentumSnapshot(1799999700, D("0.015"), D("1.0"), D("0.015"), 1)
    await coord._evaluate_entry(ctrl, now=1800000000.0)
    pos = pm.get_active("SOL-USDT")
    assert pos is not None
    assert pos.spec.side == TradeType.BUY
    assert pos.spec.exit_plan.open_order_type == OrderType.MARKET
    assert pos.spec.exit_plan.take_profit_quote is None
    assert pos.spec.exit_plan.trailing_stop is not None


@pytest.mark.asyncio
async def test_unconfirmed_leverage_blocks_entry():
    cfg = PairConfig(id="lev_test", trading_pair="SOL-USDT", total_amount_quote=D("1000"), leverage=10, signal_mode="human_swing")
    _, _, pm, coord = _make_live_harness([cfg], leverage_override={"SOL-USDT": 3})
    ctrl = coord.controllers["SOL-USDT"]
    ctrl.snapshot = HumanSwingSnapshot(
        candle_timestamp=1799999700, signal=1, stop_pct=D("0.015"),
        trail_trig=D("0.015"), trail_pb=D("0.0056"), atr15=D("0.75"),
        rsi9=D("42.0"), er4h=D("0.35"), eff_risk_frac=D("0.015"),
        regime_dir=1, reason="human_swing_long",
    )
    await coord._evaluate_entry(ctrl, now=1800000000.0)
    assert pm.get_active("SOL-USDT") is None
    assert ctrl.processed_data["reason"] == "leverage_not_ready"


@pytest.mark.asyncio
async def test_human_swing_sizing_occupied_margin_and_chop_mr():
    # Equal-risk sizing checks
    assert human_swing_notional(
        cap=D("37500"), equity=D("10000"), leverage=15, eff_risk_frac=D("0.015"),
        stop_pct=D("0.015"), margin_ratio=D("0.20"), max_margin_cap=D("2500"),
    ) == D("10000")
    assert human_swing_notional(
        cap=D("25000"), equity=D("336"), leverage=10, eff_risk_frac=D("0.015"),
        stop_pct=D("0.015"), margin_ratio=D("0.20"), max_margin_cap=D("2500"),
    ) == D("336")

    # Occupied margin: total=10000, avail=1500 -> usable=1500 caps notional
    cfg = PairConfig(
        id="test_occ", trading_pair="SOL-USDT", total_amount_quote=D("200000"), leverage=10,
        signal_mode="human_swing", long_only=False, risk_frac=D("0.015"), swing_tp_pct=D("0.15"),
        chop_mr_enabled=True, chop_mr_leverage=3, chop_mr_margin_ratio=D("0.05"), chop_mr_max_margin_cap=None,
    )
    _, _, pm, coord = _make_live_harness([cfg], balance=D("10000"), avail=D("1500"))
    ctrl = coord.controllers["SOL-USDT"]
    ctrl.snapshot = HumanSwingSnapshot(
        candle_timestamp=1799999700, signal=0, stop_pct=D("0.015"),
        trail_trig=D("0.015"), trail_pb=D("0.0056"), atr15=D("0.75"),
        rsi9=D("35.0"), er4h=D("0.12"), eff_risk_frac=D("0.015"),
        regime_dir=0, reason="regime_neutral",
    )
    ctrl.chop_snapshot = ChopMRSnapshot(
        candle_timestamp=1799999700, signal=1, stop_pct=D("0.03"), take_profit_pct=D("0.15"),
        z_score=D("-2.1"), ema288=D("98.0"), atr15=D("0.75"), er4h=D("0.12"),
        btc_er4h=D("0.11"), regime_dir=0, reason="chop_mr_long_dip",
    )
    await coord._evaluate_entry(ctrl, now=1800000000.0)
    pos = pm.get_active("SOL-USDT")
    assert pos is not None
    assert pos.spec.mode == "CHOP_MR"
    # Batch 0 parity: total_eq=10000 -> 10000 * 0.05 * 3 = 1500 USDT (within avail cap 1500 * 0.90 * 10 = 13500)
    assert D("1450") <= pos.spec.amount * pos.spec.entry_price <= D("1500")


@pytest.mark.asyncio
async def test_human_swing_corr_budget_and_dd_derisking():
    sol_cfg = PairConfig(
        id="test_sol", trading_pair="SOL-USDT", total_amount_quote=D("200000"), leverage=10,
        signal_mode="human_swing", long_only=False, risk_frac=D("0.015"), swing_tp_pct=D("0.15"),
        max_open_risk_pct=D("0.032"), corr_risk_budget=True, dd_derisk_thresh=D("0.08"), dd_derisk_scale=D("0.50"),
    )
    zec_cfg = PairConfig(
        id="test_zec", trading_pair="ZEC-USDT", total_amount_quote=D("200000"), leverage=10,
        signal_mode="human_swing", long_only=False, risk_frac=D("0.015"), swing_tp_pct=D("0.15"),
        max_open_risk_pct=D("0.032"), corr_risk_budget=True, dd_derisk_thresh=D("0.08"), dd_derisk_scale=D("0.50"),
    )
    client, store, pm, coord = _make_live_harness([sol_cfg, zec_cfg], balance=D("10000"), avail=D("9000"))
    store.regime_cache = {"pair_corrs": {"BTC-USDT": 1.0, "ETH-USDT": 0.90, "SOL-USDT": 0.90, "ZEC-USDT": 0.40}}
    store.open_risk_meta = {
        "BTC-USDT": {
            "mode": "SWING", "side": 1, "entry_price": 100.0, "stop_loss": 98.5,
            "trail_trig": 0.016, "trail_pb": 0.006, "peak": 100.0, "trough": 100.0, "amount": 120.0,
        },
        "ETH-USDT": {
            "mode": "SWING", "side": 1, "entry_price": 100.0, "stop_loss": 98.5,
            "trail_trig": 0.016, "trail_pb": 0.006, "peak": 100.0, "trough": 100.0, "amount": 60.0,
        },
    }
    client.account_positions = {
        "btc": SimpleNamespace(trading_pair="BTC-USDT", amount=D("120"), entry_price=D("100"), unrealized_pnl=D("0")),
        "eth": SimpleNamespace(trading_pair="ETH-USDT", amount=D("60"), entry_price=D("100"), unrealized_pnl=D("0")),
    }
    store.equity_state = {"peak_equity": 10000.0, "daily_close": {f"2027-01-{d:02d}": 9800.0 for d in range(3, 15)}}

    snap = HumanSwingSnapshot(
        candle_timestamp=1799999700, signal=1, stop_pct=D("0.015"),
        trail_trig=D("0.015"), trail_pb=D("0.0056"), atr15=D("0.75"),
        rsi9=D("42.0"), er4h=D("0.35"), eff_risk_frac=D("0.015"),
        regime_dir=1, reason="human_swing_long",
    )
    sol_ctrl = coord.controllers["SOL-USDT"]
    sol_ctrl.snapshot = snap
    await coord._evaluate_entry(sol_ctrl, now=1800000000.0)
    sol_pos = pm.get_active("SOL-USDT")
    assert sol_pos is not None
    sol_amt = sol_pos.spec.amount
    pm.active_positions.pop("SOL-USDT")

    zec_ctrl = coord.controllers["ZEC-USDT"]
    zec_ctrl.snapshot = snap
    await coord._evaluate_entry(zec_ctrl, now=1800000000.0)
    zec_pos = pm.get_active("ZEC-USDT")
    assert zec_pos is not None
    # Low-correlation ZEC (0.40) receives strictly higher risk budget & size than high-corr SOL (0.90)
    assert zec_ctrl.processed_data["eff_risk_frac"] > sol_ctrl.processed_data["eff_risk_frac"]
    assert zec_pos.spec.amount > sol_amt
    pm.active_positions.pop("ZEC-USDT")

    # Simulate 11% drawdown below peak & 30d MA -> dd_risk_mult drops to 0.5000
    client.account_positions = {}
    store.open_risk_meta = {}
    client._account_balances["USDT"] = D("8900")
    client._account_available_balances["USDT"] = D("8900")
    zec_ctrl.last_entry_candle = None
    await coord._evaluate_entry(zec_ctrl, now=1800000000.0)
    assert zec_ctrl.processed_data["dd_risk_mult"] == D("0.5000")
    assert zec_ctrl.processed_data["eff_risk_frac"] == D("0.007500")


@pytest.mark.asyncio
async def test_human_swing_champion_c7_exit_barriers_configured_from_yaml():
    cfg_data = yaml.safe_load((ROOT / "conf/controllers/conf_okx_pmm_btc.yml").read_text())
    cfg_data["id"] = "test_champ_btc"
    cfg = PairConfig(**cfg_data)
    _, _, pm, coord = _make_live_harness([cfg], bid=D("99.98"), ask=D("100.02"))
    ctrl = coord.controllers["BTC-USDT"]
    ctrl.snapshot = HumanSwingSnapshot(
        candle_timestamp=1799999700, signal=1, stop_pct=D("0.015"),
        trail_trig=D("0.015"), trail_pb=D("0.0056"), atr15=D("0.75"),
        rsi9=D("42.0"), er4h=D("0.35"), eff_risk_frac=D("0.015"),
        regime_dir=1, reason="human_swing_long", atr1h=D("1.20"), atr4h=D("2.40"),
    )
    await coord._evaluate_entry(ctrl, now=1800000000.0)
    pos = pm.get_active("BTC-USDT")
    assert pos is not None
    tb = pos.spec.exit_plan
    assert tb.take_profit == D("0.50")
    assert tb.non_emerg_maker_exit_timeout_s == 12
    assert tb.time_limit == 259200
    assert tb.soft_be_trigger_pct is None
    assert tb.tp1_take_profit == D("0.020")
    assert tb.tp1_close_pct == D("0.40")
    assert tb.tp1_be_stop_loss_pct == D("0.005")
    assert tb.tp2_take_profit == D("0.045")
    assert tb.tp2_close_pct == D("0.30")
    assert tb.tp2_be_stop_loss_pct == D("0.015")
    assert tb.trailing_arm_on_tp1 is True
    assert tb.trailing_floor_pct == D("0.005")
    assert tb.chandelier_atr1h_mult == D("1.5")
    assert tb.use_gross_pnl_triggers is True
    assert tb.trailing_stop.activation_price == D("0.020")
    assert abs(tb.trailing_stop.trailing_delta - D("0.018004")) <= D("0.00001")
