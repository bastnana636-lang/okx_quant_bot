"""Unit tests for the retained optimal CHOP_MR + B3 strategy, funding causality, and live controller parity."""

from __future__ import annotations

from decimal import Decimal
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from nabot.config.settings import PairConfig
from nabot.execution.position_manager import OKXPositionManager
from nabot.market.store import MarketDataStore
from nabot.okx.client import OKXPerpClient
from nabot.strategy.coordinator import StrategyCoordinator, required_candles_configs
from nabot.types import BookTicker, CloseType, OrderState, PositionAction, PositionStatus, TrackedOrder, TradeType, TradingRule
from chop_strategies import (
    ChopStrategyConfig,
    load_causal_funding_arrays,
    precompute_chop_b3_features,
)
from controllers.market_making.human_swing import ChopFundingSnapshot, chop_funding_snapshot
from controllers.market_making.mean_reversion import MeanReversionSettings
from okx_human_trader import SYMBOLS, run_human_trading_simulation
from regime_engine import precompute_regime_features
from test.strategy_unit.test_regime_engine import _make_synthetic_market


def _full_synthetic_11(n_bars: int = 2400, seed: int = 123):
    ts, _, base = _make_synthetic_market(n_bars=n_bars, seed=seed)
    full = {}
    for idx, sym in enumerate(SYMBOLS):
        src = base[list(base.keys())[idx % len(base)]]
        sd = {k: v.copy() for k, v in src.items()}
        c = pd.Series(sd["c"])
        diff = c.diff()
        up = diff.clip(lower=0.0)
        dn = -diff.clip(upper=0.0)
        ma_up = up.ewm(alpha=1.0 / 9.0, adjust=False).mean()
        ma_dn = dn.ewm(alpha=1.0 / 9.0, adjust=False).mean()
        sd["rsi9"] = (100.0 - (100.0 / (1.0 + ma_up / (ma_dn + 1e-9)))).to_numpy()
        macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
        sd["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()).to_numpy()
        full[sym] = sd
    return ts, full


def test_chop_b3_zero_lookahead_features():
    """Perturbing bars strictly after cut MUST NOT change any CHOP_B3 feature <= cut."""
    ts, data_orig = _full_synthetic_11(n_bars=2200, seed=41)
    reg_orig = precompute_regime_features(ts, data_orig, SYMBOLS)
    cfg = ChopStrategyConfig()
    b_orig = precompute_chop_b3_features(ts, data_orig, SYMBOLS, reg_orig, cfg, need_funding=False)

    cut = 1600
    data_pert = {}
    for sym in SYMBOLS:
        sd = {k: v.copy() for k, v in data_orig[sym].items()}
        for k in ("o", "h", "l", "c", "v", "ema144", "ema288", "rsi9", "macd_hist"):
            sd[k][cut + 1 :] *= 3.0
        data_pert[sym] = sd
    reg_pert = precompute_regime_features(ts, data_pert, SYMBOLS)
    b_pert = precompute_chop_b3_features(ts, data_pert, SYMBOLS, reg_pert, cfg, need_funding=False)

    for key in ("atr15_pct", "er4h"):
        assert np.array_equal(b_orig[key][:, : cut + 1], b_pert[key][:, : cut + 1], equal_nan=True), f"Leak in {key}"
    assert np.array_equal(b_orig["btc_non_trend"][: cut + 1], b_pert["btc_non_trend"][: cut + 1])


def test_causal_funding_alignment_boundary(tmp_path):
    """Funding settlement at exact bar_end_dt must NOT leak into that bar; only strictly earlier settlements appear."""
    ts = list(pd.date_range("2026-01-01 07:50:00+00:00", periods=4, freq="5min"))
    t_00 = int(pd.Timestamp("2026-01-01 00:00:00+00:00").timestamp() * 1000)
    t_08 = int(pd.Timestamp("2026-01-01 08:00:00+00:00").timestamp() * 1000)
    pd.DataFrame({"fundingTime": [t_00, t_08], "fundingRate": [0.0001, 0.0009]}).to_csv(
        tmp_path / "BTC-USDT-SWAP_funding_2years.csv", index=False
    )
    res = load_causal_funding_arrays(ts, ["BTC-USDT-SWAP", "ETH-USDT-SWAP"], funding_dir=tmp_path)
    fr = res["latest_fr"][0]
    assert abs(fr[0] - 0.0001) < 1e-12
    assert abs(fr[1] - 0.0001) < 1e-12  # 07:55 close must NOT see 08:00 settlement
    assert abs(fr[2] - 0.0009) < 1e-12  # 08:00 close sees 08:00 settlement


def test_chop_mr_and_b3_accounting_and_swing_isolation():
    """Retained CHOP_MR, CHOP_B3, and CHOP_MR+B3 preserve exact PnL accounting and SWING isolation."""
    ts, full = _full_synthetic_11(n_bars=2200, seed=77)
    reg = precompute_regime_features(ts, full, SYMBOLS)
    bundle = precompute_chop_b3_features(ts, full, SYMBOLS, reg, ChopStrategyConfig(), need_funding=True)

    cash_sw, tr_sw, _ = run_human_trading_simulation(
        period="2years",
        enable_chop_mr=False,
        enable_chop_b3=False,
        signal_ranking="none",
        preloaded_data=(ts, full),
        precomputed_regime=reg,
    )
    sw_only = tr_sw[tr_sw["mode"] == "SWING"].reset_index(drop=True)

    for kw in (
        dict(enable_chop_mr=True, enable_chop_b3=False, chop_cfg=None),
        dict(enable_chop_mr=False, enable_chop_b3=True, chop_cfg=ChopStrategyConfig()),
        dict(enable_chop_mr=True, enable_chop_b3=True, chop_cfg=None),
    ):
        cash_val, tdf, eqdf = run_human_trading_simulation(
            period="2years",
            signal_ranking="none",
            isolate_swing_equity=True,
            preloaded_data=(ts, full),
            precomputed_regime=reg,
            precomputed_chop_bundle=bundle,
            **kw,
        )
        pnl_sum = float(tdf["net_pnl"].sum()) if len(tdf) else 0.0
        assert abs((10000.0 + pnl_sum) - cash_val) < 0.05
        assert abs(float(eqdf["equity"].iloc[-1]) - cash_val) < 0.05
        sw_cur = tdf[tdf["mode"] == "SWING"].reset_index(drop=True)
        assert len(sw_cur) == len(sw_only)
        if len(sw_only) > 0:
            assert np.allclose(sw_cur["net_pnl"].to_numpy(), sw_only["net_pnl"].to_numpy(), atol=1e-6)


def test_chop_funding_snapshot_causality_and_isolation():
    now = 1800000000.0
    settings = MeanReversionSettings(
        signal_mode="human_swing",
        chop_funding_enabled=True,
        max_stop_loss=Decimal("0.20"),
    )
    end_4h = int(now // 14400) * 14400 - 14400
    ts4 = end_4h - (72 - 1 - np.arange(72)) * 14400
    c4 = 100.0 + np.where(np.arange(72) % 2 == 0, 0.4, -0.4)
    c4[-1] = 100.1
    df4 = pd.DataFrame({"timestamp": ts4, "open": c4, "high": c4 + 0.5, "low": c4 - 0.5, "close": c4})

    end_15m = int(now // 900) * 900 - 900
    ts15 = end_15m - (40 - 1 - np.arange(40)) * 900
    df15 = pd.DataFrame({"timestamp": ts15, "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0})

    end_5m = int(now // 300) * 300 - 300
    ts5 = end_5m - (200 - 1 - np.arange(200)) * 300
    c5 = 90.0 + np.linspace(0.0, 20.0, 200)
    o5 = np.roll(c5, 1)
    o5[0] = c5[0]
    o5[-1] = c5[-1] + 0.5
    c5[-1] = c5[-1] - 0.2
    df5 = pd.DataFrame({"timestamp": ts5, "open": o5, "high": np.maximum(o5, c5) + 0.1, "low": np.minimum(o5, c5) - 0.1, "close": c5})

    df5_unclosed = pd.concat([
        df5,
        pd.DataFrame({"timestamp": [now], "open": [50.0], "high": [51.0], "low": [49.0], "close": [49.5]}),
    ], ignore_index=True)

    snap = chop_funding_snapshot(df5, df15, df4, now, 0.00020, 1.8, settings, regime_dir=0, btc_candles_4h=df4)
    snap_unclosed = chop_funding_snapshot(df5_unclosed, df15, df4, now, 0.00020, 1.8, settings, regime_dir=0, btc_candles_4h=df4)
    assert isinstance(snap, ChopFundingSnapshot)
    assert snap == snap_unclosed
    assert snap.signal == -1
    assert snap.reason == "chop_funding_short_exhaustion"

    assert chop_funding_snapshot(df5, df15, df4, now, 0.00020, 1.8, settings, regime_dir=-1, btc_candles_4h=df4).signal == 0
    assert chop_funding_snapshot(df5, df15, df4, now, 0.00005, 0.2, settings, regime_dir=0, btc_candles_4h=df4).signal == 0
    assert chop_funding_snapshot(
        df5, df15, df4, now, 0.00020, 1.8, settings, regime_dir=0, precomputed_btc_state=(True, False, 0.05)
    ).signal == 0


@pytest.mark.asyncio
async def test_coordinator_chop_b3_entry_and_regime_flatten():
    cfg = PairConfig(
        id="test_b3", trading_pair="SOL-USDT", total_amount_quote=Decimal("25000"), leverage=10,
        signal_mode="human_swing", long_only=False, risk_frac=Decimal("0.015"), swing_tp_pct=Decimal("0.15"),
        cooldown_time=3600, stop_loss_cooldown_time=3600, time_limit=86400, executor_refresh_time=300,
        chop_mr_enabled=True, chop_funding_enabled=True,
    )
    client = OKXPerpClient(api_key="k", secret_key="s", passphrase="p", trading_pairs=["SOL-USDT"])
    client.trading_rules["SOL-USDT"] = TradingRule(
        trading_pair="SOL-USDT", inst_id="SOL-USDT-SWAP", contract_size=Decimal("0.01"),
        min_order_size=Decimal("0.01"), min_price_increment=Decimal("0.01"), min_base_amount_increment=Decimal("0.01"),
    )
    client._contract_sizes["SOL-USDT"] = Decimal("0.01")
    client._leverage_by_pair["SOL-USDT"] = 10
    client._account_balances["USDT"] = Decimal("10000")
    client._account_available_balances["USDT"] = Decimal("9000")
    client._ready_flags.update({"trading_rules": True, "balances": True, "positions": True})

    store = MarketDataStore(client, required_candles_configs([cfg]))
    store.tickers["SOL-USDT"] = BookTicker(
        trading_pair="SOL-USDT", best_bid=Decimal("99.95"), best_ask=Decimal("100.05"), updated_at=1800000000.0,
    )

    async def fake_place(**kwargs):
        return TrackedOrder(
            client_order_id="bnt_b3_1", trading_pair=kwargs["trading_pair"], trade_type=kwargs["side"],
            order_type=kwargs["order_type"], amount=kwargs["amount"], price=kwargs.get("price") or Decimal("100.05"),
            position_action=kwargs.get("position_action", PositionAction.OPEN), state=OrderState.FILLED,
            executed_amount_base=kwargs["amount"], executed_amount_quote=kwargs["amount"] * Decimal("100.05"),
        )

    async def fake_cancel(pair, cid):
        return True

    client.place_order = fake_place  # type: ignore[assignment]
    client.cancel_order = fake_cancel  # type: ignore[assignment]

    pm = OKXPositionManager(client, store)
    coord = StrategyCoordinator([cfg], client, store, pm)
    ctrl = coord.controllers["SOL-USDT"]
    ctrl.snapshot = SimpleNamespace(
        candle_timestamp=1800000000.0, signal=0, stop_pct=Decimal("0.015"),
        trail_trig=Decimal("0.015"), trail_pb=Decimal("0.0056"), atr15=Decimal("0.75"),
        rsi9=Decimal("64.0"), er4h=Decimal("0.20"), eff_risk_frac=Decimal("0.015"),
        regime_dir=0, reason="regime_neutral",
    )
    ctrl.chop_snapshot = None
    ctrl.chop_funding_snapshot = ChopFundingSnapshot(
        candle_timestamp=1800000000.0, signal=-1, stop_pct=Decimal("0.03"),
        take_profit_pct=Decimal("0.030"), funding_rate=Decimal("0.0002"),
        funding_z=Decimal("1.8"), ema144=Decimal("98.0"), rsi9=Decimal("64.0"),
        atr15=Decimal("0.75"), er4h=Decimal("0.20"), regime_dir=0,
        reason="chop_funding_short_exhaustion",
    )

    await coord._human_swing_entry(ctrl, now=1800000000.0)
    pos = pm.get_active("SOL-USDT")
    assert pos is not None
    assert pos.spec.mode == "CHOP_B3"
    assert pos.spec.level_id == "chop_b3_sell"
    assert pos.spec.side == TradeType.SELL
    assert pos.spec.exit_plan.take_profit == Decimal("0.030")
    assert pos.spec.exit_plan.trailing_stop is None
    # Batch 0 parity: sized off total equity (10000 * 0.05 * 3 = 1500), capped by avail * 0.90 * lev
    assert Decimal("1450") <= pos.spec.amount * pos.spec.entry_price <= Decimal("1500")

    # Mark position active & filled -> trend regime resumes -> coordinator flattens immediately
    pos.status = PositionStatus.ACTIVE
    pos.open_order = None
    pos.cum_open_filled = pos.spec.amount
    pos.cum_open_quote = pos.spec.amount * pos.spec.entry_price
    ctrl.processed_data = {"signal": 1, "chop_mr_signal": 0, "chop_funding_signal": 0, "regime_dir": 1}
    stopped = await coord._evaluate_stops(ctrl, now=1800000010.0)
    assert stopped is True
    assert pos.close_type == CloseType.EARLY_STOP
