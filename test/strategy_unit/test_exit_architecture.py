import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import okx_human_trader as trader
from regime_engine import precompute_regime_features


def _build_trending_synthetic_universe(n_bars: int = 1600, seed: int = 7):
    """Build causal 5m OHLCV across all SYMBOLS with uptrends, pullbacks, and follow-through surges."""
    rng = np.random.default_rng(seed)
    ts = list(pd.date_range("2025-01-01 00:00:00+00:00", periods=n_bars, freq="5min"))

    # Start with gentle drift so ema144 > ema288, punctuated by multi-bar cool-offs (pushing
    # RSI9 & MACD down), then controlled recovery bars where macd_hist flips > 0 with RSI9 in
    # [35, 48] and wick testing EMA12/EMA36, followed by multi-percent trend swings.
    rets = np.full(n_bars, 0.00015, dtype=np.float64)
    # 1) Mild 18-bar pullback around bar 600 -> 6-bar recovery -> +4.5% impulse -> -2.2% shakeout
    # 2) Mild 20-bar pullback around bar 880 -> 6-bar recovery -> +1.1% bounce -> -2.6% reversal (SoftBE -> BE_SL)
    # 3) Mild 18-bar pullback around bar 1180 -> 6-bar recovery -> +9.0% trend surge
    events = [
        (600, 618, -0.0012),
        (618, 625, +0.0014),
        (628, 645, +0.0024),
        (655, 675, -0.0011),
        (880, 900, -0.0012),
        (900, 907, +0.0013),
        (910, 916, +0.0016),
        (922, 945, -0.0013),
        (1180, 1198, -0.0011),
        (1198, 1205, +0.0014),
        (1208, 1255, +0.0018),
    ]
    for a, b, val in events:
        if b <= n_bars:
            rets[a:b] = val

    base_wave = 100.0 * np.cumprod(1.0 + rets)
    data = {}
    for sym_idx, sym in enumerate(trader.SYMBOLS):
        scale = 1.0 + 0.01 * sym_idx
        noise = rng.normal(0.0, 0.00015, size=n_bars)
        close = base_wave * scale * np.cumprod(1.0 + noise)
        open_ = np.roll(close, 1)
        open_[0] = close[0] * 0.999
        high = np.maximum(open_, close) * (1.0 + 0.0022)
        low = np.minimum(open_, close) * (1.0 - 0.0022)
        # Deepen wicks slightly during recovery windows so EMA12/36 support retest holds cleanly
        for rec_start, rec_end in ((618, 628), (900, 910), (1198, 1208)):
            if rec_end <= n_bars:
                low[rec_start:rec_end] = np.minimum(open_[rec_start:rec_end], close[rec_start:rec_end]) * 0.994
        vol = np.full(n_bars, 5000.0, dtype=np.float64)

        ema12 = pd.Series(close).ewm(span=12, adjust=False).mean().to_numpy()
        ema36 = pd.Series(close).ewm(span=36, adjust=False).mean().to_numpy()
        ema144 = pd.Series(close).ewm(span=144, adjust=False).mean().to_numpy()
        ema288 = pd.Series(close).ewm(span=288, adjust=False).mean().to_numpy()

        prev_c = np.roll(close, 1)
        prev_c[0] = close[0]
        tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
        atr14 = pd.Series(tr).rolling(14, min_periods=14).mean().to_numpy()

        diff = pd.Series(close).diff()
        ma_up9 = diff.clip(lower=0).ewm(alpha=1.0 / 9, adjust=False).mean()
        ma_dn9 = (-diff.clip(upper=0)).ewm(alpha=1.0 / 9, adjust=False).mean()
        rsi9 = (100.0 - 100.0 / (1.0 + ma_up9 / (ma_dn9 + 1e-9))).to_numpy()

        macd = pd.Series(close).ewm(span=12, adjust=False).mean() - pd.Series(close).ewm(span=26, adjust=False).mean()
        macd_hist = (macd - macd.ewm(span=9, adjust=False).mean()).to_numpy()

        data[sym] = {
            "o": open_,
            "h": high,
            "l": low,
            "c": close,
            "v": vol,
            "ema12": ema12,
            "ema36": ema36,
            "ema144": ema144,
            "ema288": ema288,
            "atr14": atr14,
            "rsi9": rsi9,
            "macd_hist": macd_hist,
        }
    return ts, data


def test_atr1h_feature_zero_lookahead():
    ts, orig_data = _build_trending_synthetic_universe(n_bars=800, seed=11)
    cut = 500
    pert_data = {s: {k: v.copy() for k, v in d.items()} for s, d in orig_data.items()}
    for col in ("o", "h", "l", "c", "v"):
        pert_data["BTC-USDT-SWAP"][col][cut + 1 :] *= 1.45

    f_orig = precompute_regime_features(ts, orig_data, ["BTC-USDT-SWAP"])
    f_pert = precompute_regime_features(ts, pert_data, ["BTC-USDT-SWAP"])

    assert np.array_equal(
        f_orig["BTC-USDT-SWAP"]["atr1h"][: cut + 1],
        f_pert["BTC-USDT-SWAP"]["atr1h"][: cut + 1],
        equal_nan=True,
    )


def test_champion_exit_accounting_and_zero_lookahead():
    ts, orig_data = _build_trending_synthetic_universe(n_bars=1500, seed=23)
    cut_bar = 1050

    cash_o, trades_o, eq_o = trader.run_human_trading_simulation(
        execution="maker",
        exit_execution="taker",
        initial_capital=10000.0,
        regime_filter=True,
        enable_chop_mr=False,
        enable_chop_b3=False,
        trail_mode="chand_1h_live",
        trail_arm_mode="tp1",
        trail_atr_pb_mult=1.5,
        trail_floor_pct=0.005,
        be_trig_pct=0.008,
        be_lock_atr_mult=-0.8,
        tp1_frac=0.50,
        tp1_pct=0.020,
        tp1_is_maker=True,
        tp1_be_lock_pct=0.005,
        swing_tp=0.08,
        max_hold_bars=864,
        struct_sl_tf="15m",
        struct_sl_lookback=8,
        preloaded_data=(ts, orig_data),
    )

    assert len(trades_o) > 0
    assert abs((10000.0 + float(trades_o["net_pnl"].sum())) - cash_o) < 0.05
    assert abs(float(eq_o["equity"].iloc[-1]) - cash_o) < 0.05
    assert cash_o > 0.0

    # Future bars strictly > cut_bar are perturbed violently; bars < cut_bar must match bit-for-bit
    pert_data = {s: {k: v.copy() for k, v in d.items()} for s, d in orig_data.items()}
    for s in trader.SYMBOLS:
        for col in ("o", "h", "l", "c", "ema12", "ema36", "ema144", "ema288", "atr14"):
            pert_data[s][col][cut_bar + 1 :] *= 1.35

    _, trades_p, eq_p = trader.run_human_trading_simulation(
        execution="maker",
        exit_execution="taker",
        initial_capital=10000.0,
        regime_filter=True,
        enable_chop_mr=False,
        enable_chop_b3=False,
        trail_mode="chand_1h_live",
        trail_arm_mode="tp1",
        trail_atr_pb_mult=1.5,
        trail_floor_pct=0.005,
        be_trig_pct=0.008,
        be_lock_atr_mult=-0.8,
        tp1_frac=0.50,
        tp1_pct=0.020,
        tp1_is_maker=True,
        tp1_be_lock_pct=0.005,
        swing_tp=0.08,
        max_hold_bars=864,
        struct_sl_tf="15m",
        struct_sl_lookback=8,
        preloaded_data=(ts, pert_data),
    )

    cut_ts = ts[cut_bar]
    eq_o_pre = eq_o[eq_o["dt"] < cut_ts].reset_index(drop=True)
    eq_p_pre = eq_p[eq_p["dt"] < cut_ts].reset_index(drop=True)
    pd.testing.assert_frame_equal(eq_o_pre, eq_p_pre)

    if len(trades_o) > 0:
        cutoff_str = cut_ts.strftime("%Y-%m-%d %H:%M UTC")
        tr_o_pre = trades_o[trades_o["exit_time"] < cutoff_str].reset_index(drop=True)
        tr_p_pre = trades_p[trades_p["exit_time"] < cutoff_str].reset_index(drop=True)
        pd.testing.assert_frame_equal(tr_o_pre, tr_p_pre)


def test_tp1_partial_exit_and_legacy_flag_accounting():
    ts, data = _build_trending_synthetic_universe(n_bars=1500, seed=42)

    # Test with regime_filter=False to guarantee abundant SWING triggers across SoftBE + TP1 (both Maker & Taker)
    for maker_tp1 in (True, False):
        cash, trades, eq = trader.run_human_trading_simulation(
            execution="maker",
            exit_execution="taker",
            initial_capital=10000.0,
            regime_filter=False,
            enable_chop_mr=False,
            enable_chop_b3=False,
            be_trig_pct=0.008,
            be_lock_atr_mult=-0.8,
            tp1_frac=0.50,
            tp1_pct=0.015,
            tp1_is_maker=maker_tp1,
            tp1_be_lock_pct=0.004,
            trail_mode="chand_1h_live",
            trail_arm_mode="tp1",
            swing_tp=0.08,
            max_hold_bars=864,
            preloaded_data=(ts, data),
        )
        assert len(trades) > 0
        assert abs((10000.0 + float(trades["net_pnl"].sum())) - cash) < 0.05
        assert abs(float(eq["equity"].iloc[-1]) - cash) < 0.05
        assert abs(float(eq["swing_equity"].iloc[-1]) - cash) < 0.05

    # Legacy override should revert swing_tp=0.045 / max_hold_bars=288 and reconcile cash
    cash_leg, trades_leg, eq_leg = trader.run_human_trading_simulation(
        execution="maker",
        exit_execution="taker",
        initial_capital=10000.0,
        regime_filter=False,
        enable_chop_mr=False,
        enable_chop_b3=False,
        legacy_exit=True,
        tp1_frac=0.50,
        be_trig_pct=0.008,
        trail_mode="chand_1h_live",
        swing_tp=0.08,
        max_hold_bars=864,
        preloaded_data=(ts, data),
    )
    assert len(trades_leg) > 0
    assert (trades_leg["hold_bars"] <= 288).all()
    assert not (trades_leg["exit_reason"] == "BE_SL").any()
    assert abs((10000.0 + float(trades_leg["net_pnl"].sum())) - cash_leg) < 0.05
    assert abs(float(eq_leg["equity"].iloc[-1]) - cash_leg) < 0.05
