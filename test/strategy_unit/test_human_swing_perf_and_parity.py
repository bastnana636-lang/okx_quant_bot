import time
from decimal import Decimal

import numpy as np
import pandas as pd

from controllers.market_making.human_swing import (
    ChopMRSnapshot,
    HumanSwingSnapshot,
    chop_mr_notional,
    chop_mr_snapshot,
    compute_btc_4h_regime,
    compute_btc_4h_state,
    compute_market_breadth,
    human_swing_snapshot,
)
from controllers.market_making.mean_reversion import MeanReversionSettings

NOW = 1800000000.0


def _make_ohlcv_df(n: int, interval_s: int, now: float, base: float, drift: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    end_ts = int(now // interval_s) * interval_s - interval_s
    ts = end_ts - (n - 1 - np.arange(n)) * interval_s
    steps = rng.normal(drift, base * 0.002, size=n)
    close = np.maximum(base + np.cumsum(steps), base * 0.2)
    open_ = np.roll(close, 1)
    open_[0] = close[0] * 0.999
    spread = np.abs(rng.normal(base * 0.0015, base * 0.0005, size=n)) + base * 0.0004
    high = np.maximum(open_, close) + spread
    low = np.maximum(np.minimum(open_, close) - spread, 1e-6)
    return pd.DataFrame({
        "timestamp": ts.astype(float),
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
    })


def _ref_completed_frame(df: pd.DataFrame, interval_s: int, now: float, required: int) -> pd.DataFrame:
    frame = df[["timestamp", "open", "high", "low", "close"]].copy()
    for col in ("timestamp", "open", "high", "low", "close"):
        frame[col] = pd.to_numeric(frame[col], errors="raise")
    frame = frame.sort_values("timestamp").drop_duplicates(subset=["timestamp"])
    frame = frame[frame["timestamp"] + interval_s <= now].reset_index(drop=True)
    if len(frame) < required:
        raise ValueError("Warming up completed candles")
    return frame


def _ref_wilder_atr(frame: pd.DataFrame, period: int) -> float:
    tr1 = frame["high"] - frame["low"]
    tr2 = (frame["high"] - frame["close"].shift(1)).abs()
    tr3 = (frame["low"] - frame["close"].shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return float(tr.ewm(alpha=1.0 / period, adjust=False).mean().iloc[-1])


def _ref_wilder_rsi(close: pd.Series, period: int = 9) -> float:
    delta = close.diff()
    up = delta.clip(lower=0.0)
    down = -delta.clip(upper=0.0)
    ma_up = up.ewm(alpha=1.0 / period, adjust=False).mean()
    ma_down = down.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = ma_up / (ma_down + 1e-9)
    return float((100.0 - (100.0 / (1.0 + rs))).iloc[-1])


def _ref_4h_structure(df4h: pd.DataFrame):
    c4 = df4h["close"]
    e20 = c4.ewm(alpha=2.0 / 21.0, adjust=False).mean()
    e50 = c4.ewm(alpha=2.0 / 51.0, adjust=False).mean()
    bull = bool(float(c4.iloc[-1]) > float(e20.iloc[-1]) and float(e20.iloc[-1]) > float(e50.iloc[-1]) and float(e20.iloc[-1]) > float(e20.iloc[-2]))
    bear = bool(float(c4.iloc[-1]) < float(e20.iloc[-1]) and float(e20.iloc[-1]) < float(e50.iloc[-1]) and float(e20.iloc[-1]) < float(e20.iloc[-2]))
    er_net = abs(float(c4.iloc[-1] - c4.iloc[-19]))
    er_path = float(c4.diff().abs().tail(18).sum())
    er4h_18 = (er_net / er_path) if er_path > 1e-12 else 0.0
    return bull, bear, er4h_18


def _ref_breadth(peer_feeds, now: float):
    if not peer_feeds:
        return 1.0, 1.0, 0.0
    bull_votes, bear_votes, ret12 = [], [], []
    for raw1h, raw4h in peer_feeds.values():
        try:
            f1 = _ref_completed_frame(raw1h, 3600, now, 21)
            f4 = _ref_completed_frame(raw4h, 14400, now, 21)
        except ValueError:
            continue
        e20_1 = float(f1["close"].ewm(alpha=2.0 / 21.0, adjust=False).mean().iloc[-1])
        e20_4 = float(f4["close"].ewm(alpha=2.0 / 21.0, adjust=False).mean().iloc[-1])
        c1 = float(f1["close"].iloc[-1])
        c4 = float(f4["close"].iloc[-1])
        bull_votes.append(1.0 if (c1 > e20_1 and c4 > e20_4) else 0.0)
        bear_votes.append(1.0 if (c1 < e20_1 and c4 < e20_4) else 0.0)
        if len(f1) >= 13 and float(f1["close"].iloc[-13]) > 0:
            ret12.append(c1 / float(f1["close"].iloc[-13]) - 1.0)
    if not bull_votes:
        return 0.0, 0.0, 0.0
    return float(np.mean(bull_votes)), float(np.mean(bear_votes)), (float(np.median(ret12)) if ret12 else 0.0)


def _ref_snapshot(c5, c15, c1h, c4h, now, mid, settings, btc4h=None, peer_feeds=None, same_side_unprotected_count=0):
    f5 = _ref_completed_frame(c5, 300, now, 290)
    f15 = _ref_completed_frame(c15, 900, now, max(settings.atr_length + 2, 16))
    f1h = _ref_completed_frame(c1h, 3600, now, 22)
    f4 = _ref_completed_frame(c4h, 14400, now, 52)
    s5 = f5["close"]
    e12 = float(s5.ewm(alpha=2.0 / 13.0, adjust=False).mean().iloc[-1])
    e36 = float(s5.ewm(alpha=2.0 / 37.0, adjust=False).mean().iloc[-1])
    e144 = float(s5.ewm(alpha=2.0 / 145.0, adjust=False).mean().iloc[-1])
    e288 = float(s5.ewm(alpha=2.0 / 289.0, adjust=False).mean().iloc[-1])
    rsi9 = _ref_wilder_rsi(s5, period=9)
    macd_line = s5.ewm(alpha=2.0 / 13.0, adjust=False).mean() - s5.ewm(alpha=2.0 / 27.0, adjust=False).mean()
    macd_sig = float(macd_line.ewm(alpha=2.0 / 10.0, adjust=False).mean().iloc[-1])
    macd_hist = float(macd_line.iloc[-1]) - macd_sig
    c_last = float(s5.iloc[-1])
    o_last = float(f5["open"].iloc[-1])
    h_last = float(f5["high"].iloc[-1])
    l_last = float(f5["low"].iloc[-1])

    raw_long = (
        c_last > e144 > e288
        and (l_last <= e12 * 1.002 or l_last <= e36 * 1.002)
        and c_last > o_last and c_last > e12
        and macd_hist > 0.0 and 32.0 <= rsi9 <= 50.0
    )
    raw_short = (
        c_last < e144 < e288
        and (h_last >= e12 * 0.998 or h_last >= e36 * 0.998)
        and c_last < o_last and c_last < e12
        and macd_hist < 0.0 and 50.0 <= rsi9 <= 68.0
    )

    atr15 = _ref_wilder_atr(f15, period=settings.atr_length)
    atr1h = _ref_wilder_atr(f1h, period=settings.atr_length)
    atr4h = _ref_wilder_atr(f4, period=settings.atr_length)
    atr15_pct = atr15 / float(mid)
    stop_pct_f = max(float(settings.min_stop_loss), float(settings.atr_stop_multiplier) * atr15_pct)
    if settings.adaptive_trail:
        trig_f = float(np.clip(float(settings.trail_atr_mult) * atr15_pct,
                               float(settings.trail_trig_min), float(settings.trail_trig_max)))
        pb_f = float(np.clip(trig_f * float(settings.trail_pb_ratio),
                             float(settings.trail_pb_min), float(settings.trail_pb_max)))
    else:
        trig_f = float(settings.trail_trig_max)
        pb_f = float(settings.trail_pb_max)

    sym_bull, sym_bear, er4h_18 = _ref_4h_structure(f4)
    if settings.require_btc_4h and btc4h is not None:
        btc_bull, btc_bear, _ = _ref_4h_structure(_ref_completed_frame(btc4h, 14400, now, 52))
    else:
        btc_bull, btc_bear = sym_bull, sym_bear
    bull_frac, bear_frac, med_ret12 = _ref_breadth(peer_feeds or {}, now)
    min_b = float(settings.min_breadth_frac)
    long_ok = sym_bull and btc_bull and bull_frac >= min_b and med_ret12 > 0.0
    short_ok = sym_bear and btc_bear and bear_frac >= min_b and med_ret12 < 0.0
    regime_dir = 1 if long_ok else (-1 if short_ok else 0)

    signal = 0
    reason = "outside_swing_setup"
    if raw_long:
        if not long_ok:
            reason = "regime_filtered_long"
        else:
            dist = (c_last - e144) / max(atr15, 1e-9)
            if float(settings.max_dist_e144_atr15) > 0 and dist > float(settings.max_dist_e144_atr15):
                reason = "overextended_ema144"
            else:
                signal, reason = 1, "human_swing_long"
    elif raw_short:
        if settings.long_only:
            reason = "long_only_blocked_short"
        elif not short_ok:
            reason = "regime_filtered_short"
        else:
            dist = (e144 - c_last) / max(atr15, 1e-9)
            if float(settings.max_dist_e144_atr15) > 0 and dist > float(settings.max_dist_e144_atr15):
                reason = "overextended_ema144"
            else:
                signal, reason = -1, "human_swing_short"
    elif regime_dir == 0:
        reason = "regime_neutral"

    eff_risk = float(settings.risk_frac)
    if float(settings.er4h_soft_thresh) > 0 and er4h_18 < float(settings.er4h_soft_thresh):
        eff_risk *= float(settings.er4h_soft_scale)
    if same_side_unprotected_count == 1:
        eff_risk *= float(settings.unprot_2nd_scale)
    elif same_side_unprotected_count >= 2:
        eff_risk *= float(settings.unprot_3rd_scale)

    return HumanSwingSnapshot(
        candle_timestamp=float(f5["timestamp"].iloc[-1]),
        signal=signal,
        stop_pct=Decimal(f"{stop_pct_f:.6f}"),
        trail_trig=Decimal(f"{trig_f:.6f}"),
        trail_pb=Decimal(f"{pb_f:.6f}"),
        atr15=Decimal(f"{atr15:.8f}"),
        rsi9=Decimal(f"{rsi9:.2f}"),
        er4h=Decimal(f"{er4h_18:.4f}"),
        eff_risk_frac=Decimal(f"{eff_risk:.6f}"),
        regime_dir=regime_dir,
        reason=reason,
        atr1h=Decimal(f"{atr1h:.8f}"),
        atr4h=Decimal(f"{atr4h:.8f}"),
    )


def test_human_swing_numpy_matches_pandas_reference_across_regimes():
    for max_e144 in (Decimal("0"), Decimal("1.2")):
        settings = MeanReversionSettings(
            signal_mode="human_swing",
            long_only=False,
            max_stop_loss=Decimal("0.20"),
            max_dist_e144_atr15=max_e144,
        )
        for seed, drift in [(11, 0.15), (22, -0.15), (33, 0.0), (44, 0.05)]:
            c5 = _make_ohlcv_df(310, 300, NOW, 100.0, drift * 0.2, seed)
            c15 = _make_ohlcv_df(40, 900, NOW, 100.0, drift * 0.3, seed + 1)
            c1h = _make_ohlcv_df(40, 3600, NOW, 100.0, drift * 0.6, seed + 2)
            c4h = _make_ohlcv_df(72, 14400, NOW, 100.0, drift * 1.2, seed + 3)
            btc4h = _make_ohlcv_df(72, 14400, NOW, 50000.0, drift * 50.0, seed + 4)

            # Inject duplicate, out-of-order, and incomplete/future rows on 5m to test alignment.
            c5_messy = pd.concat([
                c5.iloc[5:6],
                c5.iloc[::-1],
                pd.DataFrame({
                    "timestamp": [NOW + 30.0, NOW + 600.0],
                    "open": [999.0, 999.0],
                    "high": [1000.0, 1000.0],
                    "low": [998.0, 998.0],
                    "close": [999.0, 999.0],
                }),
            ], ignore_index=True)

            peers = {
                f"COIN{i}-USDT": (
                    _make_ohlcv_df(40, 3600, NOW, 50.0 + i, drift * 0.5, seed + 10 + i),
                    _make_ohlcv_df(72, 14400, NOW, 50.0 + i, drift, seed + 30 + i),
                )
                for i in range(11)
            }

            mid = Decimal(str(round(float(c5["close"].iloc[-1]), 4)))
            expected = _ref_snapshot(
                c5_messy, c15, c1h, c4h, NOW, mid, settings,
                btc4h=btc4h, peer_feeds=peers, same_side_unprotected_count=(seed % 3),
            )
            got_df = human_swing_snapshot(
                c5_messy, c15, c1h, c4h, NOW, mid, settings,
                btc_candles_4h=btc4h, peer_feeds=peers, same_side_unprotected_count=(seed % 3),
            )
            assert got_df == expected

            # Verify pure ndarray inputs + precomputed regime helpers yield identical result.
            pre_btc = compute_btc_4h_regime(btc4h.to_numpy(dtype=np.float64), NOW)
            pre_breadth = compute_market_breadth(
                {k: (v1.to_numpy(dtype=np.float64), v4.to_numpy(dtype=np.float64)) for k, (v1, v4) in peers.items()},
                NOW,
            )
            got_arr = human_swing_snapshot(
                c5_messy.to_numpy(dtype=np.float64),
                c15.to_numpy(dtype=np.float64),
                c1h.to_numpy(dtype=np.float64),
                c4h.to_numpy(dtype=np.float64),
                NOW,
                mid,
                settings,
                precomputed_btc_4h=pre_btc,
                precomputed_breadth=pre_breadth,
                same_side_unprotected_count=(seed % 3),
            )
            assert got_arr == expected


def test_eleven_controller_cycle_runtime_budget():
    settings = MeanReversionSettings(signal_mode="human_swing", max_stop_loss=Decimal("0.20"))
    arr5 = _make_ohlcv_df(310, 300, NOW, 100.0, 0.05, 101).to_numpy(dtype=np.float64)
    arr15 = _make_ohlcv_df(40, 900, NOW, 100.0, 0.05, 102).to_numpy(dtype=np.float64)
    arr1h = _make_ohlcv_df(40, 3600, NOW, 100.0, 0.05, 103).to_numpy(dtype=np.float64)
    arr4h = _make_ohlcv_df(72, 14400, NOW, 100.0, 0.05, 104).to_numpy(dtype=np.float64)
    btc4h = arr4h.copy()
    peers = {f"P{i}-USDT": (arr1h, arr4h) for i in range(11)}
    mid = Decimal(str(round(float(arr5[-1, 4]), 4)))

    t0 = time.perf_counter()
    pre_btc = compute_btc_4h_regime(btc4h, NOW)
    pre_breadth = compute_market_breadth(peers, NOW)
    for _ in range(11):
        snap = human_swing_snapshot(
            arr5, arr15, arr1h, arr4h, NOW, mid, settings,
            precomputed_btc_4h=pre_btc,
            precomputed_breadth=pre_breadth,
        )
        assert isinstance(snap, HumanSwingSnapshot)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 250.0, f"11x human_swing cycle too slow: {elapsed_ms:.2f}ms"


def test_chop_mr_snapshot_causality_and_regime_isolation():
    settings = MeanReversionSettings(
        signal_mode="human_swing",
        chop_mr_enabled=True,
        chop_mr_er_max=Decimal("0.18"),
        chop_mr_window=96,
        chop_mr_long_z=Decimal("1.8"),
        chop_mr_short_z=Decimal("2.5"),
        max_stop_loss=Decimal("0.20"),
    )
    # Build choppy 4H candles so ER4H ~ 0 (< 0.18) and close > ema20 < ema50 (strictly non-trending)
    end_4h = int(NOW // 14400) * 14400 - 14400
    ts4 = end_4h - (72 - 1 - np.arange(72)) * 14400
    c4 = 100.0 + np.where(np.arange(72) % 2 == 0, 0.4, -0.4)
    c4[-1] = 100.1  # Above EMA20 while EMA20 < EMA50 -> neither bull nor bear 4H trend
    df4 = pd.DataFrame({"timestamp": ts4, "open": c4, "high": c4 + 0.5, "low": c4 - 0.5, "close": c4})

    df15 = _make_ohlcv_df(40, 900, NOW, 100.0, 0.0, 7)
    end_5m = int(NOW // 300) * 300 - 300
    ts5 = end_5m - (320 - 1 - np.arange(320)) * 300
    # Steady uptrend keeps ema288 well below 8h mean, followed by a sharp last-bar dip (z ~ -2.1 > ema288)
    c5 = 90.0 + np.linspace(0.0, 12.0, 320) + np.where(np.arange(320) % 2 == 0, 0.25, -0.25)
    c5[-1] = float(np.mean(c5[-96:-1])) - 2.30
    df5 = pd.DataFrame({"timestamp": ts5, "open": c5, "high": c5 + 0.3, "low": c5 - 0.3, "close": c5})

    # Append unclosed bar at NOW that would destroy signal if leaked
    df5_unclosed = pd.concat([
        df5,
        pd.DataFrame({"timestamp": [NOW], "open": [200.0], "high": [205.0], "low": [199.0], "close": [204.0]}),
    ], ignore_index=True)

    mid = Decimal(str(round(float(c5[-1]), 4)))
    snap_clean = chop_mr_snapshot(df5, df15, df4, NOW, mid, settings, regime_dir=0, btc_candles_4h=df4)
    snap_with_unclosed = chop_mr_snapshot(df5_unclosed, df15, df4, NOW, mid, settings, regime_dir=0, btc_candles_4h=df4)
    assert isinstance(snap_clean, ChopMRSnapshot)
    assert snap_clean == snap_with_unclosed
    assert snap_clean.signal == 1
    assert snap_clean.reason == "chop_mr_long_dip"

    # Steep downward ramp keeps ema288 well above 8h mean, followed by a spike (2.5 <= z <= 4.0 and c < ema288)
    c5_dn = 120.0 - np.linspace(0.0, 24.0, 320) + np.where(np.arange(320) % 2 == 0, 0.25, -0.25)
    c5_dn[-1] = float(np.mean(c5_dn[-96:-1])) + 5.80
    df5_dn = pd.DataFrame({"timestamp": ts5, "open": c5_dn, "high": c5_dn + 0.3, "low": c5_dn - 0.3, "close": c5_dn})
    snap_short = chop_mr_snapshot(df5_dn, df15, df4, NOW, Decimal("103"), settings, regime_dir=0, btc_candles_4h=df4)
    assert snap_short.signal == -1
    assert snap_short.reason == "chop_mr_short_spike"

    # Must strictly block whenever swing regime_dir != 0, BTC trends, or ER4H >= 0.18
    assert chop_mr_snapshot(df5, df15, df4, NOW, mid, settings, regime_dir=1, btc_candles_4h=df4).signal == 0
    assert chop_mr_snapshot(
        df5, df15, df4, NOW, mid, settings, regime_dir=0, precomputed_btc_state=(True, False, 0.05)
    ).signal == 0
    assert chop_mr_snapshot(
        df5, df15, df4, NOW, mid, settings, regime_dir=0, precomputed_btc_state=(False, False, 0.25)
    ).signal == 0
    bull_b, bear_b, er_b = compute_btc_4h_state(df4, NOW)
    assert (bull_b, bear_b) == compute_btc_4h_regime(df4, NOW)
    assert er_b < 0.18


def test_chop_mr_notional_bounds():
    assert chop_mr_notional(Decimal("2500"), Decimal("10000"), 3, Decimal("0.05"), Decimal("800")) == Decimal("1500")
    assert chop_mr_notional(Decimal("2500"), Decimal("50000"), 3, Decimal("0.05"), Decimal("800")) == Decimal("2400")
    assert chop_mr_notional(Decimal("900"), Decimal("50000"), 3, Decimal("0.05"), Decimal("800")) == Decimal("900")
    assert chop_mr_notional(Decimal("2500"), Decimal("0"), 3, Decimal("0.05"), Decimal("800")) == Decimal("0")


def test_dynamic_margin_cap_and_causal_corr_and_eq_state(tmp_path):
    from controllers.market_making.human_swing import (
        compute_corr_btc_7d,
        human_swing_notional,
        update_equity_curve_state,
    )

    # Pure equity ratio (max_margin_cap=None) allows compounding beyond 2500 margin
    assert human_swing_notional(
        cap=Decimal("200000"), equity=Decimal("40000"), leverage=10,
        eff_risk_frac=Decimal("0.015"), stop_pct=Decimal("0.008"),
        margin_ratio=Decimal("0.20"), max_margin_cap=None,
    ) == Decimal("75000")

    # Causal 7d BTC correlation ignores unclosed future 1H bar
    c1h_btc = _make_ohlcv_df(180, 3600, NOW, 50000.0, 10.0, 7)
    c1h_alt = c1h_btc.copy()
    c1h_alt["close"] = c1h_alt["close"] * 0.01 + np.sin(np.arange(len(c1h_alt))) * 0.1
    corr_clean = compute_corr_btc_7d(c1h_alt, c1h_btc, NOW)
    c1h_future = pd.concat([
        c1h_alt,
        pd.DataFrame({"timestamp": [NOW], "open": [1.0], "high": [100.0], "low": [0.5], "close": [99.0]}),
    ], ignore_index=True)
    assert abs(compute_corr_btc_7d(c1h_future, c1h_btc, NOW) - corr_clean) < 1e-12
    assert 0.0 <= corr_clean <= 1.0

    # Equity curve state keeps prior days strictly before current UTC day and persists atomically
    state_file = tmp_path / "eq_state.json"
    st = {"peak_equity": 10000.0, "daily_close": {"2026-12-01": 9900.0}, "last_day": "2026-12-01"}
    ts_day2 = pd.Timestamp("2026-12-02 12:00:00+00:00").timestamp()
    st2, peak, prior = update_equity_curve_state(st, ts_day2, 10500.0, eq_ma_days=30, state_path=state_file)
    assert peak == 10500.0
    assert prior == [9900.0]
    assert state_file.exists()
    assert st2["daily_close"]["2026-12-02"] == 10500.0
