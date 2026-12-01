"""Live causal signal & sizing engine aligned with okx_human_trader.py + regime_engine.py."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd

from controllers.market_making.mean_reversion import MeanReversionSettings


@dataclass(frozen=True)
class HumanSwingSnapshot:
    candle_timestamp: float
    signal: int  # +1 LONG, -1 SHORT, 0 NONE
    stop_pct: Decimal
    trail_trig: Decimal
    trail_pb: Decimal
    atr15: Decimal
    rsi9: Decimal
    er4h: Decimal
    eff_risk_frac: Decimal
    regime_dir: int  # +1 bull, -1 bear, 0 neutral
    reason: str

    @property
    def closed_z_score(self) -> Decimal:
        return self.rsi9

    @property
    def z_score(self) -> Decimal:
        return self.rsi9


CandleSource = Union[pd.DataFrame, np.ndarray]


def _column_to_float_array(series: pd.Series) -> np.ndarray:
    if np.issubdtype(series.dtype, np.number):
        return series.to_numpy(dtype=np.float64, copy=False)
    return pd.to_numeric(series, errors="raise").to_numpy(dtype=np.float64, copy=False)


def _extract_completed_ohlcv(
    candles: Optional[CandleSource],
    interval_s: int,
    now: float,
    required: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if candles is None or len(candles) < required:
        raise ValueError("Warming up candles")

    if isinstance(candles, np.ndarray):
        if candles.ndim != 2 or candles.shape[1] < 5:
            raise ValueError("Invalid candle prices")
        arr = np.asarray(candles[:, :5], dtype=np.float64)
        ts = arr[:, 0]
        o = arr[:, 1]
        h = arr[:, 2]
        l = arr[:, 3]
        c = arr[:, 4]
    else:
        ts = _column_to_float_array(candles["timestamp"])
        o = _column_to_float_array(candles["open"])
        h = _column_to_float_array(candles["high"])
        l = _column_to_float_array(candles["low"])
        c = _column_to_float_array(candles["close"])

    if not np.isfinite(ts).all():
        raise ValueError("Invalid candle timestamp")

    n = len(ts)
    if n > 1 and not np.all(ts[1:] > ts[:-1]):
        # Match pandas sort_values("timestamp").drop_duplicates(subset=["timestamp"]) (keep first after sort).
        order = np.argsort(ts, kind="quicksort")
        ts = ts[order]
        o = o[order]
        h = h[order]
        l = l[order]
        c = c[order]
        if n > 1:
            unique_mask = np.empty(n, dtype=bool)
            unique_mask[0] = True
            unique_mask[1:] = ts[1:] != ts[:-1]
            if not unique_mask.all():
                ts = ts[unique_mask]
                o = o[unique_mask]
                h = h[unique_mask]
                l = l[unique_mask]
                c = c[unique_mask]

    completed_mask = (ts + interval_s) <= now
    if not completed_mask.all():
        ts = ts[completed_mask]
        o = o[completed_mask]
        h = h[completed_mask]
        l = l[completed_mask]
        c = c[completed_mask]

    if len(ts) < required:
        raise ValueError("Warming up completed candles")

    if (
        not np.isfinite(o).all()
        or not np.isfinite(h).all()
        or not np.isfinite(l).all()
        or not np.isfinite(c).all()
        or (o <= 0).any()
        or (h <= 0).any()
        or (l <= 0).any()
        or (c <= 0).any()
    ):
        raise ValueError("Invalid candle prices")

    return ts, o, h, l, c


def _ewm_values(values: np.ndarray, alpha: float) -> np.ndarray:
    """Exact match for pandas ewm(alpha=alpha, adjust=False).mean() on finite 1D float64 arrays."""
    n = len(values)
    out = np.empty(n, dtype=np.float64)
    one_minus = 1.0 - alpha
    cur = float(values[0])
    out[0] = cur
    for i in range(1, n):
        cur = alpha * float(values[i]) + one_minus * cur
        out[i] = cur
    return out


def _ewm_last_two(values: np.ndarray, alpha: float) -> Tuple[float, float]:
    """Return (last, prev) matching pandas ewm(alpha=alpha, adjust=False).mean()."""
    n = len(values)
    one_minus = 1.0 - alpha
    cur = float(values[0])
    prev = cur
    for i in range(1, n):
        prev = cur
        cur = alpha * float(values[i]) + one_minus * cur
    return cur, prev


def _wilder_atr_last_arr(h: np.ndarray, l: np.ndarray, c: np.ndarray, period: int = 14) -> float:
    n = len(c)
    alpha = 1.0 / period
    one_minus = 1.0 - alpha
    atr = float(h[0] - l[0])
    for i in range(1, n):
        hi = float(h[i])
        lo = float(l[i])
        pc = float(c[i - 1])
        d1 = hi - lo
        d2 = abs(hi - pc)
        d3 = abs(lo - pc)
        tr = d1 if d1 >= d2 else d2
        if d3 > tr:
            tr = d3
        atr = alpha * tr + one_minus * atr
    if not np.isfinite(atr) or atr <= 0:
        raise ValueError("Invalid 15m ATR")
    return atr


def _wilder_rsi_last_arr(c: np.ndarray, period: int = 9) -> float:
    n = len(c)
    if n < 2:
        return float("nan")
    alpha = 1.0 / period
    one_minus = 1.0 - alpha
    # Match pandas diff() where index 0 is NaN and ewm(adjust=False) initializes at index 1.
    d0 = float(c[1] - c[0])
    ma_up = d0 if d0 > 0.0 else 0.0
    ma_dn = -d0 if d0 < 0.0 else 0.0
    for i in range(2, n):
        d = float(c[i] - c[i - 1])
        up = d if d > 0.0 else 0.0
        dn = -d if d < 0.0 else 0.0
        ma_up = alpha * up + one_minus * ma_up
        ma_dn = alpha * dn + one_minus * ma_dn
    rs = ma_up / (ma_dn + 1e-9)
    return 100.0 - (100.0 / (1.0 + rs))


def _four_hour_structure_arr(c: np.ndarray) -> Tuple[bool, bool, float, float]:
    """Return (bull_4h, bear_4h, close_gt_ema20, er4h_18) on completed 4H bars."""
    e20_last, e20_prev = _ewm_last_two(c, 2.0 / 21.0)
    e50_last, _ = _ewm_last_two(c, 2.0 / 51.0)
    c_last = float(c[-1])
    bull = bool(c_last > e20_last and e20_last > e50_last and e20_last > e20_prev)
    bear = bool(c_last < e20_last and e20_last < e50_last and e20_last < e20_prev)
    n = len(c)
    if n >= 19:
        er_net = abs(float(c[-1] - c[-19]))
        er_path = float(np.abs(np.diff(c[-19:])).sum())
    else:
        er_net = 0.0
        er_path = 0.0
    er4h_18 = (er_net / er_path) if er_path > 1e-12 else 0.0
    above_ema20 = float(c_last > e20_last)
    below_ema20 = float(c_last < e20_last)
    return bull, bear, above_ema20 - below_ema20, er4h_18


def compute_btc_4h_state(btc_candles_4h: CandleSource, now: float) -> Tuple[bool, bool, float]:
    """Compute (btc_bull_4h, btc_bear_4h, btc_er4h_18) from completed BTC 4H candles."""
    _, _, _, _, c = _extract_completed_ohlcv(btc_candles_4h, 14400, now, 52)
    btc_bull_4h, btc_bear_4h, _, btc_er4h_18 = _four_hour_structure_arr(c)
    return btc_bull_4h, btc_bear_4h, btc_er4h_18


def compute_btc_4h_regime(btc_candles_4h: CandleSource, now: float) -> Tuple[bool, bool]:
    """Compute (btc_bull_4h, btc_bear_4h) from BTC 4H candles."""
    btc_bull_4h, btc_bear_4h, _ = compute_btc_4h_state(btc_candles_4h, now)
    return btc_bull_4h, btc_bear_4h


def compute_market_breadth(
    peer_feeds: Dict[str, Tuple[CandleSource, CandleSource]],
    now: float,
) -> Tuple[float, float, float]:
    """Compute (bull_frac, bear_frac, median_ret_12h) across available 1h/4h peer feeds."""
    if not peer_feeds:
        return 1.0, 1.0, 0.0
    bull_votes = []
    bear_votes = []
    ret12_vals = []
    alpha20 = 2.0 / 21.0
    for df1h_raw, df4h_raw in peer_feeds.values():
        try:
            _, _, _, _, c1 = _extract_completed_ohlcv(df1h_raw, 3600, now, 21)
            _, _, _, _, c4 = _extract_completed_ohlcv(df4h_raw, 14400, now, 21)
        except ValueError:
            continue
        e20_1h, _ = _ewm_last_two(c1, alpha20)
        e20_4h, _ = _ewm_last_two(c4, alpha20)
        c1_last = float(c1[-1])
        c4_last = float(c4[-1])
        bull_votes.append(1.0 if (c1_last > e20_1h and c4_last > e20_4h) else 0.0)
        bear_votes.append(1.0 if (c1_last < e20_1h and c4_last < e20_4h) else 0.0)
        if len(c1) >= 13 and float(c1[-13]) > 0:
            ret12_vals.append(c1_last / float(c1[-13]) - 1.0)
    if not bull_votes:
        return 0.0, 0.0, 0.0
    med_ret = float(np.median(ret12_vals)) if ret12_vals else 0.0
    return float(np.mean(bull_votes)), float(np.mean(bear_votes)), med_ret


def human_swing_snapshot(
    candles_5m: CandleSource,
    candles_15m: CandleSource,
    candles_1h: CandleSource,
    candles_4h: CandleSource,
    now: float,
    mid: Decimal,
    settings: MeanReversionSettings,
    *,
    btc_candles_4h: Optional[CandleSource] = None,
    peer_feeds: Optional[Dict[str, Tuple[CandleSource, CandleSource]]] = None,
    same_side_unprotected_count: int = 0,
    precomputed_btc_4h: Optional[Tuple[bool, bool]] = None,
    precomputed_breadth: Optional[Tuple[float, float, float]] = None,
) -> HumanSwingSnapshot:
    """Evaluate causal 5m swing entry + 4H/BTC/Breadth regime + 15m ATR stop & adaptive trail."""
    if not mid.is_finite() or mid <= 0:
        raise ValueError("Invalid mid price")

    ts5, o5, h5, l5, c5 = _extract_completed_ohlcv(candles_5m, 300, now, 290)
    _, _, h15, l15, c15 = _extract_completed_ohlcv(candles_15m, 900, now, max(settings.atr_length + 2, 16))
    _ = _extract_completed_ohlcv(candles_1h, 3600, now, 22)
    _, _, _, _, c4 = _extract_completed_ohlcv(candles_4h, 14400, now, 52)

    last_ts = float(ts5[-1])
    if now - (last_ts + 300) > 330:
        raise ValueError("Stale 5m candles")

    e12_last, _ = _ewm_last_two(c5, 2.0 / 13.0)
    e36_last, _ = _ewm_last_two(c5, 2.0 / 37.0)
    e144_last, _ = _ewm_last_two(c5, 2.0 / 145.0)
    e288_last, _ = _ewm_last_two(c5, 2.0 / 289.0)
    rsi9 = _wilder_rsi_last_arr(c5, period=9)

    ema12_arr = _ewm_values(c5, 2.0 / 13.0)
    ema26_arr = _ewm_values(c5, 2.0 / 27.0)
    macd_line = ema12_arr - ema26_arr
    macd_sig_last, _ = _ewm_last_two(macd_line, 2.0 / 10.0)
    macd_hist = float(macd_line[-1] - macd_sig_last)

    c_last = float(c5[-1])
    o_last = float(o5[-1])
    h_last = float(h5[-1])
    l_last = float(l5[-1])

    # Raw 5m swing signals
    macro_bull = c_last > e144_last > e288_last
    tested_sup = (l_last <= e12_last * 1.002) or (l_last <= e36_last * 1.002)
    closed_strong = c_last > o_last and c_last > e12_last
    mom_bull = macd_hist > 0.0 and 32.0 <= rsi9 <= 50.0
    raw_long = macro_bull and tested_sup and closed_strong and mom_bull

    macro_bear = c_last < e144_last < e288_last
    tested_res = (h_last >= e12_last * 0.998) or (h_last >= e36_last * 0.998)
    closed_weak = c_last < o_last and c_last < e12_last
    mom_bear = macd_hist < 0.0 and 50.0 <= rsi9 <= 68.0
    raw_short = macro_bear and tested_res and closed_weak and mom_bear

    # 15m ATR stop & adaptive trail
    atr15 = _wilder_atr_last_arr(h15, l15, c15, period=settings.atr_length)
    mid_f = float(mid)
    atr15_pct = atr15 / mid_f
    stop_pct_f = float(settings.atr_stop_multiplier) * atr15_pct
    stop_pct_f = max(float(settings.min_stop_loss), stop_pct_f)
    if stop_pct_f > float(settings.max_stop_loss):
        raise ValueError("Required volatility stop exceeds the risk cap")

    if settings.adaptive_trail:
        trig_f = float(np.clip(float(settings.trail_atr_mult) * atr15_pct,
                               float(settings.trail_trig_min), float(settings.trail_trig_max)))
        pb_f = float(np.clip(trig_f * float(settings.trail_pb_ratio),
                             float(settings.trail_pb_min), float(settings.trail_pb_max)))
    else:
        trig_f = float(settings.trail_trig_max)
        pb_f = float(settings.trail_pb_max)

    # 4H Structure + BTC resonance + 11-coin market breadth
    sym_bull_4h, sym_bear_4h, _, er4h_18 = _four_hour_structure_arr(c4)
    if precomputed_btc_4h is not None:
        btc_bull_4h, btc_bear_4h = precomputed_btc_4h
    elif settings.require_btc_4h and btc_candles_4h is not None:
        btc_bull_4h, btc_bear_4h = compute_btc_4h_regime(btc_candles_4h, now)
    else:
        btc_bull_4h = sym_bull_4h
        btc_bear_4h = sym_bear_4h

    if precomputed_breadth is not None:
        bull_frac, bear_frac, med_ret12 = precomputed_breadth
    else:
        bull_frac, bear_frac, med_ret12 = compute_market_breadth(peer_feeds or {}, now)

    min_breadth = float(settings.min_breadth_frac)
    long_regime_ok = sym_bull_4h and btc_bull_4h and bull_frac >= min_breadth and med_ret12 > 0.0
    short_regime_ok = sym_bear_4h and btc_bear_4h and bear_frac >= min_breadth and med_ret12 < 0.0
    regime_dir = 1 if long_regime_ok else (-1 if short_regime_ok else 0)

    signal = 0
    reason = "outside_swing_setup"
    if raw_long:
        if not long_regime_ok:
            reason = "regime_filtered_long"
        else:
            dist = (c_last - e144_last) / max(atr15, 1e-9)
            if float(settings.max_dist_e144_atr15) > 0 and dist > float(settings.max_dist_e144_atr15):
                reason = "overextended_ema144"
            else:
                signal = 1
                reason = "human_swing_long"
    elif raw_short:
        if settings.long_only:
            reason = "long_only_blocked_short"
        elif not short_regime_ok:
            reason = "regime_filtered_short"
        else:
            dist = (e144_last - c_last) / max(atr15, 1e-9)
            if float(settings.max_dist_e144_atr15) > 0 and dist > float(settings.max_dist_e144_atr15):
                reason = "overextended_ema144"
            else:
                signal = -1
                reason = "human_swing_short"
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
        candle_timestamp=last_ts,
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
    )


def human_swing_notional(
    cap: Decimal,
    equity: Decimal,
    leverage: int,
    eff_risk_frac: Decimal,
    stop_pct: Decimal,
    margin_ratio: Decimal,
    max_margin_cap: Decimal,
) -> Decimal:
    """Compute equal-risk notional bounded by live equity margin cap and controller notional cap."""
    if stop_pct <= 0 or cap <= 0 or eff_risk_frac <= 0 or equity <= 0 or leverage <= 0:
        return Decimal("0")
    risk_notional = (equity * eff_risk_frac) / stop_pct
    max_margin = min(equity * margin_ratio, max_margin_cap)
    margin_notional = max_margin * Decimal(leverage)
    return min(cap, risk_notional, margin_notional)


@dataclass(frozen=True)
class ChopMRSnapshot:
    candle_timestamp: float
    signal: int
    stop_pct: Decimal
    take_profit_pct: Decimal
    z_score: Decimal
    ema288: Decimal
    atr15: Decimal
    er4h: Decimal
    btc_er4h: Decimal
    regime_dir: int
    reason: str


def chop_mr_snapshot(
    candles_5m: CandleSource,
    candles_15m: CandleSource,
    candles_4h: CandleSource,
    now: float,
    mid: Decimal,
    settings,
    *,
    regime_dir: int = 0,
    btc_candles_4h: Optional[CandleSource] = None,
    precomputed_btc_state: Optional[Tuple[bool, bool, float]] = None,
) -> ChopMRSnapshot:
    """Compute causal regime-isolated local mean reversion signal strictly in non-trending chop."""
    del mid  # Signal evaluates strictly on completed bars matching okx_human_trader parity.
    mr_window = int(getattr(settings, "chop_mr_window", 96))
    min_5m = max(290, mr_window + 2)
    ts5, _, _, _, c5 = _extract_completed_ohlcv(candles_5m, 300, now, min_5m)
    last_ts = float(ts5[-1])

    atr_len = int(getattr(settings, "atr_length", 14))
    _, _, h15, l15, c15 = _extract_completed_ohlcv(candles_15m, 900, now, atr_len + 1)
    _, _, _, _, c4 = _extract_completed_ohlcv(candles_4h, 14400, now, 52)

    atr15 = _wilder_atr_last_arr(h15, l15, c15, atr_len)
    _, _, _, er4h_18 = _four_hour_structure_arr(c4)

    if precomputed_btc_state is not None:
        btc_bull, btc_bear, btc_er4h = precomputed_btc_state
    elif btc_candles_4h is not None:
        btc_bull, btc_bear, btc_er4h = compute_btc_4h_state(btc_candles_4h, now)
    else:
        btc_bull, btc_bear, _, btc_er4h = _four_hour_structure_arr(c4)

    ema288_val = float(_ewm_values(c5, 2.0 / 289.0)[-1])
    window_slice = c5[-mr_window:]
    mean_val = float(np.mean(window_slice))
    std_val = float(np.std(window_slice, ddof=0))
    c_last = float(c5[-1])
    z_val = (c_last - mean_val) / max(std_val, 1e-12) if np.isfinite(std_val) and std_val > 0 else 0.0

    entry_ref = c_last if c_last > 0 else 1.0
    sl_mult = float(getattr(settings, "chop_mr_sl_mult", Decimal("5.0")))
    min_stop = float(getattr(settings, "chop_mr_min_stop_pct", Decimal("0.015")))
    max_stop = float(getattr(settings, "chop_mr_max_stop_pct", Decimal("0.08")))
    raw_stop_pct = max(min_stop, (sl_mult * atr15) / entry_ref)
    er_max = float(getattr(settings, "chop_mr_er_max", Decimal("0.18")))
    long_z = float(getattr(settings, "chop_mr_long_z", Decimal("1.8")))
    short_z = float(getattr(settings, "chop_mr_short_z", Decimal("2.5")))
    allow_short = bool(getattr(settings, "chop_mr_allow_short", True))

    signal = 0
    reason = "chop_mr_no_signal"
    if regime_dir != 0:
        reason = "chop_mr_blocked_swing_regime"
    elif btc_bull or btc_bear:
        reason = "chop_mr_blocked_btc_trend"
    elif not (er4h_18 < er_max and btc_er4h < er_max):
        reason = "chop_mr_blocked_er4h"
    elif not (np.isfinite(std_val) and std_val > 0 and mean_val > 0 and std_val / mean_val >= 0.001):
        reason = "chop_mr_low_vol"
    elif raw_stop_pct > max_stop:
        reason = "chop_mr_stop_too_wide"
    elif -4.0 <= z_val <= -long_z and c_last > ema288_val:
        signal = 1
        reason = "chop_mr_long_dip"
    elif allow_short and short_z <= z_val <= 4.0 and c_last < ema288_val:
        signal = -1
        reason = "chop_mr_short_spike"

    return ChopMRSnapshot(
        candle_timestamp=last_ts,
        signal=signal,
        stop_pct=Decimal(f"{min(max_stop, raw_stop_pct):.6f}"),
        take_profit_pct=Decimal("0.15"),
        z_score=Decimal(f"{z_val:.4f}"),
        ema288=Decimal(f"{ema288_val:.8f}"),
        atr15=Decimal(f"{atr15:.8f}"),
        er4h=Decimal(f"{er4h_18:.4f}"),
        btc_er4h=Decimal(f"{btc_er4h:.4f}"),
        regime_dir=regime_dir,
        reason=reason,
    )


def chop_mr_notional(
    cap: Decimal,
    equity: Decimal,
    chop_leverage: int,
    margin_ratio: Decimal,
    max_margin_cap: Decimal,
) -> Decimal:
    """Compute low-leverage margin-capped notional for regime-isolated chop MR."""
    if cap <= 0 or equity <= 0 or chop_leverage <= 0 or margin_ratio <= 0 or max_margin_cap <= 0:
        return Decimal("0")
    max_margin = min(equity * margin_ratio, max_margin_cap)
    return min(cap, max_margin * Decimal(chop_leverage))


@dataclass(frozen=True)
class ChopFundingSnapshot:
    candle_timestamp: float
    signal: int  # -1 SHORT positive funding exhaustion, 0 NONE
    stop_pct: Decimal
    take_profit_pct: Decimal
    funding_rate: Decimal
    funding_z: Decimal
    ema144: Decimal
    rsi9: Decimal
    atr15: Decimal
    er4h: Decimal
    regime_dir: int
    reason: str


def chop_funding_snapshot(
    candles_5m: CandleSource,
    candles_15m: CandleSource,
    candles_4h: CandleSource,
    now: float,
    funding_rate: Optional[float],
    funding_z: float,
    settings,
    *,
    regime_dir: int = 0,
    btc_candles_4h: Optional[CandleSource] = None,
    precomputed_btc_state: Optional[Tuple[bool, bool, float]] = None,
) -> ChopFundingSnapshot:
    """Compute causal B3 funding-rate extremes exhaustion signal in non-trending chop."""
    ts5, o5, _, _, c5 = _extract_completed_ohlcv(candles_5m, 300, now, 160)
    last_ts = float(ts5[-1])
    atr_len = int(getattr(settings, "atr_length", 14))
    _, _, h15, l15, c15 = _extract_completed_ohlcv(candles_15m, 900, now, atr_len + 1)
    _, _, _, _, c4 = _extract_completed_ohlcv(candles_4h, 14400, now, 52)

    atr15 = _wilder_atr_last_arr(h15, l15, c15, atr_len)
    _, _, _, er4h_18 = _four_hour_structure_arr(c4)

    if precomputed_btc_state is not None:
        btc_bull, btc_bear, _ = precomputed_btc_state
    elif btc_candles_4h is not None:
        btc_bull, btc_bear, _ = compute_btc_4h_state(btc_candles_4h, now)
    else:
        btc_bull, btc_bear, _, _ = _four_hour_structure_arr(c4)

    ema144_val = float(_ewm_values(c5, 2.0 / 145.0)[-1])
    rsi9_val = _wilder_rsi_last_arr(c5, period=9)
    c_last = float(c5[-1])
    o_last = float(o5[-1])
    entry_ref = c_last if c_last > 0 else 1.0

    er_max = float(getattr(settings, "chop_funding_er_max", Decimal("0.25")))
    high_fr = float(getattr(settings, "chop_funding_high_fr", Decimal("0.00015")))
    min_abs_fr = float(getattr(settings, "chop_funding_min_abs_fr", Decimal("0.00008")))
    z_thresh = float(getattr(settings, "chop_funding_z_thresh", Decimal("1.4")))
    tp_pct = float(getattr(settings, "chop_funding_tp_pct", Decimal("0.030")))
    sl_mult = float(getattr(settings, "chop_funding_sl_mult", Decimal("4.0")))
    min_stop = float(getattr(settings, "chop_funding_min_stop_pct", Decimal("0.015")))
    max_stop = float(getattr(settings, "chop_funding_max_stop_pct", Decimal("0.06")))
    raw_stop_pct = max(min_stop, (sl_mult * atr15) / entry_ref)

    fr_val = float(funding_rate) if (funding_rate is not None and np.isfinite(float(funding_rate))) else float("nan")
    fz_val = float(funding_z) if np.isfinite(float(funding_z)) else 0.0

    signal = 0
    reason = "chop_funding_no_signal"
    if regime_dir != 0:
        reason = "chop_funding_blocked_swing_regime"
    elif btc_bull or btc_bear:
        reason = "chop_funding_blocked_btc_trend"
    elif er4h_18 >= er_max:
        reason = "chop_funding_blocked_er4h"
    elif not np.isfinite(fr_val):
        reason = "chop_funding_unavailable"
    elif raw_stop_pct > max_stop:
        reason = "chop_funding_stop_too_wide"
    elif (
        (fr_val >= high_fr or (fr_val >= min_abs_fr and fz_val >= z_thresh))
        and c_last > ema144_val
        and rsi9_val >= 58.0
        and c_last < o_last
    ):
        signal = -1
        reason = "chop_funding_short_exhaustion"

    return ChopFundingSnapshot(
        candle_timestamp=last_ts,
        signal=signal,
        stop_pct=Decimal(f"{min(max_stop, raw_stop_pct):.6f}"),
        take_profit_pct=Decimal(f"{tp_pct:.6f}"),
        funding_rate=Decimal(f"{(fr_val if np.isfinite(fr_val) else 0.0):.8f}"),
        funding_z=Decimal(f"{fz_val:.4f}"),
        ema144=Decimal(f"{ema144_val:.8f}"),
        rsi9=Decimal(f"{rsi9_val:.2f}"),
        atr15=Decimal(f"{atr15:.8f}"),
        er4h=Decimal(f"{er4h_18:.4f}"),
        regime_dir=regime_dir,
        reason=reason,
    )
