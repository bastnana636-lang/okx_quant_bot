"""Live causal signal & sizing engine aligned with okx_human_trader.py + regime_engine.py."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from controllers.market_making.mean_reversion import MeanReversionSettings
from regime_engine import compute_dd_derisk_multiplier, solve_corr_factor_risk_cap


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
    atr1h: Decimal = Decimal("0")
    atr4h: Decimal = Decimal("0")
    mode: str = "SWING"  # "SWING" or "IDIO_SWING"
    is_solo: bool = False
    regime_confirmed: bool = False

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


def _four_hour_structure_arr(c: np.ndarray, offset: int = 0) -> Tuple[bool, bool, float, float]:
    """Return (bull_4h, bear_4h, close_gt_ema20, er4h_18) on completed 4H bars (optionally shifted back by `offset`)."""
    if offset > 0:
        if len(c) <= offset + 2:
            return False, False, 0.0, 0.0
        c = c[:-offset]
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


def compute_btc_1d_bull(btc_candles_1d: CandleSource, now: float) -> bool:
    """Compute strictly causal BTC 1D macro bull flag (completed 1D close > EMA50_1D)."""
    _, _, _, _, c1d = _extract_completed_ohlcv(btc_candles_1d, 86400, now, 51)
    e50_1d, _ = _ewm_last_two(c1d, 2.0 / 51.0)
    return bool(float(c1d[-1]) > e50_1d)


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


def compute_market_breadth_with_prev(
    peer_feeds: Dict[str, Tuple[CandleSource, CandleSource]],
    now: float,
    offset_1h: int = 2,
) -> Tuple[Tuple[float, float, float], Optional[Tuple[float, float, float]]]:
    """Compute current breadth and causal breadth `offset_1h` completed 1h bars earlier."""
    cur = compute_market_breadth(peer_feeds, now)
    if not peer_feeds or offset_1h <= 0:
        return cur, None
    latest_1h_end: Optional[float] = None
    for df1h_raw, _ in peer_feeds.values():
        try:
            ts1, _, _, _, _ = _extract_completed_ohlcv(df1h_raw, 3600, now, 21 + offset_1h)
            t_end = float(ts1[-1]) + 3600.0
            if latest_1h_end is None or t_end > latest_1h_end:
                latest_1h_end = t_end
        except ValueError:
            continue
    if latest_1h_end is None:
        return cur, None
    prev_now = latest_1h_end - float(offset_1h) * 3600.0
    if prev_now <= 0:
        return cur, None
    prev = compute_market_breadth(peer_feeds, prev_now)
    return cur, prev


def compute_vr_30d(
    candles_4h: Optional[CandleSource],
    now: float,
    window: int = 180,
) -> float:
    """Compute strictly causal 30-day 4H Variance Ratio: Var(16h log-ret) / (4 * Var(4h log-ret)).

    Matches regime_engine.py `vr_30d`. Returns 1.0 (neutral fail-open) when < window+5 bars exist.
    """
    if candles_4h is None:
        return 1.0
    try:
        _, _, _, _, c4 = _extract_completed_ohlcv(candles_4h, 14400, now, window + 5)
    except ValueError:
        return 1.0
    log_c = np.log(np.maximum(c4, 1e-12))
    r1 = np.diff(log_c)[-window:]
    r4 = (log_c[4:] - log_c[:-4])[-window:]
    if len(r1) < window or len(r4) < window:
        return 1.0
    v1 = float(np.var(r1, ddof=1))
    v4 = float(np.var(r4, ddof=1))
    if not (np.isfinite(v1) and np.isfinite(v4)) or v1 <= 1e-12:
        return 1.0
    vr = v4 / (4.0 * v1)
    return float(vr) if np.isfinite(vr) else 1.0


def compute_xsec_ir72_targets(
    peer_4h_arrays: Dict[str, CandleSource],
    now: float,
    top_k: int = 2,
    funding_rates: Optional[Dict[str, float]] = None,
    funding_tilt: float = 0.0,
) -> Tuple[Dict[str, int], Dict[str, float]]:
    """Compute strictly causal 72h vol-adjusted Information Ratio (IR_72h) cross-sectional L/S targets.

    Matches okx_human_trader.py Champion C8/C10 `XSEC_MOM`:
      - ret_72h = c4[-1] / c4[-19] - 1  (18 completed 4H bars = 72h)
      - vol_4h  = std(pct_change(c4[-19:]), ddof=1)
      - ir_72h  = ret_72h / max(vol_4h * sqrt(18), 1e-9)
      - Optional C10 funding tilt: score = ir_72h - funding_tilt * (fr / 0.0001)
      - Top-k highest score -> +1 (LONG), Bottom-k lowest score -> -1 (SHORT), others -> 0.
    """
    ir_scores: Dict[str, float] = {}
    for pair, arr in (peer_4h_arrays or {}).items():
        try:
            _, _, _, _, c4 = _extract_completed_ohlcv(arr, 14400, now, 20)
        except ValueError:
            continue
        c_now = float(c4[-1])
        c_prev = float(c4[-19])
        if c_prev <= 0.0:
            continue
        ret_72h = c_now / c_prev - 1.0
        rets_4h = np.diff(c4[-19:]) / np.maximum(c4[-19:-1], 1e-12)
        vol_4h = float(np.std(rets_4h, ddof=1)) if len(rets_4h) >= 2 else 0.0
        denom = vol_4h * float(np.sqrt(18.0))
        if not np.isfinite(denom) or denom <= 1e-9:
            continue
        ir = ret_72h / denom
        if np.isfinite(ir):
            score = float(ir)
            if funding_tilt > 0.0 and funding_rates is not None and pair in funding_rates:
                fr_v = funding_rates[pair]
                if fr_v is not None and np.isfinite(float(fr_v)):
                    score = score - float(funding_tilt) * (float(fr_v) / 0.0001)
            ir_scores[pair] = score

    k = max(1, int(top_k))
    if len(ir_scores) < max(4, 2 * k):
        return {}, ir_scores

    ranked = sorted(ir_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    targets: Dict[str, int] = {pair: 0 for pair in ir_scores}
    for pair, _ in ranked[:k]:
        targets[pair] = 1
    for pair, _ in ranked[-k:]:
        targets[pair] = -1
    return targets, ir_scores


def xsec_mom_notional(
    cap: Decimal,
    equity: Decimal,
    xsec_leverage: Decimal,
    leg_margin_ratio: Decimal,
) -> Decimal:
    """Compute equal-dollar Beta-neutral leg notional for Champion C8 XSEC_MOM."""
    if cap <= 0 or equity <= 0 or xsec_leverage <= 0 or leg_margin_ratio <= 0:
        return Decimal("0")
    return min(cap, equity * leg_margin_ratio * xsec_leverage)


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
    btc_candles_1d: Optional[CandleSource] = None,
    peer_feeds: Optional[Dict[str, Tuple[CandleSource, CandleSource]]] = None,
    same_side_unprotected_count: int = 0,
    precomputed_btc_4h: Optional[Tuple[bool, bool]] = None,
    precomputed_btc_1d_bull: Optional[bool] = None,
    precomputed_breadth: Optional[Tuple[float, float, float]] = None,
    precomputed_prev_breadth: Optional[Tuple[float, float, float]] = None,
    precomputed_vr_30d: Optional[float] = None,
    is_btc: bool = False,
    rvol_1h: Optional[float] = None,
    funding_rate: Optional[float] = None,
) -> HumanSwingSnapshot:
    """Evaluate causal 5m swing entry + 4H/BTC/Breadth regime + 15m ATR stop & adaptive trail."""
    if not mid.is_finite() or mid <= 0:
        raise ValueError("Invalid mid price")

    ts5, o5, h5, l5, c5 = _extract_completed_ohlcv(candles_5m, 300, now, 290)
    _, _, h15, l15, c15 = _extract_completed_ohlcv(candles_15m, 900, now, max(settings.atr_length + 2, 16))
    _, _, h1h, l1h, c1h = _extract_completed_ohlcv(candles_1h, 3600, now, 22)
    _, _, h4, l4, c4 = _extract_completed_ohlcv(candles_4h, 14400, now, 52)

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

    # 15m ATR, 1h ATR, and 4h ATR stop / Chandelier
    atr15 = _wilder_atr_last_arr(h15, l15, c15, period=settings.atr_length)
    atr1h = _wilder_atr_last_arr(h1h, l1h, c1h, period=settings.atr_length)
    atr4h = _wilder_atr_last_arr(h4, l4, c4, period=settings.atr_length)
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
        prev_breadth = precomputed_prev_breadth
    else:
        (bull_frac, bear_frac, med_ret12), prev_breadth = compute_market_breadth_with_prev(peer_feeds or {}, now, offset_1h=2)

    min_breadth = float(settings.min_breadth_frac)
    long_regime_ok = sym_bull_4h and btc_bull_4h and bull_frac >= min_breadth and med_ret12 > 0.0
    short_regime_ok = sym_bear_4h and btc_bear_4h and bear_frac >= min_breadth and med_ret12 < 0.0

    # P2a: BTC Solo 4H trend breadth exemption
    is_solo_entry = False
    sym_ret12 = (float(c1h[-1]) / float(c1h[-13]) - 1.0) if (len(c1h) >= 13 and float(c1h[-13]) > 0) else 0.0
    if bool(getattr(settings, "btc_solo_trend", False)) and is_btc:
        solo_min_er = float(getattr(settings, "solo_min_er4h", Decimal("0.32")))
        if not long_regime_ok and sym_bull_4h and er4h_18 >= solo_min_er and sym_ret12 > 0.0:
            long_regime_ok = True
            is_solo_entry = True
        if not short_regime_ok and sym_bear_4h and er4h_18 >= solo_min_er and sym_ret12 < 0.0:
            short_regime_ok = True
            is_solo_entry = True

    regime_dir = 1 if long_regime_ok else (-1 if short_regime_ok else 0)

    # P1b: 4H fresh-regime confirmation (require >= 1 prior completed 4H bar in same regime unless >= 85% breadth & ER >= 0.35)
    min_age_hrs = float(getattr(settings, "min_regime_age_hours", Decimal("0")))
    fresh_blocked = False
    if min_age_hrs > 0.0 and regime_dir != 0:
        step_4h = max(1, int(min_age_hrs // 4.0))
        prev_sym_bull, prev_sym_bear, _, _ = _four_hour_structure_arr(c4, offset=step_4h)
        sym_aged_ok = prev_sym_bull if regime_dir == 1 else prev_sym_bear
        btc_aged_ok = True
        if not is_solo_entry and settings.require_btc_4h and btc_candles_4h is not None:
            try:
                _, _, _, _, bc4 = _extract_completed_ohlcv(btc_candles_4h, 14400, now, 52 + step_4h)
                pb_bull, pb_bear, _, _ = _four_hour_structure_arr(bc4, offset=step_4h)
                btc_aged_ok = pb_bull if regime_dir == 1 else pb_bear
            except ValueError:
                btc_aged_ok = True
        exempt_br = float(getattr(settings, "fresh_regime_breadth_exempt", Decimal("0.85")))
        cur_br = bull_frac if regime_dir == 1 else bear_frac
        if not (sym_aged_ok and btc_aged_ok) and not (cur_br >= exempt_br and er4h_18 >= 0.35):
            fresh_blocked = True

    # C7 Pillar 1: Asymmetric 1D BTC macro trend flag (fail-open to True if 1D feed unavailable)
    if precomputed_btc_1d_bull is not None:
        btc_1d_bull = bool(precomputed_btc_1d_bull)
    elif btc_candles_1d is not None:
        try:
            btc_1d_bull = compute_btc_1d_bull(btc_candles_1d, now)
        except ValueError:
            btc_1d_bull = True
    else:
        btc_1d_bull = True

    idio_mode = str(getattr(settings, "idio_trigger_mode", "pullback"))
    idio_er_min = float(getattr(settings, "idio_er_min", Decimal("0.38")))
    idio_rs12_min = float(getattr(settings, "idio_rs12_min", Decimal("0.020")))
    idio_rvol_min = float(getattr(settings, "idio_rvol_min", Decimal("1.25")))
    idio_full_guards = bool(getattr(settings, "idio_full_guards", False))
    idio_max_rv = float(getattr(settings, "idio_max_rvol_1h", Decimal("0")))
    idio_rvol_ok = rvol_1h is None or (
        np.isfinite(rvol_1h)
        and rvol_1h >= idio_rvol_min
        and (not (idio_full_guards and idio_max_rv > 0.0) or rvol_1h <= idio_max_rv)
    )

    signal = 0
    snap_mode = "SWING"
    reason = "outside_swing_setup"
    if raw_long:
        if not long_regime_ok:
            if (
                idio_mode == "pullback"
                and bool(getattr(settings, "enable_idio_swing", False))
                and not is_btc
                and sym_bull_4h
                and not btc_bear_4h
                and er4h_18 >= idio_er_min
                and (sym_ret12 - med_ret12) >= idio_rs12_min
                and idio_rvol_ok
            ):
                signal = 1
                snap_mode = "IDIO_SWING"
                reason = "idio_swing_long"
            else:
                reason = "regime_filtered_long"
        elif fresh_blocked:
            reason = "regime_fresh_4h_wait"
        else:
            dist = (c_last - e144_last) / max(atr15, 1e-9)
            if float(settings.max_dist_e144_atr15) > 0 and dist > float(settings.max_dist_e144_atr15):
                reason = "overextended_ema144"
            else:
                signal = 1
                reason = "human_swing_solo_long" if is_solo_entry else "human_swing_long"
    elif raw_short:
        if settings.long_only:
            reason = "long_only_blocked_short"
        elif not short_regime_ok:
            if (
                idio_mode == "pullback"
                and bool(getattr(settings, "enable_idio_swing", False))
                and not is_btc
                and sym_bear_4h
                and not btc_bull_4h
                and er4h_18 >= idio_er_min
                and (med_ret12 - sym_ret12) >= idio_rs12_min
                and idio_rvol_ok
            ):
                signal = -1
                snap_mode = "IDIO_SWING"
                reason = "idio_swing_short"
            else:
                reason = "regime_filtered_short"
        elif fresh_blocked:
            reason = "regime_fresh_4h_wait"
        else:
            dist = (e144_last - c_last) / max(atr15, 1e-9)
            if float(settings.max_dist_e144_atr15) > 0 and dist > float(settings.max_dist_e144_atr15):
                reason = "overextended_ema144"
            else:
                signal = -1
                reason = "human_swing_solo_short" if is_solo_entry else "human_swing_short"
    elif regime_dir == 0:
        reason = "regime_neutral"

    # Champion C11 (F1_Core4): Block SWING LONG in low-ER choppy 4H drift
    if signal == 1 and snap_mode == "SWING":
        long_er_min = float(getattr(settings, "long_require_er_min", Decimal("0")))
        if long_er_min > 0.0 and er4h_18 < long_er_min:
            signal = 0
            reason = "long_low_er4h_blocked"

    # C7 Pillar 1 & Pillar 2: Macro 1D asymmetric gate + 1H climax volume guard (primary SWING only)
    macro_scale_mult = 1.0
    rvol_scale_mult = 1.0
    if signal != 0 and snap_mode == "SWING":
        cm_long = float(getattr(settings, "counter_macro_long_scale", Decimal("1.0")))
        cm_short = float(getattr(settings, "counter_macro_short_scale", Decimal("1.0")))
        if signal == 1 and (not btc_1d_bull) and cm_long < 1.0:
            if cm_long <= 0.0:
                signal = 0
                reason = "counter_macro_1d_blocked_long"
            else:
                macro_scale_mult = cm_long
        elif signal == -1 and btc_1d_bull and cm_short < 1.0:
            if cm_short <= 0.0:
                signal = 0
                reason = "counter_macro_1d_blocked_short"
            else:
                macro_scale_mult = cm_short

    if signal != 0 and snap_mode == "SWING":
        max_rv = float(getattr(settings, "max_rvol_1h", Decimal("0")))
        rv_sc = float(getattr(settings, "rvol_climax_scale", Decimal("0")))
        if max_rv > 0.0 and rvol_1h is not None and np.isfinite(rvol_1h) and rvol_1h > max_rv:
            if rv_sc <= 0.0:
                signal = 0
                reason = "climax_rvol_blocked"
            else:
                rvol_scale_mult = rv_sc

    # C8 Pillar 1 & Pillar 4: EU dead-zone (08:00-13:00 UTC) de-risk + 30d 4H Variance Ratio regime gate
    eu_scale_mult = 1.0
    vr_scale_mult = 1.0
    if signal != 0 and snap_mode == "SWING":
        eu_sc = float(getattr(settings, "eu_session_scale", Decimal("1.0")))
        if eu_sc < 1.0:
            utc_hr = datetime.fromtimestamp(last_ts + 300.0, tz=timezone.utc).hour
            if 8 <= utc_hr < 13:
                if eu_sc <= 0.0:
                    signal = 0
                    reason = "eu_session_blocked"
                else:
                    eu_scale_mult = eu_sc
    if signal != 0 and snap_mode == "SWING":
        vr_thr = float(getattr(settings, "vr_low_thresh", Decimal("0")))
        vr_sc = float(getattr(settings, "vr_low_scale", Decimal("1.0")))
        if vr_thr > 0.0 and vr_sc < 1.0:
            vr_val = float(precomputed_vr_30d) if precomputed_vr_30d is not None else compute_vr_30d(candles_4h, now)
            if np.isfinite(vr_val) and vr_val < vr_thr:
                vr_scale_mult = vr_sc

    # Champion C9: Breadth velocity edge contraction de-risk (past 2 completed 1h bars)
    bv_scale_mult = 1.0
    if signal != 0 and snap_mode == "SWING":
        bv_sc = float(getattr(settings, "breadth_contract_scale", Decimal("1.0")))
        bv_edge = float(getattr(settings, "breadth_edge_thresh", Decimal("0.75")))
        if bv_sc < 1.0 and prev_breadth is not None:
            cur_br_v = bull_frac if signal == 1 else bear_frac
            prev_br_v = prev_breadth[0] if signal == 1 else prev_breadth[1]
            if cur_br_v < bv_edge and (cur_br_v - prev_br_v) < -1e-9:
                if bv_sc <= 0.0:
                    signal = 0
                    reason = "breadth_contraction_blocked"
                else:
                    bv_scale_mult = bv_sc

    # Champion C11 (F1_Core4): Halve SWING risk when paying crowded funding (outside soft_mult_floor)
    fr_crowd_mult = 1.0
    if signal != 0 and snap_mode == "SWING":
        fr_thr = float(getattr(settings, "swing_crowd_fr_thresh", Decimal("0")))
        fr_sc = float(getattr(settings, "swing_crowd_fr_scale", Decimal("1.0")))
        if fr_thr > 0.0 and funding_rate is not None and np.isfinite(funding_rate):
            fr_signed = float(funding_rate) * (1.0 if signal == 1 else -1.0)
            if fr_signed >= fr_thr:
                if fr_sc <= 0.0:
                    signal = 0
                    reason = "crowded_funding_blocked"
                else:
                    fr_crowd_mult = fr_sc

    # C7 Pillar 4: Idiosyncratic altcoin 12h Donchian volume-confirmed breakout (decoupled from RSI pullback)
    if (
        signal == 0
        and idio_mode == "breakout"
        and bool(getattr(settings, "enable_idio_swing", False))
        and not is_btc
        and idio_rvol_ok
        and er4h_18 >= idio_er_min
    ):
        bw = max(12, int(getattr(settings, "idio_breakout_bars", 144)))
        if len(c5) >= bw + 1:
            hh_prev = float(np.max(h5[-(bw + 1) : -1]))
            ll_prev = float(np.min(l5[-(bw + 1) : -1]))
            if (
                c_last > hh_prev
                and not long_regime_ok
                and sym_bull_4h
                and not btc_bear_4h
                and (sym_ret12 - med_ret12) >= idio_rs12_min
            ):
                signal = 1
                snap_mode = "IDIO_SWING"
                reason = "idio_breakout_long"
            elif (
                not settings.long_only
                and c_last < ll_prev
                and not short_regime_ok
                and sym_bear_4h
                and not btc_bull_4h
                and (med_ret12 - sym_ret12) >= idio_rs12_min
            ):
                signal = -1
                snap_mode = "IDIO_SWING"
                reason = "idio_breakout_short"

    if snap_mode == "IDIO_SWING":
        eff_risk = float(getattr(settings, "idio_risk_frac", Decimal("0.0075")))
        if signal != 0 and idio_full_guards:
            cm_long_i = float(getattr(settings, "counter_macro_long_scale", Decimal("1.0")))
            cm_short_i = float(getattr(settings, "counter_macro_short_scale", Decimal("1.0")))
            if signal == 1 and (not btc_1d_bull) and cm_long_i < 1.0:
                if cm_long_i <= 0.0:
                    signal = 0
                    reason = "idio_counter_macro_1d_blocked_long"
                else:
                    eff_risk *= cm_long_i
            elif signal == -1 and btc_1d_bull and cm_short_i < 1.0:
                if cm_short_i <= 0.0:
                    signal = 0
                    reason = "idio_counter_macro_1d_blocked_short"
                else:
                    eff_risk *= cm_short_i
        if signal != 0 and idio_full_guards:
            fr_thr_i = float(getattr(settings, "swing_crowd_fr_thresh", Decimal("0")))
            fr_sc_i = float(getattr(settings, "swing_crowd_fr_scale", Decimal("1.0")))
            if fr_thr_i > 0.0 and funding_rate is not None and np.isfinite(funding_rate):
                fr_signed_i = float(funding_rate) * (1.0 if signal == 1 else -1.0)
                if fr_signed_i >= fr_thr_i:
                    if fr_sc_i <= 0.0:
                        signal = 0
                        reason = "idio_crowded_funding_blocked"
                    else:
                        eff_risk *= fr_sc_i
        if signal != 0 and idio_full_guards:
            vr_thr_i = float(getattr(settings, "vr_low_thresh", Decimal("0")))
            vr_sc_i = float(getattr(settings, "vr_low_scale", Decimal("1.0")))
            if vr_thr_i > 0.0 and vr_sc_i < 1.0:
                vr_val_i = float(precomputed_vr_30d) if precomputed_vr_30d is not None else compute_vr_30d(candles_4h, now)
                if np.isfinite(vr_val_i) and vr_val_i < vr_thr_i:
                    eff_risk *= vr_sc_i
    else:
        eff_risk = float(settings.risk_frac)
        solo_mult = float(getattr(settings, "solo_risk_scale", Decimal("0.75"))) if is_solo_entry else 1.0
        er_mult = (
            float(settings.er4h_soft_scale)
            if (float(settings.er4h_soft_thresh) > 0 and er4h_18 < float(settings.er4h_soft_thresh))
            else 1.0
        )
        soft_floor = float(getattr(settings, "soft_mult_floor", Decimal("0")))
        soft_prod = solo_mult * macro_scale_mult * eu_scale_mult * vr_scale_mult * bv_scale_mult * er_mult
        if soft_floor > 0.0:
            soft_prod = max(soft_floor, soft_prod)
        eff_risk *= rvol_scale_mult * fr_crowd_mult * soft_prod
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
        atr1h=Decimal(f"{atr1h:.8f}"),
        atr4h=Decimal(f"{atr4h:.8f}"),
        mode=snap_mode,
        is_solo=is_solo_entry,
        regime_confirmed=(regime_dir != 0 and not fresh_blocked),
    )


def human_swing_notional(
    cap: Decimal,
    equity: Decimal,
    leverage: int,
    eff_risk_frac: Decimal,
    stop_pct: Decimal,
    margin_ratio: Decimal,
    max_margin_cap: Optional[Decimal] = None,
    max_nominal_equity_mult: Optional[Decimal] = None,
) -> Decimal:
    """Compute equal-risk notional bounded by live equity margin cap and controller notional cap."""
    if stop_pct <= 0 or cap <= 0 or eff_risk_frac <= 0 or equity <= 0 or leverage <= 0:
        return Decimal("0")
    risk_notional = (equity * eff_risk_frac) / stop_pct
    if max_nominal_equity_mult is not None and max_nominal_equity_mult > 0:
        risk_notional = min(risk_notional, equity * max_nominal_equity_mult)
    if max_margin_cap is not None and max_margin_cap > 0:
        max_margin = min(equity * margin_ratio, max_margin_cap)
    else:
        max_margin = equity * margin_ratio
    margin_notional = max_margin * Decimal(leverage)
    return min(cap, risk_notional, margin_notional)


def compute_corr_btc_7d(
    candles_1h: Optional[CandleSource],
    btc_candles_1h: Optional[CandleSource],
    now: float,
    window_hours: int = 168,
    min_periods: int = 48,
) -> float:
    """Compute strictly causal 7-day rolling return correlation vs BTC on completed 1H bars."""
    if candles_1h is None or btc_candles_1h is None:
        return 0.75
    try:
        ts_s, _, _, _, c_s = _extract_completed_ohlcv(candles_1h, 3600, now, min_periods + 2)
        ts_b, _, _, _, c_b = _extract_completed_ohlcv(btc_candles_1h, 3600, now, min_periods + 2)
    except ValueError:
        return 0.75

    if len(ts_s) == len(ts_b) and np.array_equal(ts_s, ts_b) and np.allclose(c_s, c_b):
        return 1.0

    _, idx_s, idx_b = np.intersect1d(ts_s, ts_b, assume_unique=False, return_indices=True)
    if len(idx_s) < min_periods + 1:
        return 0.75

    cs = c_s[idx_s]
    cb = c_b[idx_b]
    # Enforce contiguous matching timestamps across return pairs where possible
    ts_common = ts_s[idx_s]
    rs = np.diff(cs) / np.maximum(cs[:-1], 1e-12)
    rb = np.diff(cb) / np.maximum(cb[:-1], 1e-12)
    valid = (np.diff(ts_common) == 3600) & np.isfinite(rs) & np.isfinite(rb)
    rs = rs[valid][-window_hours:]
    rb = rb[valid][-window_hours:]
    if len(rs) < min_periods:
        return 0.75
    sd_s = float(np.std(rs, ddof=1))
    sd_b = float(np.std(rb, ddof=1))
    if sd_s <= 1e-12 or sd_b <= 1e-12:
        return 0.75
    corr = float(np.corrcoef(rs, rb)[0, 1])
    if not np.isfinite(corr):
        return 0.75
    return float(np.clip(corr, 0.0, 1.0))


def estimate_open_swing_risk_items(
    account_positions: dict,
    in_flight_orders: dict,
    open_risk_meta: dict,
    pair_corrs: dict,
    equity: float,
    exclude_pair: str = "",
    fallback_stop_pct: float = 0.02,
) -> List[Tuple[float, float, float]]:
    """Build (side_sign, rem_risk_frac, corr_btc) list for live open/pending SWING exposure."""
    if equity <= 0.0:
        return []
    items: List[Tuple[float, float, float]] = []
    seen_pairs = set()

    for pos in (account_positions or {}).values():
        pair = getattr(pos, "trading_pair", "") or ""
        if not pair or pair == exclude_pair:
            continue
        amt = float(getattr(pos, "amount", 0) or 0)
        if abs(amt) <= 1e-12:
            continue
        seen_pairs.add(pair)
        meta = (open_risk_meta or {}).get(pair)
        if isinstance(meta, dict) and meta.get("mode") in ("CHOP_MR", "CHOP_B3", "CORE_TREND", "XSEC_MOM"):
            continue
        sgn = 1.0 if amt > 0 else -1.0
        qty = abs(amt)
        rem_loss: Optional[float] = None
        if isinstance(meta, dict) and meta.get("side") == (1 if sgn > 0 else -1):
            entry_px = float(meta.get("entry_price") or getattr(pos, "entry_price", 0) or 0)
            sl_px = float(meta.get("stop_loss") or 0)
            if entry_px > 0 and sl_px > 0:
                trail_trig = float(meta.get("trail_trig") or 0.016)
                trail_pb = float(meta.get("trail_pb") or 0.006)
                if sgn > 0:
                    peak = max(entry_px, float(meta.get("peak") or entry_px))
                    eff_sl = sl_px
                    if (peak - entry_px) / entry_px >= trail_trig:
                        eff_sl = max(eff_sl, peak * (1.0 - trail_pb))
                    rem_loss = max(0.0, (entry_px - eff_sl) * qty)
                else:
                    trough = min(entry_px, float(meta.get("trough") or entry_px))
                    eff_sl = sl_px
                    if (entry_px - trough) / entry_px >= trail_trig:
                        eff_sl = min(eff_sl, trough * (1.0 + trail_pb))
                    rem_loss = max(0.0, (eff_sl - entry_px) * qty)
        if rem_loss is None:
            ref_px = float(getattr(pos, "entry_price", 0) or getattr(pos, "mark_price", 0) or 0)
            rem_loss = qty * ref_px * fallback_stop_pct if ref_px > 0 else 0.0
        if rem_loss > 0.0:
            items.append((sgn, rem_loss / equity, float((pair_corrs or {}).get(pair, 0.75))))

    for order in (in_flight_orders or {}).values():
        if getattr(order, "is_done", True):
            continue
        pair = getattr(order, "trading_pair", "") or ""
        if not pair or pair == exclude_pair or pair in seen_pairs:
            continue
        meta = (open_risk_meta or {}).get(pair)
        if not isinstance(meta, dict) or meta.get("mode", "SWING") != "SWING":
            continue
        seen_pairs.add(pair)
        sgn = float(meta.get("side") or 1)
        entry_px = float(meta.get("entry_price") or 0)
        sl_px = float(meta.get("stop_loss") or 0)
        amt = float(meta.get("amount") or getattr(order, "amount", 0) or 0)
        if entry_px > 0 and sl_px > 0 and amt > 0:
            rem_loss = abs(entry_px - sl_px) * amt
            if rem_loss > 0.0:
                items.append((sgn, rem_loss / equity, float((pair_corrs or {}).get(pair, 0.75))))

    return items


def update_equity_curve_state(
    state: Optional[dict],
    now: float,
    curr_equity: float,
    eq_ma_days: int = 30,
    state_path: Optional[Union[str, Path]] = None,
) -> Tuple[dict, float, List[float]]:
    """Update peak equity and strictly prior-day daily equity closes with optional atomic persistence."""
    utc_day = datetime.fromtimestamp(float(now), tz=timezone.utc).strftime("%Y-%m-%d")
    cur_state = dict(state) if isinstance(state, dict) else {}
    daily_close = dict(cur_state.get("daily_close") or {})

    if not cur_state and state_path is not None:
        p = Path(state_path)
        if p.exists():
            try:
                loaded = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    cur_state = loaded
                    daily_close = dict(loaded.get("daily_close") or {})
            except Exception:
                pass

    prev_peak = float(cur_state.get("peak_equity") or 0.0)
    peak_equity = max(prev_peak, float(curr_equity)) if curr_equity > 0 else prev_peak
    prev_day_saved = cur_state.get("last_day")
    last_flush = float(cur_state.get("last_flush_ts") or 0.0)

    if curr_equity > 0:
        daily_close[utc_day] = round(float(curr_equity), 2)
    keep_n = max(int(eq_ma_days) + 5, 45)
    if len(daily_close) > keep_n:
        for old_k in sorted(daily_close.keys())[:-keep_n]:
            del daily_close[old_k]

    prior_days = [float(v) for k, v in sorted(daily_close.items()) if k < utc_day]
    new_state = {
        "peak_equity": round(peak_equity, 2),
        "daily_close": daily_close,
        "last_day": utc_day,
        "last_flush_ts": last_flush,
    }
    if state_path is not None and curr_equity > 0:
        should_flush = (prev_day_saved != utc_day) or (peak_equity > prev_peak + 1e-6) or ((now - last_flush) >= 300.0)
        if should_flush:
            new_state["last_flush_ts"] = float(now)
            p = Path(state_path)
            try:
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_suffix(".tmp")
                tmp.write_text(json.dumps(new_state, sort_keys=True), encoding="utf-8")
                os.replace(tmp, p)
            except Exception:
                pass

    return new_state, peak_equity, prior_days


def compute_live_dd_risk_mult(
    state: Optional[dict],
    now: float,
    curr_equity: float,
    settings: MeanReversionSettings,
) -> Tuple[dict, float]:
    """Update shared equity state and compute drawdown + equity-MA de-risk multiplier."""
    dd_thresh = float(getattr(settings, "dd_derisk_thresh", Decimal("0.08")))
    dd_scale = float(getattr(settings, "dd_derisk_scale", Decimal("0.50")))
    eq_ma_days = int(getattr(settings, "eq_ma_days", 30))
    eq_ma_min_days = int(getattr(settings, "eq_ma_min_days", 10))
    state_path = getattr(settings, "equity_state_file", None)

    new_state, peak_eq, prior_days = update_equity_curve_state(
        state=state,
        now=now,
        curr_equity=curr_equity,
        eq_ma_days=eq_ma_days,
        state_path=state_path,
    )
    mult = compute_dd_derisk_multiplier(
        curr_equity=curr_equity,
        peak_equity=peak_eq,
        daily_eq_history=prior_days,
        dd_thresh=dd_thresh,
        dd_scale=dd_scale,
        eq_ma_days=eq_ma_days,
        eq_ma_min_days=eq_ma_min_days,
    )
    return new_state, mult


def cap_swing_risk_fraction(
    base_eff_risk: Decimal,
    candidate_sign: float,
    candidate_corr: float,
    account_positions: dict,
    in_flight_orders: dict,
    open_risk_meta: dict,
    pair_corrs: dict,
    equity: float,
    settings: MeanReversionSettings,
    exclude_pair: str = "",
) -> Optional[Decimal]:
    """Apply concurrent unprotected scaling and correlation/open-risk budget to SWING risk."""
    eff_risk = float(base_eff_risk)
    if eff_risk <= 0.0:
        return None
    items = estimate_open_swing_risk_items(
        account_positions=account_positions,
        in_flight_orders=in_flight_orders,
        open_risk_meta=open_risk_meta,
        pair_corrs=pair_corrs,
        equity=equity,
        exclude_pair=exclude_pair,
    )
    same_side_items = [it for it in items if it[0] == candidate_sign]
    if same_side_items:
        unprot_2 = float(getattr(settings, "unprot_2nd_scale", Decimal("0.60")))
        unprot_3 = float(getattr(settings, "unprot_3rd_scale", Decimal("0.40")))
        if unprot_2 < 1.0 or unprot_3 < 1.0:
            has_prot = False
            for pos in (account_positions or {}).values():
                pair = getattr(pos, "trading_pair", "") or ""
                if pair in ("", exclude_pair):
                    continue
                if float(getattr(pos, "amount", 0) or 0) * candidate_sign <= 0:
                    continue
                meta = (open_risk_meta or {}).get(pair)
                if isinstance(meta, dict) and meta.get("mode", "SWING") != "SWING":
                    continue
                upnl = getattr(pos, "unrealized_pnl", None)
                if upnl is not None and float(upnl) >= 0.0:
                    has_prot = True
                    break
            if not has_prot:
                eff_risk *= (unprot_2 if len(same_side_items) == 1 else unprot_3)

    max_open = getattr(settings, "max_open_risk_pct", None)
    if max_open is not None and float(max_open) > 0.0:
        max_open_f = float(max_open)
        if bool(getattr(settings, "corr_risk_budget", True)):
            capped = solve_corr_factor_risk_cap(
                open_risk_items=items,
                candidate_sign=candidate_sign,
                candidate_corr=candidate_corr,
                desired_risk=eff_risk,
                max_factor_risk=max_open_f,
                min_rem_budget=0.003,
            )
            if capped is None:
                return None
            eff_risk = capped
        else:
            rem_budget = max_open_f - sum(r for _, r, _ in items)
            if rem_budget < 0.003:
                return None
            eff_risk = min(eff_risk, rem_budget)

    return Decimal(f"{eff_risk:.6f}")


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

    min_net_edge_bps = float(getattr(settings, "mr_min_net_edge_bps", Decimal("0")))
    if signal != 0 and min_net_edge_bps > 0.0:
        est_friction_bps = float(getattr(settings, "mr_est_friction_bps", Decimal("9")))
        dist_mean_bps = ((mean_val - c_last) / c_last * 1e4) if signal == 1 else ((c_last - mean_val) / c_last * 1e4)
        if (dist_mean_bps - est_friction_bps) < min_net_edge_bps:
            signal = 0
            reason = "chop_mr_low_net_edge"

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
    max_margin_cap: Optional[Decimal] = None,
) -> Decimal:
    """Compute low-leverage margin-capped notional for regime-isolated chop MR (pure equity ratio if cap is None)."""
    if cap <= 0 or equity <= 0 or chop_leverage <= 0 or margin_ratio <= 0:
        return Decimal("0")
    if max_margin_cap is not None and max_margin_cap > 0:
        max_margin = min(equity * margin_ratio, max_margin_cap)
    else:
        max_margin = equity * margin_ratio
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


@dataclass(frozen=True)
class CoreTrendSnapshot:
    candle_timestamp: float
    signal: int  # +1 LONG, -1 SHORT, 0 NONE
    stop_pct: Decimal
    take_profit_pct: Decimal
    atr4h: Decimal
    eff_risk_frac: Decimal
    reason: str


def core_trend_snapshot(
    candles_4h: CandleSource,
    now: float,
    mid: Decimal,
    settings: MeanReversionSettings,
    *,
    btc_candles_4h: Optional[CandleSource] = None,
    precomputed_btc_4h: Optional[Tuple[bool, bool]] = None,
    precomputed_btc_1d_bull: Optional[bool] = None,
    btc_candles_1d: Optional[CandleSource] = None,
) -> CoreTrendSnapshot:
    """C7 Pillar 5: Slow 4H Donchian-20 structural trend core sleeve (aligned with okx_human_trader.py)."""
    if not mid.is_finite() or mid <= 0:
        raise ValueError("Invalid mid price")
    ts4, _, h4, l4, c4 = _extract_completed_ohlcv(candles_4h, 14400, now, 52)
    last_ts = float(ts4[-1])
    atr4h = _wilder_atr_last_arr(h4, l4, c4, period=int(getattr(settings, "atr_length", 14)))
    sym_bull_4h, sym_bear_4h, _, _ = _four_hour_structure_arr(c4)

    if precomputed_btc_4h is not None:
        btc_bull_4h, btc_bear_4h = precomputed_btc_4h
    elif btc_candles_4h is not None:
        btc_bull_4h, btc_bear_4h = compute_btc_4h_regime(btc_candles_4h, now)
    else:
        btc_bull_4h, btc_bear_4h = sym_bull_4h, sym_bear_4h

    if precomputed_btc_1d_bull is not None:
        btc_1d_bull = bool(precomputed_btc_1d_bull)
    elif btc_candles_1d is not None:
        try:
            btc_1d_bull = compute_btc_1d_bull(btc_candles_1d, now)
        except ValueError:
            btc_1d_bull = True
    else:
        btc_1d_bull = True

    hh20 = float(np.max(h4[-21:-1]))
    ll20 = float(np.min(l4[-21:-1]))
    c4_last = float(c4[-1])

    atr_mult = float(getattr(settings, "core_trend_atr_mult", Decimal("3.0")))
    stop_pct_f = float(np.clip(atr_mult * (atr4h / float(mid)), 0.025, 0.14))
    eff_risk = float(getattr(settings, "core_trend_risk_pct", Decimal("0.004")))
    cm_long = float(getattr(settings, "counter_macro_long_scale", Decimal("1.0")))

    signal = 0
    reason = "core_trend_no_breakout"
    if c4_last > hh20 and sym_bull_4h and btc_bull_4h:
        if (not btc_1d_bull) and cm_long <= 0.0:
            reason = "core_trend_macro_blocked_long"
        else:
            if (not btc_1d_bull) and cm_long < 1.0:
                eff_risk *= cm_long
            signal = 1
            reason = "core_trend_4h_donchian_long"
    elif (
        (not settings.long_only)
        and (not bool(getattr(settings, "core_long_only", False)))
        and c4_last < ll20
        and sym_bear_4h
        and btc_bear_4h
    ):
        signal = -1
        reason = "core_trend_4h_donchian_short"

    return CoreTrendSnapshot(
        candle_timestamp=last_ts,
        signal=signal,
        stop_pct=Decimal(f"{stop_pct_f:.6f}"),
        take_profit_pct=Decimal("0.50"),
        atr4h=Decimal(f"{atr4h:.8f}"),
        eff_risk_frac=Decimal(f"{eff_risk:.6f}"),
        reason=reason,
    )


def core_trend_notional(
    cap: Decimal,
    equity: Decimal,
    core_leverage: int,
    eff_risk_frac: Decimal,
    stop_pct: Decimal,
    max_margin_ratio: Decimal = Decimal("0.12"),
) -> Decimal:
    """Compute conservative 3x-capped equal-risk notional for slow 4H CORE_TREND sleeve."""
    if cap <= 0 or equity <= 0 or core_leverage <= 0 or eff_risk_frac <= 0 or stop_pct <= 0:
        return Decimal("0")
    risk_notional = (equity * eff_risk_frac) / stop_pct
    margin_notional = equity * max_margin_ratio * Decimal(core_leverage)
    return min(cap, risk_notional, margin_notional)
