"""Causal multi-timeframe regime detection engine for OKX perpetual swing trading.

Zero-Lookahead Guarantee:
All higher-timeframe (15m / 1h / 4h) candles are labeled by their *completion*
timestamp (`label='right', closed='left'`) and aligned onto 5m bars using the
5m bar close time (`bar_end_dt = bar_start_dt + 5m`) via forward-fill (`ffill`).
Thus, at the close of 5m bar `i`, only higher-timeframe bars whose completion
timestamp is `<= bar_end_dt` are ever visible.

Retained Optimal Regime Combination:
1. 4H Structural Alignment + BTC Resonance:
   - Bullish: 4H Close > EMA20_4h > EMA50_4h and EMA20_4h rising, for both symbol and BTC.
   - Bearish: 4H Close < EMA20_4h < EMA50_4h and EMA20_4h falling, for both symbol and BTC.
2. Cross-Sectional Market Breadth (multi-asset universe on completed 1H/4H bars):
   - Bullish breadth >= 60% (Close_1h > EMA20_1h and Close_4h > EMA20_4h) & median 12h return > 0.
   - Bearish breadth >= 60% (Close_1h < EMA20_1h and Close_4h < EMA20_4h) & median 12h return < 0.
3. 15m Wilder ATR(14) exported for stop-loss volatility scaling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RegimeConfig:
    """Parameters for the optimal 4H + BTC + Market Breadth regime engine."""

    require_btc_4h: bool = True
    min_breadth_frac: float = 0.60
    long_min_breadth_frac: Optional[float] = None
    short_min_breadth_frac: Optional[float] = None
    min_median_ret_12h: float = 0.0
    min_er4h_18: float = 0.0
    btc_solo_trend: bool = False
    eth_solo_with_btc: bool = False
    solo_min_er4h: float = 0.30
    alt_basket_solo: bool = False
    alt_basket_min_cnt: int = 6
    alt_basket_min_er: float = 0.25


def _wilder_atr(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> pd.Series:
    """Compute causal Wilder ATR."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False).mean()
    atr.iloc[:period] = np.nan
    return atr


def _resample_completed(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    v: np.ndarray,
    bar_start_idx: pd.DatetimeIndex,
    rule: str,
) -> pd.DataFrame:
    """Resample 5m bars into completed higher-TF bars indexed by completion timestamp."""
    df = pd.DataFrame({"o": o, "h": h, "l": l, "c": c, "v": v}, index=bar_start_idx)
    res = df.resample(rule, origin="epoch", closed="left", label="right").agg(
        {"o": "first", "h": "max", "l": "min", "c": "last", "v": "sum"}
    )
    counts = df["c"].resample(rule, origin="epoch", closed="left", label="right").count()
    res = res[counts > 0].dropna()
    final_end = bar_start_idx[-1] + pd.Timedelta(minutes=5)
    return res[res.index <= final_end]


def precompute_regime_features(
    common_ts: List[pd.Timestamp],
    market_data: Dict[str, Dict[str, np.ndarray]],
    symbols: List[str],
) -> Dict[str, Dict[str, np.ndarray]]:
    """Precompute strictly causal 15m ATR, 4H structure, and 10-coin breadth features."""
    bar_start_idx = pd.DatetimeIndex(common_ts)
    bar_end_idx = bar_start_idx + pd.Timedelta(minutes=5)
    n_bars = len(common_ts)

    def _align(series: pd.Series, fill_val=np.nan, dtype=np.float64) -> np.ndarray:
        aligned = series.reindex(bar_end_idx, method="ffill")
        if fill_val is not None and not (isinstance(fill_val, float) and np.isnan(fill_val)):
            aligned = aligned.fillna(fill_val)
        return aligned.to_numpy(dtype=dtype, copy=True)

    sym_1h: Dict[str, pd.DataFrame] = {}
    sym_4h: Dict[str, pd.DataFrame] = {}
    features: Dict[str, Dict[str, np.ndarray]] = {}

    for s in symbols:
        sd = market_data[s]
        df15 = _resample_completed(sd["o"], sd["h"], sd["l"], sd["c"], sd["v"], bar_start_idx, "15min")
        df1h = _resample_completed(sd["o"], sd["h"], sd["l"], sd["c"], sd["v"], bar_start_idx, "1h")
        df4h = _resample_completed(sd["o"], sd["h"], sd["l"], sd["c"], sd["v"], bar_start_idx, "4h")

        atr15 = _wilder_atr(df15["h"], df15["l"], df15["c"], period=14)
        atr1h = _wilder_atr(df1h["h"], df1h["l"], df1h["c"], period=14)
        atr4h = _wilder_atr(df4h["h"], df4h["l"], df4h["c"], period=14)

        ema20_1h = df1h["c"].ewm(span=20, adjust=False).mean()
        df1h["ema20"] = ema20_1h
        df1h["ret1h"] = df1h["c"].pct_change()
        df1h["ret12"] = df1h["c"] / df1h["c"].shift(12) - 1.0
        atr1h_med_7d = atr1h.rolling(168, min_periods=48).median().replace(0.0, np.nan)
        atr_exp_1h = atr1h / atr1h_med_7d
        sym_1h[s] = df1h

        ema20_4h = df4h["c"].ewm(span=20, adjust=False).mean()
        ema50_4h = df4h["c"].ewm(span=50, adjust=False).mean()
        bull_4h = (df4h["c"] > ema20_4h) & (ema20_4h > ema50_4h) & (ema20_4h > ema20_4h.shift(1))
        bear_4h = (df4h["c"] < ema20_4h) & (ema20_4h < ema50_4h) & (ema20_4h < ema20_4h.shift(1))
        er4h_net = (df4h["c"] - df4h["c"].shift(18)).abs()
        er4h_path = df4h["c"].diff().abs().rolling(18, min_periods=18).sum().replace(0.0, np.nan)
        er4h_18 = er4h_net / er4h_path
        # Causal 72h (18 x 4h) volatility-adjusted momentum (Information Ratio)
        ret4h_1 = df4h["c"].pct_change()
        ret72_4h = df4h["c"] / df4h["c"].shift(18) - 1.0
        vol72_4h = ret4h_1.rolling(18, min_periods=18).std(ddof=0).clip(lower=1e-4)
        ir_72h = ret72_4h / vol72_4h
        # Causal 30-day (180 x 4h) Variance Ratio (trend persistence vs chop, pure price structure)
        log_r1 = np.log(df4h["c"] / df4h["c"].shift(1))
        log_r4 = np.log(df4h["c"] / df4h["c"].shift(4))
        var1 = log_r1.rolling(180, min_periods=60).var(ddof=0)
        var4 = log_r4.rolling(180, min_periods=60).var(ddof=0)
        vr_30d = var4 / np.maximum(4.0 * var1, 1e-12)
        hh4h_20 = df4h["h"].rolling(20, min_periods=20).max().shift(1)
        ll4h_20 = df4h["l"].rolling(20, min_periods=20).min().shift(1)
        brk_4h_long = df4h["c"] > hh4h_20
        brk_4h_short = df4h["c"] < ll4h_20
        df4h["ema20"] = ema20_4h
        sym_4h[s] = df4h

        features[s] = {
            "atr15m": _align(atr15),
            "atr1h": _align(atr1h),
            "atr4h": _align(atr4h),
            "atr_exp_ratio": _align(atr_exp_1h, fill_val=1.0, dtype=np.float64),
            "bull_4h": _align(bull_4h.astype(float), fill_val=0.0, dtype=np.float64) > 0.5,
            "bear_4h": _align(bear_4h.astype(float), fill_val=0.0, dtype=np.float64) > 0.5,
            "er4h_18": _align(er4h_18, fill_val=0.0, dtype=np.float64),
            "ir_72h": _align(ir_72h, fill_val=0.0, dtype=np.float64),
            "vr_30d": _align(vr_30d, fill_val=1.0, dtype=np.float64),
            "ret12h": _align(df1h["ret12"], fill_val=0.0, dtype=np.float64),
            "brk_4h_long": _align(brk_4h_long.astype(float), fill_val=0.0, dtype=np.float64) > 0.5,
            "brk_4h_short": _align(brk_4h_short.astype(float), fill_val=0.0, dtype=np.float64) > 0.5,
        }

    # Causal 24h (1D) BTC macro trend on completed UTC-aligned 24h bars
    btc_sym = "BTC-USDT-SWAP" if "BTC-USDT-SWAP" in features else symbols[0]
    btc_sd = market_data[btc_sym]
    df_btc_1d = _resample_completed(btc_sd["o"], btc_sd["h"], btc_sd["l"], btc_sd["c"], btc_sd["v"], bar_start_idx, "24h")
    ema50_1d = df_btc_1d["c"].ewm(span=50, adjust=False).mean()
    btc_1d_bull = _align((df_btc_1d["c"] > ema50_1d).astype(float), fill_val=1.0, dtype=np.float64) > 0.5

    # Causal 7-day (168h) rolling return correlation with BTC on completed 1H bars
    btc_ret1h = sym_1h[btc_sym]["ret1h"]
    for s in symbols:
        features[s]["btc_1d_bull"] = btc_1d_bull
        if s == btc_sym:
            features[s]["corr_btc_7d"] = np.ones(n_bars, dtype=np.float64)
        else:
            corr_1h = sym_1h[s]["ret1h"].rolling(168, min_periods=48).corr(btc_ret1h)
            features[s]["corr_btc_7d"] = np.clip(_align(corr_1h, fill_val=0.75, dtype=np.float64), 0.0, 1.0)

    # Cross-sectional 10-symbol breadth on aligned completed 1H grid
    common_1h_idx = sym_1h[symbols[0]].index
    for s in symbols[1:]:
        common_1h_idx = common_1h_idx.intersection(sym_1h[s].index)

    bull_mat = np.zeros((len(symbols), len(common_1h_idx)), dtype=np.float64)
    bear_mat = np.zeros((len(symbols), len(common_1h_idx)), dtype=np.float64)
    ret12_mat = np.full((len(symbols), len(common_1h_idx)), np.nan, dtype=np.float64)

    for idx_s, s in enumerate(symbols):
        d1 = sym_1h[s].reindex(common_1h_idx)
        d4 = sym_4h[s].reindex(common_1h_idx, method="ffill")
        bull_mat[idx_s] = ((d1["c"] > d1["ema20"]) & (d4["c"] > d4["ema20"])).fillna(False).to_numpy(dtype=np.float64)
        bear_mat[idx_s] = ((d1["c"] < d1["ema20"]) & (d4["c"] < d4["ema20"])).fillna(False).to_numpy(dtype=np.float64)
        ret12_mat[idx_s] = d1["ret12"].to_numpy(dtype=np.float64)

    bull_frac_1h = pd.Series(np.mean(bull_mat, axis=0), index=common_1h_idx)
    bear_frac_1h = pd.Series(np.mean(bear_mat, axis=0), index=common_1h_idx)
    valid_ret_cols = np.any(np.isfinite(ret12_mat), axis=0)
    med_vals = np.zeros(len(common_1h_idx), dtype=np.float64)
    if np.any(valid_ret_cols):
        med_vals[valid_ret_cols] = np.nanmedian(ret12_mat[:, valid_ret_cols], axis=0)
    med_ret12_1h = pd.Series(med_vals, index=common_1h_idx)

    bull_frac_5m = _align(bull_frac_1h, fill_val=0.0, dtype=np.float64)
    bear_frac_5m = _align(bear_frac_1h, fill_val=0.0, dtype=np.float64)
    med_ret12_5m = _align(med_ret12_1h, fill_val=0.0, dtype=np.float64)

    btc_bull_4h = features[btc_sym]["bull_4h"]
    btc_bear_4h = features[btc_sym]["bear_4h"]

    # Causal ALT_INDEX / BTC 4H relative strength (internal BTC.D proxy) & altcoin 4H trend counts
    alt_syms = [s for s in symbols if s != btc_sym]
    common_4h_idx = sym_4h[btc_sym].index
    for s in alt_syms:
        common_4h_idx = common_4h_idx.intersection(sym_4h[s].index)
    if alt_syms and len(common_4h_idx) > 0:
        btc_c4 = sym_4h[btc_sym]["c"].reindex(common_4h_idx).to_numpy(dtype=np.float64)
        log_ratios = np.mean(
            [np.log(np.maximum(sym_4h[s]["c"].reindex(common_4h_idx).to_numpy(dtype=np.float64), 1e-12) / np.maximum(btc_c4, 1e-12)) for s in alt_syms],
            axis=0,
        )
        alt_btc_ser = pd.Series(np.exp(log_ratios), index=common_4h_idx)
        ab_e20 = alt_btc_ser.ewm(span=20, adjust=False).mean()
        ab_e50 = alt_btc_ser.ewm(span=50, adjust=False).mean()
        alt_btc_bull = _align(((alt_btc_ser > ab_e20) & (ab_e20 > ab_e50)).astype(float), fill_val=0.0, dtype=np.float64) > 0.5
        alt_btc_bear = _align(((alt_btc_ser < ab_e20) & (ab_e20 < ab_e50)).astype(float), fill_val=0.0, dtype=np.float64) > 0.5
        alt_bull_cnt = np.sum([features[s]["bull_4h"].astype(np.int32) for s in alt_syms], axis=0)
        alt_bear_cnt = np.sum([features[s]["bear_4h"].astype(np.int32) for s in alt_syms], axis=0)
    else:
        alt_btc_bull = np.zeros(n_bars, dtype=bool)
        alt_btc_bear = np.zeros(n_bars, dtype=bool)
        alt_bull_cnt = np.zeros(n_bars, dtype=np.int32)
        alt_bear_cnt = np.zeros(n_bars, dtype=np.int32)

    for s in symbols:
        features[s]["btc_bull_4h"] = btc_bull_4h
        features[s]["btc_bear_4h"] = btc_bear_4h
        features[s]["univ_bull_frac"] = bull_frac_5m
        features[s]["univ_bear_frac"] = bear_frac_5m
        features[s]["univ_med_ret12"] = med_ret12_5m
        features[s]["alt_btc_bull_4h"] = alt_btc_bull
        features[s]["alt_btc_bear_4h"] = alt_btc_bear
        features[s]["alt_bull_cnt_4h"] = alt_bull_cnt
        features[s]["alt_bear_cnt_4h"] = alt_bear_cnt

    assert len(bull_frac_5m) == n_bars
    return features


def compute_regime_masks(
    regime_features: Dict[str, Dict[str, np.ndarray]],
    symbols: List[str],
    cfg: RegimeConfig,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Compute per-bar boolean masks (long_allowed, short_allowed) for each symbol."""
    masks: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    long_b_min = cfg.long_min_breadth_frac if cfg.long_min_breadth_frac is not None else cfg.min_breadth_frac
    short_b_min = cfg.short_min_breadth_frac if cfg.short_min_breadth_frac is not None else cfg.min_breadth_frac
    btc_rf = regime_features.get("BTC-USDT-SWAP")

    for s in symbols:
        rf = regime_features[s]
        long_ok = rf["bull_4h"] & (rf["univ_bull_frac"] >= long_b_min) & (
            rf["univ_med_ret12"] > cfg.min_median_ret_12h
        )
        short_ok = rf["bear_4h"] & (rf["univ_bear_frac"] >= short_b_min) & (
            rf["univ_med_ret12"] < -cfg.min_median_ret_12h
        )
        if cfg.require_btc_4h:
            long_ok = long_ok & rf["btc_bull_4h"]
            short_ok = short_ok & rf["btc_bear_4h"]
        if cfg.min_er4h_18 > 0.0 and "er4h_18" in rf:
            er_ok = rf["er4h_18"] >= cfg.min_er4h_18
            long_ok = long_ok & er_ok
            short_ok = short_ok & er_ok

        # Optional P2a: Allow BTC (and optionally ETH when aligned with BTC) to trade solo 4H trend without 60% alt breadth
        if cfg.btc_solo_trend and (s == "BTC-USDT-SWAP" or (cfg.eth_solo_with_btc and s == "ETH-USDT-SWAP")):
            ret12_arr = rf.get("ret12h")
            er_arr = rf.get("er4h_18")
            if ret12_arr is not None and er_arr is not None:
                solo_er_ok = er_arr >= cfg.solo_min_er4h
                btc_er_ok = (btc_rf["er4h_18"] >= cfg.solo_min_er4h) if (btc_rf is not None and "er4h_18" in btc_rf) else True
                solo_long = rf["bull_4h"] & rf["btc_bull_4h"] & solo_er_ok & btc_er_ok & (ret12_arr > 0.0)
                solo_short = rf["bear_4h"] & rf["btc_bear_4h"] & solo_er_ok & btc_er_ok & (ret12_arr < 0.0)
                long_ok = long_ok | solo_long
                short_ok = short_ok | solo_short

        # Optional C8 M1C-2: Allow altcoin basket trend when BTC 4H is flat but >= N alts trend together
        if cfg.alt_basket_solo and s != "BTC-USDT-SWAP" and "alt_bull_cnt_4h" in rf:
            btc_flat = (~rf["btc_bull_4h"]) & (~rf["btc_bear_4h"])
            er_ok_a = rf["er4h_18"] >= cfg.alt_basket_min_er
            ab_long = (
                btc_flat
                & rf["bull_4h"]
                & er_ok_a
                & (rf["alt_bull_cnt_4h"] >= cfg.alt_basket_min_cnt)
                & (rf["univ_bull_frac"] >= long_b_min)
                & (rf["univ_med_ret12"] > cfg.min_median_ret_12h)
            )
            ab_short = (
                btc_flat
                & rf["bear_4h"]
                & er_ok_a
                & (rf["alt_bear_cnt_4h"] >= cfg.alt_basket_min_cnt)
                & (rf["univ_bear_frac"] >= short_b_min)
                & (rf["univ_med_ret12"] < -cfg.min_median_ret_12h)
            )
            long_ok = long_ok | ab_long
            short_ok = short_ok | ab_short

        masks[s] = (long_ok, short_ok)
    return masks


def compute_chop_masks(
    regime_features: Dict[str, Dict[str, np.ndarray]],
    symbols: List[str],
    regime_masks: Dict[str, Tuple[np.ndarray, np.ndarray]],
    *,
    chop_er_max: float = 0.18,
    div_low: float = 0.35,
    div_high: float = 0.65,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Compute strictly causal non-trending chop masks isolated from SWING trend regimes.

    Returns:
        any_swing_regime: (n_bars,) bool array, True when any symbol allows SWING trend entry.
        chop_pair_mask: (n_bars,) bool array, True when regime_dir==0 and breadth is in [div_low, div_high].
        chop_mr_masks: per-symbol (n_bars,) bool array, True when not in SWING regime,
            BTC 4H is non-trending, and both BTC & symbol 4H ER < chop_er_max.
    """
    first_sym = symbols[0]
    n_bars = len(regime_features[first_sym]["er4h_18"])
    any_swing_regime = np.zeros(n_bars, dtype=bool)
    for s in symbols:
        lo, sh = regime_masks[s]
        any_swing_regime |= (lo | sh)

    btc_sym = "BTC-USDT-SWAP" if "BTC-USDT-SWAP" in regime_features else first_sym
    btc_rf = regime_features[btc_sym]
    btc_non_trend = (~btc_rf["btc_bull_4h"]) & (~btc_rf["btc_bear_4h"])
    btc_er_low = btc_rf["er4h_18"] < chop_er_max

    bf = btc_rf["univ_bull_frac"]
    sf = btc_rf["univ_bear_frac"]
    div_ok = ((bf >= div_low) & (bf <= div_high)) | ((sf >= div_low) & (sf <= div_high))
    chop_pair_mask = (~any_swing_regime) & div_ok

    base_mr = (~any_swing_regime) & btc_non_trend & btc_er_low
    chop_mr_masks: Dict[str, np.ndarray] = {}
    for s in symbols:
        sym_er_low = regime_features[s]["er4h_18"] < chop_er_max
        chop_mr_masks[s] = base_mr & sym_er_low

    return any_swing_regime, chop_pair_mask, chop_mr_masks


def _corr_factor_moments(
    open_risk_items: Iterable[Tuple[float, float, float]],
) -> Tuple[float, float]:
    """Return (systematic_signed_sum, idiosyncratic_variance) for single-factor BTC correlation risk."""
    sys_sum = 0.0
    idio_var = 0.0
    for sgn, rem_risk, rho in open_risk_items:
        if rem_risk <= 0.0:
            continue
        rho_c = float(np.clip(rho, 0.0, 1.0))
        sys_sum += float(sgn) * float(rem_risk) * rho_c
        idio_var += float(rem_risk) * float(rem_risk) * max(0.0, 1.0 - rho_c * rho_c)
    return sys_sum, idio_var


def compute_corr_factor_open_risk(
    open_risk_items: Iterable[Tuple[float, float, float]],
    extra_item: Optional[Tuple[float, float, float]] = None,
) -> float:
    """Compute single-factor BTC-correlation-adjusted open downside risk.

    Each item is ``(side_sign, rem_risk_frac, corr_btc)`` with ``side_sign`` in
    ``{+1.0, -1.0}``, ``rem_risk_frac >= 0``, and ``corr_btc`` in ``[0, 1]``.
    """
    items = list(open_risk_items)
    if extra_item is not None:
        items.append(extra_item)
    sys_sum, idio_var = _corr_factor_moments(items)
    return float(np.sqrt(sys_sum * sys_sum + idio_var))


def solve_corr_factor_risk_cap(
    open_risk_items: Sequence[Tuple[float, float, float]],
    candidate_sign: float,
    candidate_corr: float,
    desired_risk: float,
    max_factor_risk: Optional[float],
    min_rem_budget: float = 0.003,
) -> Optional[float]:
    """Return max allowed per-trade risk <= desired_risk under correlation factor budget, or None if blocked."""
    if desired_risk <= 0.0:
        return None
    if max_factor_risk is None or max_factor_risk <= 0.0:
        return desired_risk

    sys_sum, idio_var = _corr_factor_moments(open_risk_items)
    cur_risk_sq = sys_sum * sys_sum + idio_var
    cur_risk = float(np.sqrt(cur_risk_sq))
    if cur_risk >= max_factor_risk - min_rem_budget:
        return None

    rho_k = float(np.clip(candidate_corr, 0.0, 1.0))
    proj = sys_sum * float(candidate_sign) * rho_k
    full_risk = float(np.sqrt(cur_risk_sq + 2.0 * proj * desired_risk + desired_risk * desired_risk))
    if full_risk <= max_factor_risk:
        return desired_risk

    # Exact positive root of r^2 + 2 * proj * r - (B^2 - cur_risk^2) = 0
    disc = proj * proj + (max_factor_risk * max_factor_risk - cur_risk_sq)
    if disc <= 0.0:
        return None
    r_star = min(desired_risk, -proj + float(np.sqrt(disc)))
    if r_star < min_rem_budget:
        return None
    return r_star


def compute_dd_derisk_multiplier(
    curr_equity: float,
    peak_equity: float,
    daily_eq_history: Sequence[float],
    dd_thresh: float = 0.08,
    dd_scale: float = 0.50,
    eq_ma_days: int = 30,
    eq_ma_min_days: int = 10,
) -> float:
    """Scale down risk when drawdown >= dd_thresh and equity is below its daily MA."""
    if peak_equity <= 0.0 or curr_equity <= 0.0 or dd_thresh <= 0.0 or dd_scale >= 1.0:
        return 1.0
    curr_dd = (peak_equity - curr_equity) / peak_equity
    if curr_dd < dd_thresh:
        return 1.0
    if eq_ma_days > 0 and len(daily_eq_history) >= eq_ma_min_days:
        eq_ma = float(np.mean(daily_eq_history[-eq_ma_days:]))
        if curr_equity >= eq_ma:
            return 1.0
    return float(dd_scale)
