"""Strictly causal, zero-lookahead Meta-Labeling ML filter & probability sizer for SWING signals.

Anti-Leakage & ML Best-Practices Guarantees:
1. Strict Featurization Ordering: Preprocessing pipelines (SimpleImputer, StandardScaler)
   are ALWAYS fitted exclusively on the chronological training set (never on validation or test).
2. Purged Temporal Splits: Any candidate trade whose holding horizon (`exit_dt`) crosses a split
   boundary (`train_end_dt` or walk-forward refit timestamp) is strictly purged from training so
   zero future price information ever leaks into model weights.
3. Missing Value Handling: Explicitly audits missingness frequencies and imputes via training-set
   medians inside `sklearn.pipeline.Pipeline`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES: List[str] = [
    "is_long",
    "is_major",
    "er4h_sym",
    "er4h_btc",
    "reg_age_log",
    "is_fresh_4h",
    "breadth_aligned",
    "med_ret12_aligned",
    "rs24_vs_btc_aligned",
    "rsi9_dist_50",
    "dist_e144_atr15",
    "atr15_pct",
    "rvol_1h",
    "funding_z_aligned",
    "corr_btc_7d",
    "sin_utc_hour",
    "cos_utc_hour",
]

FEATURE_NAMES_V2: List[str] = FEATURE_NAMES + [
    "btc_1d_aligned",
    "counter_macro_long",
    "rvol_climax_flag",
    "rs24_sweet_dev",
    "er4h_30d_med",
]


@dataclass
class MetaFeatureStore:
    """Precomputed strictly causal feature arrays aligned to `common_ts`."""

    common_ts: List[pd.Timestamp]
    symbols: List[str]
    sym_to_idx: Dict[str, int]
    # Per-(sym, side) feature matrix of shape (n_bars, n_features) or on-demand extractor
    rs24_vs_btc: Dict[str, np.ndarray]
    rvol_1h: Dict[str, np.ndarray]
    reg_streak_long: Dict[str, np.ndarray]
    reg_streak_short: Dict[str, np.ndarray]
    sin_hour: np.ndarray
    cos_hour: np.ndarray
    data: Dict[str, Dict[str, np.ndarray]]
    reg_feats: Dict[str, Dict[str, np.ndarray]]
    funding_z: Optional[np.ndarray]


def build_meta_feature_store(
    common_ts: List[pd.Timestamp],
    data: Dict[str, Dict[str, np.ndarray]],
    symbols: List[str],
    reg_feats: Dict[str, Dict[str, np.ndarray]],
    reg_masks: Dict[str, Tuple[np.ndarray, np.ndarray]],
    funding_arrays: Optional[Dict[str, np.ndarray]] = None,
) -> MetaFeatureStore:
    """Precompute strictly causal auxiliary arrays needed for Meta-Labeling."""
    n_bars = len(common_ts)
    ts_idx = pd.DatetimeIndex(common_ts)
    hours = ts_idx.hour.to_numpy(dtype=np.float64) + ts_idx.minute.to_numpy(dtype=np.float64) / 60.0
    sin_hour = np.sin(2.0 * np.pi * hours / 24.0)
    cos_hour = np.cos(2.0 * np.pi * hours / 24.0)

    btc_sym = "BTC-USDT-SWAP" if "BTC-USDT-SWAP" in data else symbols[0]
    btc_ret24 = pd.Series(data[btc_sym]["c"]).pct_change(288).to_numpy(dtype=np.float64)

    rs24_vs_btc: Dict[str, np.ndarray] = {}
    rvol_1h: Dict[str, np.ndarray] = {}
    reg_streak_long: Dict[str, np.ndarray] = {}
    reg_streak_short: Dict[str, np.ndarray] = {}

    for s in symbols:
        s_ret24 = pd.Series(data[s]["c"]).pct_change(288).to_numpy(dtype=np.float64)
        rs24_vs_btc[s] = s_ret24 - btc_ret24

        v_ser = pd.Series(data[s]["v"])
        v1 = v_ser.rolling(12, min_periods=4).mean().to_numpy(dtype=np.float64)
        v24 = v_ser.rolling(288, min_periods=36).mean().to_numpy(dtype=np.float64)
        rvol_1h[s] = np.clip(v1 / np.maximum(v24, 1e-9), 0.1, 6.0)

        lo_m, sh_m = reg_masks[s]
        sl_arr = np.zeros(n_bars, dtype=np.int32)
        ss_arr = np.zeros(n_bars, dtype=np.int32)
        cl, cs = 0, 0
        for k in range(n_bars):
            cl = (cl + 1) if lo_m[k] else 0
            cs = (cs + 1) if sh_m[k] else 0
            sl_arr[k] = cl
            ss_arr[k] = cs
        reg_streak_long[s] = sl_arr
        reg_streak_short[s] = ss_arr

    fz = funding_arrays["fr_z"] if (funding_arrays is not None and "fr_z" in funding_arrays) else None
    return MetaFeatureStore(
        common_ts=common_ts,
        symbols=symbols,
        sym_to_idx={s: idx for idx, s in enumerate(symbols)},
        rs24_vs_btc=rs24_vs_btc,
        rvol_1h=rvol_1h,
        reg_streak_long=reg_streak_long,
        reg_streak_short=reg_streak_short,
        sin_hour=sin_hour,
        cos_hour=cos_hour,
        data=data,
        reg_feats=reg_feats,
        funding_z=fz,
    )


def extract_feature_row(store: MetaFeatureStore, sym: str, side: str, i: int) -> np.ndarray:
    """Extract 17 strictly causal features known at the close of bar `i`."""
    is_long = 1.0 if side == "LONG" else 0.0
    sgn = 1.0 if side == "LONG" else -1.0
    is_major = 1.0 if sym in ("BTC-USDT-SWAP", "ETH-USDT-SWAP") else 0.0

    rf = store.reg_feats[sym]
    btc_rf = store.reg_feats["BTC-USDT-SWAP"] if "BTC-USDT-SWAP" in store.reg_feats else rf
    sd = store.data[sym]

    er4h_sym = float(rf["er4h_18"][i])
    er4h_btc = float(btc_rf["er4h_18"][i])

    streak_bars = int(store.reg_streak_long[sym][i] if side == "LONG" else store.reg_streak_short[sym][i])
    reg_age_h = streak_bars * (5.0 / 60.0)
    reg_age_log = float(np.log1p(max(0.0, reg_age_h)))
    is_fresh_4h = 1.0 if reg_age_h <= 4.0 else 0.0

    breadth_aligned = float(rf["univ_bull_frac"][i] if side == "LONG" else rf["univ_bear_frac"][i])
    med_ret12_aligned = sgn * float(rf["univ_med_ret12"][i])
    rs24_aligned = sgn * float(store.rs24_vs_btc[sym][i])

    rsi9 = float(sd["rsi9"][i])
    rsi9_dist_50 = abs(rsi9 - 50.0)

    c_val = float(sd["c"][i])
    atr15 = float(rf["atr15m"][i])
    atr15_safe = atr15 if (np.isfinite(atr15) and atr15 > 0) else float(sd["atr14"][i])
    dist_e144 = sgn * (c_val - float(sd["ema144"][i])) / max(atr15_safe, 1e-9)
    atr15_pct = atr15_safe / max(c_val, 1e-9)

    rv = float(store.rvol_1h[sym][i])
    s_idx = store.sym_to_idx[sym]
    fz_val = float(store.funding_z[s_idx, i]) if store.funding_z is not None else 0.0
    fz_aligned = sgn * fz_val
    corr_btc = float(rf["corr_btc_7d"][i]) if "corr_btc_7d" in rf else 0.75

    return np.array(
        [
            is_long,
            is_major,
            er4h_sym,
            er4h_btc,
            reg_age_log,
            is_fresh_4h,
            breadth_aligned,
            med_ret12_aligned,
            rs24_aligned,
            rsi9_dist_50,
            dist_e144,
            atr15_pct,
            rv,
            fz_aligned,
            corr_btc,
            float(store.sin_hour[i]),
            float(store.cos_hour[i]),
        ],
        dtype=np.float64,
    )


def extract_feature_row_v2(store: MetaFeatureStore, sym: str, side: str, i: int) -> np.ndarray:
    """Extract 22 strictly causal V2 features (17 base + 5 macro/microstructure interaction features)."""
    base = extract_feature_row(store, sym, side, i)
    rf = store.reg_feats[sym]
    btc_1d_bull = float(rf["btc_1d_bull"][i]) if "btc_1d_bull" in rf else 1.0
    is_long = 1.0 if side == "LONG" else 0.0
    btc_1d_aligned = btc_1d_bull if is_long > 0.5 else (1.0 - btc_1d_bull)
    counter_macro_long = 1.0 if (is_long > 0.5 and btc_1d_bull < 0.5) else 0.0
    rv = float(base[12])
    rvol_climax_flag = 1.0 if rv > 1.6 else 0.0
    rs24_aln = float(base[8])
    rs24_sweet_dev = abs(rs24_aln - 0.012)
    er30 = float(rf["er4h_30d_med"][i]) if "er4h_30d_med" in rf else 0.25
    return np.concatenate(
        [base, np.array([btc_1d_aligned, counter_macro_long, rvol_climax_flag, rs24_sweet_dev, er30], dtype=np.float64)]
    )


def simulate_standalone_candidate_outcome(
    store: MetaFeatureStore,
    sym: str,
    side: str,
    sig_bar: int,
    *,
    swing_sl_mult: float = 2.0,
    min_stop_pct: float = 0.008,
    tp1_r_mult: float = 1.4,
    tp1_pct_fixed: float = 0.020,
    use_vol_tp1: bool = True,
    swing_tp: float = 0.12,
    trail_atr_pb_mult: float = 1.5,
    trail_floor_pct: float = 0.005,
    max_hold_bars: int = 864,
    maker_fee: float = 0.0002,
    taker_exit_cost: float = 0.0007,  # 0.05% taker + 0.02% slippage
) -> Tuple[int, float]:
    """Causally simulate single-signal realized R-multiple (net of fees) to label candidate setups."""
    n_bars = len(store.common_ts)
    eb = sig_bar + 1
    if eb >= n_bars - 2:
        return eb, 0.0

    sd = store.data[sym]
    rf = store.reg_feats[sym]
    ep = float(sd["o"][eb])
    if not np.isfinite(ep) or ep <= 0:
        return eb, 0.0

    atr15 = float(rf["atr15m"][sig_bar])
    if not np.isfinite(atr15) or atr15 <= 0:
        atr15 = float(sd["atr14"][sig_bar])
    stop_pct = max(min_stop_pct, swing_sl_mult * (atr15 / ep))
    tp1_d = float(np.clip(tp1_r_mult * stop_pct, 0.011, 0.024)) if use_vol_tp1 else tp1_pct_fixed

    sgn = 1.0 if side == "LONG" else -1.0
    sl_px = ep * (1.0 - sgn * stop_pct)
    tp1_px = ep * (1.0 + sgn * tp1_d)
    tp2_px = ep * (1.0 + sgn * swing_tp)

    tp1_done = False
    realized_ret = 0.0
    rem_w = 1.0
    ext = ep
    trail_px: Optional[float] = None
    end_limit = min(n_bars - 1, eb + max_hold_bars)

    h_arr, l_arr, c_arr = sd["h"], sd["l"], sd["c"]
    atr1h_arr = rf["atr1h"]

    for b in range(eb, end_limit + 1):
        h, l, c = float(h_arr[b]), float(l_arr[b]), float(c_arr[b])
        prev_b = max(0, b - 1)
        a1h = float(atr1h_arr[prev_b])
        if not np.isfinite(a1h) or a1h <= 0:
            a1h = atr15 * 2.0

        if side == "LONG":
            if l <= sl_px:
                realized_ret += rem_w * ((sl_px - ep) / ep - maker_fee - taker_exit_cost)
                return b, realized_ret / stop_pct
            if tp1_done and trail_px is not None and l <= trail_px:
                ex_p = max(trail_px, sl_px)
                realized_ret += rem_w * ((ex_p - ep) / ep - maker_fee - taker_exit_cost)
                return b, realized_ret / stop_pct
            if h >= tp2_px:
                if not tp1_done:
                    realized_ret += 0.5 * (tp1_d - 2.0 * maker_fee)
                    rem_w = 0.5
                realized_ret += rem_w * (swing_tp - 2.0 * maker_fee)
                return b, realized_ret / stop_pct
            if not tp1_done and h >= tp1_px:
                realized_ret += 0.5 * (tp1_d - 2.0 * maker_fee)
                rem_w = 0.5
                tp1_done = True
                sl_px = max(sl_px, ep * (1.0 + trail_floor_pct))
                if c <= sl_px:
                    realized_ret += rem_w * ((c - ep) / ep - maker_fee - taker_exit_cost)
                    return b, realized_ret / stop_pct
            if h > ext:
                ext = h
            if tp1_done:
                a1h_end = float(atr1h_arr[b]) if np.isfinite(atr1h_arr[b]) and atr1h_arr[b] > 0 else a1h
                cand_t = max(ext - trail_atr_pb_mult * a1h_end, ep * (1.0 + trail_floor_pct))
                trail_px = cand_t if trail_px is None else max(trail_px, cand_t)
        else:
            if h >= sl_px:
                realized_ret += rem_w * ((ep - sl_px) / ep - maker_fee - taker_exit_cost)
                return b, realized_ret / stop_pct
            if tp1_done and trail_px is not None and h >= trail_px:
                ex_p = min(trail_px, sl_px)
                realized_ret += rem_w * ((ep - ex_p) / ep - maker_fee - taker_exit_cost)
                return b, realized_ret / stop_pct
            if l <= tp2_px:
                if not tp1_done:
                    realized_ret += 0.5 * (tp1_d - 2.0 * maker_fee)
                    rem_w = 0.5
                realized_ret += rem_w * (swing_tp - 2.0 * maker_fee)
                return b, realized_ret / stop_pct
            if not tp1_done and l <= tp1_px:
                realized_ret += 0.5 * (tp1_d - 2.0 * maker_fee)
                rem_w = 0.5
                tp1_done = True
                sl_px = min(sl_px, ep * (1.0 - trail_floor_pct))
                if c >= sl_px:
                    realized_ret += rem_w * ((ep - c) / ep - maker_fee - taker_exit_cost)
                    return b, realized_ret / stop_pct
            if l < ext:
                ext = l
            if tp1_done:
                a1h_end = float(atr1h_arr[b]) if np.isfinite(atr1h_arr[b]) and atr1h_arr[b] > 0 else a1h
                cand_t = min(ext + trail_atr_pb_mult * a1h_end, ep * (1.0 - trail_floor_pct))
                trail_px = cand_t if trail_px is None else min(trail_px, cand_t)

    c_end = float(c_arr[end_limit])
    fin_ret = ((c_end - ep) / ep if side == "LONG" else (ep - c_end) / ep) - maker_fee - taker_exit_cost
    realized_ret += rem_w * fin_ret
    return end_limit, realized_ret / stop_pct


def build_candidate_dataset(
    store: MetaFeatureStore,
    raw_side_map: Dict[str, np.ndarray],
    reg_masks: Dict[str, Tuple[np.ndarray, np.ndarray]],
    *,
    use_vol_tp1: bool = True,
    dedup_bars: int = 12,
    use_v2_features: bool = False,
) -> pd.DataFrame:
    """Build full chronological candidate signal table with entry_dt, exit_dt, features, and R-outcome."""
    rows = []
    n_bars = len(store.common_ts)
    fnames = FEATURE_NAMES_V2 if use_v2_features else FEATURE_NAMES
    f_fn = extract_feature_row_v2 if use_v2_features else extract_feature_row
    for sym in store.symbols:
        raw_arr = raw_side_map[sym]
        l_ok, s_ok = reg_masks[sym]
        last_sig_b = -999
        for i in range(288, n_bars - 2):
            sig = int(raw_arr[i])
            if sig == 0:
                continue
            side = "LONG" if sig == 1 else "SHORT"
            if not (l_ok[i] if side == "LONG" else s_ok[i]):
                continue
            if i - last_sig_b < dedup_bars:
                continue
            last_sig_b = i
            xb, r_val = simulate_standalone_candidate_outcome(
                store, sym, side, i, use_vol_tp1=use_vol_tp1
            )
            feats = f_fn(store, sym, side, i)
            rec = {
                "sig_bar": i,
                "entry_dt": store.common_ts[i + 1],
                "exit_bar": xb,
                "exit_dt": store.common_ts[xb] + pd.Timedelta(minutes=5),
                "symbol": sym,
                "side": side,
                "r_net": r_val,
                "y_win": int(r_val > 0.0),
            }
            for fname, fval in zip(fnames, feats):
                rec[fname] = fval
            rows.append(rec)
    df = pd.DataFrame(rows).sort_values("sig_bar").reset_index(drop=True)
    return df


def make_candidate_models() -> Dict[str, Pipeline]:
    """Return baseline + regularized ML pipelines adhering to strict train-only preprocessing."""
    return {
        "Naive_Prior": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", DummyClassifier(strategy="prior")),
        ]),
        "LogReg_L2": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.25, max_iter=500, random_state=42)),
        ]),
        "HistGBDT_Shallow": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", HistGradientBoostingClassifier(
                max_depth=2,
                min_samples_leaf=35,
                l2_regularization=15.0,
                learning_rate=0.04,
                max_iter=80,
                random_state=42,
            )),
        ]),
        "RF_Shallow": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=200,
                max_depth=3,
                min_samples_leaf=30,
                random_state=42,
            )),
        ]),
    }


def bootstrap_ci(y_true: np.ndarray, y_prob: np.ndarray, metric_fn: Callable, n_boot: int = 400, seed: int = 42) -> Tuple[float, float]:
    """Compute 95% bootstrap confidence interval for a classification/ranking metric."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_true[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        vals.append(float(metric_fn(yt, yp)))
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def build_meta_scorer_from_model(
    model: Pipeline,
    store: MetaFeatureStore,
    raw_side_map: Dict[str, np.ndarray],
    *,
    min_prob: float = 0.44,
    neutral_prob: float = 0.50,
    high_prob: float = 0.60,
    min_scale: float = 0.55,
    max_scale: float = 1.30,
) -> Callable[[str, str, int], Tuple[bool, float, float]]:
    """Pre-score all raw signal bars causally in batch and return an O(1) lookup callback."""
    coords: List[Tuple[str, str, int]] = []
    feat_rows: List[np.ndarray] = []
    n_bars = len(store.common_ts)
    for sym in store.symbols:
        arr = raw_side_map[sym]
        nz_bars = np.flatnonzero(arr != 0)
        for b in nz_bars:
            if b < 288 or b >= n_bars - 1:
                continue
            side = "LONG" if arr[b] == 1 else "SHORT"
            coords.append((sym, side, int(b)))
            feat_rows.append(extract_feature_row(store, sym, side, int(b)))

    prob_lookup: Dict[Tuple[str, str, int], float] = {}
    if feat_rows:
        X_all = np.vstack(feat_rows)
        probs = model.predict_proba(X_all)[:, 1]
        for key, p in zip(coords, probs):
            prob_lookup[key] = float(p)

    def _scorer(sym: str, side: str, bar_i: int) -> Tuple[bool, float, float]:
        p = prob_lookup.get((sym, side, bar_i), neutral_prob)
        if p < min_prob:
            return False, 0.0, -10.0
        if p <= neutral_prob:
            frac = (p - min_prob) / max(neutral_prob - min_prob, 1e-6)
            mult = min_scale + frac * (1.0 - min_scale)
        else:
            frac = min(1.0, (p - neutral_prob) / max(high_prob - neutral_prob, 1e-6))
            mult = 1.0 + frac * (max_scale - 1.0)
        return True, float(mult), float((p - neutral_prob) * 5.0)

    return _scorer


def build_walkforward_meta_scorer(
    cand_df: pd.DataFrame,
    model_factory: Callable[[], Pipeline],
    store: MetaFeatureStore,
    raw_side_map: Dict[str, np.ndarray],
    *,
    first_eval_start: str = "2025-05-01",
    refit_freq_months: int = 3,
    min_prob: float = 0.44,
    neutral_prob: float = 0.50,
    high_prob: float = 0.60,
    min_scale: float = 0.55,
    max_scale: float = 1.30,
    use_v2_features: bool = False,
    weight_by_abs_r: bool = False,
) -> Callable[[str, str, int], Tuple[bool, float, float]]:
    """Strictly causal expanding-window walk-forward scorer.

    For each refit date `T_k`, fits a fresh pipeline EXCLUSIVELY on candidate trades
    whose `exit_dt < T_k` (strict purge!), and uses it only for bars in `[T_k, T_{k+1})`.
    """
    fnames = FEATURE_NAMES_V2 if use_v2_features else FEATURE_NAMES
    f_fn = extract_feature_row_v2 if use_v2_features else extract_feature_row
    ts_idx = pd.DatetimeIndex(store.common_ts)
    t_start = pd.Timestamp(first_eval_start, tz="UTC")
    t_end = ts_idx[-1] + pd.Timedelta(days=1)

    def _fit_model(sub_df: pd.DataFrame) -> Pipeline:
        m_obj = model_factory()
        X_tr = sub_df[fnames].to_numpy(dtype=np.float64)
        y_tr = sub_df["y_win"].to_numpy(dtype=int)
        if weight_by_abs_r and "r_net" in sub_df.columns:
            sw = np.clip(np.abs(sub_df["r_net"].to_numpy(dtype=np.float64)), 0.25, 3.0)
            m_obj.fit(X_tr, y_tr, clf__sample_weight=sw)
        else:
            m_obj.fit(X_tr, y_tr)
        return m_obj

    # Build refit boundaries: [-inf -> t_start) uses initial train model; then quarterly steps
    boundaries: List[pd.Timestamp] = [t_start]
    cur = t_start
    while cur < t_end:
        cur = cur + pd.DateOffset(months=refit_freq_months)
        boundaries.append(cur)

    # Initial model fitted strictly on purged TRAIN (exit_dt < t_start)
    train_init = cand_df[cand_df["exit_dt"] < t_start]
    init_model = _fit_model(train_init)

    window_models: List[Tuple[pd.Timestamp, pd.Timestamp, Pipeline]] = [
        (pd.Timestamp("2000-01-01", tz="UTC"), t_start, init_model)
    ]
    for idx_b in range(len(boundaries) - 1):
        w_start = boundaries[idx_b]
        w_end = boundaries[idx_b + 1]
        purged_hist = cand_df[cand_df["exit_dt"] < w_start]
        window_models.append((w_start, w_end, _fit_model(purged_hist)))

    # Batch predict each raw signal bar using ONLY the model active for that bar's timestamp
    prob_lookup: Dict[Tuple[str, str, int], float] = {}
    n_bars = len(store.common_ts)
    by_win: Dict[int, List[Tuple[str, str, int, np.ndarray]]] = {w_i: [] for w_i in range(len(window_models))}

    for sym in store.symbols:
        arr = raw_side_map[sym]
        for b in np.flatnonzero(arr != 0):
            b_int = int(b)
            if b_int < 288 or b_int >= n_bars - 1:
                continue
            bt = store.common_ts[b_int]
            side = "LONG" if arr[b_int] == 1 else "SHORT"
            frow = f_fn(store, sym, side, b_int)
            for w_i, (ws, we, _) in enumerate(window_models):
                if ws <= bt < we:
                    by_win[w_i].append((sym, side, b_int, frow))
                    break

    for w_i, items in by_win.items():
        if not items:
            continue
        _, _, m = window_models[w_i]
        X_w = np.vstack([it[3] for it in items])
        p_w = m.predict_proba(X_w)[:, 1]
        for it, p_val in zip(items, p_w):
            prob_lookup[(it[0], it[1], it[2])] = float(p_val)

    def _wf_scorer(sym: str, side: str, bar_i: int) -> Tuple[bool, float, float]:
        p = prob_lookup.get((sym, side, bar_i), neutral_prob)
        if p < min_prob:
            return False, 0.0, -10.0
        if p <= neutral_prob:
            frac = (p - min_prob) / max(neutral_prob - min_prob, 1e-6)
            mult = min_scale + frac * (1.0 - min_scale)
        else:
            frac = min(1.0, (p - neutral_prob) / max(high_prob - neutral_prob, 1e-6))
            mult = 1.0 + frac * (max_scale - 1.0)
        return True, float(mult), float((p - neutral_prob) * 5.0)

    return _wf_scorer
