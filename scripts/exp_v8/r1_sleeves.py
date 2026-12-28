"""Round 1A: Build & evaluate 14 strictly-causal orthogonal 1H alpha sleeves on DEV ONLY.

NO held-out OOS (bear / recent / dec / blind_8) metrics are ever printed or inspected here!
All signs are pre-registered from financial theory (zero post-hoc sign flipping).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common_v8 import (  # noqa: E402
    D8,
    DEV_SLICE,
    O8,
    apply_dual_projection_fast,
    load_engine,
    load_overlay,
    load_shared_1h,
    save_sleeve_v8,
    verify_causality,
)
from engines_v4 import _zscore_rows  # noqa: E402


# ---------- Shared causal feature helpers ----------

def _base_features(panel: Dict[str, Any], max_univ: int = 28) -> Dict[str, Any]:
    ix = panel["index"]
    cols = list(panel["close"].columns)
    ret = panel["ret"][cols].fillna(0.0)
    qv = panel["qvol"][cols]
    fr = panel["fund_rate"][cols].fillna(0.0)
    pr = panel["prem"][cols]
    nt = panel["ntrades"][cols]
    imb = panel["taker_imb"][cols]

    r_btc = ret["BTC"].fillna(0.0)
    var_b = r_btc.rolling(336, min_periods=120).var(ddof=0).clip(lower=1e-8)
    beta_dict = {
        c: (pd.Series(1.0, index=ix) if c == "BTC" else (ret[c].rolling(336, min_periods=120).cov(r_btc) / var_b).clip(0.0, 2.5).fillna(1.0))
        for c in cols
    }
    beta = pd.DataFrame(beta_dict, index=ix)[cols]
    eps = ret.sub(beta.mul(r_btc, axis=0))
    vol_14d = ret.rolling(336, min_periods=120).std(ddof=0).clip(lower=1e-4)
    esd_120 = eps.rolling(120, min_periods=72).std(ddof=0).clip(lower=1e-5)
    esd_336 = eps.rolling(336, min_periods=120).std(ddof=0).clip(lower=1e-5)
    qv_30d = qv.rolling(720, min_periods=720).mean()
    valid = qv_30d.notna() & vol_14d.notna() & esd_120.notna()
    elig = valid & (qv_30d.rank(axis=1, ascending=False, method="first") <= max_univ)

    return dict(
        ix=ix, cols=cols, ret=ret, qv=qv, fr=fr, pr=pr, nt=nt, imb=imb,
        r_btc=r_btc, beta=beta, eps=eps, vol_14d=vol_14d, esd_120=esd_120, esd_336=esd_336,
        elig=elig, valid=valid,
    )


def _extract_adr(oc: pd.DataFrame, ix: pd.DatetimeIndex, cols: Sequence[str]) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=ix, columns=list(cols), dtype=np.float64)
    for c in cols:
        col = f"adr_act_14d_{c}"
        if col in oc.columns:
            out[c] = oc[col].reindex(ix).to_numpy(dtype=np.float64)
    return out


def _continuous_xsec_tranches(
    score_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    beta_df: pd.DataFrame,
    elig_df: pd.DataFrame,
    *,
    rebal_hours: int = 24,
    phases: Sequence[int] = (0, 6, 12, 18),
    top_n: int = 10,
    deadband: float = 0.25,
    gross_lev: float = 1.0,
) -> pd.DataFrame:
    """Strictly causal continuous soft-rank/z-score dual-neutral weights across staggered tranches.

    Note: score_df / vol_df / beta_df / elig_df are computed on bar t close; the resulting
    weight is shifted by 1 hour BEFORE returning so w_held[t] uses ONLY data <= t-1.
    """
    ix = score_df.index
    cols = list(score_df.columns)
    n_t, n_c = len(ix), len(cols)
    sc_v = score_df.to_numpy(dtype=np.float64)
    vol_v = vol_df.to_numpy(dtype=np.float64)
    beta_v = beta_df.to_numpy(dtype=np.float64)
    elig_v = elig_df.to_numpy(dtype=bool)
    hrs = (ix.view("int64") // (3600 * 10**9)) if str(ix.dtype).endswith("[ns]") else ((ix - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(hours=1)).to_numpy(dtype=np.int64)

    w_acc = np.zeros((n_t, n_c), dtype=np.float64)
    for ph in phases:
        w_ph = np.zeros((n_t, n_c), dtype=np.float64)
        cur = np.zeros(n_c, dtype=np.float64)
        for t in range(720, n_t):
            if (int(hrs[t]) - ph) % rebal_hours == 0:
                ok = elig_v[t] & np.isfinite(sc_v[t]) & np.isfinite(vol_v[t])
                idx_ok = np.where(ok)[0]
                if len(idx_ok) < max(6, top_n):
                    cur = np.zeros(n_c, dtype=np.float64)
                else:
                    order = idx_ok[np.argsort(-sc_v[t, idx_ok])]
                    k = min(top_n, len(order) // 2)
                    long_i = order[:k]
                    short_i = order[-k:]
                    # Soft magnitude proportional to clipped z-score rank excess / vol
                    raw = np.zeros(n_c, dtype=np.float64)
                    z_l = np.maximum(sc_v[t, long_i], 0.15)
                    z_s = np.maximum(-sc_v[t, short_i], 0.15)
                    iv_l = 1.0 / np.maximum(vol_v[t, long_i], 1e-4)
                    iv_s = 1.0 / np.maximum(vol_v[t, short_i], 1e-4)
                    wl = z_l * iv_l
                    ws = z_s * iv_s
                    wl /= max(wl.sum(), 1e-12)
                    ws /= max(ws.sum(), 1e-12)
                    raw[long_i] = 0.5 * gross_lev * wl
                    raw[short_i] = -0.5 * gross_lev * ws
                    # Dual projection onto Dollar-neutral & BTC-beta-neutral
                    mask = np.abs(raw) > 1e-12
                    if mask.sum() > 2:
                        u = raw[mask]
                        b = beta_v[t, mask]
                        b = np.where(np.isfinite(b), b, 1.0)
                        g = float(np.abs(u).sum())
                        u = u - u.mean()
                        b = b - b.mean()
                        den = float(b @ b)
                        if den > 1e-12:
                            u = u - b * (float(b @ u) / den)
                        ng = float(np.abs(u).sum())
                        if ng > 1e-12:
                            raw[:] = 0.0
                            raw[mask] = u * (g / ng)
                    # Deadband hysteresis
                    same = (raw * cur) > 0
                    keep = same & (np.abs(raw - cur) < deadband * np.maximum(np.abs(cur), 1e-6))
                    cur = np.where(keep, cur, raw)
            w_ph[t] = cur
        w_acc += w_ph / float(len(phases))

    # Strictly causal shift(1): signal decided at close of hour t-1 is held during [t, t+1)
    return pd.DataFrame(w_acc, index=ix, columns=cols).shift(1).fillna(0.0)


def _vol_stabilize_weights(w_held: pd.DataFrame, panel: Dict[str, Any], target_vol: float = 0.18, min_s: float = 0.55, max_s: float = 1.85) -> pd.DataFrame:
    """Apply strictly causal lagged 14d realized-vol stabilization updated 1x/day at 00 UTC."""
    ret = panel["ret"].reindex(index=w_held.index, columns=w_held.columns).fillna(0.0)
    fr = panel["fund_settle"].reindex(index=w_held.index, columns=w_held.columns).fillna(0.0)
    r_raw = (w_held * ret - w_held.shift(1).fillna(0.0) * fr).sum(axis=1)
    rv = (r_raw.shift(1).rolling(336, min_periods=120).std(ddof=0) * np.sqrt(8760.0)).clip(lower=0.05)
    sc = (target_vol / rv).clip(min_s, max_s).fillna(1.0)
    sc = sc.where(sc.index.hour == 0).ffill().fillna(1.0)
    return w_held.mul(sc, axis=0)


# ---------- Direction 1: XSEC_V8 ----------

def build_xsec_cont_7f(panel, spot, oc) -> pd.DataFrame:
    f = _base_features(panel, max_univ=28)
    eps, esd_120, esd_336, fr, pr, elig = f["eps"], f["esd_120"], f["esd_336"], f["fr"], f["pr"], f["elig"]
    adr = _extract_adr(oc, f["ix"], f["cols"])
    facs = {
        "mom_120": (1.0, eps.rolling(120, min_periods=72).sum() / (esd_120 * np.sqrt(120.0))),
        "fund_72": (0.5, -fr.rolling(72, min_periods=24).mean() * 1e4),
        "fund_24": (0.5, -fr.rolling(24, min_periods=12).mean() * 1e4),
        "basis_24": (0.5, -pr.rolling(24, min_periods=12).mean() * 1e4),
        "neg_max14d": (0.5, -eps.rolling(336, min_periods=120).max()),
        "low_idiovol": (0.5, -np.log(esd_336)),
        "adr_act": (0.5, adr),
    }
    w_tot = sum(w for w, _ in facs.values())
    sc = pd.DataFrame(0.0, index=f["ix"], columns=f["cols"])
    for wt, raw in facs.values():
        sc = sc + _zscore_rows(raw.where(elig)).fillna(0.0) * (wt / w_tot)
    return _continuous_xsec_tranches(sc.where(elig), f["vol_14d"], f["beta"], elig, rebal_hours=24, phases=(0, 6, 12, 18), top_n=10, deadband=0.25)


def _micro_score(f: Dict[str, Any], spot: pd.DataFrame) -> pd.DataFrame:
    ix, cols, elig = f["ix"], f["cols"], f["elig"]
    # Lag spot/flow by 1 extra bar so after _continuous_xsec_tranches shift(1) total lag is 2h
    s_flow = pd.DataFrame(
        {c: spot[f"{c}_flow"].shift(1) if f"{c}_flow" in spot.columns else np.nan for c in cols},
        index=ix,
    )
    s_px = pd.DataFrame(
        {c: spot[c].shift(1) if c in spot.columns else np.nan for c in cols},
        index=ix,
    )
    s_ret24 = s_px.pct_change(24, fill_method=None)
    p_ret24 = panel_close_ret24 = f["ret"].rolling(24, min_periods=16).sum()
    avg_ticket = (f["qv"] / f["nt"].replace(0.0, np.nan)).replace(0.0, np.nan)
    facs = {
        "spot_flow_24": (1.0, s_flow.rolling(24, min_periods=12).mean()),
        "perp_imb_24": (0.7, f["imb"].rolling(24, min_periods=12).mean()),
        "spot_perp_div": (0.8, s_ret24 - p_ret24),  # spot leading perp -> bullish
        "whale_ticket_72": (0.7, np.log(avg_ticket.rolling(72, min_periods=36).mean() / avg_ticket.rolling(336, min_periods=120).mean().replace(0.0, np.nan))),
        "fund_accel": (0.8, -(f["fr"].rolling(24, min_periods=12).mean() - f["fr"].rolling(168, min_periods=72).mean()) * 1e4),
    }
    w_tot = sum(w for w, _ in facs.values())
    sc = pd.DataFrame(0.0, index=ix, columns=cols)
    for wt, raw in facs.values():
        sc = sc + _zscore_rows(raw.where(elig)).fillna(0.0) * (wt / w_tot)
    return sc.where(elig)


def build_xsec_micro_flow(panel, spot, oc) -> pd.DataFrame:
    f = _base_features(panel, max_univ=28)
    sc = _micro_score(f, spot)
    return _continuous_xsec_tranches(sc, f["vol_14d"], f["beta"], f["elig"], rebal_hours=24, phases=(0, 6, 12, 18), top_n=8, deadband=0.25)


def build_xsec_micro_12h(panel, spot, oc) -> pd.DataFrame:
    f = _base_features(panel, max_univ=28)
    sc = _micro_score(f, spot)
    return _continuous_xsec_tranches(sc, f["vol_14d"], f["beta"], f["elig"], rebal_hours=12, phases=(0, 6), top_n=8, deadband=0.30)


def build_xsec_struct_slow(panel, spot, oc) -> pd.DataFrame:
    f = _base_features(panel, max_univ=28)
    eps, esd_336, fr, elig, beta = f["eps"], f["esd_336"], f["fr"], f["elig"], f["beta"]
    adr = _extract_adr(oc, f["ix"], f["cols"])
    down_vol = np.sqrt(eps.clip(upper=0.0).pow(2).rolling(336, min_periods=120).mean()).clip(lower=1e-5)
    facs = {
        "mom_240": (1.0, eps.rolling(240, min_periods=120).sum() / (esd_336 * np.sqrt(240.0))),
        "bab": (0.8, -beta),
        "neg_skew_168": (0.6, -eps.rolling(168, min_periods=72).skew()),
        "low_downvol": (0.8, -np.log(down_vol)),
        "fund_168": (0.8, -fr.rolling(168, min_periods=72).mean() * 1e4),
        "adr_act": (0.8, adr),
    }
    w_tot = sum(w for w, _ in facs.values())
    sc = pd.DataFrame(0.0, index=f["ix"], columns=f["cols"])
    for wt, raw in facs.values():
        sc = sc + _zscore_rows(raw.where(elig)).fillna(0.0) * (wt / w_tot)
    return _continuous_xsec_tranches(sc.where(elig), f["vol_14d"], beta, elig, rebal_hours=48, phases=(0, 12, 24, 36), top_n=8, deadband=0.20)


def build_xsec_super_v8(panel, spot, oc) -> pd.DataFrame:
    f = _base_features(panel, max_univ=28)
    eps, esd_120, esd_336, fr, pr, elig, beta = f["eps"], f["esd_120"], f["esd_336"], f["fr"], f["pr"], f["elig"], f["beta"]
    adr = _extract_adr(oc, f["ix"], f["cols"])
    s_flow = pd.DataFrame({c: spot[f"{c}_flow"].shift(1) if f"{c}_flow" in spot.columns else np.nan for c in f["cols"]}, index=f["ix"])
    s_px = pd.DataFrame({c: spot[c].shift(1) if c in spot.columns else np.nan for c in f["cols"]}, index=f["ix"])

    def z(x):
        return _zscore_rows(x.where(elig)).fillna(0.0)

    # Equal-weight 5 orthogonal economic pillars
    p_mom = 0.5 * z(eps.rolling(120, min_periods=72).sum() / (esd_120 * np.sqrt(120.0))) + 0.5 * z(eps.rolling(240, min_periods=120).sum() / (esd_336 * np.sqrt(240.0)))
    p_carry = (z(-fr.rolling(24, min_periods=12).mean()) + z(-fr.rolling(72, min_periods=24).mean()) + z(-pr.rolling(24, min_periods=12).mean())) / 3.0
    p_def = (z(-eps.rolling(336, min_periods=120).max()) + z(-np.log(esd_336)) + z(-beta)) / 3.0
    p_oc = z(adr)
    p_micro = 0.5 * z(s_flow.rolling(24, min_periods=12).mean()) + 0.5 * z(s_px.pct_change(24, fill_method=None) - f["ret"].rolling(24, min_periods=16).sum())
    sc = (p_mom + p_carry + p_def + p_oc + p_micro).where(elig) / 5.0
    w = _continuous_xsec_tranches(sc, f["vol_14d"], beta, elig, rebal_hours=24, phases=(0, 6, 12, 18), top_n=10, deadband=0.25)
    return _vol_stabilize_weights(w, panel, target_vol=0.18, min_s=0.60, max_s=1.80)


# ---------- Direction 2: MR_35 (Beta-Neutral Residual MR & Liquidation Flush) ----------

def build_resid_mr_2f(panel, spot, oc) -> pd.DataFrame:
    f = _base_features(panel, max_univ=28)
    ix, cols, ret, elig, beta, vol = f["ix"], f["cols"], f["ret"], f["elig"], f["beta"], f["vol_14d"]
    # 2-factor residual: subtract equal-weight eligible market return & BTC beta excess
    mkt_eq = ret.where(elig).mean(axis=1).fillna(0.0)
    r_btc = f["r_btc"]
    res_1h = ret.sub(mkt_eq, axis=0)
    res_8h = res_1h.rolling(8, min_periods=6).sum()
    res_std = res_1h.rolling(168, min_periods=72).std(ddof=0).clip(lower=1e-4) * np.sqrt(8.0)
    z8 = res_8h / res_std
    # Climax confirmation: 4h dollar volume > 1.25x 7d median
    qv4 = f["qv"].rolling(4, min_periods=3).mean()
    qv_med = f["qv"].rolling(168, min_periods=72).median().replace(0.0, np.nan)
    climax = qv4 > 1.25 * qv_med

    raw_sig = pd.DataFrame(0.0, index=ix, columns=cols)
    enter_l = elig & climax & (z8 < -1.8)
    enter_s = elig & climax & (z8 > 1.8)
    raw_sig = raw_sig.where(~enter_l, 1.0).where(~enter_s, -1.0)
    # Hold 6 hours, non-overlapping re-entry
    z_v = raw_sig.to_numpy(dtype=np.float64)
    elig_v = elig.to_numpy(dtype=bool)
    beta_v = beta.to_numpy(dtype=np.float64)
    vol_v = vol.to_numpy(dtype=np.float64)
    n_t, n_c = z_v.shape
    w_out = np.zeros((n_t, n_c), dtype=np.float64)
    rem = np.zeros(n_c, dtype=np.int32)
    cur_d = np.zeros(n_c, dtype=np.float64)
    for t in range(336, n_t):
        rem = np.maximum(0, rem - 1)
        cur_d = np.where(rem > 0, cur_d, 0.0)
        new_e = (rem == 0) & (z_v[t] != 0.0)
        if np.any(new_e):
            cur_d[new_e] = z_v[t, new_e]
            rem[new_e] = 6
        act = np.where((cur_d != 0.0) & elig_v[t])[0]
        if len(act) >= 1:
            wt = cur_d[act] / np.maximum(vol_v[t, act], 1e-4)
            wt = wt / max(np.abs(wt).sum(), 1e-12) * min(1.0, len(act) / 3.0)
            w_row = np.zeros(n_c, dtype=np.float64)
            w_row[act] = wt
            # Hedge net BTC-beta exposure using BTC
            btc_i = cols.index("BTC")
            net_b = float(np.sum(w_row * beta_v[t]))
            w_row[btc_i] -= net_b
            g = float(np.abs(w_row).sum())
            if g > 1.0:
                w_row /= g
            w_out[t] = w_row
    return pd.DataFrame(w_out, index=ix, columns=cols).shift(1).fillna(0.0)


def build_liq_flush_35(panel, spot, oc) -> pd.DataFrame:
    f = _base_features(panel, max_univ=28)
    ix, cols, eps, elig, beta, vol = f["ix"], f["cols"], f["eps"], f["elig"], f["beta"], f["vol_14d"]
    s_flow = pd.DataFrame({c: spot[f"{c}_flow"].shift(1) if f"{c}_flow" in spot.columns else np.nan for c in cols}, index=ix)
    eps4 = eps.rolling(4, min_periods=3).sum()
    qv4 = f["qv"].rolling(4, min_periods=3).mean()
    qv_avg = f["qv"].rolling(168, min_periods=72).mean().replace(0.0, np.nan)
    # Capitulation drop > 2.5 * 4h-vol (5 * hourly vol) + elevated volume + stabilizing flow/discount
    cond = elig & (eps4 < -5.0 * vol) & (qv4 > 1.5 * qv_avg) & ((s_flow > -0.05) | (f["pr"] < -0.0008))
    c_v = cond.to_numpy(dtype=bool)
    beta_v = beta.to_numpy(dtype=np.float64)
    vol_v = vol.to_numpy(dtype=np.float64)
    btc_i = cols.index("BTC")
    n_t, n_c = c_v.shape
    w_out = np.zeros((n_t, n_c), dtype=np.float64)
    rem = np.zeros(n_c, dtype=np.int32)
    for t in range(336, n_t):
        rem = np.maximum(0, rem - 1)
        new_i = np.where(c_v[t] & (rem == 0))[0]
        if len(new_i) > 0:
            avail = max(0, 5 - int((rem > 0).sum()))
            for j in new_i[:avail]:
                rem[j] = 8
        act = np.where(rem > 0)[0]
        if len(act) > 0:
            w_row = np.zeros(n_c, dtype=np.float64)
            inv = 1.0 / np.maximum(vol_v[t, act], 1e-4)
            # Each active slot gets up to 0.15 gross long, capped so total <= 0.75 before hedge
            wt = np.minimum(0.20, inv / max(inv.sum(), 1e-12) * min(0.75, 0.20 * len(act)))
            w_row[act] = wt
            net_b = float(np.sum(w_row * beta_v[t]))
            w_row[btc_i] -= net_b
            g = float(np.abs(w_row).sum())
            if g > 1.0:
                w_row /= g
            w_out[t] = w_row
    return pd.DataFrame(w_out, index=ix, columns=cols).shift(1).fillna(0.0)


# ---------- Direction 3: TREND_35 (Bidirectional 35-coin Vol-Managed Trend) ----------

def _tsmom_bidir_raw(f: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ix, cols, elig, vol = f["ix"], f["cols"], f["elig"], f["vol_14d"]
    close = pd.DataFrame({c: (1.0 + f["ret"][c]).cumprod() for c in cols}, index=ix)
    # Use log cumulative return to avoid floating overflow
    lc = f["ret"].cumsum()
    speeds = ((24, 72), (72, 240), (168, 720))
    sig_acc = pd.DataFrame(0.0, index=ix, columns=cols)
    for fast, slow in speeds:
        ef = lc.ewm(span=fast, min_periods=fast).mean()
        es = lc.ewm(span=slow, min_periods=slow).mean()
        diff_norm = (ef - es) / (vol * np.sqrt(float(slow)))
        sig_acc = sig_acc + np.tanh(diff_norm * 1.2)
    sig = (sig_acc / float(len(speeds))).where(elig, 0.0)
    # Crowding brake: halve signal when trailing 24h funding is extreme in the same direction
    fr_z = ((f["fr"].rolling(24, min_periods=12).mean() - f["fr"].rolling(720, min_periods=168).mean()) / f["fr"].rolling(720, min_periods=168).std().replace(0.0, np.nan)).clip(-4, 4).fillna(0.0)
    crowd_brake = np.where((sig * fr_z) > 1.5, 0.5, 1.0)
    sig = sig * crowd_brake
    return sig, close


def _apply_4h_deadband(w_raw: pd.DataFrame, deadband: float = 0.20, rebal_hours: int = 4) -> pd.DataFrame:
    ix, cols = w_raw.index, w_raw.columns
    wv = w_raw.to_numpy(dtype=np.float64)
    n_t, n_c = wv.shape
    out = np.zeros_like(wv)
    cur = np.zeros(n_c, dtype=np.float64)
    hrs = ((ix - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(hours=1)).to_numpy(dtype=np.int64)
    for t in range(720, n_t):
        if int(hrs[t]) % rebal_hours == 0:
            tgt = wv[t]
            same = (tgt * cur) > 0
            keep = same & (np.abs(tgt - cur) < deadband * np.maximum(np.abs(cur), 1e-6))
            cur = np.where(keep, cur, tgt)
        out[t] = cur
    return pd.DataFrame(out, index=ix, columns=cols)


def build_tsmom_bidir_35(panel, spot, oc) -> pd.DataFrame:
    f = _base_features(panel, max_univ=28)
    sig, _ = _tsmom_bidir_raw(f)
    inv_v = (1.0 / f["vol_14d"].clip(lower=1e-4)).where(f["elig"], 0.0)
    # Normalize so sum(|w|) <= 1.0 (equal vol risk across active coins)
    denom = inv_v.sum(axis=1).replace(0.0, np.nan)
    w_raw = (sig * inv_v).div(denom, axis=0).fillna(0.0)
    w_db = _apply_4h_deadband(w_raw, deadband=0.20, rebal_hours=4)
    w_held = w_db.shift(1).fillna(0.0)
    return _vol_stabilize_weights(w_held, panel, target_vol=0.20, min_s=0.40, max_s=2.0)


def build_donchian_bidir_35(panel, spot, oc) -> pd.DataFrame:
    f = _base_features(panel, max_univ=28)
    ix, cols, elig, vol = f["ix"], f["cols"], f["elig"], f["vol_14d"]
    hi = panel["high"][cols]
    lo = panel["low"][cols]
    cl = panel["close"][cols]
    # Combine 48h & 168h Donchian breakouts with mid-channel exit
    sig_acc = pd.DataFrame(0.0, index=ix, columns=cols)
    for win in (48, 168):
        hh = hi.rolling(win, min_periods=win).max().shift(1)
        ll = lo.rolling(win, min_periods=win).min().shift(1)
        mid = 0.5 * (hh + ll)
        pos = pd.DataFrame(np.nan, index=ix, columns=cols)
        pos = pos.where(~(cl > hh), 1.0).where(~(cl < ll), -1.0)
        # Exit to 0 when crossing mid channel
        exit_m = (pos.ffill() > 0) & (cl < mid) | (pos.ffill() < 0) & (cl > mid)
        pos = pos.where(~exit_m, 0.0).ffill().fillna(0.0)
        sig_acc = sig_acc + pos * 0.5
    sig = sig_acc.where(elig, 0.0)
    inv_v = (1.0 / vol.clip(lower=1e-4)).where(elig, 0.0)
    denom = inv_v.sum(axis=1).replace(0.0, np.nan)
    w_raw = (sig * inv_v).div(denom, axis=0).fillna(0.0)
    w_db = _apply_4h_deadband(w_raw, deadband=0.20, rebal_hours=4)
    w_held = w_db.shift(1).fillna(0.0)
    return _vol_stabilize_weights(w_held, panel, target_vol=0.20, min_s=0.40, max_s=2.0)


def build_trend_quality_35(panel, spot, oc) -> pd.DataFrame:
    f = _base_features(panel, max_univ=28)
    sig, _ = _tsmom_bidir_raw(f)
    # 72h Efficiency Ratio quality gate
    lc = f["ret"].cumsum()
    net72 = (lc - lc.shift(72)).abs()
    path72 = f["ret"].abs().rolling(72, min_periods=48).sum().replace(0.0, np.nan)
    er72 = (net72 / path72).clip(0.0, 1.0).fillna(0.0)
    gate = ((er72 - 0.12) / 0.25).clip(0.0, 1.0)
    # Apply CEX inflow veto (already strictly causal +26h lagged in oc)
    cexz3 = oc["cex_nf_z3"].reindex(f["ix"], method="ffill").fillna(0.0) if "cex_nf_z3" in oc.columns else pd.Series(0.0, index=f["ix"])
    cexsp7 = oc["cex_sply_7d"].reindex(f["ix"], method="ffill").fillna(0.0) if "cex_sply_7d" in oc.columns else pd.Series(0.0, index=f["ix"])
    veto_l = (cexz3 > 1.5) | (cexsp7 > 0.01)
    veto_s = (cexz3 < -1.5) & (cexsp7 < -0.01)
    sig_g = sig * gate
    sig_g = sig_g.where(~((sig_g > 0).mul(1) & pd.DataFrame(np.broadcast_to(veto_l.to_numpy()[:, None], sig_g.shape), index=f["ix"], columns=f["cols"])), sig_g * 0.5)
    sig_g = sig_g.where(~((sig_g < 0).mul(1) & pd.DataFrame(np.broadcast_to(veto_s.to_numpy()[:, None], sig_g.shape), index=f["ix"], columns=f["cols"])), sig_g * 0.5)

    inv_v = (1.0 / f["vol_14d"].clip(lower=1e-4)).where(f["elig"], 0.0)
    denom = inv_v.sum(axis=1).replace(0.0, np.nan)
    w_raw = (sig_g * inv_v).div(denom, axis=0).fillna(0.0)
    w_db = _apply_4h_deadband(w_raw, deadband=0.20, rebal_hours=4)
    w_held = w_db.shift(1).fillna(0.0)
    return _vol_stabilize_weights(w_held, panel, target_vol=0.20, min_s=0.40, max_s=2.0)


# ---------- Direction 4: CARRY_V8 ----------

def build_carry_plus(panel, spot, oc) -> pd.DataFrame:
    """Upgraded Delta-Neutral Spot Long + Perp Short carry (up to 10 pairs, max_w=0.25, total <= 2.0x)."""
    ix = panel["index"]
    cols = list(panel["close"].columns)
    fr = panel["fund_rate"][cols].fillna(0.0)
    pr = panel["prem"][cols].fillna(0.0)
    qv = panel["qvol"][cols]
    qv_30d = qv.rolling(720, min_periods=720).mean()
    # Require spot data to be present on previous bar
    spot_ok = pd.DataFrame({c: spot[c].shift(1).notna() if c in spot.columns else False for c in cols}, index=ix)
    elig = qv_30d.notna() & spot_ok & (qv_30d.rank(axis=1, ascending=False, method="first") <= 28)

    # Trailing 72h mean funding per 8h equivalent (8 * hourly average)
    fr_8h = fr.rolling(72, min_periods=24).mean() * 8.0
    pr_24 = pr.rolling(24, min_periods=12).mean()
    hrs = ((ix - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(hours=1)).to_numpy(dtype=np.int64)
    fr_v = fr_8h.to_numpy(dtype=np.float64)
    pr_v = pr_24.to_numpy(dtype=np.float64)
    el_v = elig.to_numpy(dtype=bool)
    n_t, n_c = fr_v.shape
    w_out = np.zeros((n_t, n_c), dtype=np.float64)
    held = set()
    max_pairs = 10
    per_pair_w = 0.20  # up to 2.0x delta-neutral notional (10 * 0.20)
    for t in range(720, n_t):
        if int(hrs[t]) % 8 == 0:
            # Exit stale pairs
            for j in list(held):
                if (not el_v[t, j]) or fr_v[t, j] < 0.00002 or pr_v[t, j] < -0.0025:
                    held.remove(j)
            # Enter top eligible pairs
            cand = [j for j in range(n_c) if j not in held and el_v[t, j] and fr_v[t, j] >= 0.00010 and pr_v[t, j] >= -0.0010]
            cand.sort(key=lambda j: -fr_v[t, j])
            for j in cand:
                if len(held) >= max_pairs:
                    break
                held.add(j)
        for j in held:
            w_out[t, j] = per_pair_w
    return pd.DataFrame(w_out, index=ix, columns=cols).shift(1).fillna(0.0)


def build_bidir_perp_carry(panel, spot, oc) -> pd.DataFrame:
    f = _base_features(panel, max_univ=28)
    fr, pr, elig = f["fr"], f["pr"], f["elig"]
    sc = (
        _zscore_rows((-fr.rolling(72, min_periods=24).mean()).where(elig)).fillna(0.0) * 0.45
        + _zscore_rows((-fr.rolling(24, min_periods=12).mean()).where(elig)).fillna(0.0) * 0.25
        + _zscore_rows((-pr.rolling(24, min_periods=12).mean()).where(elig)).fillna(0.0) * 0.30
    ).where(elig)
    return _continuous_xsec_tranches(sc, f["vol_14d"], f["beta"], elig, rebal_hours=24, phases=(0, 6, 12, 18), top_n=8, deadband=0.25)


# ---------- Direction 5: ALT_BTC_ROT & VOL_TIMING ----------

def build_alt_btc_rot(panel, spot, oc) -> pd.DataFrame:
    f = _base_features(panel, max_univ=20)
    ix, cols, ret, elig, vol = f["ix"], f["cols"], f["ret"], f["elig"], f["vol_14d"]
    alts = [c for c in cols if c != "BTC"]
    btc_i = cols.index("BTC")
    # Equal-vol alt index vs BTC log ratio
    alt_r = ret[alts].where(elig[alts]).mean(axis=1).fillna(0.0)
    ratio_lc = (alt_r - f["r_btc"]).cumsum()
    e_fast = ratio_lc.ewm(span=48, min_periods=48).mean()
    e_slow = ratio_lc.ewm(span=192, min_periods=192).mean()
    spread_vol = (alt_r - f["r_btc"]).rolling(336, min_periods=120).std(ddof=0).clip(lower=1e-4)
    trend_z = ((e_fast - e_slow) / (spread_vol * np.sqrt(192.0))).clip(-3.0, 3.0).fillna(0.0)

    # Deribit IV regime filter (lagged 1 extra bar so total lag >= 2h)
    iv = spot["iv"].shift(1).ffill()
    iv_rel = (iv / iv.rolling(720, min_periods=120).median()).fillna(1.0)
    # High IV compresses altcoins -> tilt toward long BTC / short Alts
    iv_tilt = -((iv_rel - 1.15) * 2.0).clip(0.0, 1.0)
    sig = np.tanh(trend_z * 1.2 + iv_tilt).fillna(0.0)

    sig_v = sig.to_numpy(dtype=np.float64)
    el_v = elig.to_numpy(dtype=bool)
    vol_v = vol.to_numpy(dtype=np.float64)
    hrs = ((ix - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(hours=1)).to_numpy(dtype=np.int64)
    w_out = np.zeros((len(ix), len(cols)), dtype=np.float64)
    cur_s = 0.0
    for t in range(720, len(ix)):
        if int(hrs[t]) % 4 == 0:
            if abs(sig_v[t] - cur_s) >= 0.20:
                cur_s = float(sig_v[t])
        act = [cols.index(c) for c in alts if el_v[t, cols.index(c)]][:15]
        if act and abs(cur_s) > 1e-4:
            inv = 1.0 / np.maximum(vol_v[t, act], 1e-4)
            inv /= max(inv.sum(), 1e-12)
            # 0.5 gross in alts, -0.5 gross in BTC
            for j, wj in zip(act, inv):
                w_out[t, j] = 0.5 * cur_s * wj
            w_out[t, btc_i] = -0.5 * cur_s
    w_held = pd.DataFrame(w_out, index=ix, columns=cols).shift(1).fillna(0.0)
    return _vol_stabilize_weights(w_held, panel, target_vol=0.18, min_s=0.45, max_s=2.0)


def build_btc_eth_vol_trend(panel, spot, oc) -> pd.DataFrame:
    """Moreira-Muir volatility-managed directional BTC+ETH trend scaled by IV & spot flow."""
    ix = panel["index"]
    cols = list(panel["close"].columns)
    ret = panel["ret"][cols].fillna(0.0)
    w = pd.DataFrame(0.0, index=ix, columns=cols)
    iv = spot["iv"].shift(1).ffill()
    iv_rel = (iv / iv.rolling(720, min_periods=120).median()).fillna(1.0)
    cexz3 = oc["cex_nf_z3"].reindex(ix, method="ffill").fillna(0.0) if "cex_nf_z3" in oc.columns else pd.Series(0.0, index=ix)
    for c in ("BTC", "ETH"):
        lc = ret[c].cumsum()
        rv = ret[c].rolling(336, min_periods=120).std(ddof=0).clip(lower=1e-4) * np.sqrt(8760.0)
        sig = (
            np.tanh((lc.ewm(span=48, min_periods=48).mean() - lc.ewm(span=192, min_periods=192).mean()) / (rv / np.sqrt(8760.0) * np.sqrt(192.0)))
            + np.tanh((lc.ewm(span=120, min_periods=120).mean() - lc.ewm(span=480, min_periods=240).mean()) / (rv / np.sqrt(8760.0) * np.sqrt(480.0)))
        ) * 0.5
        s_flow = spot[f"{c}_flow"].shift(1).rolling(24, min_periods=12).mean().fillna(0.0) if f"{c}_flow" in spot.columns else pd.Series(0.0, index=ix)
        # Gate: boost slightly when flow agrees, halve when CEX inflow distribution hits long
        mult = np.where((sig > 0) & (cexz3 > 1.5), 0.5, 1.0)
        mult = mult * np.where((sig * s_flow) < -0.05, 0.7, 1.0)
        # Inverse vol scaling targeting 15% per coin (30% combined before capping)
        pos_w = (sig * mult * (0.15 / rv).clip(0.1, 1.2) / iv_rel.clip(0.7, 1.6)).clip(-0.75, 0.75)
        w[c] = pos_w.where(ix.hour % 4 == 0).ffill().fillna(0.0)
    return w.shift(1).fillna(0.0)


BUILDERS: List[Tuple[str, Callable, float, bool]] = [
    # (name, builder_fn, fee_bps_per_side, is_carry)
    ("xsec_cont_7f", build_xsec_cont_7f, 3.0, False),
    ("xsec_micro_flow", build_xsec_micro_flow, 3.0, False),
    ("xsec_micro_12h", build_xsec_micro_12h, 3.0, False),
    ("xsec_struct_slow", build_xsec_struct_slow, 3.0, False),
    ("xsec_super_v8", build_xsec_super_v8, 3.0, False),
    ("resid_mr_2f", build_resid_mr_2f, 3.0, False),
    ("liq_flush_35", build_liq_flush_35, 3.0, False),
    ("tsmom_bidir_35", build_tsmom_bidir_35, 3.0, False),
    ("donchian_bidir_35", build_donchian_bidir_35, 3.0, False),
    ("trend_quality_35", build_trend_quality_35, 3.0, False),
    ("carry_plus", build_carry_plus, 10.0, True),
    ("bidir_perp_carry", build_bidir_perp_carry, 3.0, False),
    ("alt_btc_rot", build_alt_btc_rot, 3.0, False),
    ("btc_eth_vol_trend", build_btc_eth_vol_trend, 3.0, False),
]


def main():
    t0 = time.time()
    panel, spot, oc, _ = load_shared_1h()
    print(f"Loaded 1H panels in {time.time() - t0:.2f}s  ({len(panel['index'])} hours x {len(panel['close'].columns)} coins)", flush=True)

    # Automated causality checks on one representative from each of the 5 families
    print("\n=== CAUSALITY TRUNCATION CHECKS (cut_pos=25000) ===", flush=True)
    for cname in ("xsec_super_v8", "resid_mr_2f", "tsmom_bidir_35", "carry_plus", "alt_btc_rot", "btc_eth_vol_trend"):
        fn = next(b[1] for b in BUILDERS if b[0] == cname)
        verify_causality(cname, fn, panel, spot, oc, cut_pos=25000)
        print(f"  PASS causality: {cname}", flush=True)

    # Load V7 core & xsec_adr_blend daily DEV returns for correlation diagnostics
    d_core = load_engine("main", "oc_cex_veto")
    c_idx = pd.to_datetime(d_core["idx"], unit="s", utc=True)
    core_d = np.expm1(np.log1p(pd.Series(d_core["ret"], index=c_idx)).resample("1D").sum()).loc[DEV_SLICE[0] : DEV_SLICE[1]]
    v7x = load_overlay("xsec_adr_blend")
    v7x_s = pd.Series(v7x["gross"] - v7x["fee"], index=pd.to_datetime(v7x["idx"], unit="s", utc=True))
    v7x_d = np.expm1(np.log1p(v7x_s.clip(lower=-0.5)).resample("1D").sum()).loc[DEV_SLICE[0] : DEV_SLICE[1]]

    print("\n=== ROUND 1A: 1H ORTHOGONAL SLEEVES (DEV ONLY: FIT 23H2-25H1 | VAL 25.07-26.03) ===", flush=True)
    print(f"{'Sleeve':20s} | {'FIT SR':>6s} | {'VAL SR':>6s} | {'DEV SR':>6s} | {'CAGR%':>7s} | {'DD%':>5s} | {'2xSR':>6s} | {'TO/y':>5s} | {'Grs':>4s} | {'cCore':>5s} | {'cV7X':>5s}", flush=True)
    print("-" * 108, flush=True)

    results: Dict[str, Any] = {}
    daily_map: Dict[str, pd.Series] = {"v7_core": core_d, "v7_xsec_adr_blend": v7x_d}

    # Include V7 reference sleeves in table for direct apples-to-apples comparison
    for ref_nm in ("aqr", "xsec_adr_blend", "carry"):
        ra = load_overlay(ref_nm)
        rs = pd.Series(ra["gross"] - ra["fee"], index=pd.to_datetime(ra["idx"], unit="s", utc=True))
        rs2 = pd.Series(ra["gross"] - 2.0 * ra["fee"], index=pd.to_datetime(ra["idx"], unit="s", utc=True))
        rd = np.expm1(np.log1p(rs.clip(lower=-0.5)).resample("1D").sum()).loc[DEV_SLICE[0] : DEV_SLICE[1]]
        from portfolio import stats
        from common_v8 import FIT_SLICE, VAL_SLICE
        m_f = stats(rs.loc[FIT_SLICE[0] : FIT_SLICE[1]].clip(lower=-0.5))
        m_v = stats(rs.loc[VAL_SLICE[0] : VAL_SLICE[1]].clip(lower=-0.5))
        m_d = stats(rs.loc[DEV_SLICE[0] : DEV_SLICE[1]].clip(lower=-0.5))
        m_2 = stats(rs2.loc[DEV_SLICE[0] : DEV_SLICE[1]].clip(lower=-0.5))
        print(f"*{ref_nm:19s} | {m_f['sh']:+6.3f} | {m_v['sh']:+6.3f} | {m_d['sh']:+6.3f} | {m_d['cagr']:+6.1f}% | {m_d['dd']:5.1f} | {m_2['sh']:+6.3f} | {'--':>5s} | {float(np.abs(ra['w']).sum(axis=1).mean()):4.2f} | {rd.corr(core_d):+5.2f} | {rd.corr(v7x_d):+5.2f}", flush=True)

    for nm, fn, fee_bps, is_carry in BUILDERS:
        t1 = time.time()
        w_held = fn(panel, spot, oc)
        m = save_sleeve_v8(nm, w_held, panel, spot, fee_bps=fee_bps, is_carry=is_carry)
        a = load_overlay(nm)
        rs = pd.Series(a["gross"] - a["fee"], index=pd.to_datetime(a["idx"], unit="s", utc=True))
        rd = np.expm1(np.log1p(rs.clip(lower=-0.5)).resample("1D").sum()).loc[DEV_SLICE[0] : DEV_SLICE[1]]
        c_core = float(rd.corr(core_d))
        c_v7x = float(rd.corr(v7x_d))
        m["corr_core"] = round(c_core, 3)
        m["corr_v7x"] = round(c_v7x, 3)
        m["fee_bps"] = fee_bps
        m["is_carry"] = is_carry
        results[nm] = m
        daily_map[nm] = rd
        print(
            f" {nm:19s} | {m['fit']['sh']:+6.3f} | {m['valid']['sh']:+6.3f} | {m['dev']['sh']:+6.3f} | "
            f"{m['dev']['cagr']:+6.1f}% | {m['dev']['dd']:5.1f} | {m['dev_2x_sh']:+6.3f} | "
            f"{m['ann_turn']:5.0f} | {m['avg_gross']:4.2f} | {c_core:+5.2f} | {c_v7x:+5.2f}  ({time.time()-t1:.1f}s)",
            flush=True,
        )

    corr_df = pd.DataFrame(daily_map).corr().round(3)
    corr_df.to_csv(D8 / "r1_sleeves_corr_dev.csv")
    (D8 / "r1_sleeves_dev.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved DEV results to {D8 / 'r1_sleeves_dev.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
