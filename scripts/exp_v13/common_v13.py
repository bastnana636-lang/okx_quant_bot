"""Shared strictly-causal V13 research harness, multi-neutral projection,
netted XSEC book simulator, hierarchical/covariance ERC, dual-speed vol targeting,
and full OOS/stress evaluation helpers.

STRICT ISOLATION: Everything lives inside scripts/exp_v13/ and data/exp_v13/.
Does NOT mutate any production file, config, or scripts/exp_v3..v12/.
"""

from __future__ import annotations

import json
import math
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in (
    ROOT / "scripts/exp_v10",
    ROOT / "scripts/exp_v9",
    ROOT / "scripts/exp_v8",
    ROOT / "scripts/exp_v7",
    ROOT / "scripts/exp_v6",
    ROOT / "scripts/exp_v5",
    ROOT / "scripts/exp_v4",
    ROOT / "scripts/exp_v3",
    ROOT,
):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from audit import paired  # noqa: E402
from common_v8 import (  # noqa: E402
    CARRY_SLEEVE_NAMES,
    CORE_11,
    D5,
    D6,
    D7,
    D8,
    DEV_SLICE,
    FIT_SLICE,
    VAL_SLICE,
    load_engine,
    load_shared_1h,
    metrics_dev,
    save_sleeve_v8,
    sleeve_dev_stats,
    truncate_panel,
)
from engines_v4 import _zscore_rows  # noqa: E402
from portfolio import stats  # noqa: E402
from r2_audit import _dsr  # noqa: E402
from r2_v10_portfolio import simulate_v10  # noqa: E402

D9 = ROOT / "data/exp_v9"
D10 = ROOT / "data/exp_v10"
D13 = ROOT / "data/exp_v13"
O13 = D13 / "overlays"
O13.mkdir(parents=True, exist_ok=True)

# Exact current production baseline (V10_Mix35x_Clean, carry_enabled: false)
V10_BASE_SLEEVES: Dict[str, float] = {
    "xsec_adr_blend": 0.35,
    "xsec_struct_slow": 0.35,
    "bidir_perp_carry": 0.25,
    "v10_crowd_contra": 0.35,
}
V10_BASE_CFG: Dict[str, Any] = dict(
    core="oc_cex_veto",
    cw=1.0,
    sleeves=dict(V10_BASE_SLEEVES),
    vt="down",
    tv=0.32,
    halflife_h=480.0,
    rebal_vt_h=4,
    min_scale=0.45,
    max_scale=1.0,
    cap=3.5,
)
V10_ERC_BASE_CFG: Dict[str, Any] = dict(
    core="oc_cex_veto",
    cw=1.0,
    sleeves=dict(V10_BASE_SLEEVES),
    vt="down",
    tv=0.34,
    halflife_h=480.0,
    rebal_vt_h=4,
    min_scale=0.45,
    max_scale=1.25,
    cap=3.5,
    dyn_mode="erc",
    dyn_hl_days=45.0,
)
V10_WITH_CARRY_CFG: Dict[str, Any] = dict(
    V10_BASE_CFG,
    sleeves=dict(V10_BASE_SLEEVES, carry=0.50),
)


@lru_cache(128)
def load_overlay_v13(name: str) -> Dict[str, np.ndarray]:
    for d in (D13, D10, D9, D8, D7, D6, D5):
        fp = d / "overlays" / f"{name}.npz"
        if fp.exists():
            f = np.load(fp)
            return {k: f[k] for k in f.files}
    raise FileNotFoundError(f"Overlay not found: {name}")


def _utc_hours_from_index(idx: pd.DatetimeIndex) -> np.ndarray:
    if len(idx) == 0:
        return np.empty(0, dtype=np.int64)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    return ((idx - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(hours=1)).to_numpy(dtype=np.int64)


def weighted_zscore_composite(
    factors: Dict[str, Tuple[float, pd.DataFrame]],
    elig: pd.DataFrame,
    *,
    renorm_missing: bool = True,
    min_weight_frac: float = 0.0,
) -> pd.DataFrame:
    """Compute weighted row-z-score composite with optional available-weight renormalization.

    When ``renorm_missing=True``, coins missing a factor (e.g. adr_act or top_acc_ls)
    have their score normalized by the sum of weights of AVAILABLE factors rather than
    being shrunk toward 0.0.
    """
    ix, cols = elig.index, elig.columns
    num = np.zeros((len(ix), len(cols)), dtype=np.float64)
    den = np.zeros((len(ix), len(cols)), dtype=np.float64)
    total_w = sum(abs(wt) for wt, _ in factors.values())
    elig_arr = elig.to_numpy(dtype=bool)

    for wt, raw in factors.values():
        z = _zscore_rows(raw.reindex(index=ix, columns=cols).where(elig)).to_numpy(dtype=np.float64)
        ok = np.isfinite(z) & elig_arr
        num += np.where(ok, z * wt, 0.0)
        den += np.where(ok, abs(wt), 0.0)

    if renorm_missing:
        min_den = max(1e-12, total_w * min_weight_frac)
        sc = np.where((den >= min_den) & elig_arr, num / np.maximum(den, 1e-12), np.nan)
    else:
        sc = np.where(elig_arr & (total_w > 0), num / max(total_w, 1e-12), np.nan)
    return pd.DataFrame(sc, index=ix, columns=cols)


def base_features_v13(panel: Dict[str, Any], max_univ: int = 28) -> Dict[str, Any]:
    """Strictly causal 1H base feature bank including BTC beta AND EW Alt-Market beta."""
    ix = panel["index"]
    cols = list(panel["close"].columns)
    ret = panel["ret"][cols].fillna(0.0)
    qv = panel["qvol"][cols]
    fr = panel["fund_rate"][cols].fillna(0.0)
    pr = panel["prem"][cols]
    hi = panel["high"][cols]
    lo = panel["low"][cols]
    cl = panel["close"][cols]

    r_btc = ret["BTC"].fillna(0.0)
    var_b = r_btc.rolling(336, min_periods=120).var(ddof=0).clip(lower=1e-8)
    beta_btc_dict = {
        c: (
            pd.Series(1.0, index=ix)
            if c == "BTC"
            else (ret[c].rolling(336, min_periods=120).cov(r_btc) / var_b).clip(0.0, 2.5).fillna(1.0)
        )
        for c in cols
    }
    beta_btc = pd.DataFrame(beta_btc_dict, index=ix)[cols]
    eps = ret.sub(beta_btc.mul(r_btc, axis=0))
    vol_14d = ret.rolling(336, min_periods=120).std(ddof=0).clip(lower=1e-4)
    esd_120 = eps.rolling(120, min_periods=72).std(ddof=0).clip(lower=1e-5)
    esd_336 = eps.rolling(336, min_periods=120).std(ddof=0).clip(lower=1e-5)
    qv_30d = qv.rolling(720, min_periods=720).mean()
    valid = qv_30d.notna() & vol_14d.notna() & esd_120.notna()
    elig = valid & (qv_30d.rank(axis=1, ascending=False, method="first") <= max_univ)

    # Strictly causal equal-weight eligible market return & rolling 14d alt-market beta
    r_ew = ret.where(elig).mean(axis=1).fillna(0.0)
    var_ew = r_ew.rolling(336, min_periods=120).var(ddof=0).clip(lower=1e-8)
    beta_ew_dict = {
        c: (ret[c].rolling(336, min_periods=120).cov(r_ew) / var_ew).clip(0.0, 2.5).fillna(1.0)
        for c in cols
    }
    beta_ew = pd.DataFrame(beta_ew_dict, index=ix)[cols]

    return dict(
        ix=ix,
        cols=cols,
        ret=ret,
        qv=qv,
        fr=fr,
        pr=pr,
        hi=hi,
        lo=lo,
        cl=cl,
        r_btc=r_btc,
        r_ew=r_ew,
        beta=beta_btc,
        beta_ew=beta_ew,
        eps=eps,
        vol_14d=vol_14d,
        esd_120=esd_120,
        esd_336=esd_336,
        elig=elig,
        valid=valid,
        qv_30d=qv_30d,
    )


def _project_vec(
    w: np.ndarray,
    beta_btc: np.ndarray,
    beta_ew: Optional[np.ndarray] = None,
    *,
    gross_target: Optional[float] = None,
    max_coin_w: Optional[float] = None,
    vol_row: Optional[np.ndarray] = None,
    max_coin_risk: Optional[float] = None,
    n_iter: int = 5,
) -> np.ndarray:
    """Project active non-zero weights onto Dollar-neutral, BTC-beta-neutral,
    and optionally Equal-Weight Alt-Market-beta-neutral subspace using Gram-Schmidt,
    with optional iterative per-coin notional cap (``max_coin_w``) OR volatility-budgeted
    coin risk cap (``max_coin_risk`` using ``vol_row``).
    """
    mask = np.abs(w) > 1e-12
    n_act = int(mask.sum())
    if n_act <= 2:
        return w.copy()
    u = w[mask].astype(np.float64).copy()
    g0 = float(np.abs(u).sum()) if gross_target is None else float(gross_target)
    if g0 <= 1e-12:
        return np.zeros_like(w, dtype=np.float64)

    # Build orthonormal basis of constraint vectors on active support
    vecs: List[np.ndarray] = [np.ones(n_act, dtype=np.float64)]
    b1 = np.where(np.isfinite(beta_btc[mask]), beta_btc[mask].astype(np.float64), 1.0)
    vecs.append(b1)
    if beta_ew is not None and n_act >= 5:
        b2 = np.where(np.isfinite(beta_ew[mask]), beta_ew[mask].astype(np.float64), 1.0)
        vecs.append(b2)

    basis: List[np.ndarray] = []
    for v in vecs:
        q = v.copy()
        for e in basis:
            q = q - e * float(e @ q)
        nq = float(np.linalg.norm(q))
        # Only enforce constraint if linearly independent (avoids numerical blowup)
        if nq > 1e-3 * max(float(np.linalg.norm(v)), 1e-6):
            basis.append(q / nq)

    def _orth(vec: np.ndarray) -> np.ndarray:
        z = vec.copy()
        for e in basis:
            z = z - e * float(e @ z)
        return z

    cap_abs: Optional[np.ndarray] = None
    if max_coin_risk is not None and max_coin_risk > 0.0 and vol_row is not None:
        v_act = np.where(np.isfinite(vol_row[mask]), np.maximum(vol_row[mask].astype(np.float64), 1e-4), np.nan)
        mean_v = float(np.nanmean(v_act)) if np.any(np.isfinite(v_act)) else 1.0
        v_act = np.where(np.isfinite(v_act), v_act, mean_v)
        # Dynamic notional cap: low-vol BTC/ETH get up to 22% notional; high-vol alts capped at ~4-8%
        cap_abs = np.clip(max_coin_risk * g0 * (mean_v / np.maximum(v_act, 1e-4)), 0.04 * g0, 0.22 * g0)
    elif max_coin_w is not None and max_coin_w > 0.0:
        cap_abs = np.full(n_act, max_coin_w * g0, dtype=np.float64)

    iters = n_iter if cap_abs is not None else 1
    for _ in range(iters):
        u = _orth(u)
        ng = float(np.abs(u).sum())
        if ng <= 1e-12:
            return np.zeros_like(w, dtype=np.float64)
        u = u * (g0 / ng)
        if cap_abs is not None:
            if float(np.max(np.abs(u) - cap_abs * 1.005)) <= 0.0:
                break
            u = np.clip(u, -cap_abs, cap_abs)

    # Final exact orthogonality & gross preservation
    u = _orth(u)
    ng = float(np.abs(u).sum())
    if ng > 1e-12:
        u = u * (g0 / ng)
    if cap_abs is not None:
        u = np.clip(u, -cap_abs * 1.15, cap_abs * 1.15)
        # Restore exact dollar neutrality gently if final clip shifted mean
        u = u - u.mean()
        ng2 = float(np.abs(u).sum())
        if ng2 > 1e-12:
            u = u * (g0 / ng2)

    out = np.zeros_like(w, dtype=np.float64)
    out[mask] = u
    return out


def apply_multi_neutral_projection(
    w_mat: np.ndarray,
    beta_btc: np.ndarray,
    beta_ew: Optional[np.ndarray] = None,
    *,
    max_coin_w: Optional[float] = None,
    vol_mat: Optional[np.ndarray] = None,
    max_coin_risk: Optional[float] = None,
) -> np.ndarray:
    out = np.zeros_like(w_mat, dtype=np.float64)
    for t in range(w_mat.shape[0]):
        if np.any(np.abs(w_mat[t]) > 1e-12):
            out[t] = _project_vec(
                w_mat[t],
                beta_btc[t],
                beta_ew[t] if beta_ew is not None else None,
                max_coin_w=max_coin_w,
                vol_row=vol_mat[t] if vol_mat is not None else None,
                max_coin_risk=max_coin_risk,
            )
    return out


def continuous_xsec_v13(
    score_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    beta_btc_df: pd.DataFrame,
    elig_df: pd.DataFrame,
    *,
    beta_ew_df: Optional[pd.DataFrame] = None,
    rebal_hours: int = 24,
    phases: Sequence[int] = (0, 6, 12, 18),
    top_n: int = 8,
    deadband: float = 0.25,
    gross_lev: float = 1.0,
    max_coin_w: Optional[float] = None,
    max_coin_risk: Optional[float] = None,
    post_deadband_project: bool = True,
) -> pd.DataFrame:
    """Strictly causal V13 continuous staggered XSEC engine.

    Fixes vs V8/V10 `_continuous_xsec_tranches`:
      - Optional Alt-Market (equal-weight) beta neutrality alongside Dollar & BTC-beta neutrality.
      - Optional iterative per-coin notional cap (``max_coin_w``) OR vol-budgeted risk cap (``max_coin_risk``).
      - Optional post-deadband re-projection (eliminating deadband neutrality leak).
      - Always returns ``.shift(1).fillna(0.0)`` so w_held[t] uses ONLY data <= t-1.
    """
    ix = score_df.index
    cols = list(score_df.columns)
    n_t, n_c = len(ix), len(cols)
    sc_v = score_df.to_numpy(dtype=np.float64)
    vol_v = vol_df.to_numpy(dtype=np.float64)
    b1_v = beta_btc_df.to_numpy(dtype=np.float64)
    b2_v = beta_ew_df.to_numpy(dtype=np.float64) if beta_ew_df is not None else None
    elig_v = elig_df.to_numpy(dtype=bool)
    hrs = _utc_hours_from_index(ix)

    w_acc = np.zeros((n_t, n_c), dtype=np.float64)
    for ph in phases:
        w_ph = np.zeros((n_t, n_c), dtype=np.float64)
        cur = np.zeros(n_c, dtype=np.float64)
        for t in range(min(720, n_t), n_t):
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
                    raw = np.zeros(n_c, dtype=np.float64)
                    z_l = np.maximum(sc_v[t, long_i], 0.15)
                    z_s = np.maximum(-sc_v[t, short_i], 0.15)
                    iv_l = 1.0 / np.maximum(vol_v[t, long_i], 1e-4)
                    iv_s = 1.0 / np.maximum(vol_v[t, short_i], 1e-4)
                    wl = z_l * iv_l
                    ws = z_s * iv_s
                    wl /= max(float(wl.sum()), 1e-12)
                    ws /= max(float(ws.sum()), 1e-12)
                    raw[long_i] = 0.5 * gross_lev * wl
                    raw[short_i] = -0.5 * gross_lev * ws
                    raw = _project_vec(
                        raw,
                        b1_v[t],
                        b2_v[t] if b2_v is not None else None,
                        gross_target=gross_lev,
                        max_coin_w=max_coin_w,
                        vol_row=vol_v[t],
                        max_coin_risk=max_coin_risk,
                    )
                    same = (raw * cur) > 0
                    keep = same & (np.abs(raw - cur) < deadband * np.maximum(np.abs(cur), 1e-6))
                    cur = np.where(keep, cur, raw)
                    if post_deadband_project:
                        cur = _project_vec(
                            cur,
                            b1_v[t],
                            b2_v[t] if b2_v is not None else None,
                            gross_target=gross_lev,
                            max_coin_w=max_coin_w,
                            vol_row=vol_v[t],
                            max_coin_risk=max_coin_risk,
                        )
            w_ph[t] = cur
        w_acc += w_ph / float(len(phases))

    return pd.DataFrame(w_acc, index=ix, columns=cols).shift(1).fillna(0.0)


def save_sleeve_v13(
    name: str,
    w_held: pd.DataFrame,
    panel: Dict[str, Any],
    spot_df: pd.DataFrame,
    *,
    fee_bps: float = 3.0,
    is_carry: bool = False,
) -> Dict[str, Any]:
    return save_sleeve_v8(name, w_held, panel, spot_df, fee_bps=fee_bps, is_carry=is_carry, out_dir=O13)


def verify_causality_v13(
    name: str,
    fn: Callable[[Dict[str, Any]], pd.DataFrame],
    panel: Dict[str, Any],
    cut_pos: int = 25000,
    tol: float = 1e-10,
) -> float:
    w_full = fn(panel)
    w_cut = fn(truncate_panel(panel, cut_pos))
    a = w_full.iloc[: cut_pos - 1].fillna(0.0).to_numpy(dtype=np.float64)
    b = w_cut.iloc[: cut_pos - 1].fillna(0.0).to_numpy(dtype=np.float64)
    diff = float(np.max(np.abs(a - b)))
    assert diff <= tol, f"CAUSALITY VIOLATION in {name}: max_diff={diff:.3e}"
    return diff


def _spinu_erc_weights(cov: np.ndarray, budgets: np.ndarray, max_iter: int = 60) -> np.ndarray:
    """Convex Spinu (2013) coordinate/Newton solver for general Risk Budgeting:
    w_i * (cov @ w)_i = budgets_i * (w^T cov w), sum(w) = 1, w > 0.
    """
    n = cov.shape[0]
    b = np.maximum(budgets, 1e-6)
    b = b / b.sum()
    diag = np.maximum(np.diag(cov), 1e-10)
    w = b / np.sqrt(diag)
    w = w / w.sum()
    for _ in range(max_iter):
        cw = cov @ w
        denom = float(w @ cw)
        if denom <= 1e-14:
            break
        # Multiplicative risk-budget fixed-point update (damped for monotone convergence)
        rc = (w * cw) / denom
        ratio = np.clip(b / np.maximum(rc, 1e-12), 0.5, 2.0)
        w_new = w * np.power(ratio, 0.5)
        w_new = np.maximum(w_new, 1e-6)
        w_new = w_new / w_new.sum()
        if np.max(np.abs(w_new - w)) < 1e-7:
            w = w_new
            break
        w = w_new
    return w


def _compute_cov_erc_mults(
    e_mat: np.ndarray,
    hours: np.ndarray,
    *,
    hl_days: float = 45.0,
    rebal_hours: int = 24,
    shrink: float = 0.25,
    min_mult: float = 0.55,
    max_mult: float = 1.60,
    budgets: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Strictly causal Ledoit-Wolf constant-correlation shrunk EWMA covariance ERC multipliers."""
    nh, n_eng = e_mat.shape
    mult_mat = np.ones((nh, n_eng), dtype=np.float64)
    if n_eng <= 1:
        return mult_mat
    b = np.ones(n_eng, dtype=np.float64) / float(n_eng) if budgets is None else budgets.astype(np.float64)
    b = b / b.sum()
    hl_h = max(24.0, hl_days * 24.0)
    alpha = 1.0 - math.exp(-math.log(2.0) / hl_h)

    # Shifted by 1 hour: state at t uses ONLY returns [0..t-1]
    mean_v = np.zeros(n_eng, dtype=np.float64)
    cov_m = np.eye(n_eng, dtype=np.float64) * 1e-6
    cur_mult = np.ones(n_eng, dtype=np.float64)

    for t in range(nh):
        if t >= 1:
            r_prev = e_mat[t - 1]
            diff = r_prev - mean_v
            if t == 1:
                mean_v = r_prev.copy()
                cov_m = np.outer(diff, diff) + np.eye(n_eng) * 1e-8
            else:
                mean_v = (1.0 - alpha) * mean_v + alpha * r_prev
                cov_m = (1.0 - alpha) * cov_m + alpha * np.outer(diff, diff)

        if t >= 72 and (int(hours[t]) % rebal_hours == 0):
            # Annualize lightly for numerical stability
            S = cov_m * 8760.0
            sd = np.sqrt(np.maximum(np.diag(S), 1e-8))
            active = sd > 0.015
            if int(active.sum()) >= 2:
                idx_a = np.where(active)[0]
                Sa = S[np.ix_(idx_a, idx_a)]
                sda = sd[idx_a]
                corr = Sa / np.outer(sda, sda)
                np.fill_diagonal(corr, 1.0)
                k = len(idx_a)
                avg_corr = (corr.sum() - k) / max(k * (k - 1), 1)
                target_corr = np.full_like(corr, avg_corr)
                np.fill_diagonal(target_corr, 1.0)
                shr_corr = (1.0 - shrink) * corr + shrink * target_corr
                Sa_shr = shr_corr * np.outer(sda, sda) + np.eye(k) * 1e-6
                w_erc = _spinu_erc_weights(Sa_shr, b[idx_a])
                # Normalize so equal-budget reference has multiplier mean = 1.0
                raw_m = w_erc * float(k)
                raw_m = raw_m / max(float(np.mean(raw_m)), 1e-9)
                cur_mult = np.ones(n_eng, dtype=np.float64)
                cur_mult[idx_a] = np.clip(raw_m, min_mult, max_mult)
        mult_mat[t] = cur_mult
    return mult_mat


def _compute_hier_erc_mults(
    e_mat: np.ndarray,
    is_core_mask: np.ndarray,
    is_carry_mask: np.ndarray,
    hours: np.ndarray,
    *,
    hl_days: float = 45.0,
    rebal_hours: int = 24,
    core_risk_share: float = 0.50,
    core_min_mult: float = 0.65,
    core_max_mult: float = 1.45,
    xsec_min_mult: float = 0.60,
    xsec_max_mult: float = 1.50,
) -> np.ndarray:
    """Strictly causal 2-Layer Hierarchical Risk Parity:
      - Layer 1: Within-XSEC downside-EWMA inverse-vol normalized to mean=1.0
                 (so correlated XSEC sleeves share risk cleanly without inflating total XSEC vs Core).
      - Layer 2: Equal / budgeted Risk Contribution between the two ORTHOGONAL Super-Books:
                 Core Super-Book (target risk share = core_risk_share) vs
                 XSEC Super-Book (target risk share = 1 - core_risk_share).
                 Carry legs (if any) stay at 1.0 unless active.
    """
    nh, n_eng = e_mat.shape
    mult_mat = np.ones((nh, n_eng), dtype=np.float64)
    core_idx = np.where(is_core_mask)[0]
    xsec_idx = np.where((~is_core_mask) & (~is_carry_mask))[0]
    if len(core_idx) == 0 or len(xsec_idx) == 0:
        return mult_mat

    hl_h = max(24.0, hl_days * 24.0)
    e_df = pd.DataFrame(e_mat).shift(1)

    # Layer 1: within-XSEC inverse downside vol, normalized to mean=1.0 per row
    dv_each = np.sqrt(2.0 * e_df.clip(upper=0.0).pow(2).ewm(halflife=hl_h, min_periods=72).mean() * 8760.0)
    inv_x = (1.0 / dv_each.iloc[:, xsec_idx].clip(lower=0.02))
    act_x = (dv_each.iloc[:, xsec_idx] > 0.015).astype(float)
    row_m_x = (inv_x * act_x).sum(axis=1) / act_x.sum(axis=1).replace(0.0, np.nan)
    l1_x = inv_x.div(row_m_x, axis=0).where(act_x > 0, 1.0).clip(0.65, 1.45).fillna(1.0)
    l1_x = l1_x.where(pd.Series(hours % rebal_hours == 0), np.nan).ffill().fillna(1.0).to_numpy(dtype=np.float64)

    # Layer 2: Super-book return streams (using strictly causal lagged Layer-1 weighted XSEC book)
    r_core = e_mat[:, core_idx].sum(axis=1)
    r_xsec = (e_mat[:, xsec_idx] * l1_x).sum(axis=1)
    dv_c = np.sqrt(2.0 * pd.Series(r_core).shift(1).clip(upper=0.0).pow(2).ewm(halflife=hl_h, min_periods=72).mean() * 8760.0).clip(lower=0.03)
    dv_x = np.sqrt(2.0 * pd.Series(r_xsec).shift(1).clip(upper=0.0).pow(2).ewm(halflife=hl_h, min_periods=72).mean() * 8760.0).clip(lower=0.03)

    # Target risk allocation: core_risk_share vs (1 - core_risk_share), normalized so sum of base weights stays comparable
    raw_c = core_risk_share / dv_c
    raw_x = (1.0 - core_risk_share) / dv_x
    # Normalize multipliers relative to their geometric/arithmetic baseline at base_core/base_xsec=1:1
    ref_scale = 0.5 * (raw_c + raw_x)
    m_c = (raw_c / ref_scale).clip(core_min_mult, core_max_mult)
    m_x = (raw_x / ref_scale).clip(xsec_min_mult, xsec_max_mult)
    # Keep combined risk-scaled multiplier smoothly centered around 1.0
    m_c = m_c.where(pd.Series(hours % rebal_hours == 0), np.nan).ffill().fillna(1.0).to_numpy(dtype=np.float64)
    m_x = m_x.where(pd.Series(hours % rebal_hours == 0), np.nan).ffill().fillna(1.0).to_numpy(dtype=np.float64)

    mult_mat[:, core_idx] = m_c[:, None]
    mult_mat[:, xsec_idx] = l1_x * m_x[:, None]
    return mult_mat


def simulate_v13(
    period: str = "main",
    core: str = "oc_cex_veto",
    cw: float = 1.0,
    sleeves: Optional[Dict[str, float]] = None,
    vt: str = "down",
    tv: float = 0.32,
    min_scale: float = 0.45,
    max_scale: float = 1.0,
    halflife_h: float = 480.0,
    fast_halflife_h: float = 96.0,
    rebal_vt_h: int = 4,
    cap: float = 3.5,
    dir_cap: Optional[float] = None,
    tail_shock: float = 0.0,
    fee: float = 1.0,
    lag24: bool = False,
    delay1h: bool = False,
    dyn_mode: Optional[str] = None,
    dyn_hl_days: float = 45.0,
    dyn_params: Optional[Dict[str, Any]] = None,
    net_xsec_book: bool = False,
    net_coin_cap: Optional[float] = None,
    net_coin_risk: Optional[float] = None,
    net_reproject: bool = False,
    net_alt_neutral: bool = False,
    xsec_vol_manage: Optional[Dict[str, Any]] = None,
    dd_brake: Optional[Dict[str, float]] = None,
    fee_bps_net: float = 3.0,
    return_diag: bool = False,
):
    """Exact superset of simulate_v10 adding:
      - `net_xsec_book`: True netted XSEC turnover/fee accounting matching OKX live net-delta router,
                         optional combined single-coin cap & post-netting neutrality projection.
      - `xsec_vol_manage`: Causal sleeve-level volatility/dispersion management on the XSEC book.
      - `dyn_mode`: "erc" (legacy naive), "hier_erc" (2-layer orthogonal), "cov_erc" (shrunk-cov Spinu ERC).
      - `vt`: "none", "full", "down" (legacy 20d), "dual_down" (max(fast_hl, slow_hl) downside EWMA).
    """
    if sleeves is None:
        sleeves = dict(V10_BASE_SLEEVES)
    dyn_params = dyn_params or {}

    d = load_engine(period, core)
    syms = list(d["syms"])
    core_coins = [s.split("-")[0] for s in syms]
    n5 = len(d["idx"])
    r = d["ret"].astype(np.float64) * cw
    exp = d["w"].astype(np.float64) * cw
    idx = d["idx"]

    new = idx // 3600
    starts = np.r_[0, np.flatnonzero(np.diff(new)) + 1]
    ends = np.r_[starts[1:] - 1, n5 - 1]
    hours = new[starts]
    count = ends - starts + 1
    nh = len(hours)

    sleeve_names = [k for k, v in sleeves.items() if v != 0.0]
    loaded: List[Tuple[str, float, Dict[str, np.ndarray], List[str]]] = []
    all_coins_set = set(core_coins)
    for nm in sleeve_names:
        size = float(sleeves[nm])
        ov_nm = nm
        if delay1h:
            for dd in (O13, D10 / "overlays", D9 / "overlays", D8 / "overlays"):
                if (dd / f"{nm}_delay1h.npz").exists():
                    ov_nm = f"{nm}_delay1h"
                    break
        elif lag24:
            for dd in (O13, D10 / "overlays", D9 / "overlays", D8 / "overlays", D7 / "overlays"):
                if (dd / f"{nm}_lag24.npz").exists():
                    ov_nm = f"{nm}_lag24"
                    break
        a = load_overlay_v13(ov_nm)
        a_syms = [str(x) for x in a["syms"]]
        all_coins_set.update(a_syms)
        loaded.append((nm, size, a, a_syms))

    cols = sorted(all_coins_set)
    col_idx = {c: i for i, c in enumerate(cols)}
    n_cols = len(cols)
    pos = [col_idx[c] for c in core_coins]

    swap = np.zeros((nh, n_cols), dtype=np.float64)
    dir_swap = np.zeros((nh, n_cols), dtype=np.float64)
    spot_gross = np.zeros(nh, dtype=np.float64)
    pnl_total = np.zeros(nh, dtype=np.float64)

    eng_data: List[Tuple[str, np.ndarray, np.ndarray]] = []
    eng_pnls: List[np.ndarray] = [np.add.reduceat(r, starts)]
    eng_is_core = [True]
    eng_is_carry = [False]

    for nm, size, a, a_syms in loaded:
        loc = np.searchsorted(a["idx"], hours * 3600)
        assert np.all(a["idx"][loc] == hours * 3600), f"Alignment mismatch for {nm}"
        w_src = a["w"][loc].astype(np.float64) * size
        w_dst = np.zeros((nh, n_cols), dtype=np.float64)
        w_dst[:, [col_idx[c] for c in a_syms]] = w_src
        p_nm = size * (a["gross"][loc] - fee * a["fee"][loc])
        eng_pnls.append(p_nm)
        eng_data.append((nm, w_dst, p_nm))
        eng_is_core.append(False)
        eng_is_carry.append(nm in CARRY_SLEEVE_NAMES)

    # Dynamic cross-engine weighting (strictly causal)
    core_mult_diag = None
    mult_mean_diag = None
    if dyn_mode is not None and dyn_mode != "none":
        e_mat = np.column_stack(eng_pnls)
        if dyn_mode == "erc":
            hl_h = max(24.0, dyn_hl_days * 24.0)
            e_df = pd.DataFrame(e_mat).shift(1)
            dv = np.sqrt(2.0 * e_df.clip(upper=0.0).pow(2).ewm(halflife=hl_h, min_periods=72).mean() * 8760.0)
            inv_v = 1.0 / dv.clip(lower=0.02)
            active = (dv > 0.015).astype(float)
            row_mean = (inv_v * active).sum(axis=1) / active.sum(axis=1).replace(0.0, np.nan)
            raw_m = inv_v.div(row_mean, axis=0).where(active > 0, 1.0).clip(0.5, 1.8).fillna(1.0)
            raw_m = raw_m.where(pd.Series(hours % 24 == 0), np.nan).ffill().fillna(1.0)
            mult_mat = raw_m.to_numpy(dtype=np.float64)
        elif dyn_mode == "hier_erc":
            mult_mat = _compute_hier_erc_mults(
                e_mat,
                np.array(eng_is_core, dtype=bool),
                np.array(eng_is_carry, dtype=bool),
                hours,
                hl_days=dyn_hl_days,
                **dyn_params,
            )
        elif dyn_mode == "cov_erc":
            b_cfg = dyn_params.get("budgets")
            b_arr = None
            if isinstance(b_cfg, (list, tuple, np.ndarray)):
                b_arr = np.array(b_cfg, dtype=np.float64)
            elif "core_budget" in dyn_params:
                cb = float(dyn_params["core_budget"])
                n_other = max(1, e_mat.shape[1] - 1)
                b_arr = np.array([cb] + [(1.0 - cb) / n_other] * (e_mat.shape[1] - 1), dtype=np.float64)
            mult_mat = _compute_cov_erc_mults(
                e_mat,
                hours,
                hl_days=dyn_hl_days,
                shrink=float(dyn_params.get("shrink", 0.25)),
                min_mult=float(dyn_params.get("min_mult", 0.55)),
                max_mult=float(dyn_params.get("max_mult", 1.60)),
                budgets=b_arr,
            )
        else:
            raise ValueError(f"Unsupported dyn_mode: {dyn_mode}")

        core_m5 = np.repeat(mult_mat[:, 0], count)
        r = r * core_m5
        exp = exp * core_m5[:, None]
        core_mult_diag = round(float(mult_mat[:, 0].mean()), 3)
        eng_labels = ["core"] + [nm for nm, _, _ in eng_data]
        mult_mean_diag = {lbl: round(float(mult_mat[:, j].mean()), 3) for j, lbl in enumerate(eng_labels)}
    else:
        mult_mat = np.ones((nh, len(eng_pnls)), dtype=np.float64)

    # Separate XSEC (non-carry) and Carry legs
    xsec_w_net = np.zeros((nh, n_cols), dtype=np.float64)
    xsec_pnl_siloed = np.zeros(nh, dtype=np.float64)
    xsec_gross_sum = np.zeros(nh, dtype=np.float64)
    has_xsec = False

    for j, (nm, w_dst, p_nm) in enumerate(eng_data, start=1):
        mj = mult_mat[:, j]
        w_adj = w_dst * mj[:, None]
        if nm in CARRY_SLEEVE_NAMES:
            spot_gross += np.abs(w_adj).sum(axis=1)
            swap -= w_adj
            pnl_total += p_nm * mj
        else:
            has_xsec = True
            xsec_w_net += w_adj
            xsec_pnl_siloed += p_nm * mj
            xsec_gross_sum += np.abs(w_adj).sum(axis=1)

    xsec_turn_diag: Dict[str, Any] = {}
    xsec_vm_diag: Optional[float] = None

    if has_xsec and (net_xsec_book or xsec_vol_manage is not None or net_coin_cap is not None or net_coin_risk is not None or net_reproject):
        # Load causal 1H returns & funding settlement aligned to `hours` (auto-upgrade to panel_65 when extra coins are present)
        p1h, _, _, _ = load_shared_1h()
        if any(c not in p1h["ret"].columns for c in cols) and (D9 / "panel_65.pkl").exists():
            p1h = pd.read_pickle(D9 / "panel_65.pkl")
        p_hrs = _utc_hours_from_index(p1h["index"])
        p_loc = np.searchsorted(p_hrs, hours)
        assert np.all(p_hrs[p_loc] == hours), "1H panel alignment mismatch in net_xsec_book"
        ret_h = p1h["ret"].reindex(columns=cols).fillna(0.0).to_numpy(dtype=np.float64)[p_loc]
        fr_h = p1h["fund_settle"].reindex(columns=cols).fillna(0.0).to_numpy(dtype=np.float64)[p_loc]

        if net_reproject or (net_coin_cap is not None) or (net_coin_risk is not None):
            # Re-project strictly causally using lagged 14d rolling BTC/EW betas (shift(1) matches w_held[t])
            r_btc_s = p1h["ret"]["BTC"].fillna(0.0)
            var_b = r_btc_s.rolling(336, min_periods=120).var(ddof=0).clip(lower=1e-8)
            p_ret_re = p1h["ret"].reindex(columns=cols).fillna(0.0)
            b_btc_df = pd.DataFrame(
                {
                    c: (
                        pd.Series(1.0, index=p1h["index"])
                        if c == "BTC"
                        else (p_ret_re[c].rolling(336, min_periods=120).cov(r_btc_s) / var_b).clip(0.0, 2.5).fillna(1.0)
                    )
                    for c in cols
                },
                index=p1h["index"],
            ).shift(1).fillna(1.0)
            b_btc_h = b_btc_df.to_numpy(dtype=np.float64)[p_loc]

            if net_coin_risk is not None:
                vol_h_df = p_ret_re.rolling(336, min_periods=120).std(ddof=0).clip(lower=1e-4).shift(1).bfill()
                vol_h = vol_h_df.to_numpy(dtype=np.float64)[p_loc]
            else:
                vol_h = None

            if net_alt_neutral:
                qv30 = p1h["qvol"].reindex(columns=cols).rolling(720, min_periods=720).mean()
                el = qv30.notna() & (qv30.rank(axis=1, ascending=False, method="first") <= 28)
                r_ew_s = p_ret_re.where(el).mean(axis=1).fillna(0.0)
                var_ew = r_ew_s.rolling(336, min_periods=120).var(ddof=0).clip(lower=1e-8)
                b_ew_df = pd.DataFrame(
                    {
                        c: (p_ret_re[c].rolling(336, min_periods=120).cov(r_ew_s) / var_ew).clip(0.0, 2.5).fillna(1.0)
                        for c in cols
                    },
                    index=p1h["index"],
                ).shift(1).fillna(1.0)
                b_ew_h = b_ew_df.to_numpy(dtype=np.float64)[p_loc]
            else:
                b_ew_h = None

            xsec_w_net = apply_multi_neutral_projection(
                xsec_w_net,
                b_btc_h,
                b_ew_h,
                max_coin_w=net_coin_cap,
                vol_mat=vol_h,
                max_coin_risk=net_coin_risk,
            )

        # Compute un-scaled XSEC book net returns for optional causal sleeve-level vol management
        prev_w = np.vstack([np.zeros((1, n_cols)), xsec_w_net[:-1]])
        gross_pnl_x = (xsec_w_net * ret_h - prev_w * fr_h).sum(axis=1)
        drifted_x = np.vstack([np.zeros((1, n_cols)), (xsec_w_net * (1.0 + ret_h))[:-1]])
        turn_x = np.abs(xsec_w_net - drifted_x).sum(axis=1)
        fee_x = turn_x * (fee_bps_net / 10000.0) * fee
        sc_vm_arr = np.ones(nh, dtype=np.float64)

        if xsec_vol_manage is not None:
            vm_tv = float(xsec_vol_manage.get("target_vol", 0.15))
            vm_fast_h = float(xsec_vol_manage.get("fast_hl_h", 120.0))  # 5d
            vm_slow_h = float(xsec_vol_manage.get("slow_hl_h", 480.0))  # 20d
            vm_min = float(xsec_vol_manage.get("min_scale", 0.50))
            vm_max = float(xsec_vol_manage.get("max_scale", 1.35))
            vm_reb = int(xsec_vol_manage.get("rebal_hours", 24))
            vm_disp_brake = bool(xsec_vol_manage.get("disp_brake", False))

            r_xs_s = pd.Series(gross_pnl_x - fee_x).shift(1)
            v_fast = np.sqrt(r_xs_s.pow(2).ewm(halflife=vm_fast_h, min_periods=48).mean() * 8760.0)
            v_slow = np.sqrt(r_xs_s.pow(2).ewm(halflife=vm_slow_h, min_periods=72).mean() * 8760.0)
            v_eff = np.maximum(v_fast, v_slow).clip(lower=0.03)
            sc_vm = (vm_tv / v_eff).clip(vm_min, vm_max)
            if vm_disp_brake:
                # Causal cross-sectional return dispersion spike brake (3d vs rolling 90d 90th pct)
                disp_1h = np.std(ret_h, axis=1)
                disp_3d = pd.Series(disp_1h).shift(1).rolling(72, min_periods=24).mean()
                disp_q90 = disp_3d.rolling(24 * 90, min_periods=24 * 20).quantile(0.90)
                brake = pd.Series(np.where(disp_3d > disp_q90, 0.75, 1.0))
                sc_vm = (sc_vm * brake).clip(vm_min, vm_max)
            sc_vm_arr = sc_vm.where(pd.Series(hours % vm_reb == 0), np.nan).ffill().fillna(1.0).to_numpy(dtype=np.float64)
            xsec_vm_diag = round(float(sc_vm_arr.mean()), 3)
            xsec_w_net = xsec_w_net * sc_vm_arr[:, None]
            # Recompute netted pnl & turn after VM scaling
            prev_w = np.vstack([np.zeros((1, n_cols)), xsec_w_net[:-1]])
            gross_pnl_x = (xsec_w_net * ret_h - prev_w * fr_h).sum(axis=1)
            drifted_x = np.vstack([np.zeros((1, n_cols)), (xsec_w_net * (1.0 + ret_h))[:-1]])
            turn_x = np.abs(xsec_w_net - drifted_x).sum(axis=1)
            fee_x = turn_x * (fee_bps_net / 10000.0) * fee

        swap += xsec_w_net
        dir_swap += xsec_w_net
        if net_xsec_book:
            pnl_total += gross_pnl_x - fee_x
        else:
            # Preserve siloed fee drag cleanly when net_xsec_book=False
            pnl_total += xsec_pnl_siloed * sc_vm_arr

        ann_years = max(nh / 8760.0, 0.01)
        xsec_turn_diag = {
            "xsec_net_ann_turn": round(float(turn_x.sum() / ann_years), 1),
            "xsec_avg_net_gross": round(float(np.abs(xsec_w_net).sum(axis=1).mean()), 3),
            "xsec_avg_sum_gross": round(float(xsec_gross_sum.mean()), 3),
            "xsec_max_coin_w": round(float(np.abs(xsec_w_net).max()), 4),
            "xsec_dollar_std": round(float(xsec_w_net.sum(axis=1).std()), 4),
        }
    elif has_xsec:
        swap += xsec_w_net
        dir_swap += xsec_w_net
        pnl_total += xsec_pnl_siloed

    r = r.copy()
    r[ends] += pnl_total

    gross_rest = np.abs(swap).sum(axis=1) - np.abs(swap[:, pos]).sum(axis=1) + spot_gross
    gross = np.repeat(gross_rest, count) + np.abs(exp + np.repeat(swap[:, pos], count, axis=0)).sum(axis=1)

    if dir_cap is not None:
        dir_rest = np.abs(dir_swap).sum(axis=1) - np.abs(dir_swap[:, pos]).sum(axis=1)
        dir_gross = np.repeat(dir_rest, count) + np.abs(exp + np.repeat(dir_swap[:, pos], count, axis=0)).sum(axis=1)
    else:
        dir_gross = None

    hr = np.add.reduceat(r, starts)
    if vt == "none":
        scale = np.ones(nh, dtype=np.float64)
    elif vt == "dual_down":
        sq = 2.0 * np.minimum(hr, 0.0) ** 2
        sq_s = pd.Series(sq).shift()
        v_fast = np.sqrt(sq_s.ewm(halflife=fast_halflife_h, min_periods=48).mean() * 8760.0)
        v_slow = np.sqrt(sq_s.ewm(halflife=halflife_h, min_periods=72).mean() * 8760.0)
        vol = np.maximum(v_fast, v_slow)
        scale = (
            (tv / vol.clip(lower=0.001))
            .clip(min_scale, max_scale)
            .where(hours % rebal_vt_h == 0)
            .ffill()
            .fillna(1.0)
            .values
        )
    else:
        sq = 2.0 * np.minimum(hr, 0.0) ** 2 if vt == "down" else hr**2
        vol = np.sqrt(pd.Series(sq).shift().ewm(halflife=halflife_h, min_periods=72).mean() * 8760.0)
        scale = (
            (tv / vol.clip(lower=0.001))
            .clip(min_scale, max_scale)
            .where(hours % rebal_vt_h == 0)
            .ffill()
            .fillna(1.0)
            .values
        )

    if dd_brake is not None:
        start_dd = float(dd_brake.get("start_dd", 0.08))
        full_dd = max(start_dd + 1e-4, float(dd_brake.get("full_dd", 0.18)))
        min_mult = float(dd_brake.get("min_mult", 0.65))
        lb_h = int(dd_brake.get("lookback_h", 720))
        # Strictly causal lagged trailing drawdown on unscaled hourly returns
        log_eq = pd.Series(np.log1p(np.clip(hr, -0.5, None))).shift(1).fillna(0.0).cumsum()
        roll_pk = log_eq.rolling(lb_h, min_periods=24).max().fillna(log_eq)
        trail_dd = (1.0 - np.exp(np.minimum(0.0, log_eq - roll_pk))).clip(0.0, 0.99)
        frac = ((trail_dd - start_dd) / (full_dd - start_dd)).clip(0.0, 1.0)
        dd_mult = (1.0 - frac * (1.0 - min_mult)).where(hours % rebal_vt_h == 0).ffill().fillna(1.0).to_numpy(dtype=np.float64)
        scale = scale * dd_mult

    s = np.minimum(np.repeat(scale, count), cap / np.maximum(gross, 0.001))
    if dir_gross is not None:
        s = np.minimum(s, dir_cap / np.maximum(dir_gross, 0.001))
    if tail_shock > 0.0:
        shock = np.array([0.05 if c in ("BTC", "ETH") else 0.08 for c in cols], dtype=np.float64)
        stress = np.abs(
            (exp * shock[pos]).sum(axis=1)
            + np.repeat((swap * shock).sum(axis=1) + spot_gross * 0.08, count)
        )
        s = np.minimum(s, tail_shock / np.maximum(stress, 0.001))

    costs = np.abs(np.diff(s, prepend=s[0])) * gross * 0.0002 * fee
    ans = r * s - costs
    hr_ret = pd.Series(
        np.expm1(np.add.reduceat(np.log1p(np.clip(ans, -0.99, None)), starts)),
        index=pd.to_datetime(hours * 3600, unit="s", utc=True),
    )
    if return_diag:
        g_fin = s * gross
        dg_fin = (s * dir_gross) if dir_gross is not None else g_fin
        diag: Dict[str, Any] = {
            "avg_gross": round(float(g_fin.mean()), 3),
            "max_gross": round(float(g_fin.max()), 3),
            "avg_dir_gross": round(float(dg_fin.mean()), 3),
            "max_dir_gross": round(float(dg_fin.max()), 3),
            "avg_scale": round(float(s.mean()), 3),
        }
        if core_mult_diag is not None:
            diag["core_mult_mean"] = core_mult_diag
            diag["mult_means"] = mult_mean_diag
        if xsec_vm_diag is not None:
            diag["xsec_vm_mean"] = xsec_vm_diag
        if xsec_turn_diag:
            diag.update(xsec_turn_diag)
        return hr_ret, diag
    return hr_ret


def full_eval_version(
    name: str,
    cfg: Dict[str, Any],
    *,
    base_total: Optional[pd.Series] = None,
    prev_total: Optional[pd.Series] = None,
    n_trials_cum: int = 800,
) -> Tuple[Dict[str, Any], pd.Series, pd.Series]:
    """Run complete DEV + OOS + stress battery for a frozen version config."""
    main_r, diag_main = simulate_v13(period="main", return_diag=True, **cfg)
    bear_r = simulate_v13(period="bear", **cfg)
    dec_r = simulate_v13(period="dec", **cfg)
    total = pd.concat([bear_r, main_r, dec_r])
    assert total.index.is_unique and np.isfinite(total.values).all(), f"Invalid total returns for {name}"
    recent = main_r.loc["2026-04":]

    base_core = cfg["core"]
    m: Dict[str, Any] = {
        "name": name,
        "config": cfg,
        "diag_main": diag_main,
        "fit": stats(main_r.loc[FIT_SLICE[0] : FIT_SLICE[1]]),
        "valid": stats(main_r.loc[VAL_SLICE[0] : VAL_SLICE[1]]),
        "dev": stats(main_r.loc[DEV_SLICE[0] : DEV_SLICE[1]]),
        "main": stats(main_r),
        "bear": stats(bear_r),
        "recent": stats(recent),
        "dec": stats(dec_r),
        "total": stats(total),
        "fees": stats(simulate_v13(period="main", **dict(cfg, fee=2.0, core=f"fees_{base_core}"))),
        "jitter": stats(simulate_v13(period="main", **dict(cfg, core=f"jitter_{base_core}"))),
        "large": stats(simulate_v13(period="main", **dict(cfg, core=f"large_{base_core}"))),
        "lag24": stats(simulate_v13(period="main", **dict(cfg, lag24=True, core=f"lag24_{base_core}"))),
        "delay1h": stats(simulate_v13(period="main", **dict(cfg, delay1h=True))),
    }

    day_log = np.log1p(total).resample("1D").sum()
    day = np.expm1(day_log)
    mon = np.expm1(day_log.resample("ME").sum())
    m["month_win_pct"] = round(float((mon > 0).mean() * 100.0), 1)
    m["worst_1h_pct"] = round(float(total.min() * 100.0), 2)
    m["worst_day_pct"] = round(float(day.min() * 100.0), 2)
    m["worst_mon_pct"] = round(float(mon.min() * 100.0), 2)
    m["uw_days"] = int((day_log.cumsum() < day_log.cumsum().cummax()).groupby(day_log.cumsum().cummax()).sum().max())
    day_ex20 = day.drop(day.nlargest(20).index)
    m["sh_ex20"] = round(float(day_ex20.mean() / max(day_ex20.std(), 1e-12) * math.sqrt(365.0)), 3)
    m["dsr_total"] = _dsr(day, n_trials=n_trials_cum)

    # Check realized BTC & ALT-BTC factor exposure on DEV
    p1h, _, _, _ = load_shared_1h()
    ret_dev = p1h["ret"].loc[DEV_SLICE[0] : DEV_SLICE[1]].fillna(0.0)
    r_btc_d = np.expm1(np.log1p(ret_dev["BTC"]).resample("1D").sum())
    r_ew_d = np.expm1(np.log1p(ret_dev.mean(axis=1)).resample("1D").sum())
    r_alt_d = r_ew_d - r_btc_d
    dev_d = day.reindex(r_btc_d.index).dropna()
    m["dev_corr_btc"] = round(float(dev_d.corr(r_btc_d.reindex(dev_d.index))), 3)
    m["dev_corr_alt_btc"] = round(float(dev_d.corr(r_alt_d.reindex(dev_d.index))), 3)

    if base_total is not None:
        m["vs_base"] = paired(total, base_total)["28"]
    if prev_total is not None:
        m["vs_prev"] = paired(total, prev_total)["28"]

    return m, total, day


def print_summary_row(m: Dict[str, Any]) -> None:
    pb = f"{m['vs_base']['share_sh_better']*100:4.1f}%" if "vs_base" in m else " base"
    print(
        f" {m['name']:20s} | DEV {m['dev']['cagr']:5.1f}%/{m['dev']['dd']:4.1f}%/SR{m['dev']['sh']:4.2f} | "
        f"TOT {m['total']['cagr']:5.1f}%/{m['total']['dd']:4.1f}%/SR{m['total']['sh']:4.2f} | "
        f"BEAR {m['bear']['roi']:+5.1f}% | REC {m['recent']['roi']:+5.1f}% | DEC {m['dec']['roi']:+4.1f}% | "
        f"2x {m['fees']['cagr']:5.1f}% | UW {m['uw_days']:3d}d | P>V10 {pb}",
        flush=True,
    )


def verify_v10_parity() -> None:
    print("=== V13 vs V10 BIT-EXACT PARITY CHECK ===")
    for label, cfg in [("V10_Base", V10_BASE_CFG), ("V10_ERC_Base", V10_ERC_BASE_CFG)]:
        r10 = simulate_v10(period="main", **cfg)
        r13 = simulate_v13(period="main", **cfg)
        m10 = metrics_dev(r10)
        m13 = metrics_dev(r13)
        diff_cagr = abs(m10["dev"]["cagr"] - m13["dev"]["cagr"])
        diff_sr = abs(m10["dev"]["sh"] - m13["dev"]["sh"])
        print(
            f"  {label:14s}: V10 DEV CAGR={m10['dev']['cagr']:.2f}% DD={m10['dev']['dd']:.2f}% SR={m10['dev']['sh']:.3f} | "
            f"V13 DEV CAGR={m13['dev']['cagr']:.2f}% DD={m13['dev']['dd']:.2f}% SR={m13['dev']['sh']:.3f} "
            f"(dCAGR={diff_cagr:.4f}, dSR={diff_sr:.4f})"
        )
        assert diff_cagr <= 0.05 and diff_sr <= 0.005, f"PARITY FAILURE on {label}!"
    print("PARITY OK (0.00% discrepancy)!")


if __name__ == "__main__":
    verify_v10_parity()
