"""Round 3 Step 1: De-concentrated (max_coin_w=0.06) market-neutral sleeves + split-universe check.

Strict DEV-only evaluation (FIT 2023-07..2025-06 | VAL 2025-07-15..2026-03).
Includes:
  - Single-coin weight cap (`max_coin_w = 0.06`) with dual Dollar+BTC-Beta projection
  - Automated causality truncation checks (`cut_pos = 25000`)
  - Split-universe validation (`Core 11` vs `Non-Core 24` blind coins)
  - `_lag24` and `_delay1h` stress sleeves for Step 3 auditing
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common_v8 import (  # noqa: E402
    CORE_11,
    D8,
    DEV_SLICE,
    O8,
    load_overlay,
    load_shared_1h,
    save_sleeve_v8,
    verify_causality,
)
from engines_v4 import _zscore_rows  # noqa: E402
from r1_sleeves import _base_features, _extract_adr  # noqa: E402


def _cap_and_dual_project(raw: np.ndarray, beta_row: np.ndarray, max_coin_w: float = 0.06, gross_lev: float = 1.0, n_iter: int = 3) -> np.ndarray:
    """Iteratively clip single-coin |w| <= max_coin_w and project onto dollar-neutral & BTC-beta-neutral."""
    mask = np.abs(raw) > 1e-12
    n_act = int(mask.sum())
    if n_act <= 2:
        return raw
    u = raw[mask].astype(np.float64).copy()
    b = beta_row[mask].astype(np.float64)
    b = np.where(np.isfinite(b), b, 1.0)
    b_c = b - b.mean()
    denom = float(b_c @ b_c)
    # Effective cap cannot be smaller than gross_lev / n_act
    eff_cap = max(max_coin_w, gross_lev / max(n_act, 1) * 1.05)

    for _ in range(n_iter):
        u = u - u.mean()
        if denom > 1e-12:
            u = u - b_c * (float(b_c @ u) / denom)
        ng = float(np.abs(u).sum())
        if ng <= 1e-12:
            return np.zeros_like(raw)
        u = u * (gross_lev / ng)
        u = np.clip(u, -eff_cap, eff_cap)
    # Final re-center & scale without blowing cap
    u = u - u.mean()
    ng = float(np.abs(u).sum())
    if ng > 1e-12:
        u = u * min(gross_lev / ng, eff_cap / max(float(np.max(np.abs(u))), 1e-12))
    out = np.zeros_like(raw, dtype=np.float64)
    out[mask] = u
    return out


def _xsec_capped_tranches(
    score_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    beta_df: pd.DataFrame,
    elig_df: pd.DataFrame,
    *,
    rebal_hours: int = 24,
    phases: Sequence[int] = (0, 6, 12, 18),
    top_n: int = 10,
    max_coin_w: float = 0.06,
    deadband: float = 0.25,
    gross_lev: float = 1.0,
) -> pd.DataFrame:
    ix = score_df.index
    cols = list(score_df.columns)
    n_t, n_c = len(ix), len(cols)
    sc_v = score_df.to_numpy(dtype=np.float64)
    vol_v = vol_df.to_numpy(dtype=np.float64)
    beta_v = beta_df.to_numpy(dtype=np.float64)
    elig_v = elig_df.to_numpy(dtype=bool)
    hrs = ((ix - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(hours=1)).to_numpy(dtype=np.int64)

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
                    raw = _cap_and_dual_project(raw, beta_v[t], max_coin_w=max_coin_w, gross_lev=gross_lev)
                    same = (raw * cur) > 0
                    keep = same & (np.abs(raw - cur) < deadband * np.maximum(np.abs(cur), 1e-6))
                    cur = np.where(keep, cur, raw)
            w_ph[t] = cur
        w_acc += w_ph / float(len(phases))

    # Strictly causal shift(1): decided at close of t-1, held during [t, t+1)
    return pd.DataFrame(w_acc, index=ix, columns=cols).shift(1).fillna(0.0)


def _restrict_elig(elig: pd.DataFrame, keep_coins: Optional[Sequence[str]]) -> pd.DataFrame:
    if keep_coins is None:
        return elig
    keep_set = set(keep_coins)
    out = elig.copy()
    for c in out.columns:
        if c not in keep_set:
            out[c] = False
    return out


# ---------- Round 3 Builders ----------

def build_xsec_struct_v8(panel, spot, oc, *, keep_coins: Optional[Sequence[str]] = None) -> pd.DataFrame:
    f = _base_features(panel, max_univ=28)
    elig = _restrict_elig(f["elig"], keep_coins)
    eps, esd_336, fr, pr, beta, qv, ret = f["eps"], f["esd_336"], f["fr"], f["pr"], f["beta"], f["qv"], f["ret"]
    adr = _extract_adr(oc, f["ix"], f["cols"])
    down_vol = np.sqrt(eps.clip(upper=0.0).pow(2).rolling(336, min_periods=120).mean()).clip(lower=1e-5)
    amihud = (ret.abs() / qv.replace(0.0, np.nan)).rolling(168, min_periods=72).mean().replace(0.0, np.nan)
    facs = {
        "mom_240": (1.0, eps.rolling(240, min_periods=120).sum() / (esd_336 * np.sqrt(240.0))),
        "bab": (0.8, -beta),
        "neg_skew_168": (0.6, -eps.rolling(168, min_periods=72).skew()),
        "low_downvol": (0.8, -np.log(down_vol)),
        "low_amihud_liq": (0.8, -np.log(amihud)),
        "basis_168": (0.8, -pr.rolling(168, min_periods=72).mean() * 1e4),
        "fund_168": (0.8, -fr.rolling(168, min_periods=72).mean() * 1e4),
        "adr_act": (0.8, adr),
    }
    w_tot = sum(w for w, _ in facs.values())
    sc = pd.DataFrame(0.0, index=f["ix"], columns=f["cols"])
    for wt, raw in facs.values():
        sc = sc + _zscore_rows(raw.where(elig)).fillna(0.0) * (wt / w_tot)
    top_n = 5 if (keep_coins is not None and len(keep_coins) <= 12) else 10
    cap_w = 0.14 if (keep_coins is not None and len(keep_coins) <= 12) else 0.06
    return _xsec_capped_tranches(sc.where(elig), f["vol_14d"], beta, elig, rebal_hours=48, phases=(0, 12, 24, 36), top_n=top_n, max_coin_w=cap_w, deadband=0.22)


def build_xsec_cont_7f_wide(panel, spot, oc, *, keep_coins: Optional[Sequence[str]] = None) -> pd.DataFrame:
    f = _base_features(panel, max_univ=28)
    elig = _restrict_elig(f["elig"], keep_coins)
    eps, esd_120, esd_336, fr, pr, beta = f["eps"], f["esd_120"], f["esd_336"], f["fr"], f["pr"], f["beta"]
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
    top_n = 5 if (keep_coins is not None and len(keep_coins) <= 12) else 10
    cap_w = 0.14 if (keep_coins is not None and len(keep_coins) <= 12) else 0.06
    return _xsec_capped_tranches(sc.where(elig), f["vol_14d"], beta, elig, rebal_hours=24, phases=(0, 6, 12, 18), top_n=top_n, max_coin_w=cap_w, deadband=0.25)


def build_bidir_perp_carry_v8(panel, spot, oc, *, keep_coins: Optional[Sequence[str]] = None) -> pd.DataFrame:
    f = _base_features(panel, max_univ=28)
    elig = _restrict_elig(f["elig"], keep_coins)
    fr, pr, beta = f["fr"], f["pr"], f["beta"]
    facs = {
        "fund_24": (0.20, -fr.rolling(24, min_periods=12).mean() * 1e4),
        "fund_72": (0.30, -fr.rolling(72, min_periods=24).mean() * 1e4),
        "fund_720": (0.15, -fr.rolling(720, min_periods=240).mean() * 1e4),
        "basis_24": (0.15, -pr.rolling(24, min_periods=12).mean() * 1e4),
        "basis_168": (0.20, -pr.rolling(168, min_periods=72).mean() * 1e4),
    }
    sc = pd.DataFrame(0.0, index=f["ix"], columns=f["cols"])
    for wt, raw in facs.values():
        sc = sc + _zscore_rows(raw.where(elig)).fillna(0.0) * wt
    top_n = 5 if (keep_coins is not None and len(keep_coins) <= 12) else 10
    cap_w = 0.14 if (keep_coins is not None and len(keep_coins) <= 12) else 0.06
    return _xsec_capped_tranches(sc.where(elig), f["vol_14d"], beta, elig, rebal_hours=24, phases=(0, 6, 12, 18), top_n=top_n, max_coin_w=cap_w, deadband=0.25)


def main():
    t0 = time.time()
    panel, spot, oc, oc_lag = load_shared_1h()
    non_core = [c for c in panel["close"].columns if c not in CORE_11]
    print(f"Loaded 1H panels in {time.time()-t0:.2f}s | Core={len(CORE_11)}, NonCore={len(non_core)}", flush=True)

    builders: Sequence[Tuple[str, Callable]] = [
        ("xsec_struct_v8", build_xsec_struct_v8),
        ("xsec_cont_7f_wide", build_xsec_cont_7f_wide),
        ("bidir_perp_carry_v8", build_bidir_perp_carry_v8),
    ]

    print("\n=== CAUSALITY TRUNCATION CHECKS (cut_pos=25000) ===", flush=True)
    for nm, fn in builders:
        verify_causality(nm, fn, panel, spot, oc, cut_pos=25000)
        print(f"  PASS causality: {nm}", flush=True)

    print("\n=== ROUND 3 DE-CONCENTRATED SLEEVES (DEV ONLY: max_coin_w=0.06) ===", flush=True)
    print(f"{'Sleeve':22s} | {'FIT SR':>6s} | {'VAL SR':>6s} | {'DEV SR':>6s} | {'CAGR%':>7s} | {'DD%':>5s} | {'2xSR':>6s} | {'TO/y':>5s} | {'maxW':>5s} | {'230713':>7s}")
    print("-" * 102, flush=True)

    out: Dict[str, Any] = {}
    for nm, fn in builders:
        w = fn(panel, spot, oc)
        m = save_sleeve_v8(nm, w, panel, spot, fee_bps=3.0, is_carry=False)
        # Also save _lag24 & _delay1h stress sleeves
        w_lag = fn(panel, spot, oc_lag)
        save_sleeve_v8(f"{nm}_lag24", w_lag, panel, spot, fee_bps=3.0, is_carry=False)
        w_d1 = w.shift(1).fillna(0.0)
        save_sleeve_v8(f"{nm}_delay1h", w_d1, panel, spot, fee_bps=3.0, is_carry=False)

        a = load_overlay(nm)
        rs = pd.Series(a["gross"] - a["fee"], index=pd.to_datetime(a["idx"], unit="s", utc=True))
        d_xrp = np.expm1(np.log1p(rs.clip(lower=-0.5)).resample("1D").sum()).loc["2023-07-10":"2023-07-20"].min() * 100.0
        max_w = float(np.max(np.abs(w.to_numpy())))
        m["max_coin_w"] = round(max_w, 4)
        m["xrp_shock_day_pct"] = round(float(d_xrp), 2)
        out[nm] = m
        print(
            f" {nm:21s} | {m['fit']['sh']:+6.3f} | {m['valid']['sh']:+6.3f} | {m['dev']['sh']:+6.3f} | "
            f"{m['dev']['cagr']:+6.1f}% | {m['dev']['dd']:5.1f} | {m['dev_2x_sh']:+6.3f} | "
            f"{m['ann_turn']:5.0f} | {max_w:5.3f} | {d_xrp:+6.2f}%",
            flush=True,
        )

    # Split-universe blind verification on DEV (Core 11 vs Non-Core 24 coins)
    print("\n=== SPLIT-UNIVERSE CHECK ON DEV (Core 11 vs Non-Core 24) ===", flush=True)
    split_res: Dict[str, Any] = {}
    for nm, fn in builders:
        split_res[nm] = {}
        for lbl, coins in (("core_11", list(CORE_11)), ("noncore_24", non_core)):
            w_sub = fn(panel, spot, oc, keep_coins=coins)
            m_sub = save_sleeve_v8(f"_tmp_{nm}_{lbl}", w_sub, panel, spot, fee_bps=3.0, is_carry=False)
            split_res[nm][lbl] = {"fit_sh": m_sub["fit"]["sh"], "val_sh": m_sub["valid"]["sh"], "dev_sh": m_sub["dev"]["sh"], "dev_cagr": m_sub["dev"]["cagr"]}
            # remove tmp file
            tmp_f = O8 / f"_tmp_{nm}_{lbl}.npz"
            if tmp_f.exists():
                tmp_f.unlink()
            print(
                f"  {nm:21s} [{lbl:10s}]: FIT SR={m_sub['fit']['sh']:+5.2f} | VAL SR={m_sub['valid']['sh']:+5.2f} | "
                f"DEV SR={m_sub['dev']['sh']:+5.2f} | CAGR={m_sub['dev']['cagr']:+6.1f}%",
                flush=True,
            )

    (D8 / "r3_sleeves_dev.json").write_text(json.dumps({"sleeves": out, "split_universe": split_res}, indent=2))
    print(f"\nSaved {D8 / 'r3_sleeves_dev.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
