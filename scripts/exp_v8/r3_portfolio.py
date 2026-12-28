"""Round 3 Step 2: 2-Book Institutional Architecture + Cold-Start Vol Prior + Idle-Core Neutral Boost.

Evaluates strictly on DEV (FIT 2023-07..2025-06 | VAL 2025-07-15..2026-03), runs LOO ablation
and ±20% parameter plateau check, then FREEZES 9 candidates (including v7_base and R2 v8_mixB_35x)
to `scripts/exp_v8/frozen_r3.json` BEFORE any held-out OOS audit runs!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common_v8 import (  # noqa: E402
    CARRY_SLEEVE_NAMES,
    D7,
    D8,
    O8,
    load_engine,
    load_overlay,
    metrics_dev,
    simulate_v8,
)


def simulate_v8_2book(
    period: str = "main",
    core: str = "oc_cex_veto",
    cw: float = 1.0,
    neutral_sleeves: Optional[Dict[str, float]] = None,
    neutral_mult: float = 1.0,
    use_2book_rp: bool = True,
    rp_hl_days: float = 45.0,
    rp_clip: tuple[float, float] = (0.65, 1.35),
    idle_boost: float = 1.0,
    vt: str = "down",
    tv: float = 0.34,
    min_scale: float = 0.45,
    max_scale: float = 1.20,
    halflife_h: float = 480.0,
    prior_h: float = 168.0,
    rebal_vt_h: int = 4,
    cap: float = 3.5,
    dir_cap: Optional[float] = None,
    tail_shock: float = 0.0,
    fee: float = 1.0,
    lag24: bool = False,
    delay1h: bool = False,
    return_diag: bool = False,
):
    """Strictly causal 2-Book (CORE_BOOK vs NEUTRAL_BOOK) portfolio simulator.

    Key upgrades over flat V7/R2:
      1. Cold-start EWMA variance shrinkage toward tv^2 with `prior_h` pseudo-hours
         (eliminates Day-1 leverage overshoot on 2023-07-02!).
      2. Hierarchical 2-Book Risk Parity balancing CORE_BOOK (5m directional swing)
         against NEUTRAL_BOOK (composite de-concentrated XSEC + Perp-Perp Carry + Spot Carry).
      3. Optional Idle-Core Opportunistic Boost: gently scales NEUTRAL_BOOK when
         CORE_BOOK is flat (core_gross < 0.05), paying full 3 bps scaling turnover fee.
    """
    if neutral_sleeves is None:
        neutral_sleeves = {"xsec_struct_v8": 0.60, "xsec_cont_7f_wide": 0.45, "bidir_perp_carry_v8": 0.30, "carry": 0.50}

    d = load_engine(period, core)
    syms = list(d["syms"])
    n5 = len(d["idx"])
    r_core5 = d["ret"].astype(np.float64) * cw
    exp_core5 = d["w"].astype(np.float64) * cw
    idx = d["idx"]

    new = idx // 3600
    starts = np.r_[0, np.flatnonzero(np.diff(new)) + 1]
    ends = np.r_[starts[1:] - 1, n5 - 1]
    hours = new[starts]
    count = ends - starts + 1
    nh = len(hours)

    ref = load_overlay("aqr")
    cols = list(ref["syms"])
    n_cols = len(cols)
    pos = [cols.index(s.split("-")[0]) for s in syms]

    # Build composite NEUTRAL_BOOK on hourly grid
    n_swap = np.zeros((nh, n_cols), dtype=np.float64)
    n_dir_swap = np.zeros((nh, n_cols), dtype=np.float64)
    n_spot = np.zeros(nh, dtype=np.float64)
    n_pnl = np.zeros(nh, dtype=np.float64)
    n_fee_base = np.zeros(nh, dtype=np.float64)

    for nm, base_sz in neutral_sleeves.items():
        size = float(base_sz) * float(neutral_mult)
        if abs(size) <= 1e-12:
            continue
        ov_nm = nm
        if delay1h and (O8 / f"{nm}_delay1h.npz").exists():
            ov_nm = f"{nm}_delay1h"
        elif lag24 and ((O8 / f"{nm}_lag24.npz").exists() or (D7 / "overlays" / f"{nm}_lag24.npz").exists()):
            ov_nm = f"{nm}_lag24"
        a = load_overlay(ov_nm)
        loc = np.searchsorted(a["idx"], hours * 3600)
        assert np.all(a["idx"][loc] == hours * 3600), f"Alignment mismatch for {ov_nm}"
        w_nm = a["w"][loc].astype(np.float64) * size
        if nm in CARRY_SLEEVE_NAMES:
            n_spot += np.abs(w_nm).sum(axis=1)
            n_swap -= w_nm
        else:
            n_swap += w_nm
            n_dir_swap += w_nm
        n_pnl += size * (a["gross"][loc] - fee * a["fee"][loc])
        n_fee_base += size * a["fee"][loc]

    r_core_h = np.add.reduceat(r_core5, starts)
    core_gross_h = np.abs(exp_core5).sum(axis=1)[starts]

    # Causal 2-Book Inverse Downside-Vol Risk Parity (updated 1x/day at 00 UTC)
    m_core = np.ones(nh, dtype=np.float64)
    m_neut = np.ones(nh, dtype=np.float64)
    if use_2book_rp:
        hl_rp = max(24.0, rp_hl_days * 24.0)
        dv_c = np.sqrt(2.0 * pd.Series(r_core_h).shift(1).clip(upper=0.0).pow(2).ewm(halflife=hl_rp, min_periods=72).mean() * 8760.0).clip(lower=0.05)
        dv_n = np.sqrt(2.0 * pd.Series(n_pnl).shift(1).clip(upper=0.0).pow(2).ewm(halflife=hl_rp, min_periods=72).mean() * 8760.0).clip(lower=0.05)
        ic = 1.0 / dv_c
        in_ = 1.0 / dv_n
        avg_i = 0.5 * (ic + in_)
        mc_s = (ic / avg_i).clip(rp_clip[0], rp_clip[1]).where(pd.Series(hours % 24 == 0), np.nan).ffill().fillna(1.0)
        mn_s = (in_ / avg_i).clip(rp_clip[0], rp_clip[1]).where(pd.Series(hours % 24 == 0), np.nan).ffill().fillna(1.0)
        m_core = mc_s.to_numpy(dtype=np.float64)
        m_neut = mn_s.to_numpy(dtype=np.float64)

    # Optional Idle-Core opportunistic boost on NEUTRAL_BOOK (causal: uses start-of-hour core_gross < 0.05)
    if idle_boost > 1.0:
        is_idle = pd.Series(core_gross_h < 0.05).shift(1).fillna(False)
        ib_raw = np.where(is_idle.to_numpy(), float(idle_boost), 1.0)
        ib_s = pd.Series(ib_raw).where(pd.Series(hours % 4 == 0), np.nan).ffill().fillna(1.0)
        m_neut = m_neut * ib_s.to_numpy(dtype=np.float64)

    # Extra turnover cost when m_neut changes dynamically (conservative 3 bps * fee)
    n_gross_h = np.abs(n_swap).sum(axis=1) + n_spot
    dm_neut_cost = np.abs(np.diff(m_neut, prepend=m_neut[0])) * n_gross_h * 0.0003 * fee

    # Combine scaled books
    m_core5 = np.repeat(m_core, count)
    r = r_core5 * m_core5
    exp = exp_core5 * m_core5[:, None]
    r[ends] += n_pnl * m_neut - dm_neut_cost

    swap = n_swap * m_neut[:, None]
    dir_swap = n_dir_swap * m_neut[:, None]
    spot_gross = n_spot * m_neut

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
    else:
        sq = 2.0 * np.minimum(hr, 0.0) ** 2 if vt == "down" else hr**2
        ew_var = pd.Series(sq).shift(1).ewm(halflife=halflife_h, min_periods=1).mean().fillna(0.0).to_numpy(dtype=np.float64) * 8760.0
        # Cold-start causal shrinkage toward tv^2 (eliminates Day-1 leverage overshoot!)
        if prior_h > 0.0:
            t_idx = np.arange(nh, dtype=np.float64)
            w_prior = prior_h / (prior_h + t_idx)
            ann_var = w_prior * (tv**2) + (1.0 - w_prior) * ew_var
        else:
            ann_var = np.where(np.arange(nh) >= 72, ew_var, tv**2)
        vol = np.sqrt(np.maximum(ann_var, 1e-6))
        scale = (
            pd.Series(tv / np.maximum(vol, 0.001))
            .clip(min_scale, max_scale)
            .where(pd.Series(hours % rebal_vt_h == 0), np.nan)
            .ffill()
            .fillna(1.0)
            .to_numpy(dtype=np.float64)
        )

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
        diag = {
            "avg_gross": round(float(g_fin.mean()), 3),
            "max_gross": round(float(g_fin.max()), 3),
            "avg_dir_gross": round(float(dg_fin.mean()), 3),
            "max_dir_gross": round(float(dg_fin.max()), 3),
            "avg_m_core": round(float(m_core.mean()), 3),
            "avg_m_neut": round(float(m_neut.mean()), 3),
        }
        return hr_ret, diag
    return hr_ret


def _eval_entry(entry: Dict[str, Any], fee: float = 1.0, return_diag: bool = False):
    kind = entry["kind"]
    cfg = dict(entry["cfg"])
    if kind == "v8":
        return simulate_v8(period="main", fee=fee, return_diag=return_diag, **cfg)
    return simulate_v8_2book(period="main", fee=fee, return_diag=return_diag, **cfg)


def main():
    NEUT_BOOK_V83 = {
        "xsec_struct_v8": 0.60,
        "xsec_cont_7f_wide": 0.45,
        "bidir_perp_carry_v8": 0.30,
        "carry": 0.50,
    }
    NEUT_BOOK_SAFE = {
        "xsec_struct_v8": 0.45,
        "xsec_cont_7f_wide": 0.35,
        "bidir_perp_carry_v8": 0.25,
        "carry": 0.50,
    }
    # Hybrid with V7's ADR blend for comparison
    NEUT_BOOK_HYB = {
        "xsec_struct_v8": 0.45,
        "xsec_adr_blend": 0.35,
        "bidir_perp_carry_v8": 0.25,
        "carry": 0.50,
    }

    CANDS: Dict[str, Dict[str, Any]] = {
        "v7_base": dict(kind="v8", cfg=dict(core="oc_cex_veto", cw=1.0, sleeves={"xsec_adr_blend": 0.65, "carry": 0.50}, vt="down", tv=0.32, min_scale=0.45, max_scale=1.0, cap=3.5)),
        "v8_mixB_35x": dict(kind="v8", cfg=dict(core="oc_cex_veto", cw=1.0, sleeves={"xsec_adr_blend": 0.40, "xsec_struct_slow": 0.40, "bidir_perp_carry": 0.30, "carry": 0.50}, vt="down", tv=0.32, min_scale=0.45, max_scale=1.0, cap=3.5)),
        "v83_lowdd_30x": dict(kind="2book", cfg=dict(core="oc_cex_veto", cw=0.85, neutral_sleeves=NEUT_BOOK_SAFE, use_2book_rp=True, tv=0.28, min_scale=0.45, max_scale=1.0, cap=3.0, prior_h=168.0)),
        "v83_safe_35x": dict(kind="2book", cfg=dict(core="oc_cex_veto", cw=1.0, neutral_sleeves=NEUT_BOOK_SAFE, use_2book_rp=False, tv=0.32, min_scale=0.45, max_scale=1.0, cap=3.5, prior_h=168.0)),
        "v83_hyb_35x": dict(kind="2book", cfg=dict(core="oc_cex_veto", cw=1.0, neutral_sleeves=NEUT_BOOK_HYB, use_2book_rp=False, tv=0.32, min_scale=0.45, max_scale=1.0, cap=3.5, prior_h=168.0)),
        "v83_2book_rp_35x": dict(kind="2book", cfg=dict(core="oc_cex_veto", cw=1.0, neutral_sleeves=NEUT_BOOK_V83, use_2book_rp=True, tv=0.34, min_scale=0.45, max_scale=1.20, cap=3.5, prior_h=168.0)),
        "v83_idle_35x": dict(kind="2book", cfg=dict(core="oc_cex_veto", cw=1.0, neutral_sleeves=NEUT_BOOK_V83, use_2book_rp=True, idle_boost=1.30, tv=0.36, min_scale=0.45, max_scale=1.25, cap=3.5, prior_h=168.0)),
        "v83_bal_50x": dict(kind="2book", cfg=dict(core="oc_cex_veto", cw=1.15, neutral_sleeves=NEUT_BOOK_V83, neutral_mult=1.25, use_2book_rp=True, tv=0.45, min_scale=0.45, max_scale=1.45, cap=5.0, dir_cap=3.0, tail_shock=0.14, prior_h=168.0)),
        "v83_high_65x": dict(kind="2book", cfg=dict(core="oc_cex_veto", cw=1.55, neutral_sleeves=NEUT_BOOK_V83, neutral_mult=1.60, use_2book_rp=True, tv=0.58, min_scale=0.45, max_scale=1.65, cap=6.5, dir_cap=4.0, tail_shock=0.18, prior_h=168.0)),
        "v83_target1000_80x": dict(kind="2book", cfg=dict(core="oc_cex_veto", cw=1.95, neutral_sleeves=NEUT_BOOK_V83, neutral_mult=2.00, use_2book_rp=True, tv=0.72, min_scale=0.45, max_scale=1.80, cap=8.0, dir_cap=5.0, tail_shock=0.22, prior_h=168.0)),
    }

    print("=== ROUND 3: 2-BOOK INSTITUTIONAL ARCHITECTURE (DEV ONLY) ===")
    print(f"{'Candidate':20s} | {'FIT':>5s} | {'VAL':>5s} | {'DEV':>5s} | {'CAGR%':>7s} | {'DD%':>6s} | {'Cap3':>4s} | {'ES5%':>7s} | {'2xSR':>5s} | {'Avg/MaxG':>9s}")
    print("-" * 104, flush=True)
    dev_res: Dict[str, Any] = {}
    for nm, entry in CANDS.items():
        hr, dg = _eval_entry(entry, fee=1.0, return_diag=True)
        m = metrics_dev(hr)
        hr2 = _eval_entry(entry, fee=2.0)
        m2 = metrics_dev(hr2)
        m["diag"] = dg
        m["dev_2x_cagr"] = m2["dev"]["cagr"]
        m["dev_2x_sh"] = m2["dev"]["sh"]
        dev_res[nm] = m
        d, f, v = m["dev"], m["fit"], m["valid"]
        print(
            f" {nm:19s} | {f['sh']:+5.2f} | {v['sh']:+5.2f} | {d['sh']:+5.2f} | "
            f"{d['cagr']:6.1f}% | {d['dd']:5.2f}% | {d['cap3']:4.2f} | {d['es']:6.3f}% | "
            f"{m['dev_2x_sh']:+5.2f} | {dg['avg_gross']:4.2f}/{dg['max_gross']:4.2f}",
            flush=True,
        )

    # LOO Ablation on v83_2book_rp_35x
    print("\n=== LOO ABLATION ON v83_2book_rp_35x (DEV ONLY) ===")
    base_m = dev_res["v83_2book_rp_35x"]["dev"]
    loo_res: Dict[str, Any] = {}
    for drop in ("xsec_struct_v8", "xsec_cont_7f_wide", "bidir_perp_carry_v8", "carry"):
        sl = {k: v for k, v in NEUT_BOOK_V83.items() if k != drop}
        entry = dict(kind="2book", cfg=dict(CANDS["v83_2book_rp_35x"]["cfg"], neutral_sleeves=sl))
        m = metrics_dev(_eval_entry(entry))
        loo_res[drop] = m["dev"]
        print(f"  drop {drop:20s}: DEV SR={m['dev']['sh']:+5.3f} (contrib {base_m['sh']-m['dev']['sh']:+.3f}) | DD={m['dev']['dd']:5.2f}%", flush=True)

    # ±20% Parameter Plateau Check on v83_2book_rp_35x
    print("\n=== PARAMETER PLATEAU CHECK ON v83_2book_rp_35x (DEV ONLY) ===")
    plateau: Dict[str, Any] = {}
    for lbl, mut in [
        ("tv_0.27", dict(tv=0.27)),
        ("tv_0.34", dict(tv=0.34)),
        ("tv_0.41", dict(tv=0.41)),
        ("nmult_0.8", dict(neutral_mult=0.8)),
        ("nmult_1.2", dict(neutral_mult=1.2)),
        ("rp_hl30", dict(rp_hl_days=30.0)),
        ("rp_hl60", dict(rp_hl_days=60.0)),
    ]:
        entry = dict(kind="2book", cfg=dict(CANDS["v83_2book_rp_35x"]["cfg"], **mut))
        m = metrics_dev(_eval_entry(entry))
        plateau[lbl] = m["dev"]
        print(f"  {lbl:12s}: DEV CAGR={m['dev']['cagr']:6.1f}% | DD={m['dev']['dd']:5.2f}% | SR={m['dev']['sh']:+5.3f}", flush=True)

    (D8 / "r3_portfolio_dev.json").write_text(json.dumps({"dev": dev_res, "loo": loo_res, "plateau": plateau}, indent=2))

    frozen = {
        "total_trials_r1_r2_r3": 45 + 3 + len(CANDS) + len(loo_res) + len(plateau),
        "candidates": CANDS,
    }
    (HERE / "frozen_r3.json").write_text(json.dumps(frozen, indent=2))
    print(f"\nFROZEN {len(CANDS)} candidates to {HERE / 'frozen_r3.json'} (total trials R1-R3={frozen['total_trials_r1_r2_r3']})", flush=True)


if __name__ == "__main__":
    main()
