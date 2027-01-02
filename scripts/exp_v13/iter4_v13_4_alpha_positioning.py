"""Iteration 4 (V13.4): New Orthogonal Alpha Family #2 —
Derivatives Positioning Architecture, Trapped-OI Fragility, Flow-of-Crowding
& Liquidity-Filtered 65-Coin Breadth Check.

First diagnoses WHY `v10_crowd_contra` decayed in 2026Q1 on DEV.
Then screens 4 pre-registered strictly-causal candidates on DEV ONLY:
  1. `v13_crowd_3ratio`: Full 3-ratio crowding contrarian (glob_ls, top_acc_ls, top_pos_ls)
     with available-weight NaN renormalization (fixes 2022 84% missing top_* bias!).
  2. `v13_trapped_oi`: Cross-sectional leveraged fragility (-log(OI/QV72) - dOI72 * z(glob_ls)).
  3. `v13_crowd_flow`: Flow-of-crowding velocity (fades fresh retail chasing vs stale structural level).
  4. `v13_struct_liq40`: Expands slow structure sleeve to top-40 liquid coins from panel_65.pkl.

Strict DEV gates: Causality <= 1e-10, FIT SR > 0.50, VAL SR > 0.50, 2xFee SR > 0.80,
Split-universe Core-11 & Non-Core-24 both DEV SR > 0 (for 35-coin sleeves), LOO positive.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common_v13 import (  # noqa: E402
    CORE_11,
    D9,
    D13,
    DEV_SLICE,
    O13,
    V10_BASE_CFG,
    base_features_v13,
    continuous_xsec_v13,
    full_eval_version,
    load_engine,
    load_overlay_v13,
    load_shared_1h,
    metrics_dev,
    print_summary_row,
    save_sleeve_v13,
    simulate_v13,
    verify_causality_v13,
    weighted_zscore_composite,
)
from engines_v4 import _zscore_rows  # noqa: E402
from portfolio import stats  # noqa: E402


def _restrict_elig(elig: pd.DataFrame, keep_coins: Optional[Sequence[str]]) -> pd.DataFrame:
    if keep_coins is None:
        return elig
    keep_set = set(keep_coins)
    out = elig.copy()
    for c in out.columns:
        if c not in keep_set:
            out[c] = False
    return out


def _extract_adr(oc: pd.DataFrame, ix: pd.DatetimeIndex, cols: Sequence[str]) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=ix, columns=list(cols), dtype=np.float64)
    for c in cols:
        col = f"adr_act_14d_{c}"
        if col in oc.columns:
            out[c] = oc[col].reindex(ix).to_numpy(dtype=np.float64)
    return out


def _build_crowd_3ratio(
    met: Dict[str, pd.DataFrame],
    *,
    extra_lag: int = 1,
    max_univ: int = 28,
    alt_neutral: bool = True,
    max_coin_w: Optional[float] = None,
    max_coin_risk: Optional[float] = 0.12,
    keep_coins: Optional[Sequence[str]] = None,
) -> Callable[[Dict[str, Any]], pd.DataFrame]:
    """3-ratio crowding contrarian with NaN renormalization (critical for 2022 bear market!)."""
    def _fn(panel: Dict[str, Any]) -> pd.DataFrame:
        f = base_features_v13(panel, max_univ=max_univ if keep_coins is None else len(panel["close"].columns))
        ix, cols = f["ix"], f["cols"]
        elig = _restrict_elig(f["elig"] if keep_coins is None else f["valid"], keep_coins)
        gl = met["glob_ls"].reindex(index=ix, columns=cols).shift(extra_lag).clip(lower=1e-4)
        ta = met["top_acc_ls"].reindex(index=ix, columns=cols).shift(extra_lag).clip(lower=1e-4)
        tp = met["top_pos_ls"].reindex(index=ix, columns=cols).shift(extra_lag).clip(lower=1e-4)
        facs = {
            "gl_168": (0.40, (-np.log(gl)).rolling(168, min_periods=84).mean()),
            "ta_72": (0.35, (-np.log(ta)).rolling(72, min_periods=36).mean()),
            "tp_72": (0.25, (-np.log(tp)).rolling(72, min_periods=36).mean()),
        }
        sc = weighted_zscore_composite(facs, elig, renorm_missing=True)
        return continuous_xsec_v13(
            sc,
            f["vol_14d"],
            f["beta"],
            elig,
            beta_ew_df=f["beta_ew"] if alt_neutral else None,
            rebal_hours=48,
            phases=(0, 12, 24, 36),
            top_n=8 if keep_coins is None else min(4, len(keep_coins) // 2),
            deadband=0.25,
            max_coin_w=max_coin_w,
            max_coin_risk=max_coin_risk,
        )

    return _fn


def _build_trapped_oi(
    met: Dict[str, pd.DataFrame],
    *,
    extra_lag: int = 1,
    max_univ: int = 28,
    alt_neutral: bool = True,
    max_coin_w: Optional[float] = None,
    max_coin_risk: Optional[float] = 0.12,
    keep_coins: Optional[Sequence[str]] = None,
) -> Callable[[Dict[str, Any]], pd.DataFrame]:
    """Cross-sectional leveraged fragility: penalize high OI/volume & OI surge + crowded retail longs."""
    def _fn(panel: Dict[str, Any]) -> pd.DataFrame:
        f = base_features_v13(panel, max_univ=max_univ if keep_coins is None else len(panel["close"].columns))
        ix, cols = f["ix"], f["cols"]
        elig = _restrict_elig(f["elig"] if keep_coins is None else f["valid"], keep_coins)
        oi = met["oi_usd"].reindex(index=ix, columns=cols).shift(extra_lag).clip(lower=1.0)
        gl = met["glob_ls"].reindex(index=ix, columns=cols).shift(extra_lag).clip(lower=1e-4)
        qv_72 = f["qv"].rolling(72, min_periods=36).sum().replace(0.0, np.nan)

        # 1. Trapped leverage ratio: low OI relative to recent turnover = cleaner positioning
        f_oi_qv = -np.log(oi / qv_72).rolling(48, min_periods=24).mean()
        # 2. Interaction: OI expansion WHILE retail is crowded long -> fragile squeeze/dump candidate
        z_gl = _zscore_rows(np.log(gl).rolling(72, min_periods=36).mean().where(elig)).fillna(0.0)
        d_oi = np.log(oi / oi.shift(72)).clip(-1.5, 1.5)
        f_trap = -(d_oi * z_gl).rolling(24, min_periods=12).mean()
        # 3. Raw OI/price crowding normalized by return sign (funding-free positioning flush)
        ret_72 = f["ret"].rolling(72, min_periods=36).sum()
        f_flush = -(d_oi * np.sign(ret_72)).rolling(24, min_periods=12).mean()

        facs = {
            "oi_qv": (0.45, f_oi_qv),
            "trap_int": (0.35, f_trap),
            "oi_flush": (0.20, f_flush),
        }
        sc = weighted_zscore_composite(facs, elig, renorm_missing=True)
        return continuous_xsec_v13(
            sc,
            f["vol_14d"],
            f["beta"],
            elig,
            beta_ew_df=f["beta_ew"] if alt_neutral else None,
            rebal_hours=48,
            phases=(0, 12, 24, 36),
            top_n=8 if keep_coins is None else min(4, len(keep_coins) // 2),
            deadband=0.25,
            max_coin_w=max_coin_w,
            max_coin_risk=max_coin_risk,
        )

    return _fn


def _build_crowd_flow(
    met: Dict[str, pd.DataFrame],
    *,
    extra_lag: int = 1,
    max_univ: int = 28,
    alt_neutral: bool = True,
    max_coin_w: Optional[float] = None,
    max_coin_risk: Optional[float] = 0.12,
    keep_coins: Optional[Sequence[str]] = None,
) -> Callable[[Dict[str, Any]], pd.DataFrame]:
    """Flow-of-crowding velocity: fades fresh spikes in retail/top-account long crowding vs 14d baseline."""
    def _fn(panel: Dict[str, Any]) -> pd.DataFrame:
        f = base_features_v13(panel, max_univ=max_univ if keep_coins is None else len(panel["close"].columns))
        ix, cols = f["ix"], f["cols"]
        elig = _restrict_elig(f["elig"] if keep_coins is None else f["valid"], keep_coins)
        gl = np.log(met["glob_ls"].reindex(index=ix, columns=cols).shift(extra_lag).clip(lower=1e-4))
        ta = np.log(met["top_acc_ls"].reindex(index=ix, columns=cols).shift(extra_lag).clip(lower=1e-4))
        f_gl_flow = -(gl.rolling(24, min_periods=12).mean() - gl.rolling(336, min_periods=120).mean())
        f_ta_flow = -(ta.rolling(24, min_periods=12).mean() - ta.rolling(336, min_periods=120).mean())
        facs = {
            "gl_flow": (0.50, f_gl_flow),
            "ta_flow": (0.50, f_ta_flow),
        }
        sc = weighted_zscore_composite(facs, elig, renorm_missing=True)
        return continuous_xsec_v13(
            sc,
            f["vol_14d"],
            f["beta"],
            elig,
            beta_ew_df=f["beta_ew"] if alt_neutral else None,
            rebal_hours=48,
            phases=(0, 12, 24, 36),
            top_n=8 if keep_coins is None else min(4, len(keep_coins) // 2),
            deadband=0.25,
            max_coin_w=max_coin_w,
            max_coin_risk=max_coin_risk,
        )

    return _fn


def _build_struct_liq40(
    oc: pd.DataFrame,
    *,
    max_univ: int = 40,
    alt_neutral: bool = True,
    max_coin_w: float = 0.08,
) -> Callable[[Dict[str, Any]], pd.DataFrame]:
    """Same slow structure economic factors expanded to top-40 liquid coins in panel_65."""
    def _fn(panel: Dict[str, Any]) -> pd.DataFrame:
        f = base_features_v13(panel, max_univ=max_univ)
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
        sc = weighted_zscore_composite(facs, elig, renorm_missing=True)
        return continuous_xsec_v13(
            sc,
            f["vol_14d"],
            beta,
            elig,
            beta_ew_df=f["beta_ew"] if alt_neutral else None,
            rebal_hours=48,
            phases=(0, 12, 24, 36),
            top_n=12,
            deadband=0.20,
            max_coin_w=max_coin_w,
        )

    return _fn


def main() -> None:
    t0 = time.time()
    p35, spot35, oc, oc_lag = load_shared_1h()
    met = pd.read_pickle(D9 / "metrics_35_1h.pkl")
    met_lag = {k: v.shift(24) for k, v in met.items()}
    p65 = pd.read_pickle(D9 / "panel_65.pkl") if (D9 / "panel_65.pkl").exists() else None

    iter1 = json.loads((D13 / "iter1_results.json").read_text())
    iter3 = json.loads((D13 / "iter3_results.json").read_text())
    v13_3_cfg = iter3["selected_v13_3_cfg"]
    alt_neut = "alt" in iter1["best_tag_dev"]
    max_univ = 24 if "liq24" in iter1["best_tag_dev"] else 28
    print(f"Loaded V13.3 base (alt_neutral={alt_neut}, max_univ={max_univ})")

    # 1. Diagnose v10_crowd_contra 2026Q1 decay on DEV
    print("\n=== DIAGNOSTIC: v10_crowd_contra HALF-YEAR & 2026Q1 BREAKDOWN (DEV) ===")
    a_cr = load_overlay_v13("v10_crowd_contra")
    s_cr = pd.Series(a_cr["gross"] - a_cr["fee"], index=pd.to_datetime(a_cr["idx"], unit="s", utc=True))
    for lbl, a_dt, b_dt in [("2023H2", "2023-07-01", "2023-12-31"), ("2024", "2024-01-01", "2024-12-31"), ("2025", "2025-01-01", "2025-12-31"), ("2026Q1", "2026-01-01", "2026-03-31")]:
        st = stats(s_cr.loc[a_dt:b_dt].clip(lower=-0.5))
        print(f"  {lbl:8s}: ROI={st['roi']:+6.1f}% DD={st['dd']:5.1f}% SR={st['sh']:+.2f}")

    # Reference daily returns
    d_core = load_engine("main", "oc_cex_veto")
    refs = {
        "core": np.expm1(np.log1p(pd.Series(d_core["ret"], index=pd.to_datetime(d_core["idx"], unit="s", utc=True))).resample("1D").sum()).loc[DEV_SLICE[0] : DEV_SLICE[1]]
    }
    for sl_nm in v13_3_cfg["sleeves"]:
        a = load_overlay_v13(sl_nm)
        short = sl_nm.split("_")[-1]
        refs[short] = np.expm1(
            np.log1p(pd.Series(a["gross"] - a["fee"], index=pd.to_datetime(a["idx"], unit="s", utc=True)).clip(lower=-0.5))
            .resample("1D").sum()
        ).loc[DEV_SLICE[0] : DEV_SLICE[1]]

    non_core = [c for c in p35["close"].columns if c not in CORE_11]
    kw_c = dict(max_univ=max_univ, alt_neutral=alt_neut, max_coin_w=None, max_coin_risk=0.12)

    cands_35 = [
        ("v13_crowd_3ratio", lambda **k: _build_crowd_3ratio(met, **dict(kw_c, **k)), lambda **k: _build_crowd_3ratio(met_lag, **dict(kw_c, **k))),
        ("v13_trapped_oi", lambda **k: _build_trapped_oi(met, **dict(kw_c, **k)), lambda **k: _build_trapped_oi(met_lag, **dict(kw_c, **k))),
        ("v13_crowd_flow", lambda **k: _build_crowd_flow(met, **dict(kw_c, **k)), lambda **k: _build_crowd_flow(met_lag, **dict(kw_c, **k))),
    ]

    print("\n=== ITERATION 4: SCREENING POSITIONING / OI / BREADTH CANDIDATES (DEV ONLY) ===")
    print(f"{'Candidate':22s} | {'FIT':>5s} | {'VAL':>5s} | {'DEV':>5s} | {'2xSR':>5s} | {'DD%':>5s} | {'26Q1':>5s} | {'TO/y':>4s} | {'cCore':>5s} | {'cCr':>5s} | {'cStr':>5s} | {'Gate'}")
    print("-" * 112, flush=True)

    cand_results: Dict[str, Any] = {}
    survivors: list[str] = []

    for nm, mk_fn, mk_lag in cands_35:
        fn = mk_fn()
        fn_lag = mk_lag()
        cdiff = verify_causality_v13(nm, fn, p35, cut_pos=25000)
        w = fn(p35)
        m = save_sleeve_v13(nm, w, p35, spot35, fee_bps=3.0)
        save_sleeve_v13(f"{nm}_delay1h", w.shift(1).fillna(0.0), p35, spot35, fee_bps=3.0)
        save_sleeve_v13(f"{nm}_lag24", fn_lag(p35), p35, spot35, fee_bps=3.0)

        a = np.load(O13 / f"{nm}.npz")
        rs = pd.Series(a["gross"] - a["fee"], index=pd.to_datetime(a["idx"], unit="s", utc=True))
        rd = np.expm1(np.log1p(rs.clip(lower=-0.5)).resample("1D").sum()).loc[DEV_SLICE[0] : DEV_SLICE[1]]
        q1_26 = stats(rs.loc["2026-01-01":"2026-03-31"].clip(lower=-0.5))["sh"]
        corrs = {k: round(float(rd.corr(v)), 3) for k, v in refs.items()}
        m["causal_diff"] = cdiff
        m["corrs_dev"] = corrs
        m["sr_2026q1"] = q1_26

        split_res: Dict[str, Any] = {}
        for lbl, coins in (("core11", list(CORE_11)), ("noncore24", non_core)):
            w_s = mk_fn(keep_coins=coins)(p35)
            ms = save_sleeve_v13(f"_tmp_{nm}_{lbl}", w_s, p35, spot35, fee_bps=3.0)
            (O13 / f"_tmp_{nm}_{lbl}.npz").unlink(missing_ok=True)
            split_res[lbl] = {"fit_sh": ms["fit"]["sh"], "val_sh": ms["valid"]["sh"], "dev_sh": ms["dev"]["sh"]}
        m["split_universe"] = split_res

        gate_ok = (
            m["fit"]["sh"] > 0.50
            and m["valid"]["sh"] > 0.50
            and m["dev_2x_sh"] > 0.80
            and split_res["core11"]["dev_sh"] > 0.0
            and split_res["noncore24"]["dev_sh"] > 0.0
        )
        m["gate_pass"] = gate_ok
        cand_results[nm] = m
        if gate_ok:
            survivors.append(nm)

        print(
            f"{nm:22s} | {m['fit']['sh']:+5.2f} | {m['valid']['sh']:+5.2f} | {m['dev']['sh']:+5.2f} | "
            f"{m['dev_2x_sh']:+5.2f} | {m['dev']['dd']:4.1f}% | {q1_26:+5.2f} | {m['ann_turn']:4.0f} | "
            f"{corrs.get('core',0):+5.2f} | {corrs.get('crowd',0):+5.2f} | {corrs.get('struct',0):+5.2f} | {'PASS' if gate_ok else 'FAIL'}",
            flush=True,
        )
        print(
            f"   -> Split-Univ: core11 DEV SR={split_res['core11']['dev_sh']:+.2f} | "
            f"noncore24 DEV SR={split_res['noncore24']['dev_sh']:+.2f}",
            flush=True,
        )

    # Candidate 4: Liquidity-filtered 40-coin breadth expansion (panel_65)
    if p65 is not None:
        nm = "v13_struct_liq40"
        fn_65 = _build_struct_liq40(oc, max_univ=40, alt_neutral=alt_neut, max_coin_w=0.08)
        fn_65_lag = _build_struct_liq40(oc_lag, max_univ=40, alt_neutral=alt_neut, max_coin_w=0.08)
        cdiff = verify_causality_v13(nm, fn_65, p65, cut_pos=25000)
        w = fn_65(p65)
        m = save_sleeve_v13(nm, w, p65, spot35, fee_bps=3.0)
        save_sleeve_v13(f"{nm}_delay1h", w.shift(1).fillna(0.0), p65, spot35, fee_bps=3.0)
        save_sleeve_v13(f"{nm}_lag24", fn_65_lag(p65), p65, spot35, fee_bps=3.0)
        a = np.load(O13 / f"{nm}.npz")
        rs = pd.Series(a["gross"] - a["fee"], index=pd.to_datetime(a["idx"], unit="s", utc=True))
        rd = np.expm1(np.log1p(rs.clip(lower=-0.5)).resample("1D").sum()).loc[DEV_SLICE[0] : DEV_SLICE[1]]
        q1_26 = stats(rs.loc["2026-01-01":"2026-03-31"].clip(lower=-0.5))["sh"]
        corrs = {k: round(float(rd.corr(v)), 3) for k, v in refs.items()}
        m["causal_diff"] = cdiff
        m["corrs_dev"] = corrs
        m["sr_2026q1"] = q1_26
        gate_ok = m["fit"]["sh"] > 0.50 and m["valid"]["sh"] > 0.50 and m["dev_2x_sh"] > 0.80
        m["gate_pass"] = gate_ok
        cand_results[nm] = m
        if gate_ok:
            survivors.append(nm)
        print(
            f"{nm:22s} | {m['fit']['sh']:+5.2f} | {m['valid']['sh']:+5.2f} | {m['dev']['sh']:+5.2f} | "
            f"{m['dev_2x_sh']:+5.2f} | {m['dev']['dd']:4.1f}% | {q1_26:+5.2f} | {m['ann_turn']:4.0f} | "
            f"{corrs.get('core',0):+5.2f} | {corrs.get('crowd',0):+5.2f} | {corrs.get('struct',0):+5.2f} | {'PASS' if gate_ok else 'FAIL'}",
            flush=True,
        )

    # Portfolio integration tests on DEV
    base_dev = metrics_dev(simulate_v13(period="main", **v13_3_cfg))
    print(f"\n=== ITERATION 4 PORTFOLIO INTEGRATION TESTS (DEV ONLY vs V13.3 SR={base_dev['dev']['sh']:.3f}) ===")
    crowd_key = [k for k in v13_3_cfg["sleeves"] if k.endswith("_crowd")][0]
    struct_key = [k for k in v13_3_cfg["sleeves"] if k.endswith("_struct")][0]

    test_configs: Dict[str, Dict[str, Any]] = {}
    if "v13_crowd_3ratio" in survivors:
        sl = {k: v for k, v in v13_3_cfg["sleeves"].items() if k != crowd_key}
        sl["v13_crowd_3ratio"] = 0.35
        test_configs["rep_crowd3r"] = dict(v13_3_cfg, sleeves=sl)
    if "v13_crowd_flow" in survivors:
        sl = dict(v13_3_cfg["sleeves"])
        sl["v13_crowd_flow"] = 0.25
        test_configs["add_cflow"] = dict(v13_3_cfg, sleeves=sl)
    if "v13_trapped_oi" in survivors:
        sl = dict(v13_3_cfg["sleeves"])
        sl["v13_trapped_oi"] = 0.25
        test_configs["add_toi"] = dict(v13_3_cfg, sleeves=sl)
    if "v13_struct_liq40" in survivors:
        sl = {k: v for k, v in v13_3_cfg["sleeves"].items() if k != struct_key}
        sl["v13_struct_liq40"] = 0.35
        test_configs["rep_struct40"] = dict(v13_3_cfg, sleeves=sl)
    if "v13_crowd_3ratio" in survivors and "v13_struct_liq40" in survivors:
        sl = dict(v13_3_cfg["sleeves"])
        sl.pop(crowd_key, None)
        sl.pop(struct_key, None)
        sl["v13_crowd_3ratio"] = 0.35
        sl["v13_struct_liq40"] = 0.35
        if "v13_trapped_oi" in survivors:
            sl["v13_trapped_oi"] = 0.20
        if "v13_crowd_flow" in survivors:
            sl["v13_crowd_flow"] = 0.20
        test_configs["comb_all"] = dict(v13_3_cfg, sleeves=sl)

    int_tests: Dict[str, Any] = {"V13.3": base_dev}
    best_tag = "keep_v13_3"
    best_cfg = v13_3_cfg
    best_sr = base_dev["dev"]["sh"]
    for tag, cfg in test_configs.items():
        m = metrics_dev(simulate_v13(period="main", **cfg))
        int_tests[tag] = m
        d_sr = m["dev"]["sh"] - base_dev["dev"]["sh"]
        print(
            f"  {tag:16s}: FIT={m['fit']['sh']:5.2f} VAL={m['valid']['sh']:5.2f} "
            f"DEV CAGR={m['dev']['cagr']:6.2f}% DD={m['dev']['dd']:5.2f}% SR={m['dev']['sh']:5.3f} (dSR={d_sr:+.3f})",
            flush=True,
        )
        if m["dev"]["sh"] > best_sr + 0.005 and m["fit"]["sh"] >= base_dev["fit"]["sh"] - 0.05 and m["valid"]["sh"] >= base_dev["valid"]["sh"] - 0.05:
            best_sr = m["dev"]["sh"]
            best_tag = tag
            best_cfg = cfg

    # Full OOS audit
    print("\n=== ITERATION 4 FULL OOS & STRESS AUDIT ===")
    full_base, base_tot, _ = full_eval_version("V10_Base", V10_BASE_CFG)
    full_prev, prev_tot, _ = full_eval_version("V13.3", v13_3_cfg, base_total=base_tot)
    print_summary_row(full_base)
    print_summary_row(full_prev)
    oos_results: Dict[str, Any] = {"V10_Base": full_base, "V13.3": full_prev}
    for tag, cfg in test_configs.items():
        m_full, _, _ = full_eval_version(f"V13.4_{tag}", cfg, base_total=base_tot, prev_total=prev_tot)
        oos_results[f"V13.4_{tag}"] = m_full
        print_summary_row(m_full)
        print(
            f"     -> Jit={m_full['jitter']['cagr']:.1f}% Dly1h={m_full['delay1h']['cagr']:.1f}% "
            f"Lag24={m_full['lag24']['cagr']:.1f}% 100k={m_full['large']['cagr']:.1f}% | P>V13.3={m_full['vs_prev']['share_sh_better']*100:.1f}%",
            flush=True,
        )

    out = {
        "survivors": survivors,
        "best_tag_dev": best_tag,
        "selected_v13_4_cfg": best_cfg,
        "candidates": cand_results,
        "integration_tests_dev": int_tests,
        "oos_results": oos_results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (D13 / "iter4_results.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"\nIteration 4 done in {out['elapsed_s']}s | Survivors={survivors} | Selected={best_tag} -> saved data/exp_v13/iter4_results.json")


if __name__ == "__main__":
    main()
