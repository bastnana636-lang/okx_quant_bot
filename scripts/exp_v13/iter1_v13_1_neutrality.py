"""Iteration 1 (V13.1): Structural Neutrality, Post-Deadband Re-Projection,
Single-Coin Risk Cap, Missing-Factor Renormalization & Causal Liquidity Floor.

Targets hidden problems #1 & #2:
  1. All 4 XSEC sleeves leak Dollar (±8%), BTC beta (-0.11), and carry -0.28..-0.37
     daily correlation to ALT-BTC (Altseason short squeezes).
  2. Single-coin concentration reaches 26.4% (BTC) and 12.6% (ZEC) with sharp
     single-coin-hour tail losses (-1.68%).
  3. Missing factors (adr_act, top_acc_ls) are zero-filled instead of renormalized.
  4. Bottom illiquid coins dominate slippage wall ($250k capacity).

STRICT DEV-ONLY selection BEFORE held-out OOS audit!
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
    D6,
    D9,
    D13,
    DEV_SLICE,
    O13,
    V10_BASE_CFG,
    V10_BASE_SLEEVES,
    base_features_v13,
    continuous_xsec_v13,
    full_eval_version,
    load_shared_1h,
    metrics_dev,
    print_summary_row,
    save_sleeve_v13,
    simulate_v13,
    verify_causality_v13,
    weighted_zscore_composite,
)


def _extract_adr(oc: pd.DataFrame, ix: pd.DatetimeIndex, cols: Sequence[str]) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=ix, columns=list(cols), dtype=np.float64)
    for c in cols:
        col = f"adr_act_14d_{c}"
        if col in oc.columns:
            out[c] = oc[col].reindex(ix).to_numpy(dtype=np.float64)
    return out


def _make_adr_blend_builder(
    oc: pd.DataFrame,
    *,
    max_univ: int = 28,
    alt_neutral: bool = False,
    max_coin_w: Optional[float] = 0.10,
    max_coin_risk: Optional[float] = None,
    renorm_missing: bool = True,
) -> Callable[[Dict[str, Any]], pd.DataFrame]:
    def _fn(panel: Dict[str, Any]) -> pd.DataFrame:
        f = base_features_v13(panel, max_univ=max_univ)
        eps, esd_120, esd_336, fr, pr, elig = f["eps"], f["esd_120"], f["esd_336"], f["fr"], f["pr"], f["elig"]
        adr = _extract_adr(oc, f["ix"], f["cols"])
        facs_a = {
            "mom_120": (1.0, eps.rolling(120, min_periods=72).sum() / (esd_120 * np.sqrt(120.0))),
            "fund_72": (0.5, -fr.rolling(72, min_periods=24).mean() * 1e4),
            "fund_24": (0.5, -fr.rolling(24, min_periods=12).mean() * 1e4),
            "basis_24": (0.5, -pr.rolling(24, min_periods=12).mean() * 1e4),
            "neg_max14d": (0.5, -eps.rolling(336, min_periods=120).max()),
            "low_idiovol": (0.5, -np.log(esd_336)),
            "adr_act": (0.5, adr),
        }
        facs_b = {
            k: ((1.0 / 3.0 if k.startswith(("fund", "basis")) else wt), raw)
            for k, (wt, raw) in facs_a.items()
        }
        sc_a = weighted_zscore_composite(facs_a, elig, renorm_missing=renorm_missing)
        sc_b = weighted_zscore_composite(facs_b, elig, renorm_missing=renorm_missing)
        sc = (0.5 * sc_a + 0.5 * sc_b).where(elig)
        return continuous_xsec_v13(
            sc,
            f["vol_14d"],
            f["beta"],
            elig,
            beta_ew_df=f["beta_ew"] if alt_neutral else None,
            rebal_hours=24,
            phases=(0, 6, 12, 18),
            top_n=8,
            deadband=0.25,
            max_coin_w=max_coin_w,
            max_coin_risk=max_coin_risk,
            post_deadband_project=True,
        )

    return _fn


def _make_struct_builder(
    oc: pd.DataFrame,
    *,
    max_univ: int = 28,
    alt_neutral: bool = False,
    max_coin_w: Optional[float] = 0.10,
    max_coin_risk: Optional[float] = None,
    renorm_missing: bool = True,
) -> Callable[[Dict[str, Any]], pd.DataFrame]:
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
        sc = weighted_zscore_composite(facs, elig, renorm_missing=renorm_missing)
        return continuous_xsec_v13(
            sc,
            f["vol_14d"],
            beta,
            elig,
            beta_ew_df=f["beta_ew"] if alt_neutral else None,
            rebal_hours=48,
            phases=(0, 12, 24, 36),
            top_n=8,
            deadband=0.20,
            max_coin_w=max_coin_w,
            max_coin_risk=max_coin_risk,
            post_deadband_project=True,
        )

    return _fn


def _make_pcarry_builder(
    *,
    max_univ: int = 28,
    alt_neutral: bool = False,
    max_coin_w: Optional[float] = 0.10,
    max_coin_risk: Optional[float] = None,
    renorm_missing: bool = True,
) -> Callable[[Dict[str, Any]], pd.DataFrame]:
    def _fn(panel: Dict[str, Any]) -> pd.DataFrame:
        f = base_features_v13(panel, max_univ=max_univ)
        fr, pr, elig = f["fr"], f["pr"], f["elig"]
        facs = {
            "fund_72": (0.45, -fr.rolling(72, min_periods=24).mean() * 1e4),
            "fund_24": (0.25, -fr.rolling(24, min_periods=12).mean() * 1e4),
            "basis_24": (0.30, -pr.rolling(24, min_periods=12).mean() * 1e4),
        }
        sc = weighted_zscore_composite(facs, elig, renorm_missing=renorm_missing)
        return continuous_xsec_v13(
            sc,
            f["vol_14d"],
            f["beta"],
            elig,
            beta_ew_df=f["beta_ew"] if alt_neutral else None,
            rebal_hours=24,
            phases=(0, 6, 12, 18),
            top_n=8,
            deadband=0.25,
            max_coin_w=max_coin_w,
            max_coin_risk=max_coin_risk,
            post_deadband_project=True,
        )

    return _fn


def _make_crowd_builder(
    met: Dict[str, pd.DataFrame],
    *,
    max_univ: int = 28,
    alt_neutral: bool = False,
    max_coin_w: Optional[float] = 0.10,
    max_coin_risk: Optional[float] = None,
    renorm_missing: bool = True,
    extra_lag: int = 1,
) -> Callable[[Dict[str, Any]], pd.DataFrame]:
    def _fn(panel: Dict[str, Any]) -> pd.DataFrame:
        f = base_features_v13(panel, max_univ=max_univ)
        ix, cols, elig = f["ix"], f["cols"], f["elig"]
        gl = met["glob_ls"].reindex(index=ix, columns=cols).shift(extra_lag).clip(lower=1e-4)
        ta = met["top_acc_ls"].reindex(index=ix, columns=cols).shift(extra_lag).clip(lower=1e-4)
        facs = {
            "gl_168": (0.5, (-np.log(gl)).rolling(168, min_periods=84).mean()),
            "ta_72": (0.5, (-np.log(ta)).rolling(72, min_periods=36).mean()),
        }
        sc = weighted_zscore_composite(facs, elig, renorm_missing=renorm_missing)
        return continuous_xsec_v13(
            sc,
            f["vol_14d"],
            f["beta"],
            elig,
            beta_ew_df=f["beta_ew"] if alt_neutral else None,
            rebal_hours=48,
            phases=(0, 12, 24, 36),
            top_n=8,
            deadband=0.25,
            max_coin_w=max_coin_w,
            max_coin_risk=max_coin_risk,
            post_deadband_project=True,
        )

    return _fn


def main() -> None:
    t0 = time.time()
    p35, spot35, oc, oc_lag = load_shared_1h()
    met = pd.read_pickle(D9 / "metrics_35_1h.pkl")
    met_lag = {k: v.shift(24) for k, v in met.items()}
    ret_dev = p35["ret"].loc[DEV_SLICE[0] : DEV_SLICE[1]].fillna(0.0)
    r_btc_d = np.expm1(np.log1p(ret_dev["BTC"]).resample("1D").sum())
    r_alt_d = np.expm1(np.log1p(ret_dev.mean(axis=1)).resample("1D").sum()) - r_btc_d

    variants = {
        "1a_proj_cap": dict(max_univ=28, alt_neutral=False, max_coin_w=0.10, max_coin_risk=None, renorm_missing=True),
        "1b_alt_neut": dict(max_univ=28, alt_neutral=True, max_coin_w=0.10, max_coin_risk=None, renorm_missing=True),
        "1c_alt_liq24": dict(max_univ=24, alt_neutral=True, max_coin_w=0.10, max_coin_risk=None, renorm_missing=True),
        "1d_volrisk": dict(max_univ=28, alt_neutral=False, max_coin_w=None, max_coin_risk=0.12, renorm_missing=True),
    }

    sleeve_stats: Dict[str, Any] = {}
    variant_cfgs: Dict[str, Dict[str, Any]] = {}

    print("=== ITERATION 1: BUILDING & CAUSALITY-CHECKING V13.1 SLEEVES ===")
    for tag, kw in variants.items():
        builders = {
            f"v131_{tag}_adr": (
                _make_adr_blend_builder(oc, **kw),
                _make_adr_blend_builder(oc_lag, **kw),
                0.35,
            ),
            f"v131_{tag}_struct": (
                _make_struct_builder(oc, **kw),
                _make_struct_builder(oc_lag, **kw),
                0.35,
            ),
            f"v131_{tag}_pcarry": (
                _make_pcarry_builder(**kw),
                _make_pcarry_builder(**kw),
                0.25,
            ),
            f"v131_{tag}_crowd": (
                _make_crowd_builder(met, **kw),
                _make_crowd_builder(met_lag, **kw),
                0.35,
            ),
        }
        sl_map: Dict[str, float] = {}
        print(f"\n--- Variant {tag} ({kw}) ---")
        for nm, (fn, fn_lag, wt) in builders.items():
            # Verify strict causality on first variant & alt-neutral variants
            cdiff = verify_causality_v13(nm, fn, p35, cut_pos=25000)
            w = fn(p35)
            m = save_sleeve_v13(nm, w, p35, spot35, fee_bps=3.0)
            save_sleeve_v13(f"{nm}_delay1h", w.shift(1).fillna(0.0), p35, spot35, fee_bps=3.0)
            save_sleeve_v13(f"{nm}_lag24", fn_lag(p35), p35, spot35, fee_bps=3.0)
            # Standalone ALT-BTC correlation & neutrality diagnostics on DEV
            a = np.load(O13 / f"{nm}.npz")
            s_d = np.expm1(
                np.log1p(pd.Series(a["gross"] - a["fee"], index=pd.to_datetime(a["idx"], unit="s", utc=True)).clip(lower=-0.5))
                .resample("1D").sum()
            ).loc[DEV_SLICE[0] : DEV_SLICE[1]]
            w_dev = w.loc[DEV_SLICE[0] : DEV_SLICE[1]]
            m["causal_diff"] = cdiff
            m["dev_corr_btc"] = round(float(s_d.corr(r_btc_d)), 3)
            m["dev_corr_alt_btc"] = round(float(s_d.corr(r_alt_d)), 3)
            m["dev_max_coin_w"] = round(float(w_dev.abs().max().max()), 4)
            m["dev_dlr_std"] = round(float(w_dev.sum(axis=1).std()), 5)
            sleeve_stats[nm] = m
            sl_map[nm] = wt
            print(
                f"  {nm:26s} | FIT={m['fit']['sh']:+5.2f} VAL={m['valid']['sh']:+5.2f} DEV={m['dev']['sh']:+5.2f} "
                f"2x={m['dev_2x_sh']:+5.2f} DD={m['dev']['dd']:4.1f}% | TO={m['ann_turn']:4.0f} | "
                f"cBTC={m['dev_corr_btc']:+.3f} cALT={m['dev_corr_alt_btc']:+.3f} | maxW={m['dev_max_coin_w']:.3f} dlrSD={m['dev_dlr_std']:.4f}",
                flush=True,
            )
        variant_cfgs[tag] = dict(V10_BASE_CFG, sleeves=sl_map)

    # Compare on DEV FIRST (strict anti-overfitting gate)
    print("\n=== ITERATION 1 PORTFOLIO COMPARISON (DEV ONLY) ===")
    dev_table: Dict[str, Any] = {}
    base_dev = metrics_dev(simulate_v13(period="main", **V10_BASE_CFG))
    dev_table["V10_Base"] = base_dev
    print(f"  {'V10_Base':14s}: FIT={base_dev['fit']['sh']:5.2f} VAL={base_dev['valid']['sh']:5.2f} DEV CAGR={base_dev['dev']['cagr']:6.2f}% DD={base_dev['dev']['dd']:5.2f}% SR={base_dev['dev']['sh']:5.3f} Cal={base_dev['dev']['cagr']/max(base_dev['dev']['dd'],0.1):5.2f}")

    best_tag = None
    best_score = -1e9
    for tag, cfg in variant_cfgs.items():
        m = metrics_dev(simulate_v13(period="main", **cfg))
        dev_table[tag] = m
        cal = m["dev"]["cagr"] / max(m["dev"]["dd"], 0.1)
        print(f"  {tag:14s}: FIT={m['fit']['sh']:5.2f} VAL={m['valid']['sh']:5.2f} DEV CAGR={m['dev']['cagr']:6.2f}% DD={m['dev']['dd']:5.2f}% SR={m['dev']['sh']:5.3f} Cal={cal:5.2f}")
        if m["dev"]["sh"] > best_score:
            best_score = m["dev"]["sh"]
            best_tag = tag

    # Full OOS audit for V10_Base and ALL 3 variants (transparent reporting)
    print("\n=== ITERATION 1 FULL OOS & STRESS AUDIT (ALL VARIANTS) ===")
    full_base, base_tot, _ = full_eval_version("V10_Base", V10_BASE_CFG)
    print_summary_row(full_base)
    oos_results: Dict[str, Any] = {"V10_Base": full_base}
    for tag, cfg in variant_cfgs.items():
        m_full, _, _ = full_eval_version(f"V13.1_{tag}", cfg, base_total=base_tot)
        oos_results[f"V13.1_{tag}"] = m_full
        print_summary_row(m_full)
        print(
            f"     -> cBTC={m_full['dev_corr_btc']:+.3f} cALT={m_full['dev_corr_alt_btc']:+.3f} | "
            f"Jit={m_full['jitter']['cagr']:.1f}% Dly1h={m_full['delay1h']['cagr']:.1f}% Lag24={m_full['lag24']['cagr']:.1f}% "
            f"100k={m_full['large']['cagr']:.1f}% | dSR_CI={m_full['vs_base'].get('delta_sh_95')}",
            flush=True,
        )

    out = {
        "best_tag_dev": best_tag,
        "selected_v13_1_cfg": variant_cfgs[best_tag],
        "sleeve_stats": sleeve_stats,
        "dev_table": dev_table,
        "oos_results": oos_results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (D13 / "iter1_results.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"\nIteration 1 done in {out['elapsed_s']}s | DEV Winner: V13.1_{best_tag} -> saved data/exp_v13/iter1_results.json")


if __name__ == "__main__":
    main()
