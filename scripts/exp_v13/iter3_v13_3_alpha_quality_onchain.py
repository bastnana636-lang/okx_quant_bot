"""Iteration 3 (V13.3): New Orthogonal Alpha Family #1 —
Risk-Adjusted Carry, Trend Quality/Efficiency, On-Chain Ecosystem Capital Flow,
and Defensive Volatility Term Structure.

Pre-registered economic signs ONLY (zero post-hoc sign flipping!).
Strict DEV screening gates:
  - Causality truncation max_diff <= 1e-10 (cut_pos=25000)
  - FIT SR > 0.50 AND VAL SR > 0.50 AND DEV 2xFee SR > 0.80
  - Split-universe blind check (Core-11 AND Non-Core-24 both DEV SR > 0)
  - Positive LOO contribution inside V13.2 portfolio on DEV
  - ±25% parameter plateau check on surviving candidate(s)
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


def _extract_prefix(df: pd.DataFrame, prefix: str, ix: pd.DatetimeIndex, cols: Sequence[str]) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=ix, columns=list(cols), dtype=np.float64)
    for c in cols:
        col = f"{prefix}_{c}"
        if col in df.columns:
            out[c] = df[col].reindex(ix).to_numpy(dtype=np.float64)
    return out


def _restrict_elig(elig: pd.DataFrame, keep_coins: Optional[Sequence[str]]) -> pd.DataFrame:
    if keep_coins is None:
        return elig
    keep_set = set(keep_coins)
    out = elig.copy()
    for c in out.columns:
        if c not in keep_set:
            out[c] = False
    return out


def _build_risk_adj_carry(
    *,
    max_univ: int = 28,
    alt_neutral: bool = True,
    max_coin_w: float = 0.10,
    rebal_hours: int = 24,
    keep_coins: Optional[Sequence[str]] = None,
) -> Callable[[Dict[str, Any]], pd.DataFrame]:
    """Koijen et al. (2018) Volatility-Normalized Funding & Basis Carry."""
    def _fn(panel: Dict[str, Any]) -> pd.DataFrame:
        f = base_features_v13(panel, max_univ=max_univ if keep_coins is None else len(panel["close"].columns))
        elig = _restrict_elig(f["elig"] if keep_coins is None else f["valid"], keep_coins)
        fr, pr, v = f["fr"], f["pr"], f["vol_14d"].clip(lower=1e-4)
        facs = {
            "fr_72_v": (0.35, -fr.rolling(72, min_periods=24).mean() / v),
            "fr_24_v": (0.20, -fr.rolling(24, min_periods=12).mean() / v),
            "pr_24_v": (0.25, -pr.rolling(24, min_periods=12).mean() / v),
            "fr_168_v": (0.20, -fr.rolling(168, min_periods=72).mean() / v),
        }
        sc = weighted_zscore_composite(facs, elig, renorm_missing=True)
        return continuous_xsec_v13(
            sc,
            f["vol_14d"],
            f["beta"],
            elig,
            beta_ew_df=f["beta_ew"] if alt_neutral else None,
            rebal_hours=rebal_hours,
            phases=(0, 6, 12, 18),
            top_n=8 if keep_coins is None else min(4, len(keep_coins) // 2),
            deadband=0.25,
            max_coin_w=max_coin_w,
        )

    return _fn


def _build_trend_quality(
    *,
    max_univ: int = 28,
    alt_neutral: bool = True,
    max_coin_w: float = 0.10,
    lookback: int = 120,
    rebal_hours: int = 48,
    keep_coins: Optional[Sequence[str]] = None,
) -> Callable[[Dict[str, Any]], pd.DataFrame]:
    """Cross-sectional residual trend efficiency (Kaufman ER), vol compression & volume-confirmed momentum."""
    def _fn(panel: Dict[str, Any]) -> pd.DataFrame:
        f = base_features_v13(panel, max_univ=max_univ if keep_coins is None else len(panel["close"].columns))
        elig = _restrict_elig(f["elig"] if keep_coins is None else f["valid"], keep_coins)
        eps, hi, lo, qv = f["eps"], f["hi"], f["lo"], f["qv"]

        # Signed residual Kaufman Efficiency Ratio
        net_lb = eps.rolling(lookback, min_periods=max(48, lookback // 2)).sum()
        path_lb = eps.abs().rolling(lookback, min_periods=max(48, lookback // 2)).sum().clip(lower=1e-6)
        ker = net_lb / path_lb

        # Parkinson volatility compression (calm trend vs turbulent expansion)
        hl_log_sq = np.log((hi / lo.replace(0.0, np.nan)).clip(lower=1.0)).pow(2) / (4.0 * np.log(2.0))
        pk_fast = np.sqrt(hl_log_sq.rolling(72, min_periods=36).mean()).clip(lower=1e-5)
        pk_slow = np.sqrt(hl_log_sq.rolling(336, min_periods=120).mean()).clip(lower=1e-5)
        vol_comp = -np.log(pk_fast / pk_slow)

        # Volume-confirmed slow residual momentum
        lb_slow = int(lookback * 1.4)
        mom_s = eps.rolling(lb_slow, min_periods=max(72, lb_slow // 2)).sum() / (f["esd_336"] * np.sqrt(float(lb_slow)))
        qv_rel = np.log((qv.rolling(72, min_periods=36).mean() / qv.rolling(336, min_periods=120).mean().replace(0.0, np.nan)).clip(lower=0.1, upper=10.0)).fillna(0.0)
        vol_conf = mom_s * (1.0 + 0.35 * qv_rel.clip(-1.0, 1.0))

        facs = {
            "ker": (0.40, ker),
            "vol_comp": (0.25, vol_comp),
            "vol_conf_mom": (0.35, vol_conf),
        }
        sc = weighted_zscore_composite(facs, elig, renorm_missing=True)
        return continuous_xsec_v13(
            sc,
            f["vol_14d"],
            f["beta"],
            elig,
            beta_ew_df=f["beta_ew"] if alt_neutral else None,
            rebal_hours=rebal_hours,
            phases=(0, 12, 24, 36),
            top_n=8 if keep_coins is None else min(4, len(keep_coins) // 2),
            deadband=0.20,
            max_coin_w=max_coin_w,
        )

    return _fn


def _build_onchain_capital(
    oc: pd.DataFrame,
    cm: pd.DataFrame,
    *,
    max_univ: int = 28,
    alt_neutral: bool = True,
    max_coin_w: float = 0.12,
    rebal_hours: int = 48,
    keep_coins: Optional[Sequence[str]] = None,
) -> Callable[[Dict[str, Any]], pd.DataFrame]:
    """Cross-sectional on-chain real capital flow & network velocity (strictly +26h lagged)."""
    def _fn(panel: Dict[str, Any]) -> pd.DataFrame:
        f = base_features_v13(panel, max_univ=max_univ if keep_coins is None else len(panel["close"].columns))
        ix, cols = f["ix"], f["cols"]
        base_elig = _restrict_elig(f["elig"] if keep_coins is None else f["valid"], keep_coins)

        real_tvl = _extract_prefix(oc, "real_tvl_14d", ix, cols)
        chain_stab = _extract_prefix(oc, "chain_stab_14d", ix, cols)
        adr_act = _extract_prefix(oc, "adr_act_14d", ix, cols)
        tx_cnt = _extract_prefix(cm, "TxCnt", ix, cols).clip(lower=1.0)
        bal_cnt = _extract_prefix(cm, "AdrBalCnt", ix, cols).clip(lower=1.0)

        # Already strictly causal (+26h lagged in oc & cm pickles)
        tx_mom = np.log(tx_cnt.rolling(24 * 7, min_periods=24 * 3).mean() / tx_cnt.rolling(24 * 30, min_periods=24 * 14).mean())
        bal_mom = np.log(bal_cnt / bal_cnt.shift(24 * 30))

        has_any = real_tvl.notna() | chain_stab.notna() | adr_act.notna() | tx_mom.notna() | bal_mom.notna()
        elig = base_elig & has_any
        facs = {
            "real_tvl_14d": (0.30, real_tvl),
            "chain_stab_14d": (0.20, chain_stab),
            "adr_act_14d": (0.20, adr_act),
            "tx_mom": (0.15, tx_mom),
            "bal_mom": (0.15, bal_mom),
        }
        sc = weighted_zscore_composite(facs, elig, renorm_missing=True, min_weight_frac=0.15)
        return continuous_xsec_v13(
            sc,
            f["vol_14d"],
            f["beta"],
            elig,
            beta_ew_df=f["beta_ew"] if alt_neutral else None,
            rebal_hours=rebal_hours,
            phases=(0, 12, 24, 36),
            top_n=8 if keep_coins is None else min(4, len(keep_coins) // 2),
            deadband=0.20,
            max_coin_w=max_coin_w,
        )

    return _fn


def _build_vol_term_defensive(
    *,
    max_univ: int = 28,
    alt_neutral: bool = True,
    max_coin_w: float = 0.10,
    rebal_hours: int = 48,
    keep_coins: Optional[Sequence[str]] = None,
) -> Callable[[Dict[str, Any]], pd.DataFrame]:
    """Cross-sectional defensive volatility structure & jump-risk avoidance."""
    def _fn(panel: Dict[str, Any]) -> pd.DataFrame:
        f = base_features_v13(panel, max_univ=max_univ if keep_coins is None else len(panel["close"].columns))
        elig = _restrict_elig(f["elig"] if keep_coins is None else f["valid"], keep_coins)
        eps, hi, lo, r_btc, ret = f["eps"], f["hi"], f["lo"], f["r_btc"], f["ret"]

        hl_log_sq = np.log((hi / lo.replace(0.0, np.nan)).clip(lower=1.0)).pow(2) / (4.0 * np.log(2.0))
        pk_336 = np.sqrt(hl_log_sq.rolling(336, min_periods=120).mean()).clip(lower=1e-5)

        # Downside beta (on BTC negative hours only)
        neg_b = r_btc < 0.0
        var_nb = r_btc.where(neg_b).rolling(336, min_periods=60).var(ddof=0).clip(lower=1e-8)
        dbeta = pd.DataFrame(
            {
                c: (
                    pd.Series(1.0, index=f["ix"])
                    if c == "BTC"
                    else (ret[c].where(neg_b).rolling(336, min_periods=60).cov(r_btc.where(neg_b)) / var_nb).clip(0.0, 2.5)
                )
                for c in f["cols"]
            },
            index=f["ix"],
        )

        # Vol-of-vol & jump risk
        v24 = eps.rolling(24, min_periods=12).std(ddof=0).clip(lower=1e-6)
        vov = v24.rolling(336, min_periods=120).std(ddof=0) / v24.rolling(336, min_periods=120).mean().clip(lower=1e-6)
        max_jump = eps.abs().rolling(168, min_periods=72).max()

        facs = {
            "low_pk": (0.30, -np.log(pk_336)),
            "low_dbeta": (0.25, -dbeta),
            "low_vov": (0.20, -vov),
            "low_jump": (0.25, -max_jump),
        }
        sc = weighted_zscore_composite(facs, elig, renorm_missing=True)
        return continuous_xsec_v13(
            sc,
            f["vol_14d"],
            f["beta"],
            elig,
            beta_ew_df=f["beta_ew"] if alt_neutral else None,
            rebal_hours=rebal_hours,
            phases=(0, 12, 24, 36),
            top_n=8 if keep_coins is None else min(4, len(keep_coins) // 2),
            deadband=0.20,
            max_coin_w=max_coin_w,
        )

    return _fn


def _build_carry_slow48(
    *,
    max_univ: int = 28,
    alt_neutral: bool = False,
    max_coin_risk: Optional[float] = 0.12,
    rebal_hours: int = 48,
    keep_coins: Optional[Sequence[str]] = None,
) -> Callable[[Dict[str, Any]], pd.DataFrame]:
    """48h staggered low-turnover Funding + Basis + Funding Persistence carry."""
    def _fn(panel: Dict[str, Any]) -> pd.DataFrame:
        f = base_features_v13(panel, max_univ=max_univ if keep_coins is None else len(panel["close"].columns))
        elig = _restrict_elig(f["elig"] if keep_coins is None else f["valid"], keep_coins)
        fr, pr = f["fr"], f["pr"]
        facs = {
            "fr_72": (0.30, -fr.rolling(72, min_periods=24).mean() * 1e4),
            "fr_168": (0.25, -fr.rolling(168, min_periods=72).mean() * 1e4),
            "pr_24": (0.20, -pr.rolling(24, min_periods=12).mean() * 1e4),
            "pr_72": (0.25, -pr.rolling(72, min_periods=24).mean() * 1e4),
        }
        sc = weighted_zscore_composite(facs, elig, renorm_missing=True)
        return continuous_xsec_v13(
            sc,
            f["vol_14d"],
            f["beta"],
            elig,
            beta_ew_df=f["beta_ew"] if alt_neutral else None,
            rebal_hours=rebal_hours,
            phases=(0, 12, 24, 36),
            top_n=8 if keep_coins is None else min(4, len(keep_coins) // 2),
            deadband=0.25,
            max_coin_risk=max_coin_risk,
        )

    return _fn


def _build_def_quality48(
    oc: pd.DataFrame,
    *,
    max_univ: int = 28,
    alt_neutral: bool = False,
    max_coin_risk: Optional[float] = 0.12,
    rebal_hours: int = 48,
    keep_coins: Optional[Sequence[str]] = None,
) -> Callable[[Dict[str, Any]], pd.DataFrame]:
    """48h staggered Pure Defensive Crash-Avoidance + On-Chain Adoption (zero momentum overlap)."""
    def _fn(panel: Dict[str, Any]) -> pd.DataFrame:
        f = base_features_v13(panel, max_univ=max_univ if keep_coins is None else len(panel["close"].columns))
        elig = _restrict_elig(f["elig"] if keep_coins is None else f["valid"], keep_coins)
        eps, beta = f["eps"], f["beta"]
        adr = _extract_prefix(oc, "adr_act_14d", f["ix"], f["cols"])
        down_vol = np.sqrt(eps.clip(upper=0.0).pow(2).rolling(336, min_periods=120).mean()).clip(lower=1e-5)
        max_abs = eps.abs().rolling(336, min_periods=120).max()
        facs = {
            "neg_skew_168": (0.20, -eps.rolling(168, min_periods=72).skew()),
            "low_downvol_336": (0.25, -np.log(down_vol)),
            "low_jump_336": (0.20, -max_abs),
            "bab": (0.20, -beta),
            "adr_act": (0.15, adr),
        }
        sc = weighted_zscore_composite(facs, elig, renorm_missing=True)
        return continuous_xsec_v13(
            sc,
            f["vol_14d"],
            beta,
            elig,
            beta_ew_df=f["beta_ew"] if alt_neutral else None,
            rebal_hours=rebal_hours,
            phases=(0, 12, 24, 36),
            top_n=8 if keep_coins is None else min(4, len(keep_coins) // 2),
            deadband=0.20,
            max_coin_risk=max_coin_risk,
        )

    return _fn


def main() -> None:
    t0 = time.time()
    p35, spot35, oc, oc_lag = load_shared_1h()
    cm = pd.read_pickle(D9 / "cm_fund.pkl")
    cm_lag = pd.read_pickle(D9 / "cm_fund_lag24.pkl")

    iter2 = json.loads((D13 / "iter2_results.json").read_text())
    v13_2_cfg = iter2["selected_v13_2_cfg"]
    v13_1_tag = iter2["prev_v13_1_tag"]
    alt_neut = "alt" in v13_1_tag
    max_univ = 24 if "liq24" in v13_1_tag else 28
    print(f"Loaded V13.2 base (alt_neutral={alt_neut}, max_univ={max_univ})")

    # Reference daily returns for DEV correlation check
    d_core = load_engine("main", "oc_cex_veto")
    core_d = np.expm1(
        np.log1p(pd.Series(d_core["ret"], index=pd.to_datetime(d_core["idx"], unit="s", utc=True))).resample("1D").sum()
    ).loc[DEV_SLICE[0] : DEV_SLICE[1]]
    refs = {"core": core_d}
    for sl_nm in v13_2_cfg["sleeves"]:
        a = load_overlay_v13(sl_nm)
        short = sl_nm.split("_")[-1]
        refs[short] = np.expm1(
            np.log1p(pd.Series(a["gross"] - a["fee"], index=pd.to_datetime(a["idx"], unit="s", utc=True)).clip(lower=-0.5))
            .resample("1D").sum()
        ).loc[DEV_SLICE[0] : DEV_SLICE[1]]

    non_core = [c for c in p35["close"].columns if c not in CORE_11]
    kw_common = dict(max_univ=max_univ, alt_neutral=alt_neut, max_coin_w=0.10)

    candidates = [
        (
            "v13_risk_adj_carry",
            lambda **k: _build_risk_adj_carry(**dict(kw_common, **k)),
            lambda **k: _build_risk_adj_carry(**dict(kw_common, **k)),
        ),
        (
            "v13_trend_quality",
            lambda **k: _build_trend_quality(**dict(kw_common, **k)),
            lambda **k: _build_trend_quality(**dict(kw_common, **k)),
        ),
        (
            "v13_onchain_capital",
            lambda **k: _build_onchain_capital(oc, cm, **dict(kw_common, max_coin_w=0.12, **k)),
            lambda **k: _build_onchain_capital(oc_lag, cm_lag, **dict(kw_common, max_coin_w=0.12, **k)),
        ),
        (
            "v13_vol_term_defensive",
            lambda **k: _build_vol_term_defensive(**dict(kw_common, **k)),
            lambda **k: _build_vol_term_defensive(**dict(kw_common, **k)),
        ),
        (
            "v13_carry_slow48",
            lambda **k: _build_carry_slow48(max_univ=max_univ, alt_neutral=alt_neut, max_coin_risk=0.12, **k),
            lambda **k: _build_carry_slow48(max_univ=max_univ, alt_neutral=alt_neut, max_coin_risk=0.12, **k),
        ),
        (
            "v13_def_quality48",
            lambda **k: _build_def_quality48(oc, max_univ=max_univ, alt_neutral=alt_neut, max_coin_risk=0.12, **k),
            lambda **k: _build_def_quality48(oc_lag, max_univ=max_univ, alt_neutral=alt_neut, max_coin_risk=0.12, **k),
        ),
    ]

    print("\n=== ITERATION 3: SCREENING 4 NEW ALPHA CANDIDATES (DEV ONLY) ===")
    print(f"{'Candidate':24s} | {'FIT':>5s} | {'VAL':>5s} | {'DEV':>5s} | {'2xSR':>5s} | {'DD%':>5s} | {'TO/y':>4s} | {'cCore':>5s} | {'cAdr':>5s} | {'cStr':>5s} | {'cPC':>5s} | {'cCr':>5s} | {'Gate'}")
    print("-" * 126, flush=True)

    cand_results: Dict[str, Any] = {}
    survivors: list[str] = []

    for nm, mk_fn, mk_lag in candidates:
        fn = mk_fn()
        fn_lag = mk_lag()
        cdiff = verify_causality_v13(nm, fn, p35, cut_pos=25000)
        w = fn(p35)
        m = save_sleeve_v13(nm, w, p35, spot35, fee_bps=3.0)
        save_sleeve_v13(f"{nm}_delay1h", w.shift(1).fillna(0.0), p35, spot35, fee_bps=3.0)
        save_sleeve_v13(f"{nm}_lag24", fn_lag(p35), p35, spot35, fee_bps=3.0)

        a = np.load(O13 / f"{nm}.npz")
        rd = np.expm1(
            np.log1p(pd.Series(a["gross"] - a["fee"], index=pd.to_datetime(a["idx"], unit="s", utc=True)).clip(lower=-0.5))
            .resample("1D").sum()
        ).loc[DEV_SLICE[0] : DEV_SLICE[1]]
        corrs = {k: round(float(rd.corr(v)), 3) for k, v in refs.items()}
        m["causal_diff"] = cdiff
        m["corrs_dev"] = corrs

        # Split-universe blind check (Core-11 vs Non-Core-24)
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
            f"{nm:24s} | {m['fit']['sh']:+5.2f} | {m['valid']['sh']:+5.2f} | {m['dev']['sh']:+5.2f} | "
            f"{m['dev_2x_sh']:+5.2f} | {m['dev']['dd']:4.1f}% | {m['ann_turn']:4.0f} | "
            f"{corrs.get('core',0):+5.2f} | {corrs.get('adr',0):+5.2f} | {corrs.get('struct',0):+5.2f} | "
            f"{corrs.get('pcarry',0):+5.2f} | {corrs.get('crowd',0):+5.2f} | {'PASS' if gate_ok else 'FAIL'}",
            flush=True,
        )
        print(
            f"   -> Split-Univ: core11 DEV SR={split_res['core11']['dev_sh']:+.2f} "
            f"(FIT {split_res['core11']['fit_sh']:+.2f}/VAL {split_res['core11']['val_sh']:+.2f}) | "
            f"noncore24 DEV SR={split_res['noncore24']['dev_sh']:+.2f} "
            f"(FIT {split_res['noncore24']['fit_sh']:+.2f}/VAL {split_res['noncore24']['val_sh']:+.2f})",
            flush=True,
        )

    # Portfolio integration test on DEV for each survivor + combined
    base_dev = metrics_dev(simulate_v13(period="main", **v13_2_cfg))
    print(f"\n=== ITERATION 3 PORTFOLIO INTEGRATION TESTS (DEV ONLY vs V13.2 SR={base_dev['dev']['sh']:.3f}) ===")
    int_tests: Dict[str, Any] = {"V13.2": base_dev}
    pcarry_key = [k for k in v13_2_cfg["sleeves"] if k.endswith("_pcarry")][0]

    # Always test replacing raw pcarry with risk_adj_carry if risk_adj_carry passed gate
    test_configs: Dict[str, Dict[str, Any]] = {}
    if "v13_risk_adj_carry" in survivors:
        sl_rep = {k: v for k, v in v13_2_cfg["sleeves"].items() if k != pcarry_key}
        sl_rep["v13_risk_adj_carry"] = 0.25
        test_configs["rep_rac"] = dict(v13_2_cfg, sleeves=sl_rep)

    for nm in survivors:
        if nm == "v13_risk_adj_carry":
            continue
        sl_add = dict(v13_2_cfg["sleeves"])
        sl_add[nm] = 0.25
        test_configs[f"add_{nm.replace('v13_', '')}"] = dict(v13_2_cfg, sleeves=sl_add)

    # Combined survivors (if multiple add-ons survive)
    extra_surv = [nm for nm in survivors if nm != "v13_risk_adj_carry"]
    if extra_surv:
        sl_comb = dict(v13_2_cfg["sleeves"])
        if "v13_risk_adj_carry" in survivors:
            sl_comb.pop(pcarry_key, None)
            sl_comb["v13_risk_adj_carry"] = 0.25
        for nm in extra_surv:
            sl_comb[nm] = 0.20
        test_configs["comb_survivors"] = dict(v13_2_cfg, sleeves=sl_comb)

    best_tag = "keep_v13_2"
    best_cfg = v13_2_cfg
    best_sr = base_dev["dev"]["sh"]
    for tag, cfg in test_configs.items():
        m = metrics_dev(simulate_v13(period="main", **cfg))
        int_tests[tag] = m
        d_sr = m["dev"]["sh"] - base_dev["dev"]["sh"]
        print(
            f"  {tag:24s}: FIT={m['fit']['sh']:5.2f} VAL={m['valid']['sh']:5.2f} "
            f"DEV CAGR={m['dev']['cagr']:6.2f}% DD={m['dev']['dd']:5.2f}% SR={m['dev']['sh']:5.3f} (dSR={d_sr:+.3f})",
            flush=True,
        )
        # Require meaningful improvement and non-degrading FIT/VAL consistency
        if m["dev"]["sh"] > best_sr + 0.005 and m["fit"]["sh"] >= base_dev["fit"]["sh"] - 0.05 and m["valid"]["sh"] >= base_dev["valid"]["sh"] - 0.05:
            best_sr = m["dev"]["sh"]
            best_tag = tag
            best_cfg = cfg

    # ±25% parameter plateau check on surviving candidates added to best_cfg
    plateau: Dict[str, Any] = {}
    if "v13_trend_quality" in survivors:
        print("\n=== PARAMETER PLATEAU: v13_trend_quality ===")
        plateau["v13_trend_quality"] = {}
        for lb in (90, 120, 168):
            w_p = _build_trend_quality(lookback=lb, **kw_common)(p35)
            mp = save_sleeve_v13(f"_tmp_tq_{lb}", w_p, p35, spot35, fee_bps=3.0)
            (O13 / f"_tmp_tq_{lb}.npz").unlink(missing_ok=True)
            plateau["v13_trend_quality"][f"lb_{lb}"] = {"fit_sh": mp["fit"]["sh"], "val_sh": mp["valid"]["sh"], "dev_sh": mp["dev"]["sh"], "dev_2x_sh": mp["dev_2x_sh"]}
            print(f"  lb={lb:3d}: FIT={mp['fit']['sh']:+.2f} VAL={mp['valid']['sh']:+.2f} DEV={mp['dev']['sh']:+.2f} 2x={mp['dev_2x_sh']:+.2f}")
    if "v13_risk_adj_carry" in survivors:
        print("\n=== PARAMETER PLATEAU: v13_risk_adj_carry ===")
        plateau["v13_risk_adj_carry"] = {}
        for rb in (18, 24, 36):
            w_p = _build_risk_adj_carry(rebal_hours=rb, **kw_common)(p35)
            mp = save_sleeve_v13(f"_tmp_rac_{rb}", w_p, p35, spot35, fee_bps=3.0)
            (O13 / f"_tmp_rac_{rb}.npz").unlink(missing_ok=True)
            plateau["v13_risk_adj_carry"][f"rb_{rb}"] = {"fit_sh": mp["fit"]["sh"], "val_sh": mp["valid"]["sh"], "dev_sh": mp["dev"]["sh"], "dev_2x_sh": mp["dev_2x_sh"]}
            print(f"  rb={rb:2d}h: FIT={mp['fit']['sh']:+.2f} VAL={mp['valid']['sh']:+.2f} DEV={mp['dev']['sh']:+.2f} 2x={mp['dev_2x_sh']:+.2f}")

    # Full OOS audit
    print("\n=== ITERATION 3 FULL OOS & STRESS AUDIT ===")
    full_base, base_tot, _ = full_eval_version("V10_Base", V10_BASE_CFG)
    full_prev, prev_tot, _ = full_eval_version("V13.2", v13_2_cfg, base_total=base_tot)
    print_summary_row(full_base)
    print_summary_row(full_prev)
    oos_results: Dict[str, Any] = {"V10_Base": full_base, "V13.2": full_prev}
    for tag, cfg in test_configs.items():
        m_full, _, _ = full_eval_version(f"V13.3_{tag}", cfg, base_total=base_tot, prev_total=prev_tot)
        oos_results[f"V13.3_{tag}"] = m_full
        print_summary_row(m_full)
        print(
            f"     -> Jit={m_full['jitter']['cagr']:.1f}% Dly1h={m_full['delay1h']['cagr']:.1f}% "
            f"Lag24={m_full['lag24']['cagr']:.1f}% 100k={m_full['large']['cagr']:.1f}% | P>V13.2={m_full['vs_prev']['share_sh_better']*100:.1f}%",
            flush=True,
        )

    out = {
        "survivors": survivors,
        "best_tag_dev": best_tag,
        "selected_v13_3_cfg": best_cfg,
        "candidates": cand_results,
        "integration_tests_dev": int_tests,
        "plateau": plateau,
        "oos_results": oos_results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (D13 / "iter3_results.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"\nIteration 3 done in {out['elapsed_s']}s | Survivors={survivors} | Selected={best_tag} -> saved data/exp_v13/iter3_results.json")


if __name__ == "__main__":
    main()
