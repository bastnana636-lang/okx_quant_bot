"""Round 1 V9: Build & evaluate truly non-OHLCV orthogonal alphas + 65-coin breadth expansion.

STRICTLY DEV ONLY (FIT 2023-07..2025-06 | VAL 2025-07-15..2026-03).
NO BEAR_2022, RECENT_OOS, or DEC_2026 metrics are ever printed or inspected here!
All signs are strictly pre-registered from economic theory (zero post-hoc sign flipping).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "scripts/exp_v8", ROOT / "scripts/exp_v7", ROOT / "scripts/exp_v5", ROOT / "scripts/exp_v4", ROOT / "scripts/exp_v3", ROOT):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from common_v8 import (  # noqa: E402
    D8,
    DEV_SLICE,
    FIT_SLICE,
    VAL_SLICE,
    load_engine,
    load_overlay,
    load_shared_1h,
    save_sleeve_v8,
    truncate_panel,
)
from engines_v4 import _zscore_rows  # noqa: E402
from r1_sleeves import _base_features, _continuous_xsec_tranches, _extract_adr, _vol_stabilize_weights  # noqa: E402

D9 = ROOT / "data/exp_v9"
O9 = D9 / "overlays"
O9.mkdir(parents=True, exist_ok=True)


def _trunc_df(obj: Any, end_idx: int) -> Any:
    if isinstance(obj, dict):
        return {k: (v.iloc[:end_idx].copy() if isinstance(v, pd.DataFrame) else v) for k, v in obj.items()}
    if isinstance(obj, pd.DataFrame):
        return obj.iloc[:end_idx].copy()
    return obj


def _verify_causality_v9(name: str, fn: Callable[[Dict[str, Any]], pd.DataFrame], panel: Dict[str, Any], cut_pos: int = 25000, tol: float = 1e-10) -> None:
    w_full = fn(panel)
    p_cut = truncate_panel(panel, cut_pos)
    w_cut = fn(p_cut)
    a = w_full.iloc[: cut_pos - 1].fillna(0.0).to_numpy(dtype=np.float64)
    b = w_cut.iloc[: cut_pos - 1].fillna(0.0).to_numpy(dtype=np.float64)
    diff = float(np.max(np.abs(a - b)))
    assert diff <= tol, f"CAUSALITY VIOLATION in {name}: max_diff={diff:.3e}"


# ==================== Family 1: POS_CROWD (Binance 35-Coin Metrics) ====================

def _pos_scores(f: Dict[str, Any], met: Dict[str, pd.DataFrame], extra_lag: int = 1) -> Dict[str, pd.DataFrame]:
    ix, cols, elig = f["ix"], f["cols"], f["elig"]

    def get_m(k: str) -> pd.DataFrame:
        return met[k].reindex(index=ix, columns=cols).shift(extra_lag)

    glob_ls = get_m("glob_ls").clip(lower=1e-4)
    top_pos_ls = get_m("top_pos_ls").clip(lower=1e-4)
    oi_usd = get_m("oi_usd").clip(lower=1.0)
    qv24 = f["qv"].rolling(24, min_periods=12).sum().replace(0.0, np.nan)
    ret72 = f["ret"].rolling(72, min_periods=36).sum()

    # 1. Pure Retail Contrarian: fade crowded retail long/short ratio
    f_retail = -np.log(glob_ls).rolling(24, min_periods=12).mean()
    f_retail_72 = -np.log(glob_ls).rolling(72, min_periods=24).mean()
    # 2. Whale vs Retail Divergence: smart money positioning minus retail positioning + 72h whale accumulation
    f_wvr = (np.log(top_pos_ls) - np.log(glob_ls)).rolling(24, min_periods=12).mean()
    f_whale_chg = np.log(top_pos_ls / top_pos_ls.shift(72)).rolling(12, min_periods=6).mean()
    # 3. OI Pressure: prefer low trapped leverage (OI/Vol) & fade leveraged chasing (dOI * sign(ret))
    f_oi_vol = -np.log(oi_usd / qv24).rolling(24, min_periods=12).mean()
    f_oi_chase = -(np.log(oi_usd / oi_usd.shift(72)) * np.sign(ret72)).rolling(12, min_periods=6).mean()

    def z(x):
        return _zscore_rows(x.where(elig)).fillna(0.0)

    s_retail = (0.5 * z(f_retail) + 0.5 * z(f_retail_72)).where(elig)
    s_wvr = (0.65 * z(f_wvr) + 0.35 * z(f_whale_chg)).where(elig)
    s_oi = (0.4 * z(f_oi_vol) + 0.3 * z(f_oi_chase) + 0.3 * z(f_retail_72)).where(elig)
    s_combo = ((s_retail.fillna(0.0) + s_wvr.fillna(0.0) + s_oi.fillna(0.0)) / 3.0).where(elig)
    return {"retail": s_retail, "wvr": s_wvr, "oi": s_oi, "combo": s_combo}


# ==================== Family 2: ONCHAIN_FUND (CoinMetrics Fundamental Valuation) ====================

def _extract_cm(cm: pd.DataFrame, prefix: str, ix: pd.DatetimeIndex, cols: Sequence[str]) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=ix, columns=list(cols), dtype=np.float64)
    for c in cols:
        col = f"{prefix}_{c}"
        if col in cm.columns:
            out[c] = cm[col].reindex(ix).to_numpy(dtype=np.float64)
    return out


def _onchain_fund_builder(cm_df: pd.DataFrame, mode: str) -> Callable[[Dict[str, Any]], pd.DataFrame]:
    def _fn(panel: Dict[str, Any]) -> pd.DataFrame:
        f = _base_features(panel, max_univ=28)
        ix, cols, elig = f["ix"], f["cols"], f["elig"]
        cm_sub = cm_df.reindex(ix)
        mvrv = _extract_cm(cm_sub, "CapMVRVCur", ix, cols).clip(lower=1e-4)
        mcap = _extract_cm(cm_sub, "CapMrktCurUSD", ix, cols).clip(lower=1.0)
        bal = _extract_cm(cm_sub, "AdrBalCnt", ix, cols).clip(lower=1.0)
        tx = _extract_cm(cm_sub, "TxCnt", ix, cols).clip(lower=1.0)
        act = _extract_cm(cm_sub, "AdrActCnt", ix, cols).clip(lower=1.0)

        def z(x):
            return _zscore_rows(x.where(elig)).fillna(0.0)

        if mode == "mvrv_value":
            # Pre-registered fundamental value + adoption growth
            f_val = -np.log(mvrv)
            f_nvt = -np.log(mcap / act)
            f_bal_g = np.log(bal / bal.shift(24 * 30))
            f_tx_g = np.log(tx / tx.shift(24 * 14))
            # Only score coins that actually have at least one CM metric!
            has_cm = mvrv.notna() | mcap.notna() | bal.notna()
            sc = (0.35 * z(f_val) + 0.25 * z(f_nvt) + 0.20 * z(f_bal_g) + 0.20 * z(f_tx_g)).where(elig & has_cm)
        else:
            # turn_mcap: low speculative churn (qvol/mcap) + low MVRV
            qv72 = f["qv"].rolling(72, min_periods=36).sum().replace(0.0, np.nan)
            has_cm = mcap.notna() | mvrv.notna()
            sc = (0.55 * z(-np.log(qv72 / mcap)) + 0.45 * z(-np.log(mvrv))).where(elig & has_cm)
        return _continuous_xsec_tranches(sc, f["vol_14d"], f["beta"], elig & has_cm, rebal_hours=48, phases=(0, 12, 24, 36), top_n=6, deadband=0.20)

    return _fn


# ==================== Family 3: OPTIONS_VRP (Deribit ETH & BTC DVOL) ====================

def _vrp_dir_builder(mv_df: pd.DataFrame, extra_lag: int = 1) -> Callable[[Dict[str, Any]], pd.DataFrame]:
    def _fn(panel: Dict[str, Any]) -> pd.DataFrame:
        ix = panel["index"]
        cols = list(panel["close"].columns)
        mv = mv_df.reindex(ix).shift(extra_lag)
        ret = panel["ret"][cols].fillna(0.0)
        w = pd.DataFrame(0.0, index=ix, columns=cols)
        for coin, dcol in (("BTC", "btc_dvol"), ("ETH", "eth_dvol")):
            if dcol not in mv.columns:
                continue
            dvol = mv[dcol].ffill()
            rv14 = ret[coin].rolling(336, min_periods=120).std(ddof=0) * np.sqrt(8760.0) * 100.0
            vrp = dvol - rv14
            d_dvol = dvol - dvol.shift(72)
            # Pre-registered: high positive VRP + falling IV -> bullish calm carry; negative VRP + rising IV -> bearish stress
            sig = pd.Series(0.0, index=ix)
            sig = sig.where(~((vrp > 5.0) & (d_dvol < 0.0)), 1.0)
            sig = sig.where(~((vrp < -8.0) & (d_dvol > 0.0)), -1.0)
            # Smooth target vol 18% combined (9% per coin)
            rv_frac = (rv14 / 100.0).clip(lower=0.15)
            pos_w = (sig * (0.12 / rv_frac)).clip(-0.45, 0.45)
            w[coin] = pos_w.where(ix.hour % 4 == 0).ffill().fillna(0.0)
        return w.shift(1).fillna(0.0)

    return _fn


def _eth_btc_iv_builder(mv_df: pd.DataFrame, extra_lag: int = 1) -> Callable[[Dict[str, Any]], pd.DataFrame]:
    def _fn(panel: Dict[str, Any]) -> pd.DataFrame:
        ix = panel["index"]
        cols = list(panel["close"].columns)
        mv = mv_df.reindex(ix).shift(extra_lag)
        w = pd.DataFrame(0.0, index=ix, columns=cols)
        ratio = (mv["eth_dvol"] / mv["btc_dvol"].replace(0.0, np.nan)).ffill()
        mu = ratio.rolling(720, min_periods=168).mean()
        sd = ratio.rolling(720, min_periods=168).std(ddof=0).replace(0.0, np.nan)
        z = ((ratio - mu) / sd).clip(-3.5, 3.5).fillna(0.0)
        # Fade extreme ETH IV premium spikes: high ETH/BTC IV -> short ETH, long BTC
        sig = (-np.tanh(z * 0.7)).where(z.abs() > 1.0, 0.0)
        sig = sig.where(ix.hour % 4 == 0).ffill().fillna(0.0)
        w["ETH"] = 0.5 * sig
        w["BTC"] = -0.5 * sig
        return w.shift(1).fillna(0.0)

    return _fn


# ==================== Family 4: MACRO_LIQ (Global Macro, ZERO crypto prices!) ====================

def _macro_dir_builder(mv_df: pd.DataFrame, extra_lag: int = 0) -> Callable[[Dict[str, Any]], pd.DataFrame]:
    def _fn(panel: Dict[str, Any]) -> pd.DataFrame:
        ix = panel["index"]
        cols = list(panel["close"].columns)
        mv = mv_df.reindex(ix).shift(extra_lag).ffill()
        ret = panel["ret"][cols].fillna(0.0)

        def z_ts(s: pd.Series, win: int = 24 * 120) -> pd.Series:
            return ((s - s.rolling(win, min_periods=24 * 30).mean()) / s.rolling(win, min_periods=24 * 30).std(ddof=0).replace(0.0, np.nan)).clip(-3.0, 3.0).fillna(0.0)

        # Pure US macro liquidity score (20 trading days ≈ 480 hours)
        qqq_r = mv["qqq"].pct_change(480, fill_method=None)
        dxy_r = mv["dxy"].pct_change(480, fill_method=None)
        vix_d = mv["vix"] - mv["vix"].shift(480)
        mstr_rel = mv["mstr"].pct_change(480, fill_method=None) - qqq_r
        score = (z_ts(qqq_r) - z_ts(dxy_r) - z_ts(vix_d) + z_ts(mstr_rel)) / 4.0
        sig = np.tanh(score * 1.4).where(ix.hour == 0).ffill().fillna(0.0)

        w = pd.DataFrame(0.0, index=ix, columns=cols)
        for coin in ("BTC", "ETH"):
            rv = (ret[coin].rolling(336, min_periods=120).std(ddof=0) * np.sqrt(8760.0)).clip(lower=0.15)
            w[coin] = (sig * (0.14 / rv)).clip(-0.50, 0.50).where(ix.hour == 0).ffill().fillna(0.0)
        return w.shift(1).fillna(0.0)

    return _fn


# ==================== Family 5: BREADTH_65 (Expanded 65-Coin Universe) ====================

def _restrict_elig(elig: pd.DataFrame, keep_set: Optional[set[str]]) -> pd.DataFrame:
    if keep_set is None:
        return elig
    out = elig.copy()
    for c in out.columns:
        if c not in keep_set:
            out[c] = False
    return out


def _build_xsec_65(panel: Dict[str, Any], oc_df: pd.DataFrame, family: str, max_univ: int = 55, top_n: int = 14, keep_set: Optional[set[str]] = None) -> pd.DataFrame:
    f = _base_features(panel, max_univ=len(panel["close"].columns) if keep_set is not None else max_univ)
    if keep_set is not None:
        elig_sub = _restrict_elig(f["valid"], keep_set)
        qv_30d = f["qv"].rolling(720, min_periods=720).mean().where(elig_sub)
        elig = elig_sub & (qv_30d.rank(axis=1, ascending=False, method="first") <= max_univ)
    else:
        elig = f["elig"]
    eps, esd_120, esd_336, fr, pr, beta = f["eps"], f["esd_120"], f["esd_336"], f["fr"], f["pr"], f["beta"]
    adr = _extract_adr(oc_df, f["ix"], f["cols"])

    def z(x):
        return _zscore_rows(x.where(elig)).fillna(0.0)

    if family == "struct_65":
        down_vol = np.sqrt(eps.clip(upper=0.0).pow(2).rolling(336, min_periods=120).mean()).clip(lower=1e-5)
        facs = [
            (1.0, eps.rolling(240, min_periods=120).sum() / (esd_336 * np.sqrt(240.0))),
            (0.8, -beta),
            (0.6, -eps.rolling(168, min_periods=72).skew()),
            (0.8, -np.log(down_vol)),
            (0.8, -fr.rolling(168, min_periods=72).mean() * 1e4),
            (0.8, adr),
        ]
        rebal_h, phases, db = 48, (0, 12, 24, 36), 0.20
    elif family == "aqr_65":
        facs = [
            (1.0, eps.rolling(120, min_periods=72).sum() / (esd_120 * np.sqrt(120.0))),
            (0.5, -fr.rolling(72, min_periods=24).mean() * 1e4),
            (0.5, -fr.rolling(24, min_periods=12).mean() * 1e4),
            (0.5, -pr.rolling(24, min_periods=12).mean() * 1e4),
            (0.5, -eps.rolling(336, min_periods=120).max()),
            (0.5, -np.log(esd_336)),
            (0.5, adr),
        ]
        rebal_h, phases, db = 24, (0, 6, 12, 18), 0.25
    else:  # perp_carry_65
        facs = [
            (0.45, -fr.rolling(72, min_periods=24).mean() * 1e4),
            (0.25, -fr.rolling(24, min_periods=12).mean() * 1e4),
            (0.30, -pr.rolling(24, min_periods=12).mean() * 1e4),
        ]
        rebal_h, phases, db = 24, (0, 6, 12, 18), 0.25

    w_tot = sum(w for w, _ in facs)
    sc = pd.DataFrame(0.0, index=f["ix"], columns=f["cols"])
    for wt, raw in facs:
        sc = sc + z(raw) * (wt / w_tot)
    return _continuous_xsec_tranches(sc.where(elig), f["vol_14d"], beta, elig, rebal_hours=rebal_h, phases=phases, top_n=top_n, deadband=db)


def main():
    t0 = time.time()
    p35, spot35, oc, oc_lag = load_shared_1h()
    mv = pd.read_pickle(D9 / "macro_vol.pkl")
    mv_lag = pd.read_pickle(D9 / "macro_vol_lag24.pkl")
    cm = pd.read_pickle(D9 / "cm_fund.pkl")
    cm_lag = pd.read_pickle(D9 / "cm_fund_lag24.pkl")
    met_ok = (D9 / "metrics_35_1h.pkl").exists()
    met = pd.read_pickle(D9 / "metrics_35_1h.pkl") if met_ok else None
    met_lag = {k: v.shift(24) for k, v in met.items()} if met_ok else None
    p65_ok = (D9 / "panel_65.pkl").exists()
    p65 = pd.read_pickle(D9 / "panel_65.pkl") if p65_ok else None
    print(f"Loaded V9 datasets in {time.time()-t0:.2f}s | met_35={met_ok} | panel_65={p65_ok} ({len(p65['close'].columns) if p65 else 0} coins)", flush=True)

    # Load V7 core & V8 references for DEV correlation
    d_core = load_engine("main", "oc_cex_veto")
    core_d = np.expm1(np.log1p(pd.Series(d_core["ret"], index=pd.to_datetime(d_core["idx"], unit="s", utc=True))).resample("1D").sum()).loc[DEV_SLICE[0] : DEV_SLICE[1]]
    def _ref_d(nm):
        a = load_overlay(nm)
        s = pd.Series(a["gross"] - a["fee"], index=pd.to_datetime(a["idx"], unit="s", utc=True))
        return np.expm1(np.log1p(s.clip(lower=-0.5)).resample("1D").sum()).loc[DEV_SLICE[0] : DEV_SLICE[1]]

    refs = {"core": core_d, "adr_bl": _ref_d("xsec_adr_blend"), "struct": _ref_d("xsec_struct_slow"), "pcarry": _ref_d("bidir_perp_carry")}

    results: Dict[str, Any] = {}
    daily_map: Dict[str, pd.Series] = dict(refs)

    print("\n=== V9 ROUND 1: NEW ORTHOGONAL ALPHAS (DEV ONLY: FIT 23H2-25H1 | VAL 25.07-26.03) ===")
    print(f"{'Sleeve':22s} | {'FIT SR':>6s} | {'VAL SR':>6s} | {'DEV SR':>6s} | {'CAGR%':>7s} | {'DD%':>5s} | {'2xSR':>6s} | {'TO/y':>5s} | {'cCore':>5s} | {'cStr':>5s} | {'cPC':>5s}", flush=True)
    print("-" * 110, flush=True)

    def _eval_and_save(nm: str, panel_use: Dict[str, Any], fn: Callable[[Dict[str, Any]], pd.DataFrame], fn_lag: Optional[Callable[[Dict[str, Any]], pd.DataFrame]] = None, fee_bps: float = 3.0, check_causality: bool = True) -> None:
        if check_causality:
            _verify_causality_v9(nm, fn, panel_use, cut_pos=25000)
        w = fn(panel_use)
        m = save_sleeve_v8(nm, w, panel_use, spot35, fee_bps=fee_bps, is_carry=False, out_dir=O9)
        save_sleeve_v8(f"{nm}_delay1h", w.shift(1).fillna(0.0), panel_use, spot35, fee_bps=fee_bps, is_carry=False, out_dir=O9)
        if fn_lag is not None:
            save_sleeve_v8(f"{nm}_lag24", fn_lag(panel_use), panel_use, spot35, fee_bps=fee_bps, is_carry=False, out_dir=O9)
        a = np.load(O9 / f"{nm}.npz")
        rs = pd.Series(a["gross"] - a["fee"], index=pd.to_datetime(a["idx"], unit="s", utc=True))
        rd = np.expm1(np.log1p(rs.clip(lower=-0.5)).resample("1D").sum()).loc[DEV_SLICE[0] : DEV_SLICE[1]]
        m["corr_core"] = round(float(rd.corr(refs["core"])), 3)
        m["corr_struct"] = round(float(rd.corr(refs["struct"])), 3)
        m["corr_pcarry"] = round(float(rd.corr(refs["pcarry"])), 3)
        results[nm] = m
        daily_map[nm] = rd
        print(
            f" {nm:21s} | {m['fit']['sh']:+6.3f} | {m['valid']['sh']:+6.3f} | {m['dev']['sh']:+6.3f} | "
            f"{m['dev']['cagr']:+6.1f}% | {m['dev']['dd']:5.1f} | {m['dev_2x_sh']:+6.3f} | "
            f"{m['ann_turn']:5.0f} | {m['corr_core']:+5.2f} | {m['corr_struct']:+5.2f} | {m['corr_pcarry']:+5.2f}",
            flush=True,
        )

    # Family 1: Binance 35-Coin Positioning & OI
    if met_ok:
        for key, nm in [("retail", "v9_retail_contra"), ("wvr", "v9_whale_vs_retail"), ("oi", "v9_oi_pressure"), ("combo", "v9_pos_combo")]:
            def _mk(m_dict, k=key):
                def _f(pan):
                    f = _base_features(pan, max_univ=28)
                    sc = _pos_scores(f, m_dict, extra_lag=1)[k]
                    return _continuous_xsec_tranches(sc, f["vol_14d"], f["beta"], f["elig"], rebal_hours=24, phases=(0, 6, 12, 18), top_n=8, deadband=0.25)
                return _f
            _eval_and_save(nm, p35, _mk(met), _mk(met_lag))

    # Family 2: CoinMetrics Fundamental Valuation
    for mode, nm in [("mvrv_value", "v9_mvrv_value"), ("turn_mcap", "v9_turn_mcap")]:
        _eval_and_save(nm, p35, _onchain_fund_builder(cm, mode), _onchain_fund_builder(cm_lag, mode))

    # Family 3: Deribit ETH & BTC DVOL / VRP
    _eval_and_save("v9_vrp_dir", p35, _vrp_dir_builder(mv), _vrp_dir_builder(mv_lag))
    _eval_and_save("v9_eth_btc_iv", p35, _eth_btc_iv_builder(mv), _eth_btc_iv_builder(mv_lag))

    # Family 4: Global Macro Liquidity (ZERO crypto prices)
    _eval_and_save("v9_macro_dir", p35, _macro_dir_builder(mv), _macro_dir_builder(mv_lag))

    # Family 5: Expanded 65-Coin Universe
    if p65_ok:
        new_coins = set(p65["close"].columns) - set(p35["close"].columns)
        print(f"\n=== BLIND VALIDATION ON {len(new_coins)} BRAND-NEW LEGACY COINS ALONE (DEV ONLY) ===", flush=True)
        for fam in ("struct_65", "aqr_65", "perp_carry_65"):
            w_new = _build_xsec_65(p65, oc, fam, max_univ=30, top_n=8, keep_set=new_coins)
            m_new = save_sleeve_v8(f"_tmp_{fam}", w_new, p65, spot35, fee_bps=3.0, out_dir=O9)
            (O9 / f"_tmp_{fam}.npz").unlink(missing_ok=True)
            print(f"  {fam:16s} [NEW_{len(new_coins)} ONLY]: FIT SR={m_new['fit']['sh']:+5.2f} | VAL SR={m_new['valid']['sh']:+5.2f} | DEV SR={m_new['dev']['sh']:+5.2f} | CAGR={m_new['dev']['cagr']:+6.1f}%", flush=True)

        print(f"\n=== FULL {len(p65['close'].columns)}-COIN EXPANDED SLEEVES (DEV ONLY) ===", flush=True)
        for fam, nm in [("struct_65", "v9_struct_65"), ("aqr_65", "v9_aqr_65"), ("perp_carry_65", "v9_perp_carry_65")]:
            _eval_and_save(
                nm, p65,
                lambda pan, fm=fam: _build_xsec_65(pan, oc, fm, max_univ=55, top_n=14),
                lambda pan, fm=fam: _build_xsec_65(pan, oc_lag, fm, max_univ=55, top_n=14),
                check_causality=(fam == "struct_65"),
            )

    (D9 / "r1_v9_alphas_dev.json").write_text(json.dumps(results, indent=2))
    pd.DataFrame(daily_map).corr().round(3).to_csv(D9 / "r1_v9_corr_dev.csv")
    print(f"\nSaved {D9 / 'r1_v9_alphas_dev.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
