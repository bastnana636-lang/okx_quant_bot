"""Round 1 V10: Pure Account-Crowding Contrarian Sleeves (ZERO price inputs in signals!).

Strictly isolated inside scripts/exp_v10/ and data/exp_v10/.
STRICTLY DEV ONLY (FIT 2023-07..2025-06 | VAL 2025-07-15..2026-03).
NO BEAR_2022, RECENT_OOS, or DEC_2026 metrics are ever printed or inspected here!

Sleeves (all pre-registered contrarian signs, shift(2) total lag, verified by truncation test):
  1. `v10_crowd_contra`: 50% -log(glob_ls)_168h + 50% -log(top_acc_ls)_72h, Dollar+Beta neutral, 48h staggered.
  2. `v10_mkt_crowd_dir`: Market-wide equal-weight 0.5*log(glob_ls)+0.5*log(top_acc_ls) 30d inverted z-score -> BTC+ETH.
  3. `v10_crowd_majors_dir`: Same market-wide crowding z-score -> BTC+ETH+SOL+XRP (breadth check).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "scripts/exp_v9", ROOT / "scripts/exp_v8", ROOT / "scripts/exp_v7", ROOT / "scripts/exp_v5", ROOT / "scripts/exp_v4", ROOT / "scripts/exp_v3", ROOT):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from common_v8 import (  # noqa: E402
    CORE_11,
    DEV_SLICE,
    load_engine,
    load_overlay,
    load_shared_1h,
    save_sleeve_v8,
    truncate_panel,
)
from engines_v4 import _zscore_rows  # noqa: E402
from r1_sleeves import _base_features, _continuous_xsec_tranches  # noqa: E402

D9 = ROOT / "data/exp_v9"
D10 = ROOT / "data/exp_v10"
O10 = D10 / "overlays"
O10.mkdir(parents=True, exist_ok=True)


def _verify_causality_v10(name: str, fn: Callable[[Dict[str, Any]], pd.DataFrame], panel: Dict[str, Any], cut_pos: int = 25000, tol: float = 1e-10) -> None:
    w_full = fn(panel)
    w_cut = fn(truncate_panel(panel, cut_pos))
    a = w_full.iloc[: cut_pos - 1].fillna(0.0).to_numpy(dtype=np.float64)
    b = w_cut.iloc[: cut_pos - 1].fillna(0.0).to_numpy(dtype=np.float64)
    diff = float(np.max(np.abs(a - b)))
    assert diff <= tol, f"CAUSALITY VIOLATION in {name}: max_diff={diff:.3e}"


def _build_crowd_contra(
    met: Dict[str, pd.DataFrame],
    *,
    extra_lag: int = 1,
    smooth_gl: int = 168,
    smooth_ta: int = 72,
    rebal_h: int = 48,
    phases: Sequence[int] = (0, 12, 24, 36),
    top_n: int = 8,
    deadband: float = 0.25,
    keep_coins: Optional[Sequence[str]] = None,
) -> Callable[[Dict[str, Any]], pd.DataFrame]:
    def _fn(panel: Dict[str, Any]) -> pd.DataFrame:
        f = _base_features(panel, max_univ=28 if keep_coins is None else len(panel["close"].columns))
        ix, cols = f["ix"], f["cols"]
        if keep_coins is not None:
            keep_set = set(keep_coins)
            elig = f["valid"].copy()
            for c in elig.columns:
                if c not in keep_set:
                    elig[c] = False
        else:
            elig = f["elig"]
        gl = met["glob_ls"].reindex(index=ix, columns=cols).shift(extra_lag).clip(lower=1e-4)
        ta = met["top_acc_ls"].reindex(index=ix, columns=cols).shift(extra_lag).clip(lower=1e-4)
        f_gl = (-np.log(gl)).rolling(smooth_gl, min_periods=max(12, smooth_gl // 2)).mean()
        f_ta = (-np.log(ta)).rolling(smooth_ta, min_periods=max(12, smooth_ta // 2)).mean()
        sc = (
            0.5 * _zscore_rows(f_gl.where(elig)).fillna(0.0)
            + 0.5 * _zscore_rows(f_ta.where(elig)).fillna(0.0)
        ).where(elig)
        return _continuous_xsec_tranches(sc, f["vol_14d"], f["beta"], elig, rebal_hours=rebal_h, phases=phases, top_n=top_n, deadband=deadband)

    return _fn


def _build_mkt_crowd_dir(
    met: Dict[str, pd.DataFrame],
    *,
    extra_lag: int = 1,
    target_coins: Sequence[str] = ("BTC", "ETH"),
    z_win: int = 720,
    target_vol_per_coin: float = 0.14,
    deadband: float = 0.15,
) -> Callable[[Dict[str, Any]], pd.DataFrame]:
    def _fn(panel: Dict[str, Any]) -> pd.DataFrame:
        f = _base_features(panel, max_univ=28)
        ix, cols, elig, ret = f["ix"], f["cols"], f["elig"], f["ret"]
        gl = np.log(met["glob_ls"].reindex(index=ix, columns=cols).shift(extra_lag).clip(lower=1e-4))
        ta = np.log(met["top_acc_ls"].reindex(index=ix, columns=cols).shift(extra_lag).clip(lower=1e-4))
        crowd_mkt = (0.5 * gl + 0.5 * ta).where(elig).mean(axis=1)
        mu = crowd_mkt.rolling(z_win, min_periods=168).mean()
        sd = crowd_mkt.rolling(z_win, min_periods=168).std(ddof=0).replace(0.0, np.nan)
        z = (-(crowd_mkt - mu) / sd).clip(-3.0, 3.0).fillna(0.0)
        sig_raw = np.tanh(z * 0.85)

        # 4h rebalance with deadband
        hrs = ((ix - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(hours=1)).to_numpy(dtype=np.int64)
        sr = sig_raw.to_numpy(dtype=np.float64)
        sig = np.zeros(len(ix), dtype=np.float64)
        cur = 0.0
        for t in range(168, len(ix)):
            if int(hrs[t]) % 4 == 0 and abs(sr[t] - cur) >= deadband:
                cur = float(sr[t])
            sig[t] = cur
        sig_s = pd.Series(sig, index=ix)

        w = pd.DataFrame(0.0, index=ix, columns=cols)
        max_w = 0.50 if len(target_coins) <= 2 else 0.28
        for coin in target_coins:
            if coin not in cols:
                continue
            rv = (ret[coin].rolling(336, min_periods=120).std(ddof=0) * np.sqrt(8760.0)).clip(lower=0.15)
            w[coin] = (sig_s * (target_vol_per_coin / rv)).clip(-max_w, max_w)
        # Strictly causal shift(1): decided at t-1 close, held during [t, t+1)
        return w.shift(1).fillna(0.0)

    return _fn


def main():
    t0 = time.time()
    p35, spot35, _, _ = load_shared_1h()
    met = pd.read_pickle(D9 / "metrics_35_1h.pkl")
    met_lag = {k: v.shift(24) for k, v in met.items()}
    print(f"Loaded panels & 35-coin metrics in {time.time()-t0:.2f}s", flush=True)

    # Load references for DEV correlation
    d_core = load_engine("main", "oc_cex_veto")
    core_d = np.expm1(np.log1p(pd.Series(d_core["ret"], index=pd.to_datetime(d_core["idx"], unit="s", utc=True))).resample("1D").sum()).loc[DEV_SLICE[0] : DEV_SLICE[1]]
    def _ref_d(nm):
        a = load_overlay(nm)
        s = pd.Series(a["gross"] - a["fee"], index=pd.to_datetime(a["idx"], unit="s", utc=True))
        return np.expm1(np.log1p(s.clip(lower=-0.5)).resample("1D").sum()).loc[DEV_SLICE[0] : DEV_SLICE[1]]

    refs = {"core": core_d, "struct": _ref_d("xsec_struct_slow"), "pcarry": _ref_d("bidir_perp_carry"), "adr_bl": _ref_d("xsec_adr_blend")}

    specs = [
        ("v10_crowd_contra", _build_crowd_contra(met), _build_crowd_contra(met_lag)),
        ("v10_mkt_crowd_dir", _build_mkt_crowd_dir(met, target_coins=("BTC", "ETH"), target_vol_per_coin=0.14), _build_mkt_crowd_dir(met_lag, target_coins=("BTC", "ETH"), target_vol_per_coin=0.14)),
        ("v10_crowd_majors_dir", _build_mkt_crowd_dir(met, target_coins=("BTC", "ETH", "SOL", "XRP"), target_vol_per_coin=0.08), _build_mkt_crowd_dir(met_lag, target_coins=("BTC", "ETH", "SOL", "XRP"), target_vol_per_coin=0.08)),
    ]

    print("\n=== V10 CAUSALITY TRUNCATION CHECKS (cut_pos=25000) ===")
    for nm, fn, _ in specs:
        _verify_causality_v10(nm, fn, p35, cut_pos=25000)
        print(f"  PASS causality: {nm}", flush=True)

    print("\n=== V10 ROUND 1 SLEEVES (DEV ONLY: FIT 23H2-25H1 | VAL 25.07-26.03) ===")
    print(f"{'Sleeve':22s} | {'FIT SR':>6s} | {'VAL SR':>6s} | {'DEV SR':>6s} | {'CAGR%':>7s} | {'DD%':>5s} | {'2xSR':>6s} | {'TO/y':>5s} | {'cCore':>5s} | {'cStr':>5s} | {'cPC':>5s} | {'cAdr':>5s}", flush=True)
    print("-" * 118, flush=True)

    results: Dict[str, Any] = {}
    daily_map: Dict[str, pd.Series] = dict(refs)
    for nm, fn, fn_lag in specs:
        w = fn(p35)
        m = save_sleeve_v8(nm, w, p35, spot35, fee_bps=3.0, is_carry=False, out_dir=O10)
        save_sleeve_v8(f"{nm}_delay1h", w.shift(1).fillna(0.0), p35, spot35, fee_bps=3.0, is_carry=False, out_dir=O10)
        save_sleeve_v8(f"{nm}_lag24", fn_lag(p35), p35, spot35, fee_bps=3.0, is_carry=False, out_dir=O10)

        a = np.load(O10 / f"{nm}.npz")
        rs = pd.Series(a["gross"] - a["fee"], index=pd.to_datetime(a["idx"], unit="s", utc=True))
        rd = np.expm1(np.log1p(rs.clip(lower=-0.5)).resample("1D").sum()).loc[DEV_SLICE[0] : DEV_SLICE[1]]
        m["corr_core"] = round(float(rd.corr(refs["core"])), 3)
        m["corr_struct"] = round(float(rd.corr(refs["struct"])), 3)
        m["corr_pcarry"] = round(float(rd.corr(refs["pcarry"])), 3)
        m["corr_adr"] = round(float(rd.corr(refs["adr_bl"])), 3)
        results[nm] = m
        daily_map[nm] = rd
        print(
            f" {nm:21s} | {m['fit']['sh']:+6.3f} | {m['valid']['sh']:+6.3f} | {m['dev']['sh']:+6.3f} | "
            f"{m['dev']['cagr']:+6.1f}% | {m['dev']['dd']:5.1f} | {m['dev_2x_sh']:+6.3f} | "
            f"{m['ann_turn']:5.0f} | {m['corr_core']:+5.2f} | {m['corr_struct']:+5.2f} | {m['corr_pcarry']:+5.2f} | {m['corr_adr']:+5.2f}",
            flush=True,
        )

    # Split-universe blind verification for v10_crowd_contra (Core 11 vs Non-Core 24)
    non_core = [c for c in p35["close"].columns if c not in CORE_11]
    print("\n=== SPLIT-UNIVERSE CHECK FOR v10_crowd_contra (DEV ONLY) ===")
    split_res: Dict[str, Any] = {}
    for lbl, coins, tn in [("core_11", list(CORE_11), 4), ("noncore_24", non_core, 8)]:
        w_s = _build_crowd_contra(met, top_n=tn, keep_coins=coins)(p35)
        m_s = save_sleeve_v8(f"_tmp_{lbl}", w_s, p35, spot35, fee_bps=3.0, out_dir=O10)
        (O10 / f"_tmp_{lbl}.npz").unlink(missing_ok=True)
        split_res[lbl] = {"fit_sh": m_s["fit"]["sh"], "val_sh": m_s["valid"]["sh"], "dev_sh": m_s["dev"]["sh"], "dev_cagr": m_s["dev"]["cagr"]}
        print(f"  {lbl:11s}: FIT SR={m_s['fit']['sh']:+5.2f} | VAL SR={m_s['valid']['sh']:+5.2f} | DEV SR={m_s['dev']['sh']:+5.2f} | CAGR={m_s['dev']['cagr']:+6.1f}%", flush=True)

    # ±30% Parameter Plateau for v10_crowd_contra
    print("\n=== PARAMETER PLATEAU FOR v10_crowd_contra (DEV ONLY) ===")
    plateau: Dict[str, Any] = {}
    for lbl, kw in [
        ("sm_72_48", dict(smooth_gl=72, smooth_ta=48)),
        ("sm_120_72", dict(smooth_gl=120, smooth_ta=72)),
        ("sm_168_72", dict(smooth_gl=168, smooth_ta=72)),
        ("rb_24h", dict(rebal_h=24, phases=(0, 6, 12, 18))),
        ("top_n_6", dict(top_n=6)),
        ("top_n_10", dict(top_n=10)),
    ]:
        w_p = _build_crowd_contra(met, **kw)(p35)
        m_p = save_sleeve_v8(f"_tmp_{lbl}", w_p, p35, spot35, fee_bps=3.0, out_dir=O10)
        (O10 / f"_tmp_{lbl}.npz").unlink(missing_ok=True)
        plateau[lbl] = {"fit_sh": m_p["fit"]["sh"], "val_sh": m_p["valid"]["sh"], "dev_sh": m_p["dev"]["sh"], "dev_2x_sh": m_p["dev_2x_sh"], "ann_turn": m_p["ann_turn"]}
        print(f"  {lbl:11s}: FIT={m_p['fit']['sh']:+5.2f} | VAL={m_p['valid']['sh']:+5.2f} | DEV={m_p['dev']['sh']:+5.2f} | 2x={m_p['dev_2x_sh']:+5.2f} | TO={m_p['ann_turn']:4.0f}", flush=True)

    (D10 / "r1_v10_dev.json").write_text(json.dumps({"sleeves": results, "split_universe": split_res, "plateau": plateau}, indent=2))
    pd.DataFrame(daily_map).corr().round(3).to_csv(D10 / "r1_v10_corr_dev.csv")
    print(f"\nSaved {D10 / 'r1_v10_dev.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
