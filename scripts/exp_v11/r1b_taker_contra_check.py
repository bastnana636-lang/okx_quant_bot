"""Round 1B V11: Second-stage hypothesis check (labeled transparently as Stage-2 discovery).

Motivation from Round 1:
  - `v11_cvd_mom` (+log(taker_ls)_48h) was consistently NEGATIVE in both FIT (-2.10) & VAL (-1.61).
  - `v11_intrabar_ofi` (+CLV_48h) was consistently NEGATIVE in both FIT (-0.79) & VAL (-3.23).
  - `v11_5m_liq_cascade` (z>=3.0) had positive gross (+1.04bp) across 8742 trades, wiped out by 10bp RT taker fee.

This script tests SLOW, LOW-TURNOVER contrarian versions (48h staggered, matching V10's turnover discipline)
and extreme-tail (z>=4.0) 5m cascades. Clearly flagged as Stage-2 so any winning factor MUST pass
extra-strict out-of-sample verification (BEAR_2022 + RECENT_OOS + DEC26 + 2xFee + +1h delay + bootstrap).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in (
    ROOT / "scripts/exp_v11",
    ROOT / "scripts/exp_v10",
    ROOT / "scripts/exp_v9",
    ROOT / "scripts/exp_v8",
    ROOT / "scripts/exp_v7",
    ROOT / "scripts/exp_v5",
    ROOT / "scripts/exp_v4",
    ROOT / "scripts/exp_v3",
    ROOT,
):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from common_v8 import DEV_SLICE, FIT_SLICE, VAL_SLICE, load_shared_1h  # noqa: E402
from engines_v4 import _zscore_rows  # noqa: E402
from r1_microstructure import (  # noqa: E402
    _eval_1h_sleeve,
    _run_5m_liq_cascade,
    _verify_causality,
)
from r1_sleeves import _base_features, _continuous_xsec_tranches  # noqa: E402

D9 = ROOT / "data/exp_v9"
D11 = ROOT / "data/exp_v11"
O11 = D11 / "overlays"


def _build_taker_contra(met: Dict[str, pd.DataFrame], *, smooth_h: int = 168, rebal_h: int = 48, extra_lag: int = 1) -> Callable[[Dict[str, Any]], pd.DataFrame]:
    def _fn(panel: Dict[str, Any]) -> pd.DataFrame:
        f = _base_features(panel, max_univ=28)
        ix, cols, elig = f["ix"], f["cols"], f["elig"]
        tk = met["taker_ls"].reindex(index=ix, columns=cols).shift(extra_lag).clip(lower=1e-4)
        raw = (-np.log(tk)).rolling(smooth_h, min_periods=max(24, smooth_h // 2)).mean()
        sc = _zscore_rows(raw.where(elig)).where(elig)
        return _continuous_xsec_tranches(sc, f["vol_14d"], f["beta"], elig, rebal_hours=rebal_h, phases=(0, 12, 24, 36), top_n=8, deadband=0.25)
    return _fn


def _build_ofi_contra(*, smooth_h: int = 168, rebal_h: int = 48) -> Callable[[Dict[str, Any]], pd.DataFrame]:
    def _fn(panel: Dict[str, Any]) -> pd.DataFrame:
        f = _base_features(panel, max_univ=28)
        ix, cols, elig = f["ix"], f["cols"], f["elig"]
        h_df = panel["high"].reindex(index=ix, columns=cols)
        l_df = panel["low"].reindex(index=ix, columns=cols)
        c_df = panel["close"].reindex(index=ix, columns=cols)
        qv = panel["qvol"].reindex(index=ix, columns=cols).clip(lower=0.0)
        rng = (h_df - l_df).replace(0.0, np.nan)
        clv = ((2.0 * c_df - h_df - l_df) / rng).clip(-1.0, 1.0).fillna(0.0)
        w_vol = np.log1p(qv)
        ofi_raw = (clv * w_vol).rolling(smooth_h, min_periods=max(24, smooth_h // 2)).sum() / (
            w_vol.rolling(smooth_h, min_periods=max(24, smooth_h // 2)).sum().clip(lower=1.0)
        )
        sc = _zscore_rows((-ofi_raw).where(elig)).where(elig)
        return _continuous_xsec_tranches(sc, f["vol_14d"], f["beta"], elig, rebal_hours=rebal_h, phases=(0, 12, 24, 36), top_n=8, deadband=0.25)
    return _fn


def main() -> int:
    t0 = time.time()
    print("=== V11 Track 1B: Stage-2 Low-Turnover Contrarian Microstructure Check (DEV ONLY) ===")
    panel, _spot, _oc, _oc_lag = load_shared_1h()
    met = pd.read_pickle(D9 / "metrics_35_1h.pkl")

    specs = [
        ("v11b_taker_contra_72", _build_taker_contra(met, smooth_h=72, rebal_h=48)),
        ("v11b_taker_contra_168", _build_taker_contra(met, smooth_h=168, rebal_h=48)),
        ("v11b_taker_contra_240", _build_taker_contra(met, smooth_h=240, rebal_h=48)),
        ("v11b_ofi_contra_72", _build_ofi_contra(smooth_h=72, rebal_h=48)),
        ("v11b_ofi_contra_168", _build_ofi_contra(smooth_h=168, rebal_h=48)),
        ("v11b_ofi_contra_240", _build_ofi_contra(smooth_h=240, rebal_h=48)),
    ]

    results: List[Dict[str, Any]] = []
    dev_rets: Dict[str, pd.Series] = {}

    for name, fn in specs:
        diff = _verify_causality(name, fn, panel, cut_pos=25000, tol=1e-10)
        w = fn(panel)
        res = _eval_1h_sleeve(name, w, panel, fee_bps=4.0)
        res["causality_max_diff"] = diff
        res["stage2_exploratory"] = True
        dev_rets[name] = res.pop("_dev_ret")
        gross_h = res.pop("_gross_h")
        fee_h = res.pop("_fee_h")
        w_save = res.pop("_w")
        results.append(res)
        flag = "PASS" if res["passed_dev_gate"] else "FAIL"
        print(
            f"  [{flag}] {name:<22} FIT={res['fit_sr']:+.3f} VAL={res['val_sr']:+.3f} "
            f"DEV={res['dev_sr']:+.3f} 2xSR={res['dev_2x_sr']:+.3f} "
            f"CAGR={res['dev_cagr_pct']:+.1f}% DD={res['dev_max_dd_pct']:.1f}% TO={res['annual_turnover_x']:.0f}x"
        )
        if res["passed_dev_gate"]:
            np.savez_compressed(
                O11 / f"{name}.npz",
                idx=(panel["index"].asi8 // 10**9).astype(np.int64),
                syms=np.array(list(panel["close"].columns)),
                w=w_save.to_numpy(dtype=np.float32),
                gross=gross_h.to_numpy(dtype=np.float64),
                fee=fee_h.to_numpy(dtype=np.float64),
            )

    # Check extreme-tail 5m liquidation cascades (z>=4.0, both Taker 5bp and Maker 2bp)
    for label, zt, fee_bps in [
        ("v11b_5m_liq_z4_taker5", 4.0, 5.0),
        ("v11b_5m_liq_z4_maker2", 4.0, 2.0),
        ("v11b_5m_liq_z45_maker2", 4.5, 2.0),
    ]:
        r5 = _run_5m_liq_cascade(
            z_thresh=zt, vol_mult=4.0, wick_min=0.40, hold_bars=24, atr_stop_mult=2.5, fee_bps_per_side=fee_bps
        )
        r5["name"] = label
        r5["stage2_exploratory"] = True
        r5.pop("_dev_ret", None)
        results.append(r5)
        flag5 = "PASS" if r5["passed_dev_gate"] else "FAIL"
        print(
            f"  [{flag5}] {label:<22} n={r5['n_trades']:4d} WR={r5.get('win_rate_pct', 0):.1f}% "
            f"gross={r5.get('avg_gross_bps', 0):+.2f}bp net={r5.get('avg_net_bps', 0):+.2f}bp "
            f"FIT={r5.get('fit_sr', 0):+.3f} VAL={r5.get('val_sr', 0):+.3f} DEV={r5.get('dev_sr', 0):+.3f}"
        )

    # Correlation vs V10 sleeves (including v10_crowd_contra!)
    v10_d = pd.read_csv(ROOT / "data/exp_v10/r2_v10_daily_returns.csv", index_col=0, parse_dates=True)
    d_df = pd.DataFrame({k: v.resample("1D").sum() for k, v in dev_rets.items()})
    for col in ("v10_mix_35x", "v10_erc_35x"):
        if col in v10_d.columns:
            d_df[col] = v10_d[col].reindex(d_df.index)
    # Also load v10_crowd_contra daily return if present
    c_npz = ROOT / "data/exp_v10/overlays/v10_crowd_contra.npz"
    if c_npz.exists():
        z = np.load(c_npz)
        ix_c = pd.to_datetime(z["idx"], unit="s", utc=True)
        r_c = pd.Series(z["gross"] - z["fee"], index=ix_c).resample("1D").sum()
        d_df["v10_crowd_contra"] = r_c.reindex(d_df.index)
    corr = d_df.corr().round(3)
    corr.to_csv(D11 / "r1b_micro_corr_dev.csv")
    print("\n[DEV Daily Correlation vs V10 & v10_crowd_contra]")
    print(corr[[c for c in ("v10_crowd_contra", "v10_mix_35x", "v10_erc_35x") if c in corr.columns]])

    out = {"meta": {"elapsed_s": round(time.time() - t0, 1)}, "candidates": results}
    (D11 / "r1b_micro_dev.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Stage-2 DEV results to {D11 / 'r1b_micro_dev.json'} ({time.time() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
