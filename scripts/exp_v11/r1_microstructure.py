"""Round 1 V11 (Track 1): Microstructure / Orderflow & 5m Liquidation-Cascade Alphas.

Strictly isolated inside scripts/exp_v11/ and data/exp_v11/.
ZERO edits to production code, configs, or scripts/exp_v4..v10/.
STRICTLY DEV ONLY (FIT 2023-07..2025-06 | VAL 2025-07-15..2026-03).
NO BEAR_2022, RECENT_OOS, or DEC_2026 metrics are printed or used for selection here!

Families tested (all pre-registered economic signs, NO post-hoc sign flipping):
  Family A — 1H Taker Orderflow / CVD & Intrabar OFI (35-coin cross-section, Dollar+BTC-Beta neutral):
    1. `v11_cvd_mom`       : Persistent aggressive taker flow  (+log(taker_ls)_48h + +log(taker_ls)_72h)
    2. `v11_cvd_exhaust`   : Taker climax + OI deleveraging contrarian (-z(log(taker_ls)_12h) - z(dlog(oi)_24h))
    3. `v11_flow_absorb`   : Orderflow-vs-price absorption divergence (-(z(log(taker_ls)_24h) - z(ret_24h/vol_14d)))
    4. `v11_intrabar_ofi`  : Intrabar CLV * log(1+qvol) orderflow imbalance smoothed 24h/72h
  Family B — True 5m Liquidation-Cascade & Micro-Shock Rebound (Core 11 5m bars):
    5. `v11_5m_liq_cascade`: Acute 15m flush (|z|>=3.0, vol>=3x rolling 24h med, absorption wick>=0.35),
                             entered at next 5m open, ATR stop + 2h time exit, 5bps/side fee (10bps at 2xFee).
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
for _p in (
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

from common_v8 import (  # noqa: E402
    CORE_11,
    DEV_SLICE,
    FIT_SLICE,
    VAL_SLICE,
    load_engine,
    load_shared_1h,
    metrics_dev,
    save_sleeve_v8,
    truncate_panel,
)
from engines_v4 import _zscore_rows  # noqa: E402
from r1_sleeves import _base_features, _continuous_xsec_tranches  # noqa: E402

D9 = ROOT / "data/exp_v9"
D11 = ROOT / "data/exp_v11"
O11 = D11 / "overlays"
O11.mkdir(parents=True, exist_ok=True)


def _verify_causality(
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


def _slice_sr(r_h: pd.Series, start: str, end: str) -> float:
    s = r_h.loc[start:end].dropna()
    if len(s) < 200 or float(s.std()) <= 1e-12:
        return 0.0
    return float((s.mean() / s.std()) * np.sqrt(8760.0))


def _daily_stats_from_hourly(r_h: pd.Series, start: str, end: str) -> Dict[str, float]:
    s = r_h.loc[start:end].fillna(0.0)
    rd = s.resample("1D").sum()
    if len(rd) < 30 or float(rd.std()) <= 1e-12:
        return {"sr": 0.0, "cagr_pct": 0.0, "max_dd_pct": 0.0, "ann_vol_pct": 0.0}
    sr = float((rd.mean() / rd.std()) * np.sqrt(365.0))
    eq = (1.0 + rd).cumprod()
    yrs = max(len(rd) / 365.0, 1e-6)
    cagr = float(eq.iloc[-1] ** (1.0 / yrs) - 1.0)
    dd = float((1.0 - eq / eq.cummax()).max())
    vol = float(rd.std() * np.sqrt(365.0))
    return {
        "sr": round(sr, 3),
        "cagr_pct": round(cagr * 100.0, 2),
        "max_dd_pct": round(dd * 100.0, 2),
        "ann_vol_pct": round(vol * 100.0, 2),
    }


def _eval_1h_sleeve(
    name: str,
    w_df: pd.DataFrame,
    panel: Dict[str, Any],
    *,
    fee_bps: float = 4.0,
) -> Dict[str, Any]:
    """Evaluate a 1H weight matrix strictly causally (w.shift(1) * ret - turnover * fee)."""
    ix = panel["index"]
    cols = panel["close"].columns
    w = w_df.reindex(index=ix, columns=cols).fillna(0.0)
    ret = panel["ret"].reindex(index=ix, columns=cols).fillna(0.0)
    fr = panel["fund_rate"].reindex(index=ix, columns=cols).fillna(0.0)

    w_eff = w.shift(1).fillna(0.0)
    gross_h = (w_eff * ret).sum(axis=1) - (w_eff * fr).sum(axis=1)
    to_h = w.diff().abs().fillna(0.0).sum(axis=1)
    fee_h = to_h * (fee_bps * 1e-4)

    net1 = gross_h - fee_h
    net2 = gross_h - 2.0 * fee_h

    dev_to = float(to_h.loc[DEV_SLICE[0] : DEV_SLICE[1]].mean() * 8760.0)
    fit_sr = _slice_sr(net1, FIT_SLICE[0], FIT_SLICE[1])
    val_sr = _slice_sr(net1, VAL_SLICE[0], VAL_SLICE[1])
    dev_st = _daily_stats_from_hourly(net1, DEV_SLICE[0], DEV_SLICE[1])
    dev2_sr = _slice_sr(net2, DEV_SLICE[0], DEV_SLICE[1])

    passed = (fit_sr >= 0.50) and (val_sr >= 0.30) and (dev_st["sr"] >= 0.80) and (dev2_sr >= 0.60)
    return {
        "name": name,
        "fit_sr": round(fit_sr, 3),
        "val_sr": round(val_sr, 3),
        "dev_sr": dev_st["sr"],
        "dev_2x_sr": round(dev2_sr, 3),
        "dev_cagr_pct": dev_st["cagr_pct"],
        "dev_max_dd_pct": dev_st["max_dd_pct"],
        "dev_ann_vol_pct": dev_st["ann_vol_pct"],
        "annual_turnover_x": round(dev_to, 1),
        "passed_dev_gate": bool(passed),
        "_dev_ret": net1.loc[DEV_SLICE[0] : DEV_SLICE[1]].copy(),
        "_gross_h": gross_h,
        "_fee_h": fee_h,
        "_w": w,
    }


def _build_cvd_mom(
    met: Dict[str, pd.DataFrame],
    *,
    extra_lag: int = 1,
    smooth_h: int = 48,
    rebal_h: int = 24,
) -> Callable[[Dict[str, Any]], pd.DataFrame]:
    def _fn(panel: Dict[str, Any]) -> pd.DataFrame:
        f = _base_features(panel, max_univ=28)
        ix, cols, elig = f["ix"], f["cols"], f["elig"]
        tk = met["taker_ls"].reindex(index=ix, columns=cols).shift(extra_lag).clip(lower=1e-4)
        raw = np.log(tk).rolling(smooth_h, min_periods=max(12, smooth_h // 2)).mean()
        sc = _zscore_rows(raw.where(elig)).where(elig)
        return _continuous_xsec_tranches(sc, f["vol_14d"], f["beta"], elig, rebal_hours=rebal_h, phases=(0, 6, 12, 18), top_n=8, deadband=0.20)
    return _fn


def _build_cvd_exhaust(
    met: Dict[str, pd.DataFrame],
    *,
    extra_lag: int = 1,
    smooth_h: int = 12,
    rebal_h: int = 24,
) -> Callable[[Dict[str, Any]], pd.DataFrame]:
    def _fn(panel: Dict[str, Any]) -> pd.DataFrame:
        f = _base_features(panel, max_univ=28)
        ix, cols, elig = f["ix"], f["cols"], f["elig"]
        tk = met["taker_ls"].reindex(index=ix, columns=cols).shift(extra_lag).clip(lower=1e-4)
        oi = met["oi_usd"].reindex(index=ix, columns=cols).shift(extra_lag).clip(lower=1e-4)
        f_tk = (-np.log(tk)).rolling(smooth_h, min_periods=max(4, smooth_h // 2)).mean()
        f_oi = -(np.log(oi) - np.log(oi.shift(24)))
        sc = (
            0.5 * _zscore_rows(f_tk.where(elig)).fillna(0.0)
            + 0.5 * _zscore_rows(f_oi.where(elig)).fillna(0.0)
        ).where(elig)
        return _continuous_xsec_tranches(sc, f["vol_14d"], f["beta"], elig, rebal_hours=rebal_h, phases=(0, 6, 12, 18), top_n=8, deadband=0.20)
    return _fn


def _build_flow_absorb(
    met: Dict[str, pd.DataFrame],
    *,
    extra_lag: int = 1,
    win_h: int = 24,
    rebal_h: int = 24,
) -> Callable[[Dict[str, Any]], pd.DataFrame]:
    def _fn(panel: Dict[str, Any]) -> pd.DataFrame:
        f = _base_features(panel, max_univ=28)
        ix, cols, elig = f["ix"], f["cols"], f["elig"]
        tk = met["taker_ls"].reindex(index=ix, columns=cols).shift(extra_lag).clip(lower=1e-4)
        flow = np.log(tk).rolling(win_h, min_periods=max(6, win_h // 2)).mean()
        ret_n = panel["ret"].reindex(index=ix, columns=cols).fillna(0.0).rolling(win_h, min_periods=max(6, win_h // 2)).sum() / (
            f["vol_14d"].clip(lower=1e-4) * np.sqrt(float(win_h))
        )
        # Pre-registered absorption hypothesis: heavy aggressive buying NOT moving price up -> passive selling -> SHORT
        sc = -(_zscore_rows(flow.where(elig)).fillna(0.0) - _zscore_rows(ret_n.where(elig)).fillna(0.0)).where(elig)
        return _continuous_xsec_tranches(sc, f["vol_14d"], f["beta"], elig, rebal_hours=rebal_h, phases=(0, 6, 12, 18), top_n=8, deadband=0.20)
    return _fn


def _build_intrabar_ofi(
    *,
    smooth_h: int = 48,
    rebal_h: int = 24,
) -> Callable[[Dict[str, Any]], pd.DataFrame]:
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
        ofi_raw = (clv * w_vol).rolling(smooth_h, min_periods=max(12, smooth_h // 2)).sum() / (
            w_vol.rolling(smooth_h, min_periods=max(12, smooth_h // 2)).sum().clip(lower=1.0)
        )
        sc = _zscore_rows(ofi_raw.where(elig)).where(elig)
        return _continuous_xsec_tranches(sc, f["vol_14d"], f["beta"], elig, rebal_hours=rebal_h, phases=(0, 6, 12, 18), top_n=8, deadband=0.20)
    return _fn


def _run_5m_liq_cascade(
    *,
    z_thresh: float = 3.0,
    vol_mult: float = 3.0,
    wick_min: float = 0.35,
    hold_bars: int = 24,
    atr_stop_mult: float = 2.0,
    fee_bps_per_side: float = 5.0,
    max_concurrent: int = 4,
    risk_alloc_per_trade: float = 0.125,
    start_str: str = DEV_SLICE[0],
    end_str: str = DEV_SLICE[1],
) -> Dict[str, Any]:
    """Strictly causal 5m liquidation-cascade rebound engine across Core 11 coins.

    Signal evaluated at close of bar t; entry at OPEN of bar t+1 (zero lookahead).
    """
    candle_dir = ROOT / "data/okx_candles"
    hourly_parts: List[pd.Series] = []
    trades: List[Dict[str, Any]] = []

    for coin in CORE_11:
        fp = candle_dir / f"{coin}-USDT-SWAP_5m_all.csv"
        if not fp.exists():
            continue
        df = pd.read_csv(fp, usecols=["ts", "o", "h", "l", "c", "vol_quote"])
        df["dt"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
        df = df.sort_values("dt").drop_duplicates("dt").set_index("dt")
        df = df.loc[start_str:end_str]
        if len(df) < 1000:
            continue

        o = df["o"].to_numpy(dtype=np.float64)
        h = df["h"].to_numpy(dtype=np.float64)
        l = df["l"].to_numpy(dtype=np.float64)
        c = df["c"].to_numpy(dtype=np.float64)
        v = df["vol_quote"].to_numpy(dtype=np.float64)
        idx = df.index
        n = len(df)

        s_c = pd.Series(c)
        ret1 = s_c.pct_change().fillna(0.0)
        ret3 = (s_c / s_c.shift(3) - 1.0).fillna(0.0)
        vol1 = ret1.rolling(288, min_periods=72).std(ddof=0).fillna(0.002).clip(lower=1e-4)
        z3 = (ret3 / (vol1 * np.sqrt(3.0))).to_numpy(dtype=np.float64)
        v_med = pd.Series(v).rolling(288, min_periods=72).median().fillna(np.inf).to_numpy(dtype=np.float64)
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.r_[c[0], c[:-1]]), np.abs(l - np.r_[c[0], c[:-1]])))
        atr = pd.Series(tr).rolling(24, min_periods=12).mean().fillna(0.0).to_numpy(dtype=np.float64)

        rng = np.maximum(h - l, 1e-12)
        lower_wick = (np.minimum(o, c) - l) / rng
        upper_wick = (h - np.maximum(o, c)) / rng

        long_sig = (z3 <= -z_thresh) & (v >= vol_mult * v_med) & (lower_wick >= wick_min) & (c > l + 0.35 * rng)
        short_sig = (z3 >= z_thresh) & (v >= vol_mult * v_med) & (upper_wick >= wick_min) & (c < h - 0.35 * rng)

        bar_pnl = np.zeros(n, dtype=np.float64)
        i = 288
        fee_rt = 2.0 * fee_bps_per_side * 1e-4
        while i < n - 2:
            side = 1 if long_sig[i] else (-1 if short_sig[i] else 0)
            if side == 0:
                i += 1
                continue
            entry_idx = i + 1
            entry_px = o[entry_idx]
            if entry_px <= 0.0:
                i += 1
                continue
            stop_dist = max(atr_stop_mult * atr[i], 0.004 * entry_px)
            stop_px = entry_px - stop_dist if side == 1 else entry_px + stop_dist
            end_idx = min(entry_idx + hold_bars, n - 1)
            exit_idx = end_idx
            exit_px = c[end_idx]
            for j in range(entry_idx, end_idx + 1):
                if side == 1 and l[j] <= stop_px:
                    exit_idx = j
                    exit_px = stop_px
                    break
                if side == -1 and h[j] >= stop_px:
                    exit_idx = j
                    exit_px = stop_px
                    break
            gross_r = side * (exit_px / entry_px - 1.0)
            net_r = gross_r - fee_rt
            bar_pnl[exit_idx] += net_r * risk_alloc_per_trade
            trades.append({"coin": coin, "ts": str(idx[entry_idx]), "side": side, "gross_r": float(gross_r), "net_r": float(net_r)})
            i = exit_idx + 2  # cooldown 2 bars

        hourly_parts.append(pd.Series(bar_pnl, index=idx).resample("1h").sum())

    if not hourly_parts:
        return {"name": "v11_5m_liq_cascade", "n_trades": 0, "passed_dev_gate": False}

    tot_h = pd.concat(hourly_parts, axis=1).fillna(0.0).sum(axis=1)
    tot_2x = tot_h.copy()
    if trades:
        # Subtract extra 1x fee per trade for 2xFee stress
        t_df = pd.DataFrame(trades)
        win_rate = float((t_df["net_r"] > 0).mean())
        avg_gross_bps = float(t_df["gross_r"].mean() * 1e4)
        avg_net_bps = float(t_df["net_r"].mean() * 1e4)
        extra_fee_h = pd.Series(0.0, index=tot_h.index)
        for tr_row in trades:
            h_ts = pd.Timestamp(tr_row["ts"]).floor("1h")
            if h_ts in extra_fee_h.index:
                extra_fee_h.loc[h_ts] += (2.0 * fee_bps_per_side * 1e-4) * risk_alloc_per_trade
        tot_2x = tot_h - extra_fee_h
    else:
        win_rate = 0.0
        avg_gross_bps = 0.0
        avg_net_bps = 0.0

    fit_sr = _slice_sr(tot_h, FIT_SLICE[0], FIT_SLICE[1])
    val_sr = _slice_sr(tot_h, VAL_SLICE[0], VAL_SLICE[1])
    dev_st = _daily_stats_from_hourly(tot_h, DEV_SLICE[0], DEV_SLICE[1])
    dev2_sr = _slice_sr(tot_2x, DEV_SLICE[0], DEV_SLICE[1])
    passed = (fit_sr >= 0.50) and (val_sr >= 0.30) and (dev_st["sr"] >= 0.80) and (dev2_sr >= 0.60)
    return {
        "name": "v11_5m_liq_cascade",
        "n_trades": len(trades),
        "win_rate_pct": round(win_rate * 100.0, 2),
        "avg_gross_bps": round(avg_gross_bps, 2),
        "avg_net_bps": round(avg_net_bps, 2),
        "fit_sr": round(fit_sr, 3),
        "val_sr": round(val_sr, 3),
        "dev_sr": dev_st["sr"],
        "dev_2x_sr": round(dev2_sr, 3),
        "dev_cagr_pct": dev_st["cagr_pct"],
        "dev_max_dd_pct": dev_st["max_dd_pct"],
        "dev_ann_vol_pct": dev_st["ann_vol_pct"],
        "passed_dev_gate": bool(passed),
        "_dev_ret": tot_h.loc[DEV_SLICE[0] : DEV_SLICE[1]].copy(),
    }


def main() -> int:
    t0 = time.time()
    print("=== V11 Track 1: Microstructure & Orderflow DEV Screen (STRICTLY DEV ONLY) ===")
    panel, _spot, _oc, _oc_lag = load_shared_1h()
    met = pd.read_pickle(D9 / "metrics_35_1h.pkl")

    candidates = [
        ("v11_cvd_mom", _build_cvd_mom(met, extra_lag=1, smooth_h=48, rebal_h=24)),
        ("v11_cvd_exhaust", _build_cvd_exhaust(met, extra_lag=1, smooth_h=12, rebal_h=24)),
        ("v11_flow_absorb", _build_flow_absorb(met, extra_lag=1, win_h=24, rebal_h=24)),
        ("v11_intrabar_ofi", _build_intrabar_ofi(smooth_h=48, rebal_h=24)),
    ]

    results: List[Dict[str, Any]] = []
    dev_rets: Dict[str, pd.Series] = {}

    for name, fn in candidates:
        diff = _verify_causality(name, fn, panel, cut_pos=25000, tol=1e-10)
        w = fn(panel)
        res = _eval_1h_sleeve(name, w, panel, fee_bps=4.0)
        res["causality_max_diff"] = diff
        dev_rets[name] = res.pop("_dev_ret")
        gross_h = res.pop("_gross_h")
        fee_h = res.pop("_fee_h")
        w_save = res.pop("_w")
        results.append(res)
        flag = "PASS" if res["passed_dev_gate"] else "FAIL"
        print(
            f"  [{flag}] {name:<18} FIT={res['fit_sr']:+.3f} VAL={res['val_sr']:+.3f} "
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

    # Family B: True 5m Liquidation-Cascade Rebound
    res_5m = _run_5m_liq_cascade(
        z_thresh=3.0, vol_mult=3.0, wick_min=0.35, hold_bars=24, atr_stop_mult=2.0, fee_bps_per_side=5.0
    )
    if "_dev_ret" in res_5m:
        dev_rets["v11_5m_liq_cascade"] = res_5m.pop("_dev_ret")
    results.append(res_5m)
    flag5 = "PASS" if res_5m["passed_dev_gate"] else "FAIL"
    print(
        f"  [{flag5}] v11_5m_liq_cascade n={res_5m['n_trades']} WR={res_5m.get('win_rate_pct', 0):.1f}% "
        f"gross={res_5m.get('avg_gross_bps', 0):+.2f}bp net={res_5m.get('avg_net_bps', 0):+.2f}bp "
        f"FIT={res_5m.get('fit_sr', 0):+.3f} VAL={res_5m.get('val_sr', 0):+.3f} "
        f"DEV={res_5m.get('dev_sr', 0):+.3f} 2xSR={res_5m.get('dev_2x_sr', 0):+.3f}"
    )

    # Parameter plateau check for any passing 1H sleeve (or best near-miss intrabar_ofi / cvd_exhaust)
    if dev_rets:
        v10_d = pd.read_csv(ROOT / "data/exp_v10/r2_v10_daily_returns.csv", index_col=0, parse_dates=True)
        d_df = pd.DataFrame({k: v.resample("1D").sum() for k, v in dev_rets.items()})
        for col in ("v10_mix_35x", "v10_erc_35x"):
            if col in v10_d.columns:
                d_df[col] = v10_d[col].reindex(d_df.index)
        corr = d_df.corr().round(3)
        corr.to_csv(D11 / "r1_micro_corr_dev.csv")
        print("\n[DEV Daily Correlation vs V10]")
        print(corr[[c for c in ("v10_mix_35x", "v10_erc_35x") if c in corr.columns]])

    out = {
        "meta": {"elapsed_s": round(time.time() - t0, 1), "dev_slice": DEV_SLICE, "fit_slice": FIT_SLICE, "val_slice": VAL_SLICE},
        "candidates": results,
    }
    (D11 / "r1_micro_dev.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved DEV results to {D11 / 'r1_micro_dev.json'} ({time.time() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
