"""Round 2 Full Held-Out OOS & Anti-Overfitting Audit (runs ONLY AFTER frozen_r2.json exists!).

Evaluates every frozen candidate in scripts/exp_v8/frozen_r2.json across:
  - FIT, VALID, DEV, MAIN (2023-07..2026-12-03)
  - BEAR_2022 (2022-01..2023-06-30)
  - RECENT_OOS (2026-04..2026-12-03)
  - DEC_2026 (2026-12-04..2026-12-21)
  - TOTAL spliced 5-year (2022-01..2026-12-21)
  - Stress tests: 2x fees, ±8bp OHLCV jitter, 100k USDT capacity, +24h onchain lag
  - Tail & stability: max gross, worst 1h/1d/rolling-365d, longest underwater days, monthly win rate, Sharpe ex-top-20 days
  - Paired 7d & 28d Circular Block Bootstrap (5000 draws) vs v7_base
  - Deflated Sharpe Ratio (DSR) & Family-wise reality-check summary
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common_v8 import D8, DEV_SLICE, FIT_SLICE, VAL_SLICE, simulate_v8  # noqa: E402
from audit import paired  # noqa: E402
from portfolio import stats  # noqa: E402


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _dsr(daily_ret: pd.Series, n_trials: int = 100) -> float:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (annualized -> daily)."""
    r = daily_ret.dropna().to_numpy(dtype=np.float64)
    n = len(r)
    if n < 30:
        return 0.0
    mu, sd = float(r.mean()), float(r.std(ddof=1))
    if sd <= 1e-12:
        return 0.0
    sr = mu / sd
    z = (r - mu) / sd
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4))
    # Expected max SR under null across n_trials independent trials
    euler = 0.5772156649
    sr_std = math.sqrt(1.0 / max(n - 1, 1))
    def _norm_ppf(p: float) -> float:
        # Rational approximation (Acklam)
        a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02, 1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
        b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02, 6.680131188771972e01, -1.328068155288572e01]
        c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00, -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
        d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]
        plow, phigh = 0.02425, 1.0 - 0.02425
        if p < plow:
            q = math.sqrt(-2.0 * math.log(p))
            return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        if p > phigh:
            q = math.sqrt(-2.0 * math.log(1.0 - p))
            return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        q = p - 0.5
        r_q = q * q
        return (((((a[0] * r_q + a[1]) * r_q + a[2]) * r_q + a[3]) * r_q + a[4]) * r_q + a[5]) * q / (((((b[0] * r_q + b[1]) * r_q + b[2]) * r_q + b[3]) * r_q + b[4]) * r_q + 1.0)

    sr0 = sr_std * ((1.0 - euler) * _norm_ppf(1.0 - 1.0 / n_trials) + euler * _norm_ppf(1.0 - 1.0 / (n_trials * math.e)))
    denom = math.sqrt(max(1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr, 1e-8))
    z_stat = (sr - sr0) * math.sqrt(n - 1) / denom
    return round(float(_norm_cdf(z_stat)), 4)


def main():
    frozen_path = HERE / "frozen_r2.json"
    assert frozen_path.exists(), "Run r2_portfolio.py first to freeze candidates!"
    frozen = json.loads(frozen_path.read_text())
    cands: Dict[str, Dict[str, Any]] = frozen["candidates"]
    n_trials_total = 600 + int(frozen.get("all_trial_count_r1_r2", 50))  # conservative cumulative across V4-V8

    print(f"=== ROUND 2 FULL HELD-OUT OOS AUDIT ({len(cands)} frozen candidates | DSR N={n_trials_total}) ===")
    hdr = f"{'Candidate':18s} | {'MAIN CAGR/DD':>14s} | {'TOT CAGR/DD/SR':>19s} | {'BEAR':>6s} | {'RECENT':>7s} | {'DEC':>6s} | {'2xFee':>6s} | {'Jit':>6s} | {'100k':>6s} | {'UWd':>4s} | {'DSR':>5s} | {'P(bt)':>5s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    results: Dict[str, Any] = {}
    daily_returns: Dict[str, pd.Series] = {}
    b_main = b_recent = b_total = None

    for nm, cfg in cands.items():
        main_r, diag_main = simulate_v8(period="main", return_diag=True, **cfg)
        bear_r = simulate_v8(period="bear", **cfg)
        dec_r = simulate_v8(period="dec", **cfg)
        total = pd.concat([bear_r, main_r, dec_r])
        assert total.index.is_unique and np.isfinite(total.values).all()
        recent = main_r.loc["2026-04":]

        m: Dict[str, Any] = {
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
        }

        # Stress tests on main
        for kind in ("fees", "jitter", "large", "lag24"):
            args = dict(cfg)
            base_core = args["core"]
            if kind == "lag24":
                args["lag24"] = True
                args["core"] = f"lag24_{base_core}"
            else:
                args["core"] = f"{kind}_{base_core}"
            if kind == "fees":
                args["fee"] = 2.0
            m[kind] = stats(simulate_v8(period="main", **args))

        # Distribution & tail metrics on spliced 5-year total
        day_log = np.log1p(total).resample("1D").sum()
        day = np.expm1(day_log)
        m["rolling365_pct"] = np.percentile(np.expm1(day_log.rolling(365).sum().dropna()) * 100.0, [0, 10, 50, 90, 100]).round(2).tolist()
        m["month_win_pct"] = round(float((day_log.resample("ME").sum() > 0).mean() * 100.0), 1)
        m["uw_days"] = int((day_log.cumsum() < day_log.cumsum().cummax()).groupby(day_log.cumsum().cummax()).sum().max())
        m["worst_1h_pct"] = round(float(total.min() * 100.0), 2)
        day_ex20 = day.drop(day.nlargest(20).index)
        m["sh_ex20"] = round(float(day_ex20.mean() / max(day_ex20.std(), 1e-12) * math.sqrt(365.0)), 3)
        m["dsr_total"] = _dsr(day, n_trials=n_trials_total)
        m["dsr_dev"] = _dsr(np.expm1(np.log1p(main_r.loc[DEV_SLICE[0] : DEV_SLICE[1]]).resample("1D").sum()), n_trials=n_trials_total)
        m["years"] = {str(y): stats(g) for y, g in total.groupby(total.index.year)}

        if nm == "v7_base":
            b_main, b_recent, b_total = main_r, recent, total
            p_bt = "--"
        else:
            m["paired"] = {
                k: paired(v, bv)
                for k, v, bv in (("main", main_r, b_main), ("recent", recent, b_recent), ("total", total, b_total))
            }
            p_bt = f"{m['paired']['total']['28']['share_sh_better']*100:4.1f}%"

        results[nm] = m
        daily_returns[nm] = day

        print(
            f"{nm:18s} | {m['main']['cagr']:6.1f}%/{m['main']['dd']:5.2f}% | "
            f"{m['total']['cagr']:6.1f}%/{m['total']['dd']:5.2f}%/{m['total']['sh']:4.2f} | "
            f"{m['bear']['roi']:+5.1f}% | {m['recent']['roi']:+6.1f}% | {m['dec']['roi']:+5.1f}% | "
            f"{m['fees']['cagr']:5.1f}% | {m['jitter']['cagr']:5.1f}% | {m['large']['cagr']:5.1f}% | "
            f"{m['uw_days']:3d}d | {m['dsr_total']:5.3f} | {p_bt:>5s}",
            flush=True,
        )

    # Save audit & daily returns
    (HERE / "audit_r2.json").write_text(json.dumps(results, indent=2, default=float))
    pd.DataFrame(daily_returns).to_csv(D8 / "r2_daily_returns.csv")

    print("\n=== PAIRED BOOTSTRAP DETAILS (28d blocks vs v7_base, TOTAL 2022-2026) ===")
    for nm, m in results.items():
        if "paired" not in m:
            continue
        p28 = m["paired"]["total"]["28"]
        p7 = m["paired"]["total"]["7"]
        print(
            f"  {nm:18s}: dSh_95%(28d)={p28['delta_sh_95']} P(beat)={p28['share_sh_better']*100:5.1f}% | "
            f"dLog_95%(28d)={p28['delta_log_95']} | P(beat,7d)={p7['share_sh_better']*100:5.1f}%",
            flush=True,
        )

    print(f"\nSaved full audit to {HERE / 'audit_r2.json'}", flush=True)


if __name__ == "__main__":
    main()
