"""Round 2 V9 Full Held-Out OOS, Stress & Anti-Overfitting Audit + Comparison Chart.

Runs ONLY AFTER scripts/exp_v9/frozen_v9.json exists.
Compares every frozen V9 candidate against BOTH `v7_base` AND `v8_mixB_35x`.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "scripts/exp_v9", ROOT / "scripts/exp_v8", ROOT / "scripts/exp_v7", ROOT / "scripts/exp_v5", ROOT / "scripts/exp_v4", ROOT / "scripts/exp_v3", ROOT):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from audit import paired  # noqa: E402
from common_v8 import DEV_SLICE, FIT_SLICE, VAL_SLICE  # noqa: E402
from portfolio import stats  # noqa: E402
from r2_audit import _dsr  # noqa: E402
from r2_v9_portfolio import simulate_v9  # noqa: E402

D9 = ROOT / "data/exp_v9"
HERE = Path(__file__).resolve().parent


def _make_chart(daily_returns: pd.DataFrame, results: Dict[str, Any], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    plot_cols = [
        ("v7_base", "V7 基线 (3.5x)", "#6c757d", "--", 1.7),
        ("v8_mixB_35x", "V8 MixB (3.5x)", "#1f77b4", "-", 1.8),
        ("v9_65_mix_35x", "V9 65币 Mix (3.5x)", "#ff7f0e", "-", 2.0),
        ("v9_65_erc_35x", "V9 65币 ERC (3.5x)", "#2ca02c", "-", 1.8),
        ("v9_65_neutbud_50x", "V9 65币 NeutBud (5.0x)", "#9467bd", "-", 1.7),
        ("v9_65_high_65x", "V9 65币 High (6.5x)", "#d62728", "-", 1.5),
    ]
    plot_cols = [t for t in plot_cols if t[0] in daily_returns.columns]

    fig = plt.figure(figsize=(14, 9.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.8, 1.1], width_ratios=[1.65, 1.0])
    ax_eq = fig.add_subplot(gs[0, 0])
    ax_dd = fig.add_subplot(gs[1, 0], sharex=ax_eq)
    ax_pf = fig.add_subplot(gs[:, 1])

    for col, lbl, color, ls, lw in plot_cols:
        r = daily_returns[col]
        eq = (1.0 + r).cumprod()
        dd = (eq / eq.cummax() - 1.0) * 100.0
        ax_eq.plot(eq.index, eq, label=f"{lbl} (SR {results[col]['total']['sh']:.2f})", color=color, linestyle=ls, linewidth=lw)
        ax_dd.plot(eq.index, dd, color=color, linestyle=ls, linewidth=lw)

    ax_eq.set_yscale("log")
    ax_eq.set_title("V9 非OHLCV正交因子 + 65币宽池 vs V8/V7：5年拼接净值 (2022–2026)", fontsize=12)
    ax_eq.set_ylabel("净值 (初始=1, 对数刻度)")
    ax_eq.grid(True, alpha=0.25)
    ax_eq.legend(loc="upper left", fontsize=8.5)

    ax_dd.set_title("日频回撤曲线 (%)", fontsize=11)
    ax_dd.set_ylabel("回撤 (%)")
    ax_dd.grid(True, alpha=0.25)
    for dt in ("2023-07-01", "2026-04-01", "2026-12-04"):
        ts = pd.Timestamp(dt)
        ax_eq.axvline(ts, color="gray", linestyle=":", linewidth=0.9, alpha=0.6)
        ax_dd.axvline(ts, color="gray", linestyle=":", linewidth=0.9, alpha=0.6)

    xs, ys, cs, names = [], [], [], []
    for nm, m in results.items():
        xs.append(m["total"]["dd"])
        ys.append(m["total"]["cagr"])
        cs.append(m["total"]["sh"])
        names.append(nm)
    sc = ax_pf.scatter(xs, ys, c=cs, cmap="viridis", s=110, edgecolors="black", linewidths=0.7, zorder=4)
    for x, y, nm in zip(xs, ys, names):
        ax_pf.annotate(nm.replace("v9_", ""), (x, y), xytext=(5, 4), textcoords="offset points", fontsize=7.5)
    cb = plt.colorbar(sc, ax=ax_pf, shrink=0.75)
    cb.set_label("拼接 5 年夏普 (2022–2026)")
    ax_pf.set_title("风险-收益帕累托前沿 (5年拼接口径)", fontsize=12)
    ax_pf.set_xlabel("最大回撤 (%)")
    ax_pf.set_ylabel("年化复合收益 CAGR (%)")
    ax_pf.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    frozen = json.loads((HERE / "frozen_v9.json").read_text())
    cands: Dict[str, Dict[str, Any]] = frozen["candidates"]
    n_trials_cum = 700 + int(frozen["n_trials_v9"])

    print(f"=== V9 FULL HELD-OUT OOS AUDIT ({len(cands)} frozen candidates | DSR N={n_trials_cum}) ===")
    hdr = f"{'Candidate':19s} | {'MAIN CAGR/DD':>14s} | {'TOT CAGR/DD/SR':>19s} | {'BEAR':>6s} | {'REC':>6s} | {'DEC':>5s} | {'2xFee':>6s} | {'Jit':>6s} | {'Dly1h':>6s} | {'Lag24':>6s} | {'100k':>6s} | {'UWd':>4s} | {'P>V8':>5s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    results: Dict[str, Any] = {}
    daily_returns: Dict[str, pd.Series] = {}
    totals: Dict[str, pd.Series] = {}

    for nm, cfg in cands.items():
        main_r, diag_main = simulate_v9(period="main", return_diag=True, **cfg)
        bear_r = simulate_v9(period="bear", **cfg)
        dec_r = simulate_v9(period="dec", **cfg)
        total = pd.concat([bear_r, main_r, dec_r])
        assert total.index.is_unique and np.isfinite(total.values).all()
        recent = main_r.loc["2026-04":]
        totals[nm] = total

        base_core = cfg["core"]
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
            "fees": stats(simulate_v9(period="main", **dict(cfg, fee=2.0, core=f"fees_{base_core}"))),
            "jitter": stats(simulate_v9(period="main", **dict(cfg, core=f"jitter_{base_core}"))),
            "large": stats(simulate_v9(period="main", **dict(cfg, core=f"large_{base_core}"))),
            "lag24": stats(simulate_v9(period="main", **dict(cfg, lag24=True, core=f"lag24_{base_core}"))),
            "delay1h": stats(simulate_v9(period="main", **dict(cfg, delay1h=True))),
        }

        day_log = np.log1p(total).resample("1D").sum()
        day = np.expm1(day_log)
        m["rolling365_pct"] = np.percentile(np.expm1(day_log.rolling(365).sum().dropna()) * 100.0, [0, 10, 50, 90, 100]).round(2).tolist()
        m["month_win_pct"] = round(float((day_log.resample("ME").sum() > 0).mean() * 100.0), 1)
        m["uw_days"] = int((day_log.cumsum() < day_log.cumsum().cummax()).groupby(day_log.cumsum().cummax()).sum().max())
        m["worst_1h_pct"] = round(float(total.min() * 100.0), 2)
        day_ex20 = day.drop(day.nlargest(20).index)
        m["sh_ex20"] = round(float(day_ex20.mean() / max(day_ex20.std(), 1e-12) * math.sqrt(365.0)), 3)
        m["dsr_total"] = _dsr(day, n_trials=n_trials_cum)

        results[nm] = m
        daily_returns[nm] = day

    # Paired bootstrap vs BOTH v7_base and v8_mixB_35x
    for nm, m in results.items():
        if nm != "v7_base":
            m["vs_v7"] = paired(totals[nm], totals["v7_base"])["28"]
        if nm not in ("v7_base", "v8_mixB_35x"):
            m["vs_v8"] = paired(totals[nm], totals["v8_mixB_35x"])["28"]
        pv8 = f"{m['vs_v8']['share_sh_better']*100:4.1f}%" if "vs_v8" in m else "--"
        print(
            f"{nm:19s} | {m['main']['cagr']:6.1f}%/{m['main']['dd']:5.2f}% | "
            f"{m['total']['cagr']:6.1f}%/{m['total']['dd']:5.2f}%/{m['total']['sh']:4.2f} | "
            f"{m['bear']['roi']:+5.1f}% | {m['recent']['roi']:+5.1f}% | {m['dec']['roi']:+4.1f}% | "
            f"{m['fees']['cagr']:5.1f}% | {m['jitter']['cagr']:5.1f}% | {m['delay1h']['cagr']:5.1f}% | "
            f"{m['lag24']['cagr']:5.1f}% | {m['large']['cagr']:5.1f}% | {m['uw_days']:3d}d | {pv8:>5s}",
            flush=True,
        )

    print("\n=== PAIRED 28d BOOTSTRAP (TOTAL 2022-2026) vs v7_base & v8_mixB_35x ===")
    for nm, m in results.items():
        if "vs_v8" not in m:
            continue
        p7 = m["vs_v7"]
        p8 = m["vs_v8"]
        print(
            f"  {nm:19s}: vsV7 dSh={p7['delta_sh_95']} P={p7['share_sh_better']*100:4.1f}% | "
            f"vsV8 dSh={p8['delta_sh_95']} P={p8['share_sh_better']*100:4.1f}% | dLog_V8={p8['delta_log_95']} | Ex20={m['sh_ex20']:.2f}",
            flush=True,
        )

    (HERE / "audit_v9.json").write_text(json.dumps({"n_trials_cum": n_trials_cum, "results": results}, indent=2, default=float))
    dr_df = pd.DataFrame(daily_returns)
    dr_df.to_csv(D9 / "r2_v9_daily_returns.csv")
    _make_chart(dr_df, results, HERE / "comparison_v9.png")
    print(f"\nSaved {HERE / 'audit_v9.json'} and {HERE / 'comparison_v9.png'}", flush=True)


if __name__ == "__main__":
    main()
