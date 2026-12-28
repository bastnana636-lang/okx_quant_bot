"""Round 2 V10 Full Held-Out OOS, Stress & Anti-Overfitting Audit + Chart.

Runs ONLY AFTER scripts/exp_v10/frozen_v10.json exists.
Compares every frozen V10 candidate against v7_base, v8_mixB_35x, AND v9_35_mix_35x!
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
for _p in (ROOT / "scripts/exp_v10", ROOT / "scripts/exp_v9", ROOT / "scripts/exp_v8", ROOT / "scripts/exp_v7", ROOT / "scripts/exp_v5", ROOT / "scripts/exp_v4", ROOT / "scripts/exp_v3", ROOT):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from audit import paired  # noqa: E402
from common_v8 import DEV_SLICE, FIT_SLICE, VAL_SLICE  # noqa: E402
from portfolio import stats  # noqa: E402
from r2_audit import _dsr  # noqa: E402
from r2_v10_portfolio import simulate_v10  # noqa: E402

D10 = ROOT / "data/exp_v10"
HERE = Path(__file__).resolve().parent


def _make_chart(daily_returns: pd.DataFrame, results: Dict[str, Any], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    plot_cols = [
        ("v7_base", "V7 基线 (3.5x)", "#6c757d", "--", 1.7),
        ("v8_mixB_35x", "V8 MixB (3.5x)", "#17becf", "-", 1.4),
        ("v9_35_mix_35x", "V9 Mix (3.5x)", "#1f77b4", "-", 1.6),
        ("v10_mix_35x", "V10 Mix (3.5x)", "#ff7f0e", "-", 2.0),
        ("v10_erc_35x", "V10 ERC (3.5x)", "#2ca02c", "-", 2.0),
        ("v10_erc_50x", "V10 ERC (5.0x)", "#9467bd", "-", 1.8),
        ("v10_erc_65x", "V10 ERC (6.5x)", "#d62728", "-", 1.6),
    ]
    plot_cols = [t for t in plot_cols if t[0] in daily_returns.columns]

    fig = plt.figure(figsize=(14.5, 9.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.8, 1.1], width_ratios=[1.65, 1.05])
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
    ax_eq.set_title("V7 → V8 → V9 → V10 账户拥挤逆向 + ERC：5年拼接净值 (2022–2026)", fontsize=12)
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
    sc = ax_pf.scatter(xs, ys, c=cs, cmap="viridis", s=115, edgecolors="black", linewidths=0.7, zorder=4)
    for x, y, nm in zip(xs, ys, names):
        ax_pf.annotate(nm.replace("_35x", "").replace("v10_", "V10_"), (x, y), xytext=(5, 4), textcoords="offset points", fontsize=7.5)
    cb = plt.colorbar(sc, ax=ax_pf, shrink=0.75)
    cb.set_label("拼接 5 年夏普 (2022–2026)")
    ax_pf.set_title("V7→V10 风险-收益帕累托前沿 (5年拼接)", fontsize=12)
    ax_pf.set_xlabel("最大回撤 (%)")
    ax_pf.set_ylabel("年化复合收益 CAGR (%)")
    ax_pf.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    frozen = json.loads((HERE / "frozen_v10.json").read_text())
    cands: Dict[str, Dict[str, Any]] = frozen["candidates"]
    n_trials_cum = 750 + int(frozen["n_trials_v10"])

    print(f"=== V10 FULL HELD-OUT OOS AUDIT ({len(cands)} frozen candidates | DSR N={n_trials_cum}) ===")
    hdr = f"{'Candidate':18s} | {'MAIN CAGR/DD':>14s} | {'TOT CAGR/DD/SR':>19s} | {'BEAR':>6s} | {'REC':>6s} | {'DEC':>5s} | {'2xFee':>6s} | {'Jit':>6s} | {'Dly1h':>6s} | {'Lag24':>6s} | {'100k':>6s} | {'UWd':>4s} | {'P>V9':>5s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    results: Dict[str, Any] = {}
    daily_returns: Dict[str, pd.Series] = {}
    totals: Dict[str, pd.Series] = {}
    dev_logs: Dict[str, pd.Series] = {}

    for nm, cfg in cands.items():
        main_r, diag_main = simulate_v10(period="main", return_diag=True, **cfg)
        bear_r = simulate_v10(period="bear", **cfg)
        dec_r = simulate_v10(period="dec", **cfg)
        total = pd.concat([bear_r, main_r, dec_r])
        assert total.index.is_unique and np.isfinite(total.values).all()
        recent = main_r.loc["2026-04":]
        totals[nm] = total
        dev_logs[nm] = np.log1p(main_r.loc[DEV_SLICE[0] : DEV_SLICE[1]]).resample("1D").sum()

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
            "fees": stats(simulate_v10(period="main", **dict(cfg, fee=2.0, core=f"fees_{base_core}"))),
            "jitter": stats(simulate_v10(period="main", **dict(cfg, core=f"jitter_{base_core}"))),
            "large": stats(simulate_v10(period="main", **dict(cfg, core=f"large_{base_core}"))),
            "lag24": stats(simulate_v10(period="main", **dict(cfg, lag24=True, core=f"lag24_{base_core}"))),
            "delay1h": stats(simulate_v10(period="main", **dict(cfg, delay1h=True))),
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

    for nm, m in results.items():
        if nm != "v7_base":
            m["vs_v7"] = paired(totals[nm], totals["v7_base"])["28"]
        if nm not in ("v7_base", "v8_mixB_35x"):
            m["vs_v8"] = paired(totals[nm], totals["v8_mixB_35x"])["28"]
        if nm not in ("v7_base", "v8_mixB_35x", "v9_35_mix_35x", "v9_35_erc_35x"):
            m["vs_v9"] = paired(totals[nm], totals["v9_35_mix_35x"])["28"]
        pv9 = f"{m['vs_v9']['share_sh_better']*100:4.1f}%" if "vs_v9" in m else "--"
        print(
            f"{nm:18s} | {m['main']['cagr']:6.1f}%/{m['main']['dd']:5.2f}% | "
            f"{m['total']['cagr']:6.1f}%/{m['total']['dd']:5.2f}%/{m['total']['sh']:4.2f} | "
            f"{m['bear']['roi']:+5.1f}% | {m['recent']['roi']:+5.1f}% | {m['dec']['roi']:+4.1f}% | "
            f"{m['fees']['cagr']:5.1f}% | {m['jitter']['cagr']:5.1f}% | {m['delay1h']['cagr']:5.1f}% | "
            f"{m['lag24']['cagr']:5.1f}% | {m['large']['cagr']:5.1f}% | {m['uw_days']:3d}d | {pv9:>5s}",
            flush=True,
        )

    # White's Reality Check (28d block bootstrap on DEV log deltas vs v7_base)
    df_dev = pd.DataFrame(dev_logs)
    delta = df_dev.sub(df_dev["v7_base"], axis=0).drop(columns=["v7_base"])
    z = delta.to_numpy() - delta.mean().to_numpy()
    n = len(delta)
    rng = np.random.default_rng(42)
    rc_max = []
    for _ in range(20):
        st = rng.integers(n, size=(100, (n + 27) // 28, 1))
        samp = ((st + np.arange(28)) % n).reshape(100, -1)[:, :n]
        wts = np.stack([np.bincount(row, minlength=n) for row in samp]) / n
        rc_max.extend((wts @ z).max(axis=1))
    rc_arr = np.array(rc_max)
    rc_p = {col: round(float(np.mean(rc_arr >= float(delta[col].mean()))), 4) for col in delta.columns}

    print("\n=== PAIRED 28d BOOTSTRAP (TOTAL 2022-2026) vs v7_base / v8_mixB / v9_mix ===")
    for nm, m in results.items():
        if "vs_v9" not in m:
            continue
        print(
            f"  {nm:18s}: vsV7 P={m['vs_v7']['share_sh_better']*100:4.1f}% dSh={m['vs_v7']['delta_sh_95']} | "
            f"vsV9 P={m['vs_v9']['share_sh_better']*100:4.1f}% dSh={m['vs_v9']['delta_sh_95']} | "
            f"Ex20={m['sh_ex20']:.2f} | MW={m['month_win_pct']:.1f}% | RC_p={rc_p[nm]:.4f}",
            flush=True,
        )

    (HERE / "audit_v10.json").write_text(json.dumps({"n_trials_cum": n_trials_cum, "reality_check_p_dev": rc_p, "results": results}, indent=2, default=float))
    dr_df = pd.DataFrame(daily_returns)
    dr_df.to_csv(D10 / "r2_v10_daily_returns.csv")
    _make_chart(dr_df, results, HERE / "comparison_v10.png")
    print(f"\nSaved {HERE / 'audit_v10.json'} and {HERE / 'comparison_v10.png'}", flush=True)


if __name__ == "__main__":
    main()
