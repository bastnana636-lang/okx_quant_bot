"""Round 3 Step 3: Full Held-Out OOS, Stress & Multiple-Testing Audit + Visual Comparison Chart.

Runs ONLY AFTER scripts/exp_v8/frozen_r3.json is written.
Produces:
  - scripts/exp_v8/audit_r3.json
  - data/exp_v8/r3_daily_returns.csv
  - scripts/exp_v8/comparison_v8.png (3-panel: log equity, drawdown, Pareto frontier)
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
from r2_audit import _dsr  # noqa: E402
from r3_portfolio import simulate_v8_2book  # noqa: E402


def _run_entry(entry: Dict[str, Any], period: str, fee: float = 1.0, lag24: bool = False, delay1h: bool = False, core_override: str | None = None, return_diag: bool = False):
    cfg = dict(entry["cfg"])
    if core_override is not None:
        cfg["core"] = core_override
    if entry["kind"] == "v8":
        return simulate_v8(period=period, fee=fee, lag24=lag24, return_diag=return_diag, **cfg)
    return simulate_v8_2book(period=period, fee=fee, lag24=lag24, delay1h=delay1h, return_diag=return_diag, **cfg)


def _make_chart(daily_returns: pd.DataFrame, results: Dict[str, Any], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    plot_cols = [
        ("v7_base", "V7 基线 (3.5x)", "#6c757d", "--", 1.8),
        ("v8_mixB_35x", "V8 R2 MixB (3.5x)", "#1f77b4", "-", 1.5),
        ("v83_lowdd_30x", "V8.3 LowDD (3.0x)", "#2ca02c", "-", 1.5),
        ("v83_2book_rp_35x", "V8.3 2-Book RP (3.5x)", "#ff7f0e", "-", 2.1),
        ("v83_bal_50x", "V8.3 Balanced (5.0x)", "#9467bd", "-", 1.7),
        ("v83_high_65x", "V8.3 High (6.5x)", "#d62728", "-", 1.5),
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
        ax_eq.plot(eq.index, eq, label=f"{lbl}  (SR {results[col]['total']['sh']:.2f})", color=color, linestyle=ls, linewidth=lw)
        ax_dd.plot(eq.index, dd, label=lbl, color=color, linestyle=ls, linewidth=lw)

    ax_eq.set_yscale("log")
    ax_eq.set_title("V8.3 双账本机构架构 vs V7 基线：拼接 5 年净值曲线 (2022–2026)", fontsize=12)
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

    # Pareto frontier: Spliced 5y MaxDD vs CAGR (color = Sharpe)
    xs, ys, cs, names = [], [], [], []
    for nm, m in results.items():
        xs.append(m["total"]["dd"])
        ys.append(m["total"]["cagr"])
        cs.append(m["total"]["sh"])
        names.append(nm)
    sc = ax_pf.scatter(xs, ys, c=cs, cmap="viridis", s=110, edgecolors="black", linewidths=0.7, zorder=4)
    for x, y, nm in zip(xs, ys, names):
        ax_pf.annotate(nm.replace("v83_", ""), (x, y), xytext=(6, 4), textcoords="offset points", fontsize=8)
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
    frozen = json.loads((HERE / "frozen_r3.json").read_text())
    cands: Dict[str, Dict[str, Any]] = frozen["candidates"]
    n_trials_r1_r3 = int(frozen["total_trials_r1_r2_r3"])
    n_trials_cum = 600 + n_trials_r1_r3

    print(f"=== ROUND 3 FULL HELD-OUT OOS AUDIT ({len(cands)} frozen candidates | DSR N={n_trials_cum}) ===")
    hdr = f"{'Candidate':19s} | {'MAIN CAGR/DD':>14s} | {'TOT CAGR/DD/SR':>19s} | {'BEAR':>6s} | {'REC':>6s} | {'DEC':>5s} | {'2xFee':>6s} | {'Jit':>6s} | {'Dly1h':>6s} | {'100k':>6s} | {'UWd':>4s} | {'P(bt)':>5s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    results: Dict[str, Any] = {}
    daily_returns: Dict[str, pd.Series] = {}
    dev_log_map: Dict[str, pd.Series] = {}
    b_main = b_recent = b_total = None

    for nm, entry in cands.items():
        main_r, diag_main = _run_entry(entry, "main", return_diag=True)
        bear_r = _run_entry(entry, "bear")
        dec_r = _run_entry(entry, "dec")
        total = pd.concat([bear_r, main_r, dec_r])
        assert total.index.is_unique and np.isfinite(total.values).all()
        recent = main_r.loc["2026-04":]
        dev_log_map[nm] = np.log1p(main_r.loc[DEV_SLICE[0] : DEV_SLICE[1]]).resample("1D").sum()

        m: Dict[str, Any] = {
            "entry": entry,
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

        base_core = entry["cfg"]["core"]
        m["fees"] = stats(_run_entry(entry, "main", fee=2.0, core_override=f"fees_{base_core}"))
        m["jitter"] = stats(_run_entry(entry, "main", core_override=f"jitter_{base_core}"))
        m["large"] = stats(_run_entry(entry, "main", core_override=f"large_{base_core}"))
        m["lag24"] = stats(_run_entry(entry, "main", lag24=True, core_override=f"lag24_{base_core}"))
        m["delay1h"] = stats(_run_entry(entry, "main", delay1h=True))

        day_log = np.log1p(total).resample("1D").sum()
        day = np.expm1(day_log)
        m["rolling365_pct"] = np.percentile(np.expm1(day_log.rolling(365).sum().dropna()) * 100.0, [0, 10, 50, 90, 100]).round(2).tolist()
        m["month_win_pct"] = round(float((day_log.resample("ME").sum() > 0).mean() * 100.0), 1)
        m["uw_days"] = int((day_log.cumsum() < day_log.cumsum().cummax()).groupby(day_log.cumsum().cummax()).sum().max())
        m["worst_1h_pct"] = round(float(total.min() * 100.0), 2)
        day_ex20 = day.drop(day.nlargest(20).index)
        m["sh_ex20"] = round(float(day_ex20.mean() / max(day_ex20.std(), 1e-12) * math.sqrt(365.0)), 3)
        m["dsr_total"] = _dsr(day, n_trials=n_trials_cum)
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
            f"{nm:19s} | {m['main']['cagr']:6.1f}%/{m['main']['dd']:5.2f}% | "
            f"{m['total']['cagr']:6.1f}%/{m['total']['dd']:5.2f}%/{m['total']['sh']:4.2f} | "
            f"{m['bear']['roi']:+5.1f}% | {m['recent']['roi']:+5.1f}% | {m['dec']['roi']:+4.1f}% | "
            f"{m['fees']['cagr']:5.1f}% | {m['jitter']['cagr']:5.1f}% | {m['delay1h']['cagr']:5.1f}% | "
            f"{m['large']['cagr']:5.1f}% | {m['uw_days']:3d}d | {p_bt:>5s}",
            flush=True,
        )

    # Family-wise White's Reality Check (28d block bootstrap on DEV log-return deltas vs v7_base)
    df_dev = pd.DataFrame(dev_log_map)
    delta = df_dev.sub(df_dev["v7_base"], axis=0).drop(columns=["v7_base"])
    mu = delta.mean().to_numpy()
    z = delta.to_numpy() - mu
    n = len(delta)
    rng = np.random.default_rng(42)
    rc_max = []
    block = 28
    for _ in range(20):
        st = rng.integers(n, size=(100, (n + block - 1) // block, 1))
        samp = ((st + np.arange(block)) % n).reshape(100, -1)[:, :n]
        wts = np.stack([np.bincount(row, minlength=n) for row in samp]) / n
        rc_max.extend((wts @ z).max(axis=1))
    rc_max_arr = np.array(rc_max)
    rc_p = {col: round(float(np.mean(rc_max_arr >= float(delta[col].mean()))), 4) for col in delta.columns}

    print("\n=== PAIRED 28d BOOTSTRAP (TOTAL 2022-2026) & REALITY CHECK (DEV) ===")
    for nm, m in results.items():
        if "paired" not in m:
            continue
        p28 = m["paired"]["total"]["28"]
        print(
            f"  {nm:19s}: dSh95={p28['delta_sh_95']} P(bt)={p28['share_sh_better']*100:5.1f}% | "
            f"dLog95={p28['delta_log_95']} | DSR={m['dsr_total']:.3f} | RC_p(DEV)={rc_p[nm]:.4f} | Ex20={m['sh_ex20']:.2f} | MW={m['month_win_pct']:.1f}%",
            flush=True,
        )

    out_payload = {"n_trials_cum": n_trials_cum, "reality_check_p_dev": rc_p, "results": results}
    (HERE / "audit_r3.json").write_text(json.dumps(out_payload, indent=2, default=float))
    dr_df = pd.DataFrame(daily_returns)
    dr_df.to_csv(D8 / "r3_daily_returns.csv")
    _make_chart(dr_df, results, HERE / "comparison_v8.png")
    print(f"\nSaved {HERE / 'audit_r3.json'} and {HERE / 'comparison_v8.png'}", flush=True)


if __name__ == "__main__":
    main()
