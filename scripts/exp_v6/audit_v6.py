"""Full OOS audit, stress testing, lag24h check, paired bootstrap, multiple-testing correction,
short attribution, and equity/drawdown chart generation for V6 frozen candidates.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/exp_v6"), str(ROOT / "scripts/exp_v5"), str(ROOT / "scripts/exp_v4"), str(ROOT / "scripts/exp_v3"), str(ROOT)]

from audit import paired  # noqa: E402
from portfolio import stats  # noqa: E402
from run_eval_v6 import simulate_v6  # noqa: E402

D5 = ROOT / "data/exp_v5"
D6 = ROOT / "data/exp_v6"
V6 = ROOT / "scripts/exp_v6"


def _run_family_selection(pick: str):
    trials = json.loads((D6 / "eval_trials.json").read_text())
    series = {}
    for k, rec in trials.items():
        r = simulate_v6(period="main", **rec["config"]).loc[:"2026-03"]
        series[k] = np.log1p(r).resample("1D").sum()
    daily = pd.DataFrame(series)
    base = daily["base"]
    delta = daily.sub(base, axis=0)
    delta = delta.loc[:, ~delta.T.duplicated()]
    mu = delta.mean().values
    n = len(delta)
    result = {
        "records": len(series),
        "unique_paths": len(mu),
        "n_days": n,
        "pick": pick,
    }
    for block in [7, 28]:
        rng = np.random.default_rng(42)
        z = delta.to_numpy() - mu
        observed = float((daily[pick] - base).mean())
        vals = []
        for _ in range(20):
            starts = rng.integers(n, size=(100, (n + block - 1) // block, 1))
            sampled = ((starts + np.arange(block)) % n).reshape(100, -1)[:, :n]
            weights = np.stack([np.bincount(row, minlength=n) for row in sampled]) / n
            vals.extend((weights @ z).max(axis=1))
        result[str(block)] = dict(
            annual_log_difference=round(365 * observed, 5),
            adjusted_p=round((1 + sum(v >= observed for v in vals)) / (1 + len(vals)), 4),
        )
    (V6 / "selection.json").write_text(json.dumps(result, indent=2))
    print(f"\n=== FAMILY-WISE MULTIPLE TESTING ===\n  {result}", flush=True)
    return result


def _short_attribution(specs: dict):
    rows = []
    for nm, cfg in specs.items():
        core_name = cfg.get("core", "base")
        for period in ["bear", "main"]:
            p6 = D6 / period / f"{core_name}.csv"
            fp = p6 if p6.exists() else (D5 / period / f"{core_name}.csv")
            if not fp.exists():
                continue
            tr = pd.read_csv(fp)
            tr = tr.loc[(tr["mode"] == "SWING") & (tr["side"] == "SHORT")].copy()
            if tr.empty:
                continue
            bps = tr["net_pnl"] / tr["nominal_size"] * 1e4
            rows.append(
                dict(
                    candidate=nm,
                    core=core_name,
                    window=period,
                    trades=len(bps),
                    win_pct=round(float(100 * (bps > 0).mean()), 2),
                    mean_bp=round(float(bps.mean()), 2),
                    win_bp=round(float(bps[bps > 0].mean()), 2) if (bps > 0).any() else 0.0,
                    loss_bp=round(float(bps[bps < 0].mean()), 2) if (bps < 0).any() else 0.0,
                    net_core_usdt=round(float(tr["net_pnl"].sum()), 2),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(V6 / "shorts.csv", index=False)
    print("\n=== SWING SHORT ATTRIBUTION ===")
    print(df.to_string(index=False), flush=True)
    return df


def _make_chart(daily_returns: pd.DataFrame, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [2.1, 1.0]})
    eq = (1.0 + daily_returns).cumprod()
    for col in daily_returns.columns:
        lw = 2.0 if col == "base" else 1.5
        ls = "--" if col == "base" else "-"
        ax1.plot(eq.index, eq[col], label=col, linewidth=lw, linestyle=ls)
        dd = (eq[col] / eq[col].cummax() - 1.0) * 100.0
        ax2.plot(eq.index, dd, label=col, linewidth=lw, linestyle=ls)

    ax1.set_yscale("log")
    ax1.set_title("V6 链上资金流策略组合：拼接净值曲线（对数坐标，2022–2026）", fontsize=12)
    ax1.set_ylabel("净值（初始=1）")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", ncol=3, fontsize=9)

    ax2.set_title("回撤曲线（%）", fontsize=11)
    ax2.set_ylabel("回撤 (%)")
    ax2.grid(True, alpha=0.25)

    # Mark segment boundaries
    for dt, label in [("2023-07-01", "主区间开始"), ("2026-04-01", "近期OOS"), ("2026-12-04", "Dec OOS")]:
        ts = pd.Timestamp(dt)
        ax1.axvline(ts, color="gray", linestyle=":", linewidth=0.9, alpha=0.6)
        ax2.axvline(ts, color="gray", linestyle=":", linewidth=0.9, alpha=0.6)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved chart -> {out_path}", flush=True)


def main():
    frozen = json.loads((V6 / "frozen.json").read_text())
    specs = frozen["specs"]
    pick = frozen["pick"]

    audit_out = {}
    returns = {}
    bmain = brecent = btotal = None

    print("=== FULL OOS & STRESS AUDIT ===", flush=True)
    for name, cfg in specs.items():
        main_r = simulate_v6(period="main", **cfg)
        bear_r = simulate_v6(period="bear", **cfg)
        dec_r = simulate_v6(period="dec", **cfg)
        total = pd.concat([bear_r, main_r, dec_r])
        assert total.index.is_unique and np.isfinite(total.values).all(), f"invalid series for {name}"
        recent = main_r.loc["2026-04":]

        m = {
            k: stats(r)
            for k, r in dict(main=main_r, bear=bear_r, dec=dec_r, total=total, recent=recent).items()
        }
        m["year"] = {str(y): stats(r) for y, r in total.groupby(total.index.year)}

        # Stress tests
        for kind in ["fees", "jitter", "large", "lag24"]:
            args = cfg.copy()
            core_name = args.get("core", "base")
            if kind == "lag24":
                args["lag24"] = True
                if (D6 / "main" / f"lag24_{core_name}.npz").exists():
                    args["core"] = f"lag24_{core_name}"
                # For base core, no on-chain core hooks exist, so keep base
            else:
                cand_core = f"{kind}_{core_name}"
                if (D6 / "main" / f"{cand_core}.npz").exists() or (D5 / "main" / f"{cand_core}.npz").exists():
                    args["core"] = cand_core
                else:
                    raise FileNotFoundError(f"Missing stress core file for {cand_core}")
            if kind == "fees":
                args["fee"] = 2.0
            m[kind] = stats(simulate_v6(period="main", **args))

        day = np.log1p(total).resample("1D").sum()
        m["rolling365_pct"] = (
            np.percentile(np.expm1(day.rolling(365).sum().dropna()) * 100.0, [0, 10, 50, 90, 100])
            .round(2)
            .tolist()
        )
        m["month_win_pct"] = round(float(100 * (day.resample("ME").sum() > 0).mean()), 2)
        m["uw"] = int(
            (day.cumsum() < day.cumsum().cummax())
            .groupby(day.cumsum().cummax())
            .sum()
            .max()
        )
        five, g = simulate_v6(period="main", **cfg, ret5=True)
        assert np.allclose(
            np.log1p(five).resample("1h").sum(), np.log1p(main_r), atol=1e-6
        ), f"5m/1h mismatch for {name}"
        m["maxgross"] = round(float(g.max()), 3)
        m["main_5m_proxy_dd"] = stats(five)["dd"]

        if name == "base":
            bmain, brecent, btotal = main_r, recent, total
        else:
            m["paired"] = {
                k: paired(v, b)
                for k, v, b in [("main", main_r, bmain), ("recent", recent, brecent), ("total", total, btotal)]
            }

        returns[name] = np.expm1(day)
        audit_out[name] = m
        print(
            f"  {name:20s} | Main={m['main']['cagr']:6.2f}%/{m['main']['dd']:5.2f}% "
            f"| Total={m['total']['cagr']:6.2f}%/{m['total']['dd']:5.2f}% SR={m['total']['sh']:.3f} "
            f"| Rec={m['recent']['roi']:6.2f}% | Dec={m['dec']['roi']:+6.2f}% "
            f"| Fees={m['fees']['cagr']:6.2f}% | Jit={m['jitter']['cagr']:6.2f}% "
            f"| Lag24={m['lag24']['cagr']:6.2f}% | UW={m['uw']}d",
            flush=True,
        )

    (V6 / "audit.json").write_text(json.dumps(audit_out, indent=2, default=float, allow_nan=False))
    daily_df = pd.DataFrame(returns)
    daily_df.to_csv(V6 / "daily_returns.csv")

    _run_family_selection(pick)
    _short_attribution(specs)
    _make_chart(daily_df, V6 / "comparison.png")


if __name__ == "__main__":
    main()
