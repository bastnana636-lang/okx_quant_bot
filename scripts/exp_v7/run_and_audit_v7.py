"""Evaluate, freeze, and run full OOS + stress audit for V7 (8 pre-registered paths).

Reuses cached Core .npz files from data/exp_v5/ and data/exp_v6/ (no Core 5m reruns needed).
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "scripts/exp_v6"),
    str(ROOT / "scripts/exp_v5"),
    str(ROOT / "scripts/exp_v4"),
    str(ROOT / "scripts/exp_v3"),
    str(ROOT),
]

from audit import paired  # noqa: E402
from portfolio import metrics, stats  # noqa: E402

D5 = ROOT / "data/exp_v5"
D6 = ROOT / "data/exp_v6"
D7 = ROOT / "data/exp_v7"
V7 = ROOT / "scripts/exp_v7"
V7.mkdir(parents=True, exist_ok=True)


@lru_cache(16)
def _load_ov(name: str):
    for d in (D7, D6, D5):
        p = d / "overlays" / f"{name}.npz"
        if p.exists():
            f = np.load(p)
            return {k: f[k] for k in f.files}
    raise FileNotFoundError(f"Overlay not found: {name}")


@lru_cache(8)
def _load_engine(period: str, core: str):
    for d in (D6, D5):
        p = d / period / f"{core}.npz"
        if p.exists():
            f = np.load(p)
            return {k: f[k] for k in f.files}
    raise FileNotFoundError(f"Core not found: {period}/{core}")


def simulate_v7(
    period: str = "main",
    core: str = "base",
    cw: float = 1.0,
    x: str = "aqr",
    xw: float = 0.55,
    carry: str = "carry",
    car: float = 0.50,
    tv: float = 0.32,
    cap: float = 3.5,
    fee: float = 1.0,
    lag24: bool = False,
    ret5: bool = False,
):
    d = _load_engine(period, core)
    syms = list(d["syms"])
    r = d["ret"] * cw
    exp = d["w"] * cw
    idx = d["idx"]
    new = idx // 3600
    starts = np.r_[0, np.flatnonzero(np.diff(new)) + 1]
    ends = np.r_[starts[1:] - 1, len(idx) - 1]
    hours = new[starts]

    ref = _load_ov("aqr")
    cols = list(ref["syms"])
    pos = [cols.index(s.split("-")[0]) for s in syms]
    swap = np.zeros((len(hours), len(cols)))
    spot = np.zeros(len(hours))
    pnl = np.zeros(len(hours))

    for name, size in [(x, xw), (carry, car)]:
        if name is None or size == 0:
            continue
        ov_name = name
        if lag24 and (D7 / "overlays" / f"{name}_lag24.npz").exists():
            ov_name = f"{name}_lag24"
        a = _load_ov(ov_name)
        loc = np.searchsorted(a["idx"], hours * 3600)
        assert np.all(a["idx"][loc] == hours * 3600)
        w = a["w"][loc] * size
        if name in ("carry", "netcarry", "carry_delayed"):
            spot += np.abs(w).sum(axis=1)
            swap -= w
        else:
            swap += w
        pnl += size * (a["gross"][loc] - fee * a["fee"][loc])

    r = r.copy()
    r[ends] += pnl
    gross_rest = np.abs(swap).sum(axis=1) - np.abs(swap[:, pos]).sum(axis=1) + spot
    count = ends - starts + 1
    gross = np.repeat(gross_rest, count) + np.abs(
        exp + np.repeat(swap[:, pos], count, axis=0)
    ).sum(axis=1)
    hr = np.add.reduceat(r, starts)

    sq = 2.0 * np.minimum(hr, 0.0) ** 2
    vol = np.sqrt(pd.Series(sq).shift().ewm(halflife=480, min_periods=72).mean() * 8760)
    scale = (
        (tv / vol.clip(lower=0.001))
        .clip(0.45, 1.0)
        .where(hours % 4 == 0)
        .ffill()
        .fillna(1.0)
        .values
    )
    s = np.minimum(np.repeat(scale, count), cap / np.maximum(gross, 0.001))
    costs = np.abs(np.diff(s, prepend=s[0])) * gross * 0.0002 * fee
    ans = r * s - costs
    if ret5:
        return pd.Series(ans, index=pd.to_datetime(idx, unit="s", utc=True)), s * gross
    return pd.Series(
        np.expm1(np.add.reduceat(np.log1p(ans), starts)),
        index=pd.to_datetime(hours * 3600, unit="s", utc=True),
    )


SPECS = {
    "base": dict(core="base", x="aqr", xw=0.55),
    "xsec_adr_add": dict(core="base", x="xsec_adr_add", xw=0.55),
    "xsec_adr_dual": dict(core="base", x="xsec_adr_dual", xw=0.55),
    "xsec_adr_blend": dict(core="base", x="xsec_adr_blend", xw=0.55),
    "v7_cex_adr_add": dict(core="oc_cex_veto", x="xsec_adr_add", xw=0.55),
    "v7_cex_adr_add65": dict(core="oc_cex_veto", x="xsec_adr_add", xw=0.65),
    "v7_cex_adr_blend65": dict(core="oc_cex_veto", x="xsec_adr_blend", xw=0.65),
    "v7_oi_cex_adr_add65": dict(core="oc_core_oi_all", x="xsec_adr_add", xw=0.65),
}


def _make_chart(daily_returns: pd.DataFrame, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    cols_to_plot = [c for c in ["base", "xsec_adr_add", "v7_cex_adr_add", "v7_cex_adr_add65", "v7_cex_adr_blend65", "v7_oi_cex_adr_add65"] if c in daily_returns.columns]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [2.1, 1.0]})
    eq = (1.0 + daily_returns[cols_to_plot]).cumprod()
    for col in cols_to_plot:
        lw = 2.1 if col == "base" else 1.4
        ls = "--" if col == "base" else "-"
        ax1.plot(eq.index, eq[col], label=col, linewidth=lw, linestyle=ls)
        dd = (eq[col] / eq[col].cummax() - 1.0) * 100.0
        ax2.plot(eq.index, dd, label=col, linewidth=lw, linestyle=ls)

    ax1.set_yscale("log")
    ax1.set_title("V7 活跃地址动量 (z_adr_act) + CEX 净流过滤：拼接净值曲线（2022–2026）", fontsize=12)
    ax1.set_ylabel("净值（初始=1）")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", ncol=3, fontsize=9)

    ax2.set_title("回撤曲线（%）", fontsize=11)
    ax2.set_ylabel("回撤 (%)")
    ax2.grid(True, alpha=0.25)
    for dt in ("2023-07-01", "2026-04-01", "2026-12-04"):
        ts = pd.Timestamp(dt)
        ax1.axvline(ts, color="gray", linestyle=":", linewidth=0.9, alpha=0.6)
        ax2.axvline(ts, color="gray", linestyle=":", linewidth=0.9, alpha=0.6)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    print("=== V7 PURE SLEEVE CORRELATION & STANDALONE STATS (DEV) ===", flush=True)
    base_dev = simulate_v7(period="main", **SPECS["base"]).loc["2023-07":"2026-03"]
    base_d = np.expm1(np.log1p(base_dev).resample("1D").sum())
    aqr_ov = _load_ov("aqr")
    aqr_s = pd.Series(aqr_ov["gross"] - aqr_ov["fee"], index=pd.to_datetime(aqr_ov["idx"], unit="s", utc=True))
    aqr_d = np.expm1(np.log1p(aqr_s.clip(lower=-0.5).loc["2023-07":"2026-03"]).resample("1D").sum())

    sleeve_stats = {}
    for ov_name in ["aqr", "xsec_adr_add", "xsec_adr_dual", "xsec_adr_blend", "xsec_adr_pure"]:
        a = _load_ov(ov_name)
        s = pd.Series(a["gross"] - a["fee"], index=pd.to_datetime(a["idx"], unit="s", utc=True))
        d = np.expm1(np.log1p(s.clip(lower=-0.5).loc["2023-07":"2026-03"]).resample("1D").sum())
        cb = float(d.corr(base_d))
        ca = float(d.corr(aqr_d))
        sr = float(d.mean() / max(d.std(), 1e-12) * np.sqrt(365))
        cagr = stats(s.loc["2023-07":"2026-03"])["cagr"]
        sleeve_stats[ov_name] = {"corr_base": round(cb, 3), "corr_aqr": round(ca, 3), "dev_sr": round(sr, 3), "dev_cagr": round(cagr, 2)}
        print(f"  {ov_name:16s}: corr_base={cb:+.3f}  corr_aqr={ca:+.3f}  dev_SR={sr:+.3f}  dev_CAGR={cagr:+.2f}%", flush=True)

    print("\n=== V7 DEV EVALUATION (FIT 2023-07..2025-06, VAL 2025-07-15..2026-03) ===", flush=True)
    dev_results = {}
    for nm, cfg in SPECS.items():
        r = simulate_v7(period="main", **cfg)
        m = metrics(r)
        dev_results[nm] = m
        print(
            f"  {nm:20s} | DEV={m['dev']['cagr']:6.2f}%/{m['dev']['dd']:5.2f}% SR={m['dev']['sh']:.3f} "
            f"| FIT SR={m['fit']['sh']:.3f} | VAL SR={m['valid']['sh']:.3f} | ES5={m['dev']['es']:6.3f}%",
            flush=True,
        )

    # Pre-registered selection rule (strictly on DEV)
    b = dev_results["base"]
    eligible = []
    for k, m in dev_results.items():
        if k == "base":
            continue
        if m["dev"]["dd"] <= 14.5 and m["fit"]["sh"] > b["fit"]["sh"] and m["valid"]["sh"] > b["valid"]["sh"]:
            eligible.append((min(m["fit"]["sh"] - b["fit"]["sh"], m["valid"]["sh"] - b["valid"]["sh"]), k))
    eligible.sort(reverse=True)
    pick = eligible[0][1] if eligible else max(
        [k for k in SPECS if k != "base"],
        key=lambda k: min(dev_results[k]["fit"]["sh"] - b["fit"]["sh"], dev_results[k]["valid"]["sh"] - b["valid"]["sh"]),
    )
    print(f"\nEligible ({len(eligible)}): {[k for _, k in eligible]}  => PICK={pick}", flush=True)

    # Full OOS & stress audit for all 8 paths
    print("\n=== V7 FULL OOS & STRESS AUDIT ===", flush=True)
    audit_out = {}
    returns = {}
    dev_log_series = {}
    bmain = brecent = btotal = None
    for nm, cfg in SPECS.items():
        main_r = simulate_v7(period="main", **cfg)
        bear_r = simulate_v7(period="bear", **cfg)
        dec_r = simulate_v7(period="dec", **cfg)
        total = pd.concat([bear_r, main_r, dec_r])
        assert total.index.is_unique and np.isfinite(total.values).all()
        recent = main_r.loc["2026-04":]
        dev_log_series[nm] = np.log1p(main_r.loc[:"2026-03"]).resample("1D").sum()

        m = {k: stats(r) for k, r in dict(main=main_r, bear=bear_r, dec=dec_r, total=total, recent=recent).items()}
        m["dev"] = dev_results[nm]["dev"]
        m["fit"] = dev_results[nm]["fit"]
        m["valid"] = dev_results[nm]["valid"]
        for kind in ["fees", "jitter", "large", "lag24"]:
            args = cfg.copy()
            c_name = args["core"]
            if kind == "lag24":
                args["lag24"] = True
                if (D6 / "main" / f"lag24_{c_name}.npz").exists():
                    args["core"] = f"lag24_{c_name}"
            else:
                args["core"] = f"{kind}_{c_name}"
            if kind == "fees":
                args["fee"] = 2.0
            m[kind] = stats(simulate_v7(period="main", **args))

        day = np.log1p(total).resample("1D").sum()
        m["rolling365_pct"] = np.percentile(np.expm1(day.rolling(365).sum().dropna()) * 100.0, [0, 10, 50, 90, 100]).round(2).tolist()
        m["uw"] = int((day.cumsum() < day.cumsum().cummax()).groupby(day.cumsum().cummax()).sum().max())
        five, g = simulate_v7(period="main", **cfg, ret5=True)
        assert np.allclose(np.log1p(five).resample("1h").sum(), np.log1p(main_r), atol=1e-6)
        m["maxgross"] = round(float(g.max()), 3)

        if nm == "base":
            bmain, brecent, btotal = main_r, recent, total
        else:
            m["paired"] = {k: paired(v, bv) for k, v, bv in [("main", main_r, bmain), ("recent", recent, brecent), ("total", total, btotal)]}

        returns[nm] = np.expm1(day)
        audit_out[nm] = m
        print(
            f"  {nm:20s} | Main={m['main']['cagr']:6.2f}%/{m['main']['dd']:5.2f}% "
            f"| Tot={m['total']['cagr']:6.2f}%/{m['total']['dd']:5.2f}% SR={m['total']['sh']:.3f} "
            f"| Bear={m['bear']['roi']:+5.2f}% | Rec={m['recent']['roi']:6.2f}% | Dec={m['dec']['roi']:+5.2f}% "
            f"| Fee2x={m['fees']['cagr']:6.2f}% | Jit={m['jitter']['cagr']:6.2f}% | Lag24={m['lag24']['cagr']:6.2f}% | UW={m['uw']}d",
            flush=True,
        )

    # Family-wise multiple testing across the 8 pre-registered paths
    daily_df_dev = pd.DataFrame(dev_log_series)
    base_dev_log = daily_df_dev["base"]
    delta = daily_df_dev.sub(base_dev_log, axis=0)
    delta = delta.loc[:, ~delta.T.duplicated()]
    mu = delta.mean().values
    n = len(delta)
    sel = {"records": len(SPECS), "unique_paths": len(mu), "n_days": n, "pick": pick, "eligible": [k for _, k in eligible]}
    for block in [7, 28]:
        rng = np.random.default_rng(42)
        z = delta.to_numpy() - mu
        obs = float((daily_df_dev[pick] - base_dev_log).mean())
        vals = []
        for _ in range(20):
            starts = rng.integers(n, size=(100, (n + block - 1) // block, 1))
            sampled = ((starts + np.arange(block)) % n).reshape(100, -1)[:, :n]
            weights = np.stack([np.bincount(row, minlength=n) for row in sampled]) / n
            vals.extend((weights @ z).max(axis=1))
        sel[str(block)] = dict(
            annual_log_difference=round(365 * obs, 5),
            adjusted_p=round(float((1 + sum(v >= obs for v in vals)) / (1 + len(vals))), 4),
        )
    print(f"\n=== FAMILY-WISE MULTIPLE TESTING (8 PATHS) ===\n  {sel}", flush=True)

    (V7 / "audit.json").write_text(json.dumps({"sleeves": sleeve_stats, "results": audit_out}, indent=2, default=float, allow_nan=False))
    (V7 / "selection.json").write_text(json.dumps(sel, indent=2))
    daily_out = pd.DataFrame(returns)
    daily_out.to_csv(V7 / "daily_returns.csv")
    _make_chart(daily_out, V7 / "comparison.png")


if __name__ == "__main__":
    main()
