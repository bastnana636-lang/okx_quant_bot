"""Evaluate V6 single on-chain ideas and structured combinations on DEV (fit + valid only).

Strictly separates development selection from OOS evaluation (bear, recent, dec, stress).
Saves all trial records to data/exp_v6/eval_trials.json and freezes candidates to scripts/exp_v6/frozen.json.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/exp_v5"), str(ROOT / "scripts/exp_v4"), str(ROOT / "scripts/exp_v3"), str(ROOT)]

from portfolio import metrics, stats  # noqa: E402

D5 = ROOT / "data/exp_v5"
D6 = ROOT / "data/exp_v6"
V6 = ROOT / "scripts/exp_v6"


@lru_cache(16)
def _load_ov(name: str):
    p6 = D6 / "overlays" / f"{name}.npz"
    path = p6 if p6.exists() else (D5 / "overlays" / f"{name}.npz")
    f = np.load(path)
    return {k: f[k] for k in f.files}


@lru_cache(4)
def _load_engine(period: str, core: str):
    p6 = D6 / period / f"{core}.npz"
    path = p6 if p6.exists() else (D5 / period / f"{core}.npz")
    f = np.load(path)
    return {k: f[k] for k in f.files}


@lru_cache(2)
def _load_gstab(lag24: bool = False) -> pd.Series:
    oc = pd.read_pickle(D6 / ("onchain_panel_lag24.pkl" if lag24 else "onchain_panel.pkl"))
    return oc["global_stab_14d"].fillna(0.0)


def simulate_v6(
    period: str = "main",
    core: str = "base",
    cw: float = 1.0,
    x: str | None = "aqr",
    xw: float = 0.55,
    carry: str | None = "carry",
    car: float = 0.50,
    ev: str | None = None,
    ew: float = 0.25,
    ev2: str | None = None,
    ew2: float = 0.0,
    vt: str = "down",
    tv: float = 0.32,
    cap: float = 3.5,
    fee: float = 1.0,
    oc_vt: bool = False,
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

    for name, size in [(x, xw), (carry, car), (ev, ew), (ev2, ew2)]:
        if name is None or size == 0:
            continue
        ov_name = name
        if lag24 and (D6 / "overlays" / f"{name}_lag24.npz").exists():
            ov_name = f"{name}_lag24"
        a = _load_ov(ov_name)
        loc = np.searchsorted(a["idx"], hours * 3600)
        assert np.all(a["idx"][loc] == hours * 3600), f"alignment mismatch for {ov_name}"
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

    if vt == "none":
        scale = np.ones(len(hr))
    else:
        sq = 2.0 * np.minimum(hr, 0.0) ** 2 if vt == "down" else hr**2
        vol = np.sqrt(
            pd.Series(sq).shift().ewm(halflife=480, min_periods=72).mean() * 8760
        )
        if oc_vt:
            gs = _load_gstab(lag24=lag24).reindex(
                pd.to_datetime(hours * 3600, unit="s", utc=True), method="ffill"
            ).fillna(0.0).to_numpy()
            # Pre-registered macro liquidity target vol: expand to 38% during inflow, tighten to 26% in outflow
            tv_arr = np.where(gs > 0.005, 0.38, np.where(gs < -0.005, 0.26, 0.32))
            if tv != 0.32:
                # Preserve relative scaling if testing higher risk frontier
                tv_arr = tv_arr * (tv / 0.32)
            scale = (
                (pd.Series(tv_arr) / vol.clip(lower=0.001))
                .clip(0.45, 1.25)
                .where(hours % 4 == 0)
                .ffill()
                .fillna(1.0)
                .values
            )
        else:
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


SINGLE_SPECS = {
    "base": dict(core="base"),
    # Idea 1: Macro stablecoin liquidity
    "oc_stab_short": dict(core="oc_stab_short"),
    "oc_stab_regime": dict(core="oc_stab_regime"),
    "oc_stab_vt": dict(core="base", oc_vt=True),
    # Idea 2: BTC/ETH CEX exchange netflow
    "oc_cex_veto": dict(core="oc_cex_veto"),
    "oc_cex_ev": dict(core="base", ev="oc_cex_ev", ew=0.25),
    # Idea 3: Cross-sectional on-chain enhanced XSEC
    "xsec_oc_add": dict(core="base", x="xsec_oc_add"),
    "xsec_oc_dual": dict(core="base", x="xsec_oc_dual"),
    "xsec_oc_blend": dict(core="base", x="xsec_oc_blend"),
    "xsec_oc_pure": dict(core="base", x="xsec_oc_pure"),
    # Idea 4: Daily low-turnover ecosystem rotation sleeve
    "oc_eco_rot": dict(core="base", ev="oc_eco_rot", ew=0.25),
    # Combined Core variants
    "oc_core_both": dict(core="oc_core_both"),
    "oc_core_oi_all": dict(core="oc_core_oi_all"),
}

COMBO_SPECS = {
    "combo_macro_xsec": dict(core="oc_stab_short", x="xsec_oc_add"),
    "combo_macro_dual": dict(core="oc_stab_short", x="xsec_oc_dual", xw=0.65),
    "combo_macro_blend": dict(core="oc_stab_short", x="xsec_oc_blend", xw=0.65),
    "combo_macro_vt_dual": dict(core="oc_stab_short", x="xsec_oc_dual", xw=0.65, oc_vt=True),
    "combo_eco_add": dict(core="base", x="aqr", ev="oc_eco_rot", ew=0.35),
    "combo_cex_ev_dual": dict(core="oc_stab_short", x="xsec_oc_dual", xw=0.65, ev="oc_cex_ev", ew=0.20),
    "combo_full_35x": dict(
        core="oc_core_both", x="xsec_oc_dual", xw=0.65, ev="oc_eco_rot", ew=0.25, oc_vt=True, cap=3.5
    ),
    "combo_full_oi_35x": dict(
        core="oc_core_oi_all", x="xsec_oc_dual", xw=0.65, ev="oc_eco_rot", ew=0.25, oc_vt=True, cap=3.5
    ),
    "combo_full_noeco_35x": dict(
        core="oc_core_oi_all", x="xsec_oc_dual", xw=0.65, oc_vt=True, cap=3.5
    ),
    "combo_return_45x": dict(
        core="oc_stab_short", x="xsec_oc_dual", xw=0.80, cw=1.25, car=0.60, ev="oc_eco_rot", ew=0.25,
        oc_vt=True, tv=0.42, cap=4.5,
    ),
}


def main():
    all_trials = {}
    daily_map = {}

    print("=== STAGE A: SINGLE IDEAS (DEV 2023-07..2026-03) ===", flush=True)
    print(f"{'ID':22s} | {'DEV CAGR':>8s} {'DEV DD':>7s} {'DEV SR':>7s} | {'FIT SR':>7s} {'VAL SR':>7s} | {'ES5%':>7s}", flush=True)
    print("-" * 82, flush=True)
    for name, cfg in SINGLE_SPECS.items():
        r = simulate_v6(period="main", **cfg)
        m = metrics(r)
        all_trials[name] = dict(group="single", config=cfg, **m)
        daily_map[name] = np.expm1(np.log1p(r.loc["2023-07":"2026-03"]).resample("1D").sum())
        print(
            f"{name:22s} | {m['dev']['cagr']:7.2f}% {m['dev']['dd']:6.2f}% {m['dev']['sh']:7.3f} | "
            f"{m['fit']['sh']:7.3f} {m['valid']['sh']:7.3f} | {m['dev']['es']:6.3f}%",
            flush=True,
        )

    # Check sleeve orthogonality (correlation of pure overlay daily returns vs base)
    print("\n=== PURE SLEEVE DAILY CORRELATION VS V4 BASE (DEV) ===", flush=True)
    base_d = daily_map["base"]
    corr_out = {}
    for ov_name in ["aqr", "xsec_oc_add", "xsec_oc_dual", "xsec_oc_pure", "oc_cex_ev", "oc_eco_rot", "carry"]:
        a = _load_ov(ov_name)
        s = pd.Series(a["gross"] - a["fee"], index=pd.to_datetime(a["idx"], unit="s", utc=True))
        d = np.expm1(np.log1p(s.clip(lower=-0.5).loc["2023-07":"2026-03"]).resample("1D").sum())
        c_val = float(d.corr(base_d))
        corr_out[ov_name] = round(c_val, 3)
        print(f"  {ov_name:16s}: corr_with_base={c_val:+.3f}  dev_SR={d.mean()/max(d.std(),1e-12)*np.sqrt(365):+.3f}  dev_CAGR={stats(s.loc['2023-07':'2026-03'])['cagr']:+.2f}%", flush=True)

    print("\n=== STAGE B: STRUCTURED COMBINATIONS (DEV 2023-07..2026-03) ===", flush=True)
    print(f"{'ID':22s} | {'DEV CAGR':>8s} {'DEV DD':>7s} {'DEV SR':>7s} | {'FIT SR':>7s} {'VAL SR':>7s} | {'ES5%':>7s}", flush=True)
    print("-" * 82, flush=True)
    for name, cfg in COMBO_SPECS.items():
        r = simulate_v6(period="main", **cfg)
        m = metrics(r)
        all_trials[name] = dict(group="combo", config=cfg, **m)
        daily_map[name] = np.expm1(np.log1p(r.loc["2023-07":"2026-03"]).resample("1D").sum())
        print(
            f"{name:22s} | {m['dev']['cagr']:7.2f}% {m['dev']['dd']:6.2f}% {m['dev']['sh']:7.3f} | "
            f"{m['fit']['sh']:7.3f} {m['valid']['sh']:7.3f} | {m['dev']['es']:6.3f}%",
            flush=True,
        )

    # Strict pre-registered selection rule (mirrors V5):
    # dev DD <= 14.5%, dev CAGR >= base, dev ES >= base (less negative), fit SR > base & valid SR > base
    # Rank eligible by min(fit_SR_gain, valid_SR_gain)
    b = all_trials["base"]
    eligible = []
    for k, rec in all_trials.items():
        if k == "base" or k == "combo_return_45x":
            continue
        if (
            rec["dev"]["dd"] <= 14.5
            and rec["dev"]["cagr"] >= b["dev"]["cagr"]
            and rec["dev"]["es"] >= b["dev"]["es"]
            and rec["fit"]["sh"] > b["fit"]["sh"]
            and rec["valid"]["sh"] > b["valid"]["sh"]
        ):
            score = min(rec["fit"]["sh"] - b["fit"]["sh"], rec["valid"]["sh"] - b["valid"]["sh"])
            eligible.append((score, k))
    eligible.sort(reverse=True)
    print("\n=== ELIGIBLE CANDIDATES (STRICT ANTI-OVERFIT FILTER) ===", flush=True)
    for sc, k in eligible:
        print(f"  {k:22s}: min_SR_gain={sc:+.3f}  dev_CAGR={all_trials[k]['dev']['cagr']:.2f}%  dev_DD={all_trials[k]['dev']['dd']:.2f}%", flush=True)

    # Freeze top pick + key benchmarks for OOS audit
    pick = eligible[0][1] if eligible else max(
        [k for k in all_trials if k not in ("base", "combo_return_45x")],
        key=lambda k: min(all_trials[k]["fit"]["sh"] - b["fit"]["sh"], all_trials[k]["valid"]["sh"] - b["valid"]["sh"]),
    )
    best_single = max(
        [k for k in SINGLE_SPECS if k != "base"],
        key=lambda k: all_trials[k]["dev"]["sh"],
    )
    best_combo = max(
        [k for k in COMBO_SPECS if k != "combo_return_45x"],
        key=lambda k: all_trials[k]["dev"]["sh"],
    )
    frozen_names = []
    for nm in ["base", pick, best_single, best_combo, "combo_full_35x", "combo_return_45x"]:
        if nm not in frozen_names:
            frozen_names.append(nm)

    frozen = {
        "pick": pick,
        "eligible": [k for _, k in eligible],
        "specs": {nm: all_trials[nm]["config"] for nm in frozen_names},
        "sleeve_corr_vs_base": corr_out,
    }
    (V6 / "frozen.json").write_text(json.dumps(frozen, indent=2))
    (D6 / "eval_trials.json").write_text(json.dumps(all_trials, indent=2))
    print(f"\nFrozen {len(frozen_names)} candidates (pick={pick}): {frozen_names}", flush=True)


if __name__ == "__main__":
    main()
