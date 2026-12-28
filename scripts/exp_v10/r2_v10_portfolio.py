"""Round 2 V10: Portfolio Synthesis, ERC High-Compound Frontier, LOO Ablation & Freeze.

STRICTLY DEV ONLY (FIT 2023-07..2025-06 | VAL 2025-07-15..2026-03).
Extends simulate_v9 cleanly to search data/exp_v10/overlays/ first.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "scripts/exp_v9", ROOT / "scripts/exp_v8", ROOT / "scripts/exp_v7", ROOT / "scripts/exp_v5", ROOT / "scripts/exp_v4", ROOT / "scripts/exp_v3", ROOT):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from common_v8 import CARRY_SLEEVE_NAMES, D5, D6, D7, D8, load_engine, metrics_dev  # noqa: E402

D9 = ROOT / "data/exp_v9"
D10 = ROOT / "data/exp_v10"
O10 = D10 / "overlays"
HERE = Path(__file__).resolve().parent


@lru_cache(64)
def load_overlay_v10(name: str) -> Dict[str, np.ndarray]:
    for d in (D10, D9, D8, D7, D6, D5):
        fp = d / "overlays" / f"{name}.npz"
        if fp.exists():
            f = np.load(fp)
            return {k: f[k] for k in f.files}
    raise FileNotFoundError(f"Overlay not found: {name}")


def simulate_v10(
    period: str = "main",
    core: str = "oc_cex_veto",
    cw: float = 1.0,
    sleeves: Optional[Dict[str, float]] = None,
    vt: str = "down",
    tv: float = 0.32,
    min_scale: float = 0.45,
    max_scale: float = 1.0,
    halflife_h: float = 480.0,
    rebal_vt_h: int = 4,
    cap: float = 3.5,
    dir_cap: Optional[float] = None,
    tail_shock: float = 0.0,
    fee: float = 1.0,
    lag24: bool = False,
    delay1h: bool = False,
    dyn_mode: Optional[str] = None,
    dyn_hl_days: float = 45.0,
    return_diag: bool = False,
):
    if sleeves is None:
        sleeves = {"xsec_adr_blend": 0.65, "carry": 0.50}

    d = load_engine(period, core)
    syms = list(d["syms"])
    core_coins = [s.split("-")[0] for s in syms]
    n5 = len(d["idx"])
    r = d["ret"].astype(np.float64) * cw
    exp = d["w"].astype(np.float64) * cw
    idx = d["idx"]

    new = idx // 3600
    starts = np.r_[0, np.flatnonzero(np.diff(new)) + 1]
    ends = np.r_[starts[1:] - 1, n5 - 1]
    hours = new[starts]
    count = ends - starts + 1
    nh = len(hours)

    sleeve_names = [k for k, v in sleeves.items() if v != 0.0]
    loaded: List[Tuple[str, float, Dict[str, np.ndarray], List[str]]] = []
    all_coins_set = set(core_coins)
    for nm in sleeve_names:
        size = float(sleeves[nm])
        ov_nm = nm
        if delay1h:
            for dd in (O10, D9 / "overlays", D8 / "overlays"):
                if (dd / f"{nm}_delay1h.npz").exists():
                    ov_nm = f"{nm}_delay1h"
                    break
        elif lag24:
            for dd in (O10, D9 / "overlays", D8 / "overlays", D7 / "overlays"):
                if (dd / f"{nm}_lag24.npz").exists():
                    ov_nm = f"{nm}_lag24"
                    break
        a = load_overlay_v10(ov_nm)
        a_syms = [str(x) for x in a["syms"]]
        all_coins_set.update(a_syms)
        loaded.append((nm, size, a, a_syms))

    cols = sorted(all_coins_set)
    col_idx = {c: i for i, c in enumerate(cols)}
    n_cols = len(cols)
    pos = [col_idx[c] for c in core_coins]

    swap = np.zeros((nh, n_cols), dtype=np.float64)
    dir_swap = np.zeros((nh, n_cols), dtype=np.float64)
    spot_gross = np.zeros(nh, dtype=np.float64)
    pnl_total = np.zeros(nh, dtype=np.float64)

    eng_data: List[Tuple[str, np.ndarray, np.ndarray]] = []
    eng_pnls: List[np.ndarray] = [np.add.reduceat(r, starts)]

    for nm, size, a, a_syms in loaded:
        loc = np.searchsorted(a["idx"], hours * 3600)
        assert np.all(a["idx"][loc] == hours * 3600), f"Alignment mismatch for {nm}"
        w_src = a["w"][loc].astype(np.float64) * size
        w_dst = np.zeros((nh, n_cols), dtype=np.float64)
        w_dst[:, [col_idx[c] for c in a_syms]] = w_src
        p_nm = size * (a["gross"][loc] - fee * a["fee"][loc])
        if dyn_mode is not None:
            eng_pnls.append(p_nm)
            eng_data.append((nm, w_dst, p_nm))
        else:
            if nm in CARRY_SLEEVE_NAMES:
                spot_gross += np.abs(w_dst).sum(axis=1)
                swap -= w_dst
            else:
                swap += w_dst
                dir_swap += w_dst
            pnl_total += p_nm

    if dyn_mode is not None:
        hl_h = max(24.0, dyn_hl_days * 24.0)
        e_mat = np.column_stack(eng_pnls)
        e_df = pd.DataFrame(e_mat).shift(1)
        dv = np.sqrt(2.0 * e_df.clip(upper=0.0).pow(2).ewm(halflife=hl_h, min_periods=72).mean() * 8760.0)
        inv_v = 1.0 / dv.clip(lower=0.02)
        active = (dv > 0.015).astype(float)
        row_mean = (inv_v * active).sum(axis=1) / active.sum(axis=1).replace(0.0, np.nan)
        raw_m = inv_v.div(row_mean, axis=0).where(active > 0, 1.0).clip(0.5, 1.8).fillna(1.0)
        raw_m = raw_m.where(pd.Series(hours % 24 == 0), np.nan).ffill().fillna(1.0)
        mult_mat = raw_m.to_numpy(dtype=np.float64)

        core_m5 = np.repeat(mult_mat[:, 0], count)
        r = r * core_m5
        exp = exp * core_m5[:, None]
        for j, (nm, w_dst, p_nm) in enumerate(eng_data, start=1):
            mj = mult_mat[:, j]
            w_adj = w_dst * mj[:, None]
            if nm in CARRY_SLEEVE_NAMES:
                spot_gross += np.abs(w_adj).sum(axis=1)
                swap -= w_adj
            else:
                swap += w_adj
                dir_swap += w_adj
            pnl_total += p_nm * mj

    r = r.copy()
    r[ends] += pnl_total

    gross_rest = np.abs(swap).sum(axis=1) - np.abs(swap[:, pos]).sum(axis=1) + spot_gross
    gross = np.repeat(gross_rest, count) + np.abs(exp + np.repeat(swap[:, pos], count, axis=0)).sum(axis=1)

    if dir_cap is not None:
        dir_rest = np.abs(dir_swap).sum(axis=1) - np.abs(dir_swap[:, pos]).sum(axis=1)
        dir_gross = np.repeat(dir_rest, count) + np.abs(exp + np.repeat(dir_swap[:, pos], count, axis=0)).sum(axis=1)
    else:
        dir_gross = None

    hr = np.add.reduceat(r, starts)
    if vt == "none":
        scale = np.ones(nh, dtype=np.float64)
    else:
        sq = 2.0 * np.minimum(hr, 0.0) ** 2 if vt == "down" else hr**2
        vol = np.sqrt(pd.Series(sq).shift().ewm(halflife=halflife_h, min_periods=72).mean() * 8760.0)
        scale = (
            (tv / vol.clip(lower=0.001))
            .clip(min_scale, max_scale)
            .where(hours % rebal_vt_h == 0)
            .ffill()
            .fillna(1.0)
            .values
        )

    s = np.minimum(np.repeat(scale, count), cap / np.maximum(gross, 0.001))
    if dir_gross is not None:
        s = np.minimum(s, dir_cap / np.maximum(dir_gross, 0.001))
    if tail_shock > 0.0:
        shock = np.array([0.05 if c in ("BTC", "ETH") else 0.08 for c in cols], dtype=np.float64)
        stress = np.abs(
            (exp * shock[pos]).sum(axis=1)
            + np.repeat((swap * shock).sum(axis=1) + spot_gross * 0.08, count)
        )
        s = np.minimum(s, tail_shock / np.maximum(stress, 0.001))

    costs = np.abs(np.diff(s, prepend=s[0])) * gross * 0.0002 * fee
    ans = r * s - costs
    hr_ret = pd.Series(
        np.expm1(np.add.reduceat(np.log1p(np.clip(ans, -0.99, None)), starts)),
        index=pd.to_datetime(hours * 3600, unit="s", utc=True),
    )
    if return_diag:
        g_fin = s * gross
        dg_fin = (s * dir_gross) if dir_gross is not None else g_fin
        return hr_ret, {
            "avg_gross": round(float(g_fin.mean()), 3),
            "max_gross": round(float(g_fin.max()), 3),
            "avg_dir_gross": round(float(dg_fin.mean()), 3),
            "max_dir_gross": round(float(dg_fin.max()), 3),
        }
    return hr_ret


def main():
    r1 = json.loads((D10 / "r1_v10_dev.json").read_text())["sleeves"]
    print("=== V10 ROUND 1 SURVIVORS (FIT > 0 & VAL > 0 & 2xFee SR > 0.80) ===")
    for nm, m in r1.items():
        ok = m["fit"]["sh"] > 0 and m["valid"]["sh"] > 0 and m["dev_2x_sh"] > 0.80
        print(f"  {nm:22s}: FIT={m['fit']['sh']:+5.2f} VAL={m['valid']['sh']:+5.2f} DEV={m['dev']['sh']:+5.2f} 2x={m['dev_2x_sh']:+5.2f} => {'SURVIVE' if ok else 'drop'}")

    MIX_V8 = {"xsec_adr_blend": 0.40, "xsec_struct_slow": 0.40, "bidir_perp_carry": 0.30, "carry": 0.50}
    MIX_V9 = dict(MIX_V8, v9_retail_contra=0.25)
    MIX_V10 = {
        "xsec_adr_blend": 0.35,
        "xsec_struct_slow": 0.35,
        "bidir_perp_carry": 0.25,
        "v10_crowd_contra": 0.35,
        "v10_crowd_majors_dir": 0.35,
        "carry": 0.50,
    }
    MIX_V10_BIG = {k: round(v * 1.45, 2) for k, v in MIX_V10.items()}
    MIX_V10_BIG["carry"] = 0.60

    CANDS: Dict[str, Dict[str, Any]] = {
        # Historical anchors
        "v7_base": dict(core="oc_cex_veto", cw=1.0, sleeves={"xsec_adr_blend": 0.65, "carry": 0.50}, vt="down", tv=0.32, min_scale=0.45, max_scale=1.0, cap=3.5),
        "v8_mixB_35x": dict(core="oc_cex_veto", cw=1.0, sleeves=MIX_V8, vt="down", tv=0.32, min_scale=0.45, max_scale=1.0, cap=3.5),
        "v9_35_mix_35x": dict(core="oc_cex_veto", cw=1.0, sleeves=MIX_V9, vt="down", tv=0.32, min_scale=0.45, max_scale=1.0, cap=3.5),
        "v9_35_erc_35x": dict(core="oc_cex_veto", cw=1.0, sleeves=MIX_V9, vt="down", tv=0.34, min_scale=0.45, max_scale=1.25, cap=3.5, dyn_mode="erc", dyn_hl_days=45.0),
        # V10 Tiers
        "v10_lowdd_30x": dict(core="oc_cex_veto", cw=0.85, sleeves=MIX_V10, vt="down", tv=0.28, min_scale=0.45, max_scale=1.0, cap=3.0),
        "v10_mix_35x": dict(core="oc_cex_veto", cw=1.0, sleeves=MIX_V10, vt="down", tv=0.32, min_scale=0.45, max_scale=1.0, cap=3.5),
        "v10_erc_35x": dict(core="oc_cex_veto", cw=1.0, sleeves=MIX_V10, vt="down", tv=0.34, min_scale=0.45, max_scale=1.25, cap=3.5, dyn_mode="erc", dyn_hl_days=45.0),
        "v10_neutbud_50x": dict(core="oc_cex_veto", cw=1.0, sleeves=MIX_V10_BIG, vt="down", tv=0.44, min_scale=0.45, max_scale=1.55, cap=5.0, dir_cap=3.0),
        "v10_erc_50x": dict(core="oc_cex_veto", cw=1.20, sleeves=MIX_V10_BIG, vt="down", tv=0.45, min_scale=0.45, max_scale=1.55, cap=5.0, dir_cap=3.5, tail_shock=0.14, dyn_mode="erc", dyn_hl_days=45.0),
        "v10_erc_65x": dict(core="oc_cex_veto", cw=1.60, sleeves={k: round(v * 1.85, 2) for k, v in MIX_V10.items()}, vt="down", tv=0.60, min_scale=0.45, max_scale=1.80, cap=6.5, tail_shock=0.18, dyn_mode="erc", dyn_hl_days=45.0),
        "v10_bal_65x": dict(core="oc_cex_veto", cw=1.60, sleeves={k: round(v * 1.65, 2) for k, v in MIX_V10.items()}, vt="down", tv=0.62, min_scale=0.45, max_scale=1.80, cap=6.5, tail_shock=0.18),
        "v10_erc_80x": dict(core="oc_cex_veto", cw=2.00, sleeves={k: round(v * 2.25, 2) for k, v in MIX_V10.items()}, vt="down", tv=0.72, min_scale=0.45, max_scale=1.95, cap=8.0, tail_shock=0.22, dyn_mode="erc", dyn_hl_days=45.0),
    }

    print("\n=== V10 ROUND 2: PORTFOLIO SYNTHESIS & ERC FRONTIER (DEV ONLY) ===")
    print(f"{'Candidate':20s} | {'FIT':>5s} | {'VAL':>5s} | {'DEV':>5s} | {'CAGR%':>7s} | {'DD%':>6s} | {'Cap3':>4s} | {'ES5%':>7s} | {'2xSR':>5s} | {'Avg/MaxG':>9s}")
    print("-" * 106, flush=True)
    dev_res: Dict[str, Any] = {}
    for nm, cfg in CANDS.items():
        hr, dg = simulate_v10(period="main", return_diag=True, **cfg)
        m = metrics_dev(hr)
        m2 = metrics_dev(simulate_v10(period="main", fee=2.0, **cfg))
        m["diag"] = dg
        m["dev_2x_sh"] = m2["dev"]["sh"]
        dev_res[nm] = m
        d, f, v = m["dev"], m["fit"], m["valid"]
        print(
            f" {nm:19s} | {f['sh']:+5.2f} | {v['sh']:+5.2f} | {d['sh']:+5.2f} | "
            f"{d['cagr']:6.1f}% | {d['dd']:5.2f}% | {d['cap3']:4.2f} | {d['es']:6.3f}% | "
            f"{m['dev_2x_sh']:+5.2f} | {dg['avg_gross']:4.2f}/{dg['max_gross']:4.2f}",
            flush=True,
        )

    # LOO Ablation on BOTH v10_mix_35x and v10_erc_35x
    loo: Dict[str, Any] = {}
    for tgt in ("v10_mix_35x", "v10_erc_35x"):
        print(f"\n=== LOO ABLATION ON {tgt} (DEV ONLY) ===")
        bsh = dev_res[tgt]["dev"]["sh"]
        loo[tgt] = {}
        for drop in list(MIX_V10.keys()):
            sl = {k: v for k, v in MIX_V10.items() if k != drop}
            m = metrics_dev(simulate_v10(period="main", **dict(CANDS[tgt], sleeves=sl)))
            loo[tgt][drop] = {"dev_sh": m["dev"]["sh"], "contrib": round(bsh - m["dev"]["sh"], 3), "dev_dd": m["dev"]["dd"]}
            print(f"  drop {drop:20s}: DEV SR={m['dev']['sh']:+5.3f} (contrib {bsh - m['dev']['sh']:+.3f}) | DD={m['dev']['dd']:5.2f}%", flush=True)

    # ±20% Parameter Plateau on v10_erc_35x
    print("\n=== PARAMETER PLATEAU CHECK ON v10_erc_35x (DEV ONLY) ===")
    plateau: Dict[str, Any] = {}
    for lbl, mut in [("tv_0.27", dict(tv=0.27)), ("tv_0.34", dict(tv=0.34)), ("tv_0.41", dict(tv=0.41)), ("hl_30d", dict(dyn_hl_days=30.0)), ("hl_60d", dict(dyn_hl_days=60.0))]:
        m = metrics_dev(simulate_v10(period="main", **dict(CANDS["v10_erc_35x"], **mut)))
        plateau[lbl] = m["dev"]
        print(f"  {lbl:10s}: DEV CAGR={m['dev']['cagr']:6.1f}% | DD={m['dev']['dd']:5.2f}% | SR={m['dev']['sh']:+5.3f}", flush=True)

    (D10 / "r2_v10_portfolio_dev.json").write_text(json.dumps({"dev": dev_res, "loo": loo, "plateau": plateau}, indent=2))
    frozen = {"n_trials_v10": 3 + 6 + 2 + len(CANDS) + 12 + len(plateau), "candidates": CANDS}
    (HERE / "frozen_v10.json").write_text(json.dumps(frozen, indent=2))
    print(f"\nFROZEN {len(CANDS)} candidates to {HERE / 'frozen_v10.json'} (V10 trials={frozen['n_trials_v10']})", flush=True)


if __name__ == "__main__":
    main()
