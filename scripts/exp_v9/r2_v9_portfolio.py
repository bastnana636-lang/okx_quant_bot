"""Round 2 V9: Portfolio Synthesis (Track A 35-coin + Track B 65-coin), LOO Ablation & Freeze.

STRICTLY DEV ONLY (FIT 2023-07..2025-06 | VAL 2025-07-15..2026-03).
Extends simulate_v8 cleanly to support 65-coin symbol union across data/exp_v9/overlays/ + D8..D5.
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
for _p in (ROOT / "scripts/exp_v8", ROOT / "scripts/exp_v7", ROOT / "scripts/exp_v5", ROOT / "scripts/exp_v4", ROOT / "scripts/exp_v3", ROOT):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from common_v8 import CARRY_SLEEVE_NAMES, D5, D6, D7, D8, DEV_SLICE, FIT_SLICE, VAL_SLICE, load_engine, metrics_dev  # noqa: E402
from portfolio import stats  # noqa: E402

D9 = ROOT / "data/exp_v9"
O9 = D9 / "overlays"
HERE = Path(__file__).resolve().parent


@lru_cache(48)
def load_overlay_v9(name: str) -> Dict[str, np.ndarray]:
    for d in (D9, D8, D7, D6, D5):
        fp = d / "overlays" / f"{name}.npz"
        if fp.exists():
            f = np.load(fp)
            return {k: f[k] for k in f.files}
    raise FileNotFoundError(f"Overlay not found: {name}")


def simulate_v9(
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
    """Exact generalization of simulate_v8 supporting arbitrary 65-coin symbol union."""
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

    # Pre-load all active sleeves and build global symbol union (35 or 65+ coins)
    sleeve_names = [k for k, v in sleeves.items() if v != 0.0]
    loaded: List[Tuple[str, float, Dict[str, np.ndarray], List[str]]] = []
    all_coins_set = set(core_coins)
    for nm in sleeve_names:
        size = float(sleeves[nm])
        ov_nm = nm
        if delay1h and (O9 / f"{nm}_delay1h.npz").exists():
            ov_nm = f"{nm}_delay1h"
        elif lag24:
            for dd in (O9, D8 / "overlays", D7 / "overlays"):
                if (dd / f"{nm}_lag24.npz").exists():
                    ov_nm = f"{nm}_lag24"
                    break
        a = load_overlay_v9(ov_nm)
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

    eng_data: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    eng_pnls: List[np.ndarray] = [np.add.reduceat(r, starts)]

    for nm, size, a, a_syms in loaded:
        loc = np.searchsorted(a["idx"], hours * 3600)
        assert np.all(a["idx"][loc] == hours * 3600), f"Alignment mismatch for {nm}"
        w_src = a["w"][loc].astype(np.float64) * size
        w_dst = np.zeros((nh, n_cols), dtype=np.float64)
        src_map = [col_idx[c] for c in a_syms]
        w_dst[:, src_map] = w_src
        p_nm = size * (a["gross"][loc] - fee * a["fee"][loc])
        if dyn_mode is not None:
            eng_pnls.append(p_nm)
            eng_data.append((nm, w_dst, p_nm, np.abs(w_dst).sum(axis=1)))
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
        for j, (nm, w_dst, p_nm, _) in enumerate(eng_data, start=1):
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

    # Exact gross across ALL 65 coins + Core 11
    gross_core_overlap = np.abs(exp + np.repeat(swap[:, pos], count, axis=0)).sum(axis=1)
    gross_rest = np.abs(swap).sum(axis=1) - np.abs(swap[:, pos]).sum(axis=1) + spot_gross
    gross = np.repeat(gross_rest, count) + gross_core_overlap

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
            "n_coins": n_cols,
            "avg_gross": round(float(g_fin.mean()), 3),
            "max_gross": round(float(g_fin.max()), 3),
            "avg_dir_gross": round(float(dg_fin.mean()), 3),
            "max_dir_gross": round(float(dg_fin.max()), 3),
        }
    return hr_ret


def main():
    r1 = json.loads((D9 / "r1_v9_alphas_dev.json").read_text())
    print("=== V9 ROUND 1 SURVIVORS (FIT SR > 0 & VAL SR > 0 & 2xFee SR > 0.50) ===")
    surv_non_breadth: List[str] = []
    for nm, m in r1.items():
        ok = (m["fit"]["sh"] > 0.0) and (m["valid"]["sh"] > 0.0) and (m["dev_2x_sh"] > 0.50)
        tag = "SURVIVE" if ok else "drop"
        print(f"  {nm:21s}: FIT={m['fit']['sh']:+5.2f} VAL={m['valid']['sh']:+5.2f} DEV={m['dev']['sh']:+5.2f} 2x={m['dev_2x_sh']:+5.2f} => {tag}")
        if ok and not nm.endswith("_65"):
            surv_non_breadth.append(nm)

    # Pick strongest non-redundant representative from each surviving non-breadth family
    pos_pick = max([x for x in surv_non_breadth if x in ("v9_pos_combo", "v9_retail_contra", "v9_whale_vs_retail", "v9_oi_pressure")], key=lambda k: r1[k]["dev"]["sh"], default=None)
    fund_pick = max([x for x in surv_non_breadth if x in ("v9_mvrv_value", "v9_turn_mcap")], key=lambda k: r1[k]["dev"]["sh"], default=None)
    iv_pick = max([x for x in surv_non_breadth if x in ("v9_vrp_dir", "v9_eth_btc_iv")], key=lambda k: r1[k]["dev"]["sh"], default=None)
    macro_pick = "v9_macro_dir" if "v9_macro_dir" in surv_non_breadth else None
    new_picks = [p for p in (pos_pick, fund_pick, iv_pick, macro_pick) if p is not None]
    print(f"\nSelected non-OHLCV family champions: {new_picks}", flush=True)

    # Base V8 mix (35 coins)
    MIX_V8 = {"xsec_adr_blend": 0.40, "xsec_struct_slow": 0.40, "bidir_perp_carry": 0.30, "carry": 0.50}
    # Track A: 35-coin + surviving non-OHLCV alphas
    MIX_V9_35 = dict(MIX_V8)
    for pk in new_picks:
        MIX_V9_35[pk] = 0.25 if "pos" in pk or "retail" in pk or "whale" in pk or "oi" in pk else 0.20

    # Track B: Expanded 65-coin + surviving non-OHLCV alphas
    use_65 = all(f"v9_{k}" in r1 for k in ("struct_65", "aqr_65", "perp_carry_65"))
    MIX_V9_65 = {"v9_aqr_65": 0.45, "v9_struct_65": 0.45, "v9_perp_carry_65": 0.30, "carry": 0.50} if use_65 else dict(MIX_V8)
    for pk in new_picks:
        MIX_V9_65[pk] = 0.25 if "pos" in pk or "retail" in pk or "whale" in pk or "oi" in pk else 0.20

    MIX_V9_65_BIG = {k: round(v * 1.45, 2) for k, v in MIX_V9_65.items()}
    MIX_V9_65_BIG["carry"] = 0.60

    CANDS: Dict[str, Dict[str, Any]] = {
        "v7_base": dict(core="oc_cex_veto", cw=1.0, sleeves={"xsec_adr_blend": 0.65, "carry": 0.50}, vt="down", tv=0.32, min_scale=0.45, max_scale=1.0, cap=3.5),
        "v8_mixB_35x": dict(core="oc_cex_veto", cw=1.0, sleeves=MIX_V8, vt="down", tv=0.32, min_scale=0.45, max_scale=1.0, cap=3.5),
        # Track A: 35-coin + new non-OHLCV
        "v9_35_mix_35x": dict(core="oc_cex_veto", cw=1.0, sleeves=MIX_V9_35, vt="down", tv=0.32, min_scale=0.45, max_scale=1.0, cap=3.5),
        "v9_35_erc_35x": dict(core="oc_cex_veto", cw=1.0, sleeves=MIX_V9_35, vt="down", tv=0.34, min_scale=0.45, max_scale=1.25, cap=3.5, dyn_mode="erc", dyn_hl_days=45.0),
        "v9_35_neutbud_50x": dict(core="oc_cex_veto", cw=1.0, sleeves={k: round(v * 1.35, 2) for k, v in MIX_V9_35.items()}, vt="down", tv=0.42, min_scale=0.45, max_scale=1.50, cap=5.0, dir_cap=3.0),
    }
    if use_65:
        CANDS.update({
            "v9_65_pure_35x": dict(core="oc_cex_veto", cw=1.0, sleeves={"v9_aqr_65": 0.40, "v9_struct_65": 0.40, "v9_perp_carry_65": 0.30, "carry": 0.50}, vt="down", tv=0.32, min_scale=0.45, max_scale=1.0, cap=3.5),
            "v9_65_lowdd_30x": dict(core="oc_cex_veto", cw=0.85, sleeves=MIX_V9_65, vt="down", tv=0.28, min_scale=0.45, max_scale=1.0, cap=3.0),
            "v9_65_mix_35x": dict(core="oc_cex_veto", cw=1.0, sleeves=MIX_V9_65, vt="down", tv=0.32, min_scale=0.45, max_scale=1.0, cap=3.5),
            "v9_65_erc_35x": dict(core="oc_cex_veto", cw=1.0, sleeves=MIX_V9_65, vt="down", tv=0.34, min_scale=0.45, max_scale=1.25, cap=3.5, dyn_mode="erc", dyn_hl_days=45.0),
            "v9_65_neutbud_50x": dict(core="oc_cex_veto", cw=1.0, sleeves=MIX_V9_65_BIG, vt="down", tv=0.42, min_scale=0.45, max_scale=1.55, cap=5.0, dir_cap=3.0),
            "v9_65_bal_50x": dict(core="oc_cex_veto", cw=1.25, sleeves=MIX_V9_65_BIG, vt="down", tv=0.50, min_scale=0.45, max_scale=1.65, cap=5.0, tail_shock=0.14),
            "v9_65_high_65x": dict(core="oc_cex_veto", cw=1.70, sleeves={k: round(v * 1.65, 2) for k, v in MIX_V9_65.items()}, vt="down", tv=0.62, min_scale=0.45, max_scale=1.80, cap=6.5, tail_shock=0.18),
            "v9_65_front_80x": dict(core="oc_cex_veto", cw=2.10, sleeves={k: round(v * 1.95, 2) for k, v in MIX_V9_65.items()}, vt="down", tv=0.72, min_scale=0.45, max_scale=1.85, cap=8.0, tail_shock=0.22),
        })

    print("\n=== V9 ROUND 2: PORTFOLIO SYNTHESIS (DEV ONLY) ===")
    print(f"{'Candidate':20s} | {'FIT':>5s} | {'VAL':>5s} | {'DEV':>5s} | {'CAGR%':>7s} | {'DD%':>6s} | {'Cap3':>4s} | {'ES5%':>7s} | {'2xSR':>5s} | {'Avg/MaxG':>9s}")
    print("-" * 106, flush=True)
    dev_res: Dict[str, Any] = {}
    for nm, cfg in CANDS.items():
        hr, dg = simulate_v9(period="main", return_diag=True, **cfg)
        m = metrics_dev(hr)
        m2 = metrics_dev(simulate_v9(period="main", fee=2.0, **cfg))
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

    # LOO Ablation on primary V9 mix
    loo_target = "v9_65_mix_35x" if "v9_65_mix_35x" in CANDS else "v9_35_mix_35x"
    print(f"\n=== LOO ABLATION ON {loo_target} (DEV ONLY) ===")
    base_sh = dev_res[loo_target]["dev"]["sh"]
    base_sl = CANDS[loo_target]["sleeves"]
    loo: Dict[str, Any] = {}
    for drop in list(base_sl.keys()):
        sl = {k: v for k, v in base_sl.items() if k != drop}
        m = metrics_dev(simulate_v9(period="main", **dict(CANDS[loo_target], sleeves=sl)))
        loo[drop] = {"dev_sh": m["dev"]["sh"], "contrib": round(base_sh - m["dev"]["sh"], 3), "dev_dd": m["dev"]["dd"]}
        print(f"  drop {drop:20s}: DEV SR={m['dev']['sh']:+5.3f} (contrib {base_sh - m['dev']['sh']:+.3f}) | DD={m['dev']['dd']:5.2f}%", flush=True)

    (D9 / "r2_v9_portfolio_dev.json").write_text(json.dumps({"dev": dev_res, "loo": loo, "new_picks": new_picks}, indent=2))
    frozen = {
        "n_trials_v9": len(r1) + len(CANDS) + len(loo),
        "new_picks": new_picks,
        "candidates": CANDS,
    }
    (HERE / "frozen_v9.json").write_text(json.dumps(frozen, indent=2))
    print(f"\nFROZEN {len(CANDS)} candidates to {HERE / 'frozen_v9.json'} (V9 trials={frozen['n_trials_v9']})", flush=True)


if __name__ == "__main__":
    main()
