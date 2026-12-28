"""Round 2: V8 Multi-Engine Portfolio Architecture, Risk Parity & Frontier Synthesis (DEV ONLY).

Tests 6 portfolio construction paradigms strictly on DEV (FIT 2023-07..2025-06 | VAL 2025-07-15..2026-03):
  - P0 (`v7_base`): exact V7_CEX_ADR_Blend65 baseline.
  - P1 (`v8_multi_35x`): V8 orthogonal mix (Core + xsec_adr_blend + xsec_struct_slow + bidir_perp_carry + carry) at 3.5x cap.
  - P2 (`v8_erc_35x`): Causal 45d ERC (inverse downside-vol) weighting across orthogonal engines, 3.5x cap.
  - P3 (`v8_neutral_budget`): Separate Directional Cap (<= 3.0x) + Total Gross Cap (<= 5.0x) allowing neutral sleeves to work without starving Core!
  - P4 (`v8_dyn_rot`): Causal ERC + gentle Sharpe tilt across engines (auto-rotates risk toward thriving engines).
  - P5 (`v8_balanced_5x` & `v8_frontier_*`): High-compound Pareto frontier (5.0x / 6.5x / 8.0x caps with tail-shock budgets).

Runs LOO ablation & ±20% parameter plateau check on DEV, then FREEZES candidates to
`scripts/exp_v8/frozen_r2.json` BEFORE any held-out OOS data is touched!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common_v8 import D8, metrics_dev, simulate_v8  # noqa: E402


def _eval_cfg(name: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    hr, diag = simulate_v8(period="main", return_diag=True, **cfg)
    m = metrics_dev(hr)
    m["diag"] = diag
    hr2 = simulate_v8(period="main", fee=2.0, **cfg)
    m2 = metrics_dev(hr2)
    m["dev_2x_cagr"] = m2["dev"]["cagr"]
    m["dev_2x_sh"] = m2["dev"]["sh"]
    return m


def _print_row(name: str, m: Dict[str, Any], mark: str = "") -> None:
    d, f, v, dg = m["dev"], m["fit"], m["valid"], m["diag"]
    print(
        f" {name:24s} | {f['sh']:+5.2f} | {v['sh']:+5.2f} | {d['sh']:+5.2f} | "
        f"{d['cagr']:6.1f}% | {d['dd']:5.2f}% | {d['cap3']:4.2f} | {d['es']:6.3f}% | "
        f"{m['dev_2x_sh']:+5.2f} | {dg['avg_gross']:4.2f}/{dg['max_gross']:4.2f}{mark}",
        flush=True,
    )


def main():
    # Dynamically pick best Core from Round 1B (only if it beat v7_core_base on BOTH FIT & VALID without higher DD)
    core_best = "oc_cex_veto"
    core_dev_path = D8 / "r1_core_dev.json"
    if core_dev_path.exists():
        cd = json.loads(core_dev_path.read_text())
        b = cd["v7_core_base"]
        best_gain = 0.0
        for nm, m in cd.items():
            if nm in ("v7_core_base", "core_combo_spec"):
                continue
            if m["fit"]["sh"] > b["fit"]["sh"] and m["valid"]["sh"] > b["valid"]["sh"] and m["dev"]["dd"] <= b["dev"]["dd"] + 0.05:
                gain = min(m["fit"]["sh"] - b["fit"]["sh"], m["valid"]["sh"] - b["valid"]["sh"])
                if gain > best_gain:
                    best_gain = gain
                    core_best = nm
    print(f"Selected Core engine from Round 1B: {core_best}", flush=True)

    # Pre-registered V8 portfolio candidates (all built strictly from R1A/R1B survivors)
    V8_MIX_A = {"xsec_adr_blend": 0.45, "xsec_struct_slow": 0.45, "carry": 0.50}
    V8_MIX_B = {"xsec_adr_blend": 0.40, "xsec_struct_slow": 0.40, "bidir_perp_carry": 0.30, "carry": 0.50}
    V8_MIX_C = {"xsec_adr_blend": 0.35, "xsec_struct_slow": 0.45, "bidir_perp_carry": 0.25, "donchian_bidir_35": 0.25, "carry": 0.50}
    V8_STRUCT_ONLY = {"xsec_struct_slow": 0.70, "carry": 0.50}
    V8_CONT_MIX = {"xsec_cont_7f": 0.35, "xsec_struct_slow": 0.45, "bidir_perp_carry": 0.20, "carry": 0.50}
    V8_HIGH_NEUT = {"xsec_adr_blend": 0.55, "xsec_struct_slow": 0.65, "bidir_perp_carry": 0.40, "carry": 0.50}
    V8_BIG_NEUT = {"xsec_adr_blend": 0.70, "xsec_struct_slow": 0.80, "bidir_perp_carry": 0.45, "carry": 0.60}

    CANDS: Dict[str, Dict[str, Any]] = {
        # P0: Exact V7 baseline
        "v7_base": dict(core="oc_cex_veto", cw=1.0, sleeves={"xsec_adr_blend": 0.65, "carry": 0.50}, vt="down", tv=0.32, min_scale=0.45, max_scale=1.0, cap=3.5),
        # P1: Clean V8 Orthogonal Upgrades at EXACT 3.5x Cap (apples-to-apples vs V7!)
        "v8_struct_35x": dict(core=core_best, cw=1.0, sleeves=V8_STRUCT_ONLY, vt="down", tv=0.32, min_scale=0.45, max_scale=1.0, cap=3.5),
        "v8_mixA_35x": dict(core=core_best, cw=1.0, sleeves=V8_MIX_A, vt="down", tv=0.32, min_scale=0.45, max_scale=1.0, cap=3.5),
        "v8_mixB_35x": dict(core=core_best, cw=1.0, sleeves=V8_MIX_B, vt="down", tv=0.32, min_scale=0.45, max_scale=1.0, cap=3.5),
        "v8_mixC_35x": dict(core=core_best, cw=1.0, sleeves=V8_MIX_C, vt="down", tv=0.32, min_scale=0.45, max_scale=1.0, cap=3.5),
        "v8_cont_35x": dict(core=core_best, cw=1.0, sleeves=V8_CONT_MIX, vt="down", tv=0.32, min_scale=0.45, max_scale=1.0, cap=3.5),
        # P1b: Low-DD Defensive V8 (3.0x Cap, target vol 0.28)
        "v8_lowdd_30x": dict(core=core_best, cw=0.85, sleeves=V8_MIX_B, vt="down", tv=0.28, min_scale=0.45, max_scale=1.0, cap=3.0),
        # P2: ERC (Inverse Downside-Vol Risk Parity) at 3.5x and 5.0x
        "v8_erc_35x": dict(core=core_best, cw=1.0, sleeves=V8_MIX_B, vt="down", tv=0.34, min_scale=0.45, max_scale=1.25, cap=3.5, dyn_mode="erc", dyn_hl_days=45.0),
        "v8_erc_50x": dict(core=core_best, cw=1.15, sleeves=V8_HIGH_NEUT, vt="down", tv=0.42, min_scale=0.45, max_scale=1.50, cap=5.0, dir_cap=3.5, dyn_mode="erc", dyn_hl_days=45.0),
        # P3: Separate Directional Cap + Total Neutral Cap (lets neutral XSEC/Carry run freely!)
        "v8_neutbud_50x": dict(core=core_best, cw=1.0, sleeves=V8_HIGH_NEUT, vt="down", tv=0.40, min_scale=0.45, max_scale=1.50, cap=5.0, dir_cap=3.0),
        "v8_neutbud_55x": dict(core=core_best, cw=1.25, sleeves=V8_BIG_NEUT, vt="down", tv=0.48, min_scale=0.45, max_scale=1.60, cap=5.5, dir_cap=3.5),
        # P4: Dynamic Cross-Engine Rotation (ERC + gentle bounded Sharpe tilt)
        "v8_dynrot_35x": dict(core=core_best, cw=1.0, sleeves=V8_MIX_B, vt="down", tv=0.34, min_scale=0.45, max_scale=1.25, cap=3.5, dyn_mode="erc_tilt", dyn_hl_days=45.0, dyn_tilt=0.5),
        "v8_dynrot_50x": dict(core=core_best, cw=1.15, sleeves=V8_HIGH_NEUT, vt="down", tv=0.42, min_scale=0.45, max_scale=1.50, cap=5.0, dir_cap=3.5, dyn_mode="erc_tilt", dyn_hl_days=45.0, dyn_tilt=0.5),
        # P5: High-Compound & Target-1000% Pareto Frontier (explicitly audited for DD/jitter!)
        "v8_bal_50x": dict(core=core_best, cw=1.35, sleeves=V8_BIG_NEUT, vt="down", tv=0.50, min_scale=0.45, max_scale=1.65, cap=5.0, tail_shock=0.14),
        "v8_front_65x": dict(core=core_best, cw=1.75, sleeves={k: round(v * 1.4, 2) for k, v in V8_HIGH_NEUT.items()}, vt="down", tv=0.62, min_scale=0.45, max_scale=1.80, cap=6.5, tail_shock=0.18),
        "v8_front_80x": dict(core=core_best, cw=2.10, sleeves={k: round(v * 1.7, 2) for k, v in V8_HIGH_NEUT.items()}, vt="down", tv=0.72, min_scale=0.45, max_scale=1.85, cap=8.0, tail_shock=0.22),
    }

    print("\n=== ROUND 2: PORTFOLIO ARCHITECTURE SYNTHESIS (DEV ONLY) ===")
    print(f"{'Candidate':25s} | {'FIT':>5s} | {'VAL':>5s} | {'DEV':>5s} | {'CAGR%':>7s} | {'DD%':>6s} | {'Cap3':>4s} | {'ES5%':>7s} | {'2xSR':>5s} | {'Avg/MaxG':>9s}")
    print("-" * 108)
    dev_res: Dict[str, Any] = {}
    for nm, cfg in CANDS.items():
        m = _eval_cfg(nm, cfg)
        dev_res[nm] = m
        _print_row(nm, m)

    # LOO Ablation on v8_mixB_35x
    print("\n=== LOO ABLATION ON v8_mixB_35x (DEV ONLY) ===")
    base_b = dev_res["v8_mixB_35x"]
    loo_res: Dict[str, Any] = {}
    for drop in ("xsec_adr_blend", "xsec_struct_slow", "bidir_perp_carry", "carry"):
        sl = {k: v for k, v in V8_MIX_B.items() if k != drop}
        cfg = dict(CANDS["v8_mixB_35x"], sleeves=sl)
        m = _eval_cfg(f"drop_{drop}", cfg)
        loo_res[drop] = m
        d_sh = base_b["dev"]["sh"] - m["dev"]["sh"]
        d_dd = base_b["dev"]["dd"] - m["dev"]["dd"]
        print(f"  drop {drop:18s}: DEV SR={m['dev']['sh']:+5.3f} (contrib {d_sh:+.3f}) | DD={m['dev']['dd']:5.2f}% (dDD {d_dd:+.2f}pp)", flush=True)

    # Parameter Plateau Check (±20% on tv & sleeve weights around v8_mixB_35x & v8_erc_35x)
    print("\n=== PARAMETER PLATEAU CHECK (DEV ONLY) ===")
    plateau: Dict[str, Any] = {}
    for lbl, cfg in [
        ("tv_0.26", dict(CANDS["v8_mixB_35x"], tv=0.26)),
        ("tv_0.32", dict(CANDS["v8_mixB_35x"], tv=0.32)),
        ("tv_0.38", dict(CANDS["v8_mixB_35x"], tv=0.38)),
        ("xw_0.8x", dict(CANDS["v8_mixB_35x"], sleeves={k: round(v * 0.8, 3) for k, v in V8_MIX_B.items()})),
        ("xw_1.2x", dict(CANDS["v8_mixB_35x"], sleeves={k: round(v * 1.2, 3) for k, v in V8_MIX_B.items()})),
        ("erc_hl30", dict(CANDS["v8_erc_35x"], dyn_hl_days=30.0)),
        ("erc_hl60", dict(CANDS["v8_erc_35x"], dyn_hl_days=60.0)),
    ]:
        m = _eval_cfg(lbl, cfg)
        plateau[lbl] = m["dev"]
        print(f"  {lbl:12s}: DEV CAGR={m['dev']['cagr']:6.1f}% | DD={m['dev']['dd']:5.2f}% | SR={m['dev']['sh']:+5.3f} | 2xSR={m['dev_2x_sh']:+5.3f}", flush=True)

    # Save DEV synthesis output
    (D8 / "r2_portfolio_dev.json").write_text(json.dumps({"dev": dev_res, "loo": loo_res, "plateau": plateau}, indent=2))

    # FREEZE diverse top candidates spanning Safe / Same-Cap 3.5x / Neutral-Budget 5.0x / ERC / Dynamic-Rotation / Frontier
    frozen_keys = [
        "v7_base",
        "v8_lowdd_30x",
        "v8_struct_35x",
        "v8_mixA_35x",
        "v8_mixB_35x",
        "v8_cont_35x",
        "v8_erc_35x",
        "v8_dynrot_35x",
        "v8_neutbud_50x",
        "v8_bal_50x",
        "v8_front_65x",
        "v8_front_80x",
    ]
    frozen = {
        "core_best": core_best,
        "all_trial_count_r1_r2": 14 + 4 + len(CANDS) + len(loo_res) + len(plateau),
        "candidates": {k: CANDS[k] for k in frozen_keys},
    }
    (HERE / "frozen_r2.json").write_text(json.dumps(frozen, indent=2))
    print(f"\nFROZEN {len(frozen_keys)} candidates to {HERE / 'frozen_r2.json'} (total trials counted={frozen['all_trial_count_r1_r2']})", flush=True)


if __name__ == "__main__":
    main()
