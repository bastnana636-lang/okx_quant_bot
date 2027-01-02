"""Iteration 5 (V13.5): True Covariance-Aware Hierarchical Risk Parity
(`Hier-ERC` & `Cov-ERC`) vs Naive Diagonal ERC (`V10_ERC_Base`).

Targets hidden problem #5:
  Legacy `ErcRiskParityController` applies naive diagonal 1/downvol across 1 Core
  sleeve + 4 correlated XSEC sleeves (corr +0.13..+0.62), slamming Core (SR=3.53,
  corr=-0.01) into its 0.50x floor 99% of the time (mean=0.502)!

Pre-registered clean portfolio allocation architectures on DEV ONLY:
  1. `5a_hier_50_50`: 2-layer Hierarchical Risk Parity (50% Core / 50% XSEC Super-Book)
  2. `5b_hier_60_40`: 2-layer Hierarchical Risk Parity (60% Core / 40% XSEC Super-Book)
  3. `5c_cov_erc`: Full Ledoit-Wolf shrunk-covariance ERC (Spinu 2013 convex solver)
  4. `5d_cov_erc_c50`: Full shrunk-covariance ERC with explicit Core 50% risk budget

Includes ±33% halflife plateau check (30d / 45d / 60d) and multiplier diagnostics.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common_v13 import (  # noqa: E402
    D13,
    V10_BASE_CFG,
    V10_ERC_BASE_CFG,
    full_eval_version,
    metrics_dev,
    print_summary_row,
    simulate_v13,
)


def main() -> None:
    t0 = time.time()
    iter4 = json.loads((D13 / "iter4_results.json").read_text())
    v13_4_cfg = iter4["selected_v13_4_cfg"]
    print(f"Loaded V13.4 base config ({len(v13_4_cfg['sleeves'])} XSEC sleeves)")

    variants: Dict[str, Dict[str, Any]] = {
        "5a_hier_50_50": dict(
            v13_4_cfg,
            dyn_mode="hier_erc",
            dyn_hl_days=45.0,
            tv=0.32,
            max_scale=1.0,
            dyn_params=dict(core_risk_share=0.50, core_min_mult=0.70, core_max_mult=1.35, xsec_min_mult=0.70, xsec_max_mult=1.60),
        ),
        "5b_hier_55_45": dict(
            v13_4_cfg,
            dyn_mode="hier_erc",
            dyn_hl_days=45.0,
            tv=0.32,
            max_scale=1.0,
            dyn_params=dict(core_risk_share=0.55, core_min_mult=0.70, core_max_mult=1.35, xsec_min_mult=0.70, xsec_max_mult=1.60),
        ),
        "5c_hier_50_s115": dict(
            v13_4_cfg,
            dyn_mode="hier_erc",
            dyn_hl_days=45.0,
            tv=0.32,
            max_scale=1.15,
            dyn_params=dict(core_risk_share=0.50, core_min_mult=0.70, core_max_mult=1.35, xsec_min_mult=0.70, xsec_max_mult=1.60),
        ),
        "5d_cov_erc_c50": dict(
            v13_4_cfg,
            dyn_mode="cov_erc",
            dyn_hl_days=45.0,
            tv=0.32,
            max_scale=1.10,
            dyn_params=dict(shrink=0.25, min_mult=0.60, max_mult=1.50, core_budget=0.50),
        ),
        # Legacy naive ERC reference on the SAME V13.4 sleeves for apples-to-apples comparison
        "5e_naive_erc_ref": dict(
            v13_4_cfg,
            dyn_mode="erc",
            dyn_hl_days=45.0,
            tv=0.34,
            max_scale=1.25,
        ),
    }

    print("\n=== ITERATION 5 PORTFOLIO COMPARISON (DEV ONLY) ===")
    dev_table: Dict[str, Any] = {}
    m_v134 = metrics_dev(simulate_v13(period="main", **v13_4_cfg))
    dev_table["V13.4"] = m_v134
    print(f"  {'V13.4 (static)':18s}: FIT={m_v134['fit']['sh']:5.2f} VAL={m_v134['valid']['sh']:5.2f} DEV CAGR={m_v134['dev']['cagr']:6.2f}% DD={m_v134['dev']['dd']:5.2f}% SR={m_v134['dev']['sh']:5.3f}")

    best_tag = "keep_v13_4"
    best_cfg = v13_4_cfg
    best_sr = m_v134["dev"]["sh"]
    for tag, cfg in variants.items():
        hr, diag = simulate_v13(period="main", return_diag=True, **cfg)
        m = metrics_dev(hr)
        m["diag"] = diag
        dev_table[tag] = m
        cm = diag.get("core_mult_mean", 1.0)
        print(
            f"  {tag:18s}: FIT={m['fit']['sh']:5.2f} VAL={m['valid']['sh']:5.2f} "
            f"DEV CAGR={m['dev']['cagr']:6.2f}% DD={m['dev']['dd']:5.2f}% SR={m['dev']['sh']:5.3f} | "
            f"core_mult={cm:.3f} | mults={diag.get('mult_means', {})}",
            flush=True,
        )
        # Select strictly from the 4 covariance-aware candidates on DEV
        if tag in ("5a_hier_50_50", "5b_hier_55_45", "5c_hier_50_s115", "5d_cov_erc_c50") and m["dev"]["sh"] > best_sr:
            best_sr = m["dev"]["sh"]
            best_tag = tag
            best_cfg = cfg

    # ±33% Halflife plateau on winning allocator
    plateau: Dict[str, Any] = {}
    if best_tag != "keep_v13_4":
        print(f"\n=== HALFLIFE PLATEAU CHECK ON {best_tag} (DEV ONLY) ===")
        for hl in (30.0, 45.0, 60.0):
            m = metrics_dev(simulate_v13(period="main", **dict(best_cfg, dyn_hl_days=hl)))
            plateau[f"hl_{int(hl)}d"] = m["dev"]
            print(f"  hl={int(hl):2d}d: DEV CAGR={m['dev']['cagr']:6.2f}% DD={m['dev']['dd']:5.2f}% SR={m['dev']['sh']:5.3f}")

    # Full OOS audit
    print("\n=== ITERATION 5 FULL OOS & STRESS AUDIT ===")
    full_base, base_tot, _ = full_eval_version("V10_Base", V10_BASE_CFG)
    full_erc_base, _, _ = full_eval_version("V10_ERC_Base", V10_ERC_BASE_CFG, base_total=base_tot)
    full_prev, prev_tot, _ = full_eval_version("V13.4", v13_4_cfg, base_total=base_tot)
    print_summary_row(full_base)
    print_summary_row(full_erc_base)
    print_summary_row(full_prev)
    oos_results: Dict[str, Any] = {"V10_Base": full_base, "V10_ERC_Base": full_erc_base, "V13.4": full_prev}
    for tag, cfg in variants.items():
        m_full, _, _ = full_eval_version(f"V13.5_{tag}", cfg, base_total=base_tot, prev_total=prev_tot)
        oos_results[f"V13.5_{tag}"] = m_full
        print_summary_row(m_full)
        print(
            f"     -> core_m={m_full['diag_main'].get('core_mult_mean',1.0):.3f} | "
            f"Jit={m_full['jitter']['cagr']:.1f}% Dly1h={m_full['delay1h']['cagr']:.1f}% Lag24={m_full['lag24']['cagr']:.1f}% "
            f"100k={m_full['large']['cagr']:.1f}% | P>V13.4={m_full['vs_prev']['share_sh_better']*100:.1f}%",
            flush=True,
        )

    out = {
        "best_tag_dev": best_tag,
        "selected_v13_5_cfg": best_cfg,
        "dev_table": dev_table,
        "plateau": plateau,
        "oos_results": oos_results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (D13 / "iter5_results.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"\nIteration 5 done in {out['elapsed_s']}s | DEV Winner: {best_tag} -> saved data/exp_v13/iter5_results.json")


if __name__ == "__main__":
    main()
