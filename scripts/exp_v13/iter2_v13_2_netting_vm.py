"""Iteration 2 (V13.2): Unified Netted XSEC Book + Combined Risk Cap +
Causal Sleeve-Level Volatility / Dispersion Management.

Targets hidden problems #3 & #4:
  3. Siloed 4-sleeve rebalancing cancels 19.3% gross & wastes 21.8% turnover.
  4. Portfolio-level vol-targeting is dominated by Core (27.4% downvol vs 4-6% per XSEC),
     so XSEC factor squeezes go unchecked when Core is calm.

Explicitly separates:
  - True alpha / risk improvement (combined coin cap & causal XSEC vol-management)
  - Realistic netted fee savings (matching OKX's live net-delta execution router!)

STRICT DEV-ONLY selection BEFORE held-out OOS audit!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common_v13 import (  # noqa: E402
    D13,
    DEV_SLICE,
    V10_BASE_CFG,
    full_eval_version,
    metrics_dev,
    print_summary_row,
    simulate_v13,
)


def main() -> None:
    t0 = time.time()
    iter1 = json.loads((D13 / "iter1_results.json").read_text())
    v13_1_tag = iter1["best_tag_dev"]
    v13_1_cfg = iter1["selected_v13_1_cfg"]
    print(f"Loaded V13.1 DEV winner: V13.1_{v13_1_tag}")

    # Determine whether V13.1 used alt_neutral or vol-budgeted risk cap
    alt_neut = "alt" in v13_1_tag
    use_volrisk = "volrisk" in v13_1_tag
    cap_kw = dict(net_coin_cap=None, net_coin_risk=0.12) if use_volrisk else dict(net_coin_cap=0.12, net_coin_risk=None)

    # Pre-registered clean structural variants on top of V13.1
    variants: Dict[str, Dict[str, Any]] = {
        "2a_netted": dict(
            v13_1_cfg,
            net_xsec_book=True,
            net_reproject=True,
            net_alt_neutral=alt_neut,
            **cap_kw,
        ),
        "2b_netted_vm": dict(
            v13_1_cfg,
            net_xsec_book=True,
            net_reproject=True,
            net_alt_neutral=alt_neut,
            **cap_kw,
            xsec_vol_manage=dict(
                target_vol=0.15,
                fast_hl_h=120.0,
                slow_hl_h=480.0,
                min_scale=0.50,
                max_scale=1.35,
                rebal_hours=24,
                disp_brake=False,
            ),
        ),
        "2c_netted_vm_disp": dict(
            v13_1_cfg,
            net_xsec_book=True,
            net_reproject=True,
            net_alt_neutral=alt_neut,
            **cap_kw,
            xsec_vol_manage=dict(
                target_vol=0.15,
                fast_hl_h=120.0,
                slow_hl_h=480.0,
                min_scale=0.50,
                max_scale=1.35,
                rebal_hours=24,
                disp_brake=True,
            ),
        ),
        # Pure apples-to-apples check: VM & cap WITHOUT netted fee savings (keeps siloed fee drag!)
        "2d_silo_cap_vm": dict(
            v13_1_cfg,
            net_xsec_book=False,
            net_reproject=True,
            net_alt_neutral=alt_neut,
            **cap_kw,
            xsec_vol_manage=dict(
                target_vol=0.15,
                fast_hl_h=120.0,
                slow_hl_h=480.0,
                min_scale=0.50,
                max_scale=1.35,
                rebal_hours=24,
                disp_brake=False,
            ),
        ),
    }

    print("\n=== ITERATION 2 PORTFOLIO COMPARISON (DEV ONLY) ===")
    dev_table: Dict[str, Any] = {}
    m_v131 = metrics_dev(simulate_v13(period="main", **v13_1_cfg))
    dev_table["V13.1"] = m_v131
    print(f"  {'V13.1 (prev)':18s}: FIT={m_v131['fit']['sh']:5.2f} VAL={m_v131['valid']['sh']:5.2f} DEV CAGR={m_v131['dev']['cagr']:6.2f}% DD={m_v131['dev']['dd']:5.2f}% SR={m_v131['dev']['sh']:5.3f}")

    best_tag = None
    best_sr = -1e9
    for tag, cfg in variants.items():
        hr, diag = simulate_v13(period="main", return_diag=True, **cfg)
        m = metrics_dev(hr)
        m["diag"] = diag
        dev_table[tag] = m
        print(
            f"  {tag:18s}: FIT={m['fit']['sh']:5.2f} VAL={m['valid']['sh']:5.2f} DEV CAGR={m['dev']['cagr']:6.2f}% "
            f"DD={m['dev']['dd']:5.2f}% SR={m['dev']['sh']:5.3f} | "
            f"xTO={diag.get('xsec_net_ann_turn', 0):.0f} xG={diag.get('xsec_avg_net_gross', 0):.2f}/{diag.get('xsec_avg_sum_gross', 0):.2f} "
            f"maxW={diag.get('xsec_max_coin_w', 0):.3f} vm={diag.get('xsec_vm_mean', 1.0):.2f}",
            flush=True,
        )
        # Only select from the 3 main netted variants for V13.2 progression
        if tag in ("2a_netted", "2b_netted_vm", "2c_netted_vm_disp") and m["dev"]["sh"] > best_sr:
            best_sr = m["dev"]["sh"]
            best_tag = tag

    # Full OOS audit
    print("\n=== ITERATION 2 FULL OOS & STRESS AUDIT ===")
    full_base, base_tot, _ = full_eval_version("V10_Base", V10_BASE_CFG)
    full_prev, prev_tot, _ = full_eval_version("V13.1", v13_1_cfg, base_total=base_tot)
    print_summary_row(full_base)
    print_summary_row(full_prev)
    oos_results: Dict[str, Any] = {"V10_Base": full_base, "V13.1": full_prev}
    for tag, cfg in variants.items():
        m_full, _, _ = full_eval_version(f"V13.2_{tag}", cfg, base_total=base_tot, prev_total=prev_tot)
        oos_results[f"V13.2_{tag}"] = m_full
        print_summary_row(m_full)
        print(
            f"     -> cALT={m_full['dev_corr_alt_btc']:+.3f} Jit={m_full['jitter']['cagr']:.1f}% "
            f"Dly1h={m_full['delay1h']['cagr']:.1f}% Lag24={m_full['lag24']['cagr']:.1f}% "
            f"100k={m_full['large']['cagr']:.1f}% | P>V13.1={m_full['vs_prev']['share_sh_better']*100:.1f}%",
            flush=True,
        )

    out = {
        "prev_v13_1_tag": v13_1_tag,
        "best_tag_dev": best_tag,
        "selected_v13_2_cfg": variants[best_tag],
        "dev_table": dev_table,
        "oos_results": oos_results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (D13 / "iter2_results.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"\nIteration 2 done in {out['elapsed_s']}s | DEV Winner: V13.2_{best_tag} -> saved data/exp_v13/iter2_results.json")


if __name__ == "__main__":
    main()
