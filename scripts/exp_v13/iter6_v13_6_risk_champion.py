"""Iteration 6 (V13.6): Asymmetric Dual-Speed Volatility Targeting,
Smooth Tail-Stress Guard & Directional-vs-Neutral Risk Budgeting.

Targets hidden problem #6:
  Slow 20d single-speed EWMA reacts sluggishly to crash onset, rigid min_scale=0.45
  limits de-risking, and a single gross cap crowds out market-neutral XSEC alpha
  when Core spikes.

Pre-registered clean risk upgrades on DEV ONLY (built on V13.5):
  1. `6a_dual_vt`: Asymmetric dual-speed downside EWMA: max(4d, 20d)
  2. `6b_dual_vt_tail`: Dual-speed downside EWMA + smooth tail-shock budget (0.12) + min_scale=0.35
  3. `6c_dir_budget`: Dual-speed downside EWMA + dir_cap=2.5, cap=3.8 (frees neutral XSEC risk budget)
  4. `6d_lowdd_30x`: Defensive tier (tv=0.28, cap=3.0, dual_down, min_scale=0.35)

Also quantifies the LIVE `EwmaVolTargetController` scaled-equity feedback-loop bug!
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
    V10_ERC_BASE_CFG,
    full_eval_version,
    metrics_dev,
    print_summary_row,
    simulate_v13,
)
from portfolio import stats  # noqa: E402


def _simulate_live_vt_feedback_bug(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Compare UNSCALED-return vol-targeting (correct, backtest) vs SCALED-equity vol-targeting
    (bug currently in nabot/execution/virtual_router.py + EwmaVolTargetController).
    """
    # Compute base unscaled portfolio hourly returns via vt='none'
    raw_cfg = dict(cfg, vt="none", cap=99.0, dir_cap=None, tail_shock=0.0)
    r_unscaled = simulate_v13(period="main", **raw_cfg).to_numpy(dtype=np.float64)
    nh = len(r_unscaled)
    tv = float(cfg.get("tv", 0.32))
    hl_h = float(cfg.get("halflife_h", 480.0))
    alpha = 1.0 - float(np.exp(-np.log(2.0) / hl_h))
    min_s = float(cfg.get("min_scale", 0.45))
    max_s = float(cfg.get("max_scale", 1.0))

    # 1. Correct: vol estimated on UNSCALED returns r_unscaled
    v_ok = 0.0
    s_ok = np.ones(nh, dtype=np.float64)
    r_ok = np.zeros(nh, dtype=np.float64)
    # 2. Buggy live code: vol estimated on SCALED account equity returns (s_prev * r_unscaled)
    v_bug = 0.0
    s_bug = np.ones(nh, dtype=np.float64)
    r_bug = np.zeros(nh, dtype=np.float64)

    cur_ok, cur_bug = 1.0, 1.0
    for t in range(nh):
        if t > 0:
            d_ok = 2.0 * min(r_unscaled[t - 1], 0.0) ** 2
            d_bug = 2.0 * min(r_bug[t - 1], 0.0) ** 2
            v_ok = d_ok if t == 1 else (1.0 - alpha) * v_ok + alpha * d_ok
            v_bug = d_bug if t == 1 else (1.0 - alpha) * v_bug + alpha * d_bug
            if t >= 72 and (t % 4 == 0):
                av_ok = float(np.sqrt(max(v_ok, 1e-10) * 8760.0))
                av_bug = float(np.sqrt(max(v_bug, 1e-10) * 8760.0))
                cur_ok = float(np.clip(tv / av_ok, min_s, max_s))
                cur_bug = float(np.clip(tv / av_bug, min_s, max_s))
        s_ok[t] = cur_ok
        s_bug[t] = cur_bug
        r_ok[t] = cur_ok * r_unscaled[t]
        r_bug[t] = cur_bug * r_unscaled[t]

    idx = simulate_v13(period="main", **raw_cfg).index
    so = pd.Series(r_ok, index=idx).loc[DEV_SLICE[0] : DEV_SLICE[1]]
    sb = pd.Series(r_bug, index=idx).loc[DEV_SLICE[0] : DEV_SLICE[1]]
    st_ok = stats(so)
    st_bug = stats(sb)
    diff_scale = np.abs(s_ok - s_bug)
    return {
        "correct_unscaled_vt": {
            "dev_cagr": st_ok["cagr"],
            "dev_dd": st_ok["dd"],
            "dev_sh": st_ok["sh"],
            "avg_scale": round(float(s_ok.mean()), 3),
            "min_scale_seen": round(float(s_ok.min()), 3),
            "scale_vol": round(float(s_ok.std()), 4),
        },
        "buggy_live_scaled_vt": {
            "dev_cagr": st_bug["cagr"],
            "dev_dd": st_bug["dd"],
            "dev_sh": st_bug["sh"],
            "avg_scale": round(float(s_bug.mean()), 3),
            "min_scale_seen": round(float(s_bug.min()), 3),
            "scale_vol": round(float(s_bug.std()), 4),
        },
        "mean_abs_scale_diff": round(float(diff_scale.mean()), 4),
        "p95_abs_scale_diff": round(float(np.percentile(diff_scale, 95)), 4),
    }


def main() -> None:
    t0 = time.time()
    iter5 = json.loads((D13 / "iter5_results.json").read_text())
    v13_5_cfg = iter5["selected_v13_5_cfg"]
    print(f"Loaded V13.5 base config (dyn_mode={v13_5_cfg.get('dyn_mode')})")

    variants: Dict[str, Dict[str, Any]] = {
        "6a_dual_vt_7d20d": dict(
            v13_5_cfg,
            vt="dual_down",
            fast_halflife_h=168.0,
            halflife_h=480.0,
            cap=3.5,
        ),
        "6b_dd_brake": dict(
            v13_5_cfg,
            vt="down",
            halflife_h=480.0,
            cap=3.5,
            dd_brake=dict(start_dd=0.08, full_dd=0.18, min_mult=0.65, lookback_h=720),
        ),
        "6c_dir_budget_dd": dict(
            v13_5_cfg,
            vt="down",
            halflife_h=480.0,
            cap=3.5,
            dir_cap=2.5,
            tail_shock=0.12,
            dd_brake=dict(start_dd=0.08, full_dd=0.18, min_mult=0.65, lookback_h=720),
        ),
        "6d_lowdd_30x": dict(
            v13_5_cfg,
            vt="down",
            tv=0.28,
            halflife_h=480.0,
            min_scale=0.35,
            max_scale=1.0,
            cap=3.0,
            dd_brake=dict(start_dd=0.08, full_dd=0.18, min_mult=0.65, lookback_h=720),
        ),
    }

    print("\n=== ITERATION 6 PORTFOLIO COMPARISON (DEV ONLY) ===")
    dev_table: Dict[str, Any] = {}
    m_v135 = metrics_dev(simulate_v13(period="main", **v13_5_cfg))
    dev_table["V13.5"] = m_v135
    print(f"  {'V13.5 (prev)':18s}: FIT={m_v135['fit']['sh']:5.2f} VAL={m_v135['valid']['sh']:5.2f} DEV CAGR={m_v135['dev']['cagr']:6.2f}% DD={m_v135['dev']['dd']:5.2f}% SR={m_v135['dev']['sh']:5.3f}")

    best_tag = "keep_v13_5"
    best_cfg = v13_5_cfg
    best_cal = m_v135["dev"]["cagr"] / max(m_v135["dev"]["dd"], 0.1)
    for tag, cfg in variants.items():
        hr, diag = simulate_v13(period="main", return_diag=True, **cfg)
        m = metrics_dev(hr)
        m["diag"] = diag
        dev_table[tag] = m
        cal = m["dev"]["cagr"] / max(m["dev"]["dd"], 0.1)
        print(
            f"  {tag:18s}: FIT={m['fit']['sh']:5.2f} VAL={m['valid']['sh']:5.2f} "
            f"DEV CAGR={m['dev']['cagr']:6.2f}% DD={m['dev']['dd']:5.2f}% SR={m['dev']['sh']:5.3f} Cal={cal:5.2f} | "
            f"avgG={diag['avg_gross']:.2f} maxG={diag['max_gross']:.2f} sc={diag['avg_scale']:.2f}",
            flush=True,
        )
        if tag in ("6a_dual_vt_7d20d", "6b_dd_brake", "6c_dir_budget_dd") and m["dev"]["sh"] >= m_v135["dev"]["sh"] - 0.02 and cal > best_cal:
            best_cal = cal
            best_tag = tag
            best_cfg = cfg

    # Quantify live scaled-equity vol-target feedback bug
    print("\n=== PRODUCTION LIVE-PARITY CHECK: SCALED-EQUITY VOL-TARGET BUG ===")
    vt_bug = _simulate_live_vt_feedback_bug(V10_BASE_CFG)
    print(f"  Correct (unscaled r) : DEV CAGR={vt_bug['correct_unscaled_vt']['dev_cagr']:.1f}% DD={vt_bug['correct_unscaled_vt']['dev_dd']:.2f}% SR={vt_bug['correct_unscaled_vt']['dev_sh']:.3f} avgScale={vt_bug['correct_unscaled_vt']['avg_scale']:.3f}")
    print(f"  Buggy live (scaled r): DEV CAGR={vt_bug['buggy_live_scaled_vt']['dev_cagr']:.1f}% DD={vt_bug['buggy_live_scaled_vt']['dev_dd']:.2f}% SR={vt_bug['buggy_live_scaled_vt']['dev_sh']:.3f} avgScale={vt_bug['buggy_live_scaled_vt']['avg_scale']:.3f}")
    print(f"  Mean |scale diff| = {vt_bug['mean_abs_scale_diff']:.4f} | P95 |scale diff| = {vt_bug['p95_abs_scale_diff']:.4f}")

    # Full OOS audit
    print("\n=== ITERATION 6 FULL OOS & STRESS AUDIT ===")
    full_base, base_tot, _ = full_eval_version("V10_Base", V10_BASE_CFG)
    full_prev, prev_tot, _ = full_eval_version("V13.5", v13_5_cfg, base_total=base_tot)
    print_summary_row(full_base)
    print_summary_row(full_prev)
    oos_results: Dict[str, Any] = {"V10_Base": full_base, "V13.5": full_prev}
    for tag, cfg in variants.items():
        m_full, _, _ = full_eval_version(f"V13.6_{tag}", cfg, base_total=base_tot, prev_total=prev_tot)
        oos_results[f"V13.6_{tag}"] = m_full
        print_summary_row(m_full)
        print(
            f"     -> Jit={m_full['jitter']['cagr']:.1f}% Dly1h={m_full['delay1h']['cagr']:.1f}% "
            f"Lag24={m_full['lag24']['cagr']:.1f}% 100k={m_full['large']['cagr']:.1f}% | "
            f"P>V10={m_full['vs_base']['share_sh_better']*100:.1f}% P>V13.5={m_full['vs_prev']['share_sh_better']*100:.1f}%",
            flush=True,
        )

    out = {
        "best_tag_dev": best_tag,
        "selected_v13_6_cfg": best_cfg,
        "lowdd_30x_cfg": variants["6d_lowdd_30x"],
        "dev_table": dev_table,
        "vt_feedback_bug_audit": vt_bug,
        "oos_results": oos_results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (D13 / "iter6_results.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"\nIteration 6 done in {out['elapsed_s']}s | DEV Winner: V13.6_{best_tag} -> saved data/exp_v13/iter6_results.json")


if __name__ == "__main__":
    main()
