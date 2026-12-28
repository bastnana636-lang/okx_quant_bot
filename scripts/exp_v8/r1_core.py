"""Round 1B: Structural Core 5m refactor experiments on DEV ONLY (isolated in scripts/exp_v8/).

Tests 5 clean, low-DoF hypotheses vs V7 Core baseline (`oc_cex_veto`):
  1. `v7_core_base`: exact `oc_cex_veto` baseline (reused from data/exp_v6/main/oc_cex_veto.npz).
  2. `core_atr_tp`: volatility-adaptive ATR-scaled TP1/TP2 (`tp1 = clip(1.6*SL, 1.2%, 3.5%)`, `tp2 = clip(3.5*SL, 3.0%, 8.0%)`).
  3. `core_bidir_ct`: bidirectional `CORE_TREND` (`core_long_only=False`, shorts only when bear 4H + BTC bear 4H).
  4. `core_vol_short_guard`: halve `SWING SHORT` risk during high-IV / high-realized-vol squeeze regimes.
  5. `core_chop_boost`: expand `CHOP_MR` sizing (`chop_margin_ratio=0.14`, `mr_max_positions=5`).
  6. `core_combo_best`: automatically stacked ONLY from individual variants beating `v7_core_base` on BOTH FIT and VALID Sharpe without raising DEV DD.

NO held-out OOS (bear / recent / dec / blind_8) metrics are printed or inspected in this script.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (ROOT / "scripts/exp_v6", ROOT / "scripts/exp_v5", ROOT / "scripts/exp_v4", ROOT / "scripts/exp_v3", ROOT):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import common_v3 as cm  # noqa: E402
import core as v5_core  # noqa: E402
import run_core_v6 as v6_core  # noqa: E402
from common_v8 import C8, D6, D8, DEV_SLICE, FIT_SLICE, VAL_SLICE, load_engine  # noqa: E402
from portfolio import stats  # noqa: E402

C_V4 = json.loads((ROOT / "scripts/exp_v4/frozen_v4_candidates.json").read_text())[2]

CORE_V8_SPECS: Dict[str, Dict[str, Any]] = {
    "core_atr_tp": dict(hook="oc_cex_veto", tp1_r_mult=1.6, tp1_min_pct=0.012, tp1_max_pct=0.035, tp2_r_mult=3.5),
    "core_bidir_ct": dict(hook="oc_cex_veto", core_long_only=False),
    "core_vol_short_guard": dict(hook="oc_cex_veto+vol_short_guard"),
    "core_chop_boost": dict(hook="oc_cex_veto", chop_margin_ratio=0.14, mr_max_positions=5),
}


def make_engine_v8():
    src = (ROOT / "scripts/exp_v4/sim_v4.py").read_text()

    def edit(a: str, b: str):
        nonlocal src
        assert src.count(a) == 1, (a, src.count(a))
        src = src.replace(a, b)

    # Exact V5/V6 notional caps and open-bar exposure tracking
    for line in [
        "margin = min(target_nominal / lev, max_allowed_margin)",
        "mrg = min(target_nom / lev, swing_equity_ref * idio_max_margin_ratio, cash * 0.90)",
    ]:
        edit(
            line,
            line[:-1]
            + ', (300000 if sym in ("BTC-USDT-SWAP","ETH-USDT-SWAP") else 200000)/lev)',
        )
    a = src.index("        equity_curve.append({")
    b = src.index("        if return_hourly_exposure", a)
    src = src[:a] + "        curve[i]=current_mtm_equity\n" + src[b:]
    edit(
        "    for i in range(start_bar, end_bar):",
        """    curve=np.zeros(n_bars)
    opening=np.zeros((n_bars,len(_syms)),dtype=np.float32)
    sw=np.zeros_like(opening) if TRACK else None
    for i in range(start_bar, end_bar):
        for p0 in _all_open_positions():
            j0=sym_to_idx_map[p0.symbol]
            w0=p0.quantity*data[p0.symbol]['o'][i]*(1 if p0.side=='LONG' else -1)
            opening[i,j0]+=w0
            if TRACK and p0.mode=='SWING': sw[i,j0]+=w0""",
    )
    edit(
        "    df_eq_out = pd.DataFrame(equity_curve)",
        """    curve[end_bar]=final_cash_rounded
    opening[end_bar]=opening[end_bar-1]
    if TRACK: sw[end_bar]=sw[end_bar-1]
    df_eq_out=(curve[start_bar:end_bar+1],opening[start_bar:end_bar+1],sw[start_bar:end_bar+1] if TRACK else None,start_bar,end_bar)""",
    )
    # Exact V5/V6 causal bugfixes
    edit(
        '_cur_gain_mr = (c - pos.entry_price) / pos.entry_price if pos.side == "LONG" else (pos.entry_price - c) / pos.entry_price',
        """_cur_gain_mr = (data[sym]['c'][prev_i]/pos.entry_price-1)*(1 if pos.side=='LONG' else -1) if i>pos.entry_bar else 0""",
    )
    edit(
        "                if hit_nt:",
        """                if hit_nt and not (age_nt>=2 and ord_nt["mode"]=="CORE_TREND"):""",
    )

    # V6 oc_cex_veto + V8 vol_short_guard hooks
    edit(
        "                    eff_risk_pct = risk_per_trade_pct * comb_mult",
        """                    eff_risk_pct = risk_per_trade_pct * comb_mult
                    oc_mult = 1.0
                    if 'oc_cex_veto' in FLAGS:
                        if side == 'LONG' and (F['cexz3'][i] > 1.5 or F['cexsp7'][i] > 0.01):
                            oc_mult *= 0.5
                        elif side == 'SHORT' and (F['cexz3'][i] < -1.5 and F['cexsp7'][i] < -0.01):
                            oc_mult *= 0.5
                    if 'vol_short_guard' in FLAGS and side == 'SHORT':
                        if F['iv'][i] > 1.25 or F['btc_rv7'][i] > 0.65:
                            oc_mult *= 0.5
                    eff_risk_pct *= max(0.25, oc_mult)""",
    )
    edit(
        "                    eff_r = idio_risk_pct * dd_risk_mult",
        """                    eff_r = idio_risk_pct * dd_risk_mult
                    if 'oc_cex_veto' in FLAGS and side == 'LONG' and (F['cexz3'][i] > 1.5 or F['cexsp7'][i] > 0.01):
                        eff_r *= 0.5""",
    )

    mod = types.ModuleType("v8_engine")
    mod.__file__ = str(ROOT / "scripts/exp_v4/sim_v4.py")
    sys.modules[mod.__name__] = mod
    exec(compile(src, "v8_engine", "exec"), mod.__dict__)
    return mod


def build_features_v8(ts, data, lag24: bool = False):
    f = v6_core.build_features(ts, data, lag24=lag24)
    p = pd.read_pickle(ROOT / "data/exp_v5/public.pkl")
    btc_rv7 = p["BTC"].pct_change(fill_method=None).rolling(168, min_periods=72).std(ddof=0) * np.sqrt(8760.0)
    known = (pd.DatetimeIndex(ts) + pd.Timedelta(minutes=5)).floor("h") - pd.Timedelta(hours=2)
    f["btc_rv7"] = btc_rv7.reindex(known).fillna(0.0).to_numpy(dtype="f")
    return f


# Globals for fork workers
MOD = None
BUNDLE = None
FEAT = None
OUT = None
DR = None
EXTRA = None


def _run_one(item):
    name, kw = item
    kw = kw.copy()
    ts, data, reg, chop = BUNDLE
    MOD.FLAGS = set(kw.pop("hook", "").split("+")) - {""}
    MOD.TRACK = False
    MOD.F = FEAT
    args = dict(cm.C12_F2_KWARGS, **C_V4["core_overrides"])
    args.update(EXTRA)
    args.update(kw)
    t0 = time.time()
    final, tr, (eq, exp, sw, first, last) = MOD.run_human_trading_simulation(
        period="all",
        start_date=DR[0],
        end_date=DR[1],
        preloaded_data=(ts, data),
        precomputed_regime=reg,
        precomputed_chop_bundle=chop,
        **args,
    )
    idx = pd.DatetimeIndex(ts[first : last + 1])
    ref = np.r_[args["initial_capital"], eq[:-1]]
    assert (eq > 0).all()
    np.savez_compressed(
        OUT / f"{name}.npz",
        eq=eq,
        ret=eq / ref - 1.0,
        w=exp / ref[:, None],
        syms=np.array(list(data)),
        idx=idx.as_unit("s").asi8,
    )
    tr.to_csv(OUT / f"{name}.csv", index=False)
    print(f"  done {name:24s}: trades={len(tr):4d} time={time.time()-t0:.1f}s", flush=True)


def _core_dev_metrics(npz_dict) -> Dict[str, Any]:
    idx = pd.to_datetime(npz_dict["idx"], unit="s", utc=True)
    hr = np.expm1(np.log1p(pd.Series(npz_dict["ret"], index=idx)).resample("1h").sum())
    return {
        "fit": stats(hr.loc[FIT_SLICE[0] : FIT_SLICE[1]]),
        "valid": stats(hr.loc[VAL_SLICE[0] : VAL_SLICE[1]]),
        "dev": stats(hr.loc[DEV_SLICE[0] : DEV_SLICE[1]]),
    }


def main():
    global MOD, BUNDLE, FEAT, OUT, DR, EXTRA
    DR = cm.FULL_RANGE
    EXTRA = {}
    OUT = C8 / "main"
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    BUNDLE = cm.load_main_bundle()
    MOD = make_engine_v8()
    FEAT = build_features_v8(*BUNDLE[:2], lag24=False)
    print(f"Loaded main 5m bundle in {time.time()-t0:.1f}s", flush=True)

    # Run the 4 new single-change Core variants in parallel
    with mp.get_context("fork").Pool(min(int(os.getenv("JOBS", 4)), len(CORE_V8_SPECS))) as pool:
        list(pool.imap_unordered(_run_one, CORE_V8_SPECS.items()))

    # Evaluate strictly on DEV
    base_m = _core_dev_metrics(load_engine("main", "oc_cex_veto"))
    print("\n=== ROUND 1B: CORE 5M STRUCTURAL REFACTOR (DEV ONLY) ===")
    print(f"{'Variant':24s} | {'FIT SR':>6s} | {'VAL SR':>6s} | {'DEV SR':>6s} | {'CAGR%':>7s} | {'DD%':>5s}")
    print("-" * 70)
    print(f"*{'v7_core_base':23s} | {base_m['fit']['sh']:+6.3f} | {base_m['valid']['sh']:+6.3f} | {base_m['dev']['sh']:+6.3f} | {base_m['dev']['cagr']:+6.1f}% | {base_m['dev']['dd']:5.2f}")

    out: Dict[str, Any] = {"v7_core_base": base_m}
    winners = []
    for nm in CORE_V8_SPECS:
        m = _core_dev_metrics(load_engine("main", nm))
        out[nm] = m
        ok = (m["fit"]["sh"] > base_m["fit"]["sh"]) and (m["valid"]["sh"] > base_m["valid"]["sh"]) and (m["dev"]["dd"] <= base_m["dev"]["dd"] + 0.05)
        mark = " <-- WIN" if ok else ""
        if ok:
            winners.append(nm)
        print(f" {nm:23s} | {m['fit']['sh']:+6.3f} | {m['valid']['sh']:+6.3f} | {m['dev']['sh']:+6.3f} | {m['dev']['cagr']:+6.1f}% | {m['dev']['dd']:5.2f}{mark}", flush=True)

    # If 2+ individual winners exist, test stacking them
    if len(winners) >= 2:
        combo_kw: Dict[str, Any] = {}
        hooks = {"oc_cex_veto"}
        for w_nm in winners:
            for k, v in CORE_V8_SPECS[w_nm].items():
                if k == "hook":
                    hooks |= set(v.split("+")) - {""}
                else:
                    combo_kw[k] = v
        combo_kw["hook"] = "+".join(sorted(hooks))
        _run_one(("core_combo_best", combo_kw))
        cm_m = _core_dev_metrics(load_engine("main", "core_combo_best"))
        out["core_combo_best"] = cm_m
        out["core_combo_spec"] = combo_kw
        print(f" {'core_combo_best':23s} | {cm_m['fit']['sh']:+6.3f} | {cm_m['valid']['sh']:+6.3f} | {cm_m['dev']['sh']:+6.3f} | {cm_m['dev']['cagr']:+6.1f}% | {cm_m['dev']['dd']:5.2f}", flush=True)

    (D8 / "r1_core_dev.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved {D8 / 'r1_core_dev.json'} (total {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
