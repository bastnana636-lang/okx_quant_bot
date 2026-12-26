"""Run V6 pre-registered Core 5m on-chain variants against the exact V4/V5 engine.

Does NOT modify any production files or scripts/exp_v5/.
Usage:
  OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python scripts/exp_v6/run_core_v6.py main
  OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python scripts/exp_v6/run_core_v6.py main oc_stab_short,oc_core_oi_all
  OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python scripts/exp_v6/run_core_v6.py bear oc_stab_short
  OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python scripts/exp_v6/run_core_v6.py stress oc_stab_short
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
V4 = ROOT / "scripts/exp_v4"
V5 = ROOT / "scripts/exp_v5"
sys.path[:0] = [str(V5), str(V4), str(ROOT / "scripts/exp_v3"), str(ROOT)]

import common_v3 as cm  # noqa: E402
from chop_v3 import ChopStrategyConfig, precompute_chop_b3_features  # noqa: E402
from regime_v3 import precompute_regime_features  # noqa: E402
from sim_v4 import SYMBOLS  # noqa: E402
import core as v5_core  # noqa: E402

D5 = ROOT / "data/exp_v5"
D6 = ROOT / "data/exp_v6"
C = json.loads((V4 / "frozen_v4_candidates.json").read_text())[2]

# Pre-registered V6 Core variants (fixed economic logic, zero parameter sweeps)
CORE_V6_SPECS = {
    "oc_stab_short": dict(hook="oc_stab_short"),
    "oc_stab_regime": dict(hook="oc_stab_regime"),
    "oc_cex_veto": dict(hook="oc_cex_veto"),
    "oc_core_both": dict(hook="oc_stab_short+oc_cex_veto"),
    "oc_core_oi_all": dict(hook="oi+oc_stab_short+oc_cex_veto", idio_risk_pct=0.00375),
}


def make_engine_v6():
    src = (V4 / "sim_v4.py").read_text()

    def edit(a: str, b: str):
        nonlocal src
        assert src.count(a) == 1, (a, src.count(a))
        src = src.replace(a, b)

    # Exact V5 notional caps and open-bar exposure tracking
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
    # Exact V5 causal bugfixes
    edit(
        '_cur_gain_mr = (c - pos.entry_price) / pos.entry_price if pos.side == "LONG" else (pos.entry_price - c) / pos.entry_price',
        """_cur_gain_mr = (data[sym]['c'][prev_i]/pos.entry_price-1)*(1 if pos.side=='LONG' else -1) if i>pos.entry_bar else 0""",
    )
    edit(
        "                if hit_nt:",
        """                if hit_nt and not (age_nt>=2 and ord_nt["mode"]=="CORE_TREND"):""",
    )

    # V6 SWING on-chain + OI hooks (floor multiplier at 0.25x so trades aren't crushed to dust)
    edit(
        "                    eff_risk_pct = risk_per_trade_pct * comb_mult",
        """                    eff_risk_pct = risk_per_trade_pct * comb_mult
                    sign0 = 1 if side == "LONG" else -1
                    oc_mult = 1.0
                    if 'oi' in FLAGS and F['oi'][i] < -0.015 and F['btc4'][i] * sign0 > 0.01:
                        eff_risk_pct *= 0.5
                    if 'oc_stab_short' in FLAGS and side == 'SHORT' and F['gstab14'][i] > 0.005:
                        oc_mult *= 0.5
                    if 'oc_stab_regime' in FLAGS:
                        if side == 'SHORT' and F['gstab14'][i] > 0.005:
                            oc_mult *= 0.5
                        elif side == 'LONG' and F['gstab14'][i] < -0.005:
                            oc_mult *= 0.5
                    if 'oc_cex_veto' in FLAGS:
                        if side == 'LONG' and (F['cexz3'][i] > 1.5 or F['cexsp7'][i] > 0.01):
                            oc_mult *= 0.5
                        elif side == 'SHORT' and (F['cexz3'][i] < -1.5 and F['cexsp7'][i] < -0.01):
                            oc_mult *= 0.5
                    eff_risk_pct *= max(0.25, oc_mult)""",
    )

    # V6 IDIO_SWING hook: halve LONG risk under strong CEX inflow distribution
    edit(
        "                    eff_r = idio_risk_pct * dd_risk_mult",
        """                    eff_r = idio_risk_pct * dd_risk_mult
                    if 'oc_cex_veto' in FLAGS and side == 'LONG' and (F['cexz3'][i] > 1.5 or F['cexsp7'][i] > 0.01):
                        eff_r *= 0.5""",
    )

    # V6 CORE_TREND hook: halve LONG risk during global stablecoin contraction
    edit(
        "                eff_r_c = core_trend_risk_pct * dd_risk_mult",
        """                eff_r_c = core_trend_risk_pct * dd_risk_mult
                if 'oc_stab_regime' in FLAGS and c_side == 'LONG' and F['gstab14'][i] < -0.005:
                    eff_r_c *= 0.5""",
    )

    mod = types.ModuleType("v6_engine")
    mod.__file__ = str(V4 / "sim_v4.py")
    sys.modules[mod.__name__] = mod
    exec(compile(src, "v6_engine", "exec"), mod.__dict__)
    return mod


def build_features(ts, data, lag24: bool = False):
    f = v5_core.external(ts, data)
    oc_path = D6 / ("onchain_panel_lag24.pkl" if lag24 else "onchain_panel.pkl")
    oc = pd.read_pickle(oc_path)
    idx5 = pd.DatetimeIndex(ts)
    if idx5.tz is None:
        idx5 = idx5.tz_localize("UTC")
    else:
        idx5 = idx5.tz_convert("UTC")

    def align(col: str) -> np.ndarray:
        if col not in oc.columns:
            return np.zeros(len(idx5), dtype="f")
        s = oc[col].reindex(idx5, method="ffill").fillna(0.0)
        return s.to_numpy(dtype="f")

    f["gstab14"] = align("global_stab_14d")
    f["cexz3"] = align("cex_nf_z3")
    f["cexsp7"] = align("cex_sply_7d")
    return f


# Globals for fork workers
DR = None
BUNDLE = None
MOD = None
OUT = None
EXTRA = None
FEAT = None
FEAT_LAG24 = None


def _run_one(item):
    name, kw = item
    kw = kw.copy()
    ts, data, reg, chop = BUNDLE
    MOD.FLAGS = set(kw.pop("hook", "").split("+")) - {""}
    MOD.TRACK = False
    use_lag = kw.pop("lag24", False)
    MOD.F = FEAT_LAG24 if use_lag else FEAT

    args = dict(cm.C12_F2_KWARGS, **C["core_overrides"])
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
    z = dict(
        eq=eq,
        ret=eq / ref - 1,
        w=exp / ref[:, None],
        syms=list(data),
        idx=idx.as_unit("s").asi8,
    )
    tr.to_csv(OUT / (name + ".csv"), index=False)
    np.savez_compressed(OUT / (name + ".npz"), **z)
    print(f"  {name}: trades={len(tr)} time={time.time() - t0:.1f}s", flush=True)


def _stress_one(item):
    global BUNDLE
    k, spec = item
    kind, name = k.split("_", 1)
    kw = spec.copy()
    ts, data, reg, chop = BUNDLE
    if kind == "jitter":
        data = cm.jitter_market_data(data, bps=8, seed=2026)
        reg = precompute_regime_features(ts, data, SYMBOLS)
        chop = precompute_chop_b3_features(
            ts, data, SYMBOLS, reg, ChopStrategyConfig(handoff_same_dir_regime=True)
        )
    elif kind == "fees":
        kw.update(
            fee_rate=0.0004,
            extra_exit_slip_bps=5.0,
            slippage=0.0002,
            non_emerg_maker_exit=False,
        )
    elif kind == "large":
        kw.update(initial_capital=100000.0)
    elif kind == "lag24":
        kw.update(lag24=True)
    orig = BUNDLE
    BUNDLE = (ts, data, reg, chop)
    _run_one((k, kw))
    BUNDLE = orig


def run_mode(mode: str, names):
    global DR, BUNDLE, MOD, OUT, EXTRA, FEAT, FEAT_LAG24
    EXTRA = {}
    if mode == "bear":
        DR = cm.BEAR22_RANGE
        BUNDLE = cm.load_custom_5m_bundle(
            ROOT / "data/exp_v3_market/5m_bear22",
            cm.BEAR_9_SYMS,
            start_date=DR[0],
            end_date=DR[1],
        )
        EXTRA = dict(
            custom_symbols=cm.BEAR_9_SYMS,
            core_trend_symbols=tuple(s + "-USDT-SWAP" for s in ["BTC", "ETH", "SOL", "XRP"]),
        )
        OUT = D6 / "bear"
    elif mode == "dec":
        DR = ("2026-12-04", "2026-12-21")
        BUNDLE = cm.load_dec26_bundle()
        EXTRA = dict(extra_funding_dir=str(ROOT / "data/okx_candles_dec26/funding"))
        OUT = D6 / "dec"
    else:
        DR = cm.FULL_RANGE
        BUNDLE = cm.load_main_bundle()
        OUT = D6 / "main"
    OUT.mkdir(parents=True, exist_ok=True)
    MOD = make_engine_v6()
    FEAT = build_features(*BUNDLE[:2], lag24=False)
    FEAT_LAG24 = build_features(*BUNDLE[:2], lag24=True)

    sub = {k: CORE_V6_SPECS[k] for k in names}
    print(f"Running mode={mode} variants={list(sub.keys())}", flush=True)
    if mode == "stress":
        jobs = [
            (f"{kind}_{k}", v)
            for kind in ["fees", "jitter", "large", "lag24"]
            for k, v in sub.items()
        ]
        with mp.get_context("fork").Pool(min(int(os.getenv("JOBS", 4)), len(jobs))) as pool:
            list(pool.imap_unordered(_stress_one, jobs))
    else:
        with mp.get_context("fork").Pool(min(int(os.getenv("JOBS", 4)), len(sub))) as pool:
            list(pool.imap_unordered(_run_one, sub.items()))


if __name__ == "__main__":
    mode = sys.argv[1]
    names = sys.argv[2].split(",") if len(sys.argv) > 2 else list(CORE_V6_SPECS.keys())
    run_mode(mode, names)
