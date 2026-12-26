"""Build V7 pure active-address momentum (z_adr_act) 1H overlays and cross-universe blind diagnostics.

Reuses causal CoinMetrics panel from data/exp_v6/onchain_panel.pkl (and lag24 version).
Does NOT modify production files, scripts/exp_v5/, or scripts/exp_v6/.
"""

from __future__ import annotations

import json
import sys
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

from core import C  # noqa: E402
from engines_v4 import _zscore_rows, load_1h_panel_v4  # noqa: E402
from run_round5_new_alphas_is import build_round5_xsec_fbank  # noqa: E402
from run_round6_synthesis_is import run_xsec_aqr_tranches  # noqa: E402

D6 = ROOT / "data/exp_v6"
D7 = ROOT / "data/exp_v7"
O7 = D7 / "overlays"
O7.mkdir(parents=True, exist_ok=True)

CORE_11 = {"BTC", "ETH", "SOL", "DOGE", "XRP", "ADA", "SUI", "LINK", "LTC", "AVAX", "ZEC"}


def _extract_adr(oc: pd.DataFrame, ix: pd.DatetimeIndex, cols) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=ix, columns=cols, dtype=float)
    for c in cols:
        col = f"adr_act_14d_{c}"
        if col in oc.columns:
            out[c] = oc[col].reindex(ix).to_numpy(dtype=float)
    return out


def _dual_project(x: pd.DataFrame, fb: dict) -> pd.DataFrame:
    ix, cols = x.index, x.columns
    values = x.values
    beta = fb["beta"].shift(1).fillna(1.0).values
    rows = np.flatnonzero(x.diff().abs().sum(axis=1) > 0)
    w = np.zeros_like(values)
    for j, t in enumerate(rows):
        v = values[t].copy()
        mask = v != 0
        if mask.sum() > 2:
            b = beta[t, mask]
            u = v[mask]
            g = np.abs(u).sum()
            u = u - np.mean(u)
            b = b - b.mean()
            u = u - b * (b @ u) / max(1e-12, b @ b)
            v[mask] = u * g / max(np.abs(u).sum(), 1e-12)
        w[t : (rows[j + 1] if j + 1 < len(rows) else len(w))] = v
    return pd.DataFrame(w, index=ix, columns=cols)


def _save_sleeve(name: str, w: pd.DataFrame, ix, cols, ret, fr, fee_bps: float = 3.0):
    w = w.reindex(index=ix, columns=cols).fillna(0.0)
    assert np.isfinite(w.values).all(), f"non-finite weights in {name}"
    cash = w.shift(1).fillna(0.0) * fr
    pnl = (w * ret - cash).sum(axis=1)
    drifted = (w * (1.0 + ret)).shift(1).fillna(0.0)
    turn = (w - drifted).abs().sum(axis=1)
    np.savez_compressed(
        O7 / f"{name}.npz",
        idx=ix.as_unit("s").asi8,
        syms=cols,
        w=w.to_numpy(dtype="f"),
        gross=pnl.to_numpy(dtype=np.float64),
        fee=(turn * fee_bps / 10000.0).to_numpy(dtype=np.float64),
    )
    active = int((w.abs().sum(axis=1) > 1e-6).sum())
    print(f"  saved {name:22s}: active_hours={active:5d} avg_turn={turn.mean():.4f}", flush=True)


def _universe_tertile_diag(score_df: pd.DataFrame, elig: pd.DataFrame, close_df: pd.DataFrame, coins: set[str], start="2023-07-01", end="2026-03-31"):
    fwd24 = close_df.pct_change(24, fill_method=None).shift(-24)
    mask_daily = (score_df.index.hour == 0) & (score_df.index >= start) & (score_df.index <= end)
    cols = [c for c in score_df.columns if c in coins]
    rows = []
    for ts in score_df.index[mask_daily]:
        s = score_df.loc[ts, cols].where(elig.loc[ts, cols]).dropna()
        s = s[s != 0]
        r = fwd24.loc[ts, s.index].dropna()
        s = s.reindex(r.index)
        if len(s) < 6:
            continue
        q = pd.qcut(s.rank(method="first"), 3, labels=["T1", "T2", "T3"])
        excess = r - r.mean()
        rows.append({
            "T1": float(excess[q == "T1"].mean()),
            "T2": float(excess[q == "T2"].mean()),
            "T3": float(excess[q == "T3"].mean()),
        })
    if not rows:
        return {}
    df = pd.DataFrame(rows)
    out = {}
    for lbl in ["T1", "T2", "T3"]:
        v = df[lbl]
        out[lbl] = {
            "mean_24h_bps": round(float(v.mean() * 1e4), 2),
            "ann_excess_pct": round(float(v.mean() * 365 * 100), 2),
            "sharpe": round(float(v.mean() / max(v.std(), 1e-12) * np.sqrt(365)), 3),
            "n_days": int(len(v)),
        }
    spread = df["T3"] - df["T1"]
    out["T3_minus_T1"] = {
        "mean_24h_bps": round(float(spread.mean() * 1e4), 2),
        "ann_pct": round(float(spread.mean() * 365 * 100), 2),
        "sharpe": round(float(spread.mean() / max(spread.std(), 1e-12) * np.sqrt(365)), 3),
        "n_days": int(len(spread)),
    }
    return out


def build_pass(p: dict, fb_base: dict, lag24: bool = False):
    ix = p["index"]
    cols = list(p["close"])
    ret = p["close"].pct_change(fill_method=None).fillna(0.0)
    fr = p["fund_settle"]
    suffix = "_lag24" if lag24 else ""
    oc = pd.read_pickle(D6 / ("onchain_panel_lag24.pkl" if lag24 else "onchain_panel.pkl")).reindex(ix)

    raw_adr = _extract_adr(oc, ix, cols)
    z_adr = _zscore_rows(raw_adr.where(fb_base["elig"])).clip(-3.0, 3.0).fillna(0.0)

    if not lag24:
        covered_core = sorted([c for c in cols if c in CORE_11 and raw_adr[c].notna().any()])
        covered_noncore = sorted([c for c in cols if c not in CORE_11 and raw_adr[c].notna().any()])
        diag = {
            "covered_core": covered_core,
            "covered_noncore": covered_noncore,
            "all_20": _universe_tertile_diag(z_adr, fb_base["elig"], p["close"], set(cols)),
            "core_subset": _universe_tertile_diag(z_adr, fb_base["elig"], p["close"], set(covered_core)),
            "noncore_subset": _universe_tertile_diag(z_adr, fb_base["elig"], p["close"], set(covered_noncore)),
            "all_20_bear22_23": _universe_tertile_diag(z_adr, fb_base["elig"], p["close"], set(cols), start="2022-01-01", end="2023-06-30"),
        }
        (D7 / "adr_diagnostics.json").write_text(json.dumps(diag, indent=2))
        print("\n=== CROSS-UNIVERSE & SUB-PERIOD BLIND CHECK (z_adr_act) ===", flush=True)
        for lbl in ["all_20", "core_subset", "noncore_subset", "all_20_bear22_23"]:
            d = diag[lbl]
            if not d:
                continue
            sp = d["T3_minus_T1"]
            print(
                f"  {lbl:18s}: T1={d['T1']['mean_24h_bps']:+5.1f}bp | T2={d['T2']['mean_24h_bps']:+5.1f}bp | "
                f"T3={d['T3']['mean_24h_bps']:+5.1f}bp => T3-T1 SR={sp['sharpe']:+.3f} ({sp['ann_pct']:+.1f}%/yr, n={sp['n_days']})",
                flush=True,
            )

    fb = {k: v for k, v in fb_base.items()}
    fb["z"] = dict(fb_base["z"], adr_act=z_adr)

    def xsec(fw):
        _, x, _ = run_xsec_aqr_tranches(p, fb, factor_weights=fw, top_k=5, buffer_mult=2.2)
        x.index = ix
        x.columns = cols
        return x

    fw_base = C["xsec_fw"]
    fw_add = dict(fw_base, adr_act=0.5)
    fw_eqg = {k: (1.0 / 3.0 if k.startswith(("fund", "basis")) else v) for k, v in fw_add.items()}

    x_add = xsec(fw_add)
    x_dual = _dual_project(x_add, fb)
    x_eqg = xsec(fw_eqg)
    x_blend = 0.5 * x_dual + 0.5 * x_eqg
    x_pure = xsec({"adr_act": 1.0})

    print(f"\nBuilding V7 overlays (lag24={lag24})...", flush=True)
    _save_sleeve(f"xsec_adr_add{suffix}", x_add, ix, cols, ret, fr, fee_bps=3.0)
    _save_sleeve(f"xsec_adr_dual{suffix}", x_dual, ix, cols, ret, fr, fee_bps=3.0)
    _save_sleeve(f"xsec_adr_blend{suffix}", x_blend, ix, cols, ret, fr, fee_bps=3.0)
    _save_sleeve(f"xsec_adr_pure{suffix}", x_pure, ix, cols, ret, fr, fee_bps=3.0)


def main():
    p = load_1h_panel_v4()
    fb_base = build_round5_xsec_fbank(p)
    build_pass(p, fb_base, lag24=False)
    build_pass(p, fb_base, lag24=True)
    print("\nDone building V7 overlays.", flush=True)


if __name__ == "__main__":
    main()
