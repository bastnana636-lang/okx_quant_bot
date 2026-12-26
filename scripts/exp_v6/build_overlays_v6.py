"""Build V6 1H on-chain cross-sectional overlays, event sleeve, and ecosystem rotation sleeve.

Also builds +24h extra-lagged versions (*_lag24.npz) for strict lag stress testing,
and computes 5-quintile monotonicity diagnostics on dev (2023-07 to 2026-03).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/exp_v5"), str(ROOT / "scripts/exp_v4"), str(ROOT / "scripts/exp_v3"), str(ROOT)]

from core import C  # noqa: E402
from engines_v4 import _zscore_rows, load_1h_panel_v4  # noqa: E402
from run_round5_new_alphas_is import build_round5_xsec_fbank  # noqa: E402
from run_round6_synthesis_is import run_xsec_aqr_tranches  # noqa: E402

D5 = ROOT / "data/exp_v5"
D6 = ROOT / "data/exp_v6"
O6 = D6 / "overlays"
O6.mkdir(parents=True, exist_ok=True)


def _extract_matrix(oc: pd.DataFrame, prefix: str, ix: pd.DatetimeIndex, cols) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=ix, columns=cols, dtype=float)
    for c in cols:
        col = f"{prefix}{c}"
        if col in oc.columns:
            out[c] = oc[col].reindex(ix).to_numpy(dtype=float)
    return out


def _build_oc_factor(oc: pd.DataFrame, elig: pd.DataFrame, ix: pd.DatetimeIndex, cols):
    z_stab = _zscore_rows(_extract_matrix(oc, "chain_stab_14d_", ix, cols).where(elig)).clip(-3.0, 3.0)
    z_tvl = _zscore_rows(_extract_matrix(oc, "real_tvl_14d_", ix, cols).where(elig)).clip(-3.0, 3.0)
    z_adr = _zscore_rows(_extract_matrix(oc, "adr_act_14d_", ix, cols).where(elig)).clip(-3.0, 3.0)

    # Equal-weight mean of available non-NaN sub-factors per coin
    stack = np.stack([z_stab.values, z_tvl.values, z_adr.values], axis=0)
    with np.errstate(all="ignore"):
        raw_cs = np.nanmean(stack, axis=0)
    raw_df = pd.DataFrame(raw_cs, index=ix, columns=cols)
    z_oc = _zscore_rows(raw_df.where(elig)).clip(-3.0, 3.0).fillna(0.0)

    # Eco-only (no active addresses): chain stablecoin + real TVL
    stack_eco = np.stack([z_stab.values, z_tvl.values], axis=0)
    with np.errstate(all="ignore"):
        raw_eco = np.nanmean(stack_eco, axis=0)
    eco_df = pd.DataFrame(raw_eco, index=ix, columns=cols)
    return z_oc, eco_df, z_stab, z_tvl, z_adr


def _save_sleeve(name: str, w: pd.DataFrame, ix, cols, ret, fr, fee_bps: float = 3.0):
    w = w.reindex(index=ix, columns=cols).fillna(0.0)
    assert np.isfinite(w.values).all(), f"non-finite weights in {name}"
    cash = w.shift(1).fillna(0.0) * fr
    pnl = (w * ret - cash).sum(axis=1)
    drifted = (w * (1.0 + ret)).shift(1).fillna(0.0)
    turn = (w - drifted).abs().sum(axis=1)
    np.savez_compressed(
        O6 / f"{name}.npz",
        idx=ix.as_unit("s").asi8,
        syms=cols,
        w=w.to_numpy(dtype="f"),
        gross=pnl.to_numpy(dtype=np.float64),
        fee=(turn * fee_bps / 10000.0).to_numpy(dtype=np.float64),
    )
    active = int((w.abs().sum(axis=1) > 1e-6).sum())
    print(f"  saved {name:22s}: active_hours={active:5d} avg_turn={turn.mean():.4f}", flush=True)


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


def _eco_rotation(eco_df: pd.DataFrame, elig: pd.DataFrame, ix, cols, top_k: int = 5) -> pd.DataFrame:
    """Daily 00:00 UTC dollar-neutral rotation on pure real funds inflow (chain stab + real TVL)."""
    w = np.zeros((len(ix), len(cols)), dtype=float)
    cur = np.zeros(len(cols), dtype=float)
    hours = ix.hour
    for t in range(1, len(ix)):
        if hours[t] == 0:
            # Use prior hour (t-1) causal score
            s = eco_df.iloc[t - 1].where(elig.iloc[t - 1]).dropna()
            if len(s) >= 2 * top_k:
                order = s.sort_values()
                new_w = np.zeros(len(cols), dtype=float)
                longs = [cols.index(c) for c in order.index[-top_k:]]
                shorts = [cols.index(c) for c in order.index[:top_k]]
                new_w[longs] = 0.5 / top_k
                new_w[shorts] = -0.5 / top_k
                cur = new_w
            else:
                cur = np.zeros(len(cols), dtype=float)
        w[t] = cur
    return pd.DataFrame(w, index=ix, columns=cols)


def _quintile_diag(score_df: pd.DataFrame, elig: pd.DataFrame, close_df: pd.DataFrame, start="2023-07-01", end="2026-03-31"):
    fwd24 = close_df.pct_change(24, fill_method=None).shift(-24)
    # Sample once per day at 00:00 UTC to avoid overlapping returns
    mask_daily = (score_df.index.hour == 0) & (score_df.index >= start) & (score_df.index <= end)
    rows = []
    for ts in score_df.index[mask_daily]:
        s = score_df.loc[ts].where(elig.loc[ts]).dropna()
        s = s[s != 0]
        r = fwd24.loc[ts].reindex(s.index).dropna()
        s = s.reindex(r.index)
        if len(s) < 10:
            continue
        q = pd.qcut(s.rank(method="first"), 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
        excess = r - r.mean()
        for lbl in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
            rows.append((lbl, float(excess[q == lbl].mean())))
    if not rows:
        return {}
    df = pd.DataFrame(rows, columns=["q", "ret24"])
    out = {}
    for lbl in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
        vals = df.loc[df["q"] == lbl, "ret24"]
        ann = float(vals.mean() * 365 * 100)
        sh = float(vals.mean() / max(vals.std(), 1e-12) * np.sqrt(365))
        out[lbl] = {"mean_24h_bps": round(float(vals.mean() * 1e4), 2), "ann_excess_pct": round(ann, 2), "sharpe": round(sh, 3), "n_days": int(len(vals))}
    q5_q1 = df.loc[df["q"] == "Q5", "ret24"].values - df.loc[df["q"] == "Q1", "ret24"].values
    out["Q5_minus_Q1"] = {
        "mean_24h_bps": round(float(np.mean(q5_q1) * 1e4), 2),
        "ann_pct": round(float(np.mean(q5_q1) * 365 * 100), 2),
        "sharpe": round(float(np.mean(q5_q1) / max(np.std(q5_q1), 1e-12) * np.sqrt(365)), 3),
    }
    return out


def build_one_pass(p: dict, fb_base: dict, lag24: bool = False):
    ix = p["index"]
    cols = list(p["close"])
    ret = p["close"].pct_change(fill_method=None).fillna(0.0)
    fr = p["fund_settle"]
    suffix = "_lag24" if lag24 else ""
    oc = pd.read_pickle(D6 / ("onchain_panel_lag24.pkl" if lag24 else "onchain_panel.pkl")).reindex(ix)

    print(f"\nBuilding overlays (lag24={lag24})...", flush=True)
    z_oc, eco_df, z_stab, z_tvl, z_adr = _build_oc_factor(oc, fb_base["elig"], ix, cols)

    if not lag24:
        diag = {
            "oc_flow_cs": _quintile_diag(z_oc, fb_base["elig"], p["close"]),
            "eco_only": _quintile_diag(eco_df.fillna(0), fb_base["elig"], p["close"]),
            "z_chain_stab": _quintile_diag(z_stab.fillna(0), fb_base["elig"], p["close"]),
            "z_real_tvl": _quintile_diag(z_tvl.fillna(0), fb_base["elig"], p["close"]),
            "z_adr_act": _quintile_diag(z_adr.fillna(0), fb_base["elig"], p["close"]),
        }
        (D6 / "factor_diagnostics.json").write_text(json.dumps(diag, indent=2))
        print("\n=== 5-QUINTILE MONOTONICITY (DEV 2023-07..2026-03) ===", flush=True)
        for k, d in diag.items():
            summary = " | ".join(f"{q}:{d[q]['mean_24h_bps']:+.1f}bp" for q in ["Q1", "Q2", "Q3", "Q4", "Q5"] if q in d)
            ls = d.get("Q5_minus_Q1", {})
            print(f"  {k:14s}: {summary}  => Q5-Q1 SR={ls.get('sharpe', 0):+.3f} ({ls.get('ann_pct', 0):+.1f}%/yr)", flush=True)

    fb = {k: v for k, v in fb_base.items()}
    fb["z"] = dict(fb_base["z"], oc_flow=z_oc)

    def xsec(fw):
        _, x, _ = run_xsec_aqr_tranches(p, fb, factor_weights=fw, top_k=5, buffer_mult=2.2)
        x.index = ix
        x.columns = cols
        return x

    fw_base = C["xsec_fw"]
    fw_add = dict(fw_base, oc_flow=0.5)
    fw_eqg = {k: (1.0 / 3.0 if k.startswith(("fund", "basis")) else v) for k, v in fw_add.items()}

    x_add = xsec(fw_add)
    x_dual = _dual_project(x_add, fb)
    x_eqg = xsec(fw_eqg)
    x_blend = 0.5 * x_dual + 0.5 * x_eqg
    x_pure = xsec({"oc_flow": 1.0})

    _save_sleeve(f"xsec_oc_add{suffix}", x_add, ix, cols, ret, fr, fee_bps=3.0)
    _save_sleeve(f"xsec_oc_dual{suffix}", x_dual, ix, cols, ret, fr, fee_bps=3.0)
    _save_sleeve(f"xsec_oc_blend{suffix}", x_blend, ix, cols, ret, fr, fee_bps=3.0)
    _save_sleeve(f"xsec_oc_pure{suffix}", x_pure, ix, cols, ret, fr, fee_bps=3.0)

    # Idea 2B: BTC exchange netflow event sleeve (5 bps one-way)
    cexz = oc["cex_nf_z3"].fillna(0.0) if "cex_nf_z3" in oc.columns else pd.Series(0.0, index=ix)
    w_ev = pd.DataFrame(0.0, index=ix, columns=cols)
    # Use previous hour's causal z-score
    sig_ev = pd.Series(0.0, index=ix)
    sig_ev = np.where(cexz < -1.5, 1.0, np.where(cexz > 1.5, -1.0, 0.0))
    w_ev["BTC"] = pd.Series(sig_ev, index=ix).shift(1).fillna(0.0)
    _save_sleeve(f"oc_cex_ev{suffix}", w_ev, ix, cols, ret, fr, fee_bps=5.0)

    # Idea 4: Daily low-turnover ecosystem rotation sleeve (pure chain_stab + real_tvl, 5 bps)
    w_eco = _eco_rotation(eco_df, fb_base["elig"], ix, cols, top_k=5)
    _save_sleeve(f"oc_eco_rot{suffix}", w_eco, ix, cols, ret, fr, fee_bps=5.0)


def main():
    p = load_1h_panel_v4()
    fb_base = build_round5_xsec_fbank(p)
    build_one_pass(p, fb_base, lag24=False)
    build_one_pass(p, fb_base, lag24=True)
    print("\nDone building V6 overlays.", flush=True)


if __name__ == "__main__":
    main()
