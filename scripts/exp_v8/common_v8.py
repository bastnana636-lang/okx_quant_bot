"""Shared strictly-causal V8 backtest harness, sleeve saver, causality tester & DEV metrics.

Isolated strictly inside scripts/exp_v8/ and data/exp_v8/.
Does NOT modify any production files or scripts/exp_v4..v7/.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
D5 = ROOT / "data/exp_v5"
D6 = ROOT / "data/exp_v6"
D7 = ROOT / "data/exp_v7"
D8 = ROOT / "data/exp_v8"
O8 = D8 / "overlays"
C8 = D8 / "core"
O8.mkdir(parents=True, exist_ok=True)
C8.mkdir(parents=True, exist_ok=True)

for _p in (ROOT / "scripts/exp_v7", ROOT / "scripts/exp_v6", ROOT / "scripts/exp_v5", ROOT / "scripts/exp_v4", ROOT / "scripts/exp_v3", ROOT):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from engines_v4 import _zscore_rows, load_1h_panel_v4  # noqa: E402
from portfolio import stats  # noqa: E402

CARRY_SLEEVE_NAMES = frozenset({"carry", "netcarry", "carry_delayed", "carry_plus", "carry_plus_lag24"})

CORE_11 = ("BTC", "ETH", "SOL", "DOGE", "XRP", "ADA", "SUI", "LINK", "LTC", "AVAX", "ZEC")

# Pre-registered DEV slices (NEVER touch bear/recent/dec in R1/R2 design!)
FIT_SLICE = ("2023-07-01", "2025-06-30")
VAL_SLICE = ("2025-07-15", "2026-03-31")
DEV_SLICE = ("2023-07-01", "2026-03-31")


@lru_cache(1)
def load_shared_1h() -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load 35-coin 1H perp panel + Binance spot/OI/IV/flow + CoinMetrics on-chain panels."""
    p = load_1h_panel_v4()
    ix = p["index"]
    spot = pd.read_pickle(D5 / "public.pkl").reindex(ix)
    oc = pd.read_pickle(D6 / "onchain_panel.pkl").reindex(ix)
    oc_lag = pd.read_pickle(D6 / "onchain_panel_lag24.pkl").reindex(ix)
    return p, spot, oc, oc_lag


def truncate_panel(p: Dict[str, Any], end_idx: int) -> Dict[str, Any]:
    """Return a strictly truncated copy of the 1H panel up to `end_idx` (exclusive)."""
    out: Dict[str, Any] = {}
    for k, v in p.items():
        if isinstance(v, (pd.DataFrame, pd.Series, pd.DatetimeIndex)):
            out[k] = v.iloc[:end_idx].copy() if not isinstance(v, pd.DatetimeIndex) else v[:end_idx].copy()
        else:
            out[k] = v
    return out


def apply_dual_projection_fast(w_mat: np.ndarray, beta_mat: np.ndarray) -> np.ndarray:
    """Project each active row of w_mat onto dollar-neutral AND BTC-beta-neutral subspace, preserving gross."""
    out = np.zeros_like(w_mat, dtype=np.float64)
    for t in range(w_mat.shape[0]):
        v = w_mat[t]
        mask = np.abs(v) > 1e-12
        if mask.sum() <= 2:
            out[t] = v
            continue
        u = v[mask].astype(np.float64)
        b = beta_mat[t, mask].astype(np.float64)
        if not np.all(np.isfinite(b)):
            b = np.where(np.isfinite(b), b, 1.0)
        g = float(np.abs(u).sum())
        if g <= 1e-12:
            continue
        u = u - u.mean()
        b = b - b.mean()
        denom = float(b @ b)
        if denom > 1e-12:
            u = u - b * (float(b @ u) / denom)
        ng = float(np.abs(u).sum())
        if ng > 1e-12:
            out[t, mask] = u * (g / ng)
    return out


def save_sleeve_v8(
    name: str,
    w_held: pd.DataFrame,
    panel: Dict[str, Any],
    spot_df: pd.DataFrame,
    *,
    fee_bps: float = 3.0,
    is_carry: bool = False,
    out_dir: Path = O8,
) -> Dict[str, Any]:
    """Save an hourly sleeve where w_held[t] is HELD during hour [t, t+1).

    Caller MUST ensure w_held[t] uses ONLY information known at or before timestamp t
    (e.g. `.shift(1)` for 1H perp features, `.shift(2)` for spot/OI/flow from public.pkl).
    """
    ix: pd.DatetimeIndex = panel["index"]
    cols = list(panel["close"].columns)
    w = w_held.reindex(index=ix, columns=cols).fillna(0.0).astype(np.float64)
    assert np.isfinite(w.values).all(), f"Non-finite weights in sleeve {name}"

    ret = panel["ret"].reindex(index=ix, columns=cols).fillna(0.0)
    fr = panel["fund_settle"].reindex(index=ix, columns=cols).fillna(0.0)

    if is_carry:
        s_cols = [c for c in cols if c in spot_df.columns]
        s_ret = spot_df.reindex(index=ix, columns=cols).pct_change(fill_method=None)
        s_ret = s_ret.fillna(ret)
        # Positive w = Spot LONG + Perp SHORT -> receives funding `fr` on perp short
        cash = w.shift(1).fillna(0.0) * fr
        pnl = (w * (s_ret - ret) + cash).sum(axis=1)
        drifted_p = (w * (1.0 + ret)).shift(1).fillna(0.0)
        drifted_s = (w * (1.0 + s_ret)).shift(1).fillna(0.0)
        turn = ((w - drifted_p).abs() + (w - drifted_s).abs()).sum(axis=1) * 0.5
    else:
        # Match exact exp_v5/exp_v7 settlement convention
        cash = w.shift(1).fillna(0.0) * fr
        pnl = (w * ret - cash).sum(axis=1)
        drifted = (w * (1.0 + ret)).shift(1).fillna(0.0)
        turn = (w - drifted).abs().sum(axis=1)

    fee = turn * (fee_bps / 10000.0)
    np.savez_compressed(
        out_dir / f"{name}.npz",
        idx=ix.as_unit("s").asi8,
        syms=np.array(cols),
        w=w.to_numpy(dtype="f"),
        gross=pnl.to_numpy(dtype=np.float64),
        fee=fee.to_numpy(dtype=np.float64),
        turn=turn.to_numpy(dtype=np.float64),
    )

    net = pnl - fee
    dev_m = sleeve_dev_stats(net, w, turn)
    dev_2x = sleeve_dev_stats(pnl - 2.0 * fee, w, turn)
    dev_m["dev_2x_sh"] = dev_2x["dev"]["sh"]
    dev_m["dev_2x_cagr"] = dev_2x["dev"]["cagr"]
    return dev_m


def verify_causality(
    name: str,
    builder: Callable[[Dict[str, Any], pd.DataFrame, pd.DataFrame], pd.DataFrame],
    panel: Dict[str, Any],
    spot_df: pd.DataFrame,
    oc_df: pd.DataFrame,
    cut_pos: int = 25000,
    tol: float = 1e-10,
) -> None:
    """Assert builder weights before cut_pos are identical when all future data is removed."""
    w_full = builder(panel, spot_df, oc_df)
    p_cut = truncate_panel(panel, cut_pos)
    s_cut = spot_df.iloc[:cut_pos].copy()
    o_cut = oc_df.iloc[:cut_pos].copy()
    w_cut = builder(p_cut, s_cut, o_cut)
    # Compare up to cut_pos - 1 (last bar untouched)
    a = w_full.iloc[: cut_pos - 1].fillna(0.0).to_numpy(dtype=np.float64)
    b = w_cut.iloc[: cut_pos - 1].fillna(0.0).to_numpy(dtype=np.float64)
    max_diff = float(np.max(np.abs(a - b)))
    assert max_diff <= tol, f"CAUSALITY VIOLATION in {name}: max_diff={max_diff:.3e}"


def sleeve_dev_stats(net_1h: pd.Series, w: pd.DataFrame, turn: Optional[pd.Series] = None) -> Dict[str, Any]:
    """Compute strictly DEV-only metrics for a standalone hourly sleeve."""
    out: Dict[str, Any] = {}
    for lbl, (a, b) in (("fit", FIT_SLICE), ("valid", VAL_SLICE), ("dev", DEV_SLICE)):
        sub = net_1h.loc[a:b].clip(lower=-0.5)
        out[lbl] = stats(sub)
    dev_w = w.loc[DEV_SLICE[0] : DEV_SLICE[1]]
    out["avg_gross"] = round(float(dev_w.abs().sum(axis=1).mean()), 3)
    out["active_pct"] = round(float((dev_w.abs().sum(axis=1) > 1e-5).mean() * 100.0), 1)
    if turn is not None:
        t_dev = turn.loc[DEV_SLICE[0] : DEV_SLICE[1]]
        out["ann_turn"] = round(float(t_dev.sum() / max(len(t_dev) / 8760.0, 0.01)), 1)
    return out


@lru_cache(32)
def load_overlay(name: str) -> Dict[str, np.ndarray]:
    for d in (D8, D7, D6, D5):
        fp = d / "overlays" / f"{name}.npz"
        if fp.exists():
            f = np.load(fp)
            return {k: f[k] for k in f.files}
    raise FileNotFoundError(f"Overlay not found: {name}")


@lru_cache(16)
def load_engine(period: str, core: str) -> Dict[str, np.ndarray]:
    for d in (D8 / "core", D6, D5):
        fp = d / period / f"{core}.npz"
        if fp.exists():
            f = np.load(fp)
            return {k: f[k] for k in f.files}
    raise FileNotFoundError(f"Core engine not found: {period}/{core}")


def simulate_v8(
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
    dyn_mode: Optional[str] = None,
    dyn_hl_days: float = 45.0,
    dyn_tilt: float = 0.0,
    ret5: bool = False,
    return_diag: bool = False,
):
    """Exact generalization of simulate_v7 supporting arbitrary sleeve dicts,
    ERC/dynamic cross-engine weighting, separate directional vs total gross caps,
    and tail-shock risk budgeting.
    """
    if sleeves is None:
        sleeves = {"xsec_adr_blend": 0.65, "carry": 0.50}

    d = load_engine(period, core)
    syms = list(d["syms"])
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

    ref = load_overlay("aqr")
    cols = list(ref["syms"])
    n_cols = len(cols)
    pos = [cols.index(s.split("-")[0]) for s in syms]

    # Collect per-sleeve hourly pnl & exposures
    sleeve_names = [k for k, v in sleeves.items() if v != 0.0]
    swap = np.zeros((nh, n_cols), dtype=np.float64)
    dir_swap = np.zeros((nh, n_cols), dtype=np.float64)
    spot_gross = np.zeros(nh, dtype=np.float64)
    pnl_total = np.zeros(nh, dtype=np.float64)

    # Optional causal dynamic weighting across engines (Core + each sleeve)
    if dyn_mode is not None:
        eng_pnls: List[np.ndarray] = [np.add.reduceat(r, starts)]
        eng_base_w: List[float] = [1.0]  # Core already scaled by cw
        eng_data: List[Tuple[str, float, np.ndarray, np.ndarray]] = []
        for nm in sleeve_names:
            size = float(sleeves[nm])
            ov_nm = f"{nm}_lag24" if (lag24 and (D7 / "overlays" / f"{nm}_lag24.npz").exists()) else nm
            if lag24 and (O8 / f"{nm}_lag24.npz").exists():
                ov_nm = f"{nm}_lag24"
            a = load_overlay(ov_nm)
            loc = np.searchsorted(a["idx"], hours * 3600)
            assert np.all(a["idx"][loc] == hours * 3600), f"Alignment mismatch for {ov_nm}"
            p_nm = size * (a["gross"][loc] - fee * a["fee"][loc])
            w_nm = a["w"][loc].astype(np.float64) * size
            eng_pnls.append(p_nm)
            eng_base_w.append(1.0)
            eng_data.append((nm, size, w_nm, p_nm))

        # Compute causal per-engine multiplier updated every 24h
        hl_h = max(24.0, dyn_hl_days * 24.0)
        e_mat = np.column_stack(eng_pnls)  # (nh, n_eng)
        n_eng = e_mat.shape[1]
        mult_mat = np.ones((nh, n_eng), dtype=np.float64)
        e_df = pd.DataFrame(e_mat).shift(1)
        if dyn_mode in ("erc", "erc_tilt"):
            # Causal inverse downside-vol scaling relative to average (zero lookahead)
            dv = np.sqrt(2.0 * e_df.clip(upper=0.0).pow(2).ewm(halflife=hl_h, min_periods=72).mean() * 8760.0)
            inv_v = 1.0 / dv.clip(lower=0.02)
            # Only equalize engines that are actually active (std > 1.5% ann)
            active_mask = (dv > 0.015).astype(float)
            row_mean = (inv_v * active_mask).sum(axis=1) / active_mask.sum(axis=1).replace(0.0, np.nan)
            raw_m = inv_v.div(row_mean, axis=0).where(active_mask > 0, 1.0).clip(0.5, 1.8).fillna(1.0)
            if dyn_mode == "erc_tilt" and dyn_tilt > 0.0:
                sh_est = (e_df.ewm(halflife=hl_h, min_periods=168).mean() / e_df.ewm(halflife=hl_h, min_periods=168).std().clip(lower=1e-5)) * np.sqrt(8760.0)
                sh_c = sh_est.clip(-2.0, 4.0).fillna(0.0)
                tilt_m = (1.0 + dyn_tilt * sh_c.sub(sh_c.mean(axis=1), axis=0) / 3.0).clip(0.65, 1.45)
                raw_m = (raw_m * tilt_m).clip(0.5, 2.0)
            raw_m = raw_m.where(pd.Series(hours % 24 == 0), np.nan).ffill().fillna(1.0)
            mult_mat = raw_m.to_numpy(dtype=np.float64)

        # Apply multiplier to Core & sleeves
        core_m5 = np.repeat(mult_mat[:, 0], count)
        r = r * core_m5
        exp = exp * core_m5[:, None]
        for j, (nm, size, w_nm, p_nm) in enumerate(eng_data, start=1):
            mj = mult_mat[:, j]
            w_adj = w_nm * mj[:, None]
            if nm in CARRY_SLEEVE_NAMES:
                spot_gross += np.abs(w_adj).sum(axis=1)
                swap -= w_adj
            else:
                swap += w_adj
                dir_swap += w_adj
            pnl_total += p_nm * mj
    else:
        for nm in sleeve_names:
            size = float(sleeves[nm])
            ov_nm = nm
            if lag24:
                if (O8 / f"{nm}_lag24.npz").exists() or (D7 / "overlays" / f"{nm}_lag24.npz").exists():
                    ov_nm = f"{nm}_lag24"
            a = load_overlay(ov_nm)
            loc = np.searchsorted(a["idx"], hours * 3600)
            assert np.all(a["idx"][loc] == hours * 3600), f"Alignment mismatch for {ov_nm}"
            w_nm = a["w"][loc].astype(np.float64) * size
            if nm in CARRY_SLEEVE_NAMES:
                spot_gross += np.abs(w_nm).sum(axis=1)
                swap -= w_nm
            else:
                swap += w_nm
                dir_swap += w_nm
            pnl_total += size * (a["gross"][loc] - fee * a["fee"][loc])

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
    if ret5:
        return pd.Series(ans, index=pd.to_datetime(idx, unit="s", utc=True)), s * gross
    hr_ret = pd.Series(
        np.expm1(np.add.reduceat(np.log1p(np.clip(ans, -0.99, None)), starts)),
        index=pd.to_datetime(hours * 3600, unit="s", utc=True),
    )
    if return_diag:
        g_fin = s * gross
        dg_fin = (s * dir_gross) if dir_gross is not None else g_fin
        diag = {
            "avg_gross": round(float(g_fin.mean()), 3),
            "p95_gross": round(float(np.percentile(g_fin, 95)), 2),
            "max_gross": round(float(g_fin.max()), 3),
            "avg_dir_gross": round(float(dg_fin.mean()), 3),
            "max_dir_gross": round(float(dg_fin.max()), 3),
            "avg_scale": round(float(s.mean()), 3),
            "p90_scale": round(float(np.percentile(s, 90)), 3),
        }
        return hr_ret, diag
    return hr_ret


def metrics_dev(hr_ret: pd.Series) -> Dict[str, Any]:
    return {
        "fit": stats(hr_ret.loc[FIT_SLICE[0] : FIT_SLICE[1]]),
        "valid": stats(hr_ret.loc[VAL_SLICE[0] : VAL_SLICE[1]]),
        "dev": stats(hr_ret.loc[DEV_SLICE[0] : DEV_SLICE[1]]),
    }


def _verify_v7_parity() -> None:
    ref = json.loads((ROOT / "scripts/exp_v7/audit.json").read_text())["results"]["v7_cex_adr_blend65"]
    hr = simulate_v8(
        period="main",
        core="oc_cex_veto",
        cw=1.0,
        sleeves={"xsec_adr_blend": 0.65, "carry": 0.50},
        vt="down",
        tv=0.32,
        min_scale=0.45,
        max_scale=1.0,
        cap=3.5,
        fee=1.0,
    )
    m = metrics_dev(hr)
    m_main = stats(hr)
    print("=== V8 PARITY CHECK vs V7_CEX_ADR_Blend65 ===")
    for k in ("fit", "valid", "dev"):
        r0 = ref[k]
        r1 = m[k]
        print(f"  {k:6s}: ref CAGR={r0['cagr']:6.2f}% DD={r0['dd']:5.2f}% SR={r0['sh']:.3f} | v8 CAGR={r1['cagr']:6.2f}% DD={r1['dd']:5.2f}% SR={r1['sh']:.3f}")
        assert abs(r0["cagr"] - r1["cagr"]) <= 0.05, f"{k} CAGR mismatch: {r0['cagr']} vs {r1['cagr']}"
        assert abs(r0["sh"] - r1["sh"]) <= 0.005, f"{k} SR mismatch: {r0['sh']} vs {r1['sh']}"
    print(f"  main  : ref CAGR={ref['main']['cagr']:6.2f}% DD={ref['main']['dd']:5.2f}% SR={ref['main']['sh']:.3f} | v8 CAGR={m_main['cagr']:6.2f}% DD={m_main['dd']:5.2f}% SR={m_main['sh']:.3f}")
    assert abs(ref["main"]["cagr"] - m_main["cagr"]) <= 0.05
    assert abs(ref["main"]["sh"] - m_main["sh"]) <= 0.005
    print("PARITY OK!")


if __name__ == "__main__":
    _verify_v7_parity()
