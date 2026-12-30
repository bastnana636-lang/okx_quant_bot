"""Track 2 (V12): Crypto-Native New Alpha — Real Deribit DVOL Options & Bi-Dir Funding Carry.

Uses ONLY local real historical data:
- data/exp_v5/public/dvol-*.json (real Deribit BTC DVOL implied vol index, 2021-12..2026-12)
- data/okx_candles/BTC-USDT-SWAP_5m_all.csv & ETH-USDT-SWAP_5m_all.csv
- data/okx_candles/funding/*.csv (11 core pairs funding history)
- data/exp_v10/r2_v10_daily_returns.csv (V10 crypto sleeve daily returns)

Studies:
- 2A: Rolling 30d OTM Put Tail-Risk Insurance on v10_erc_35x (priced with REAL Deribit DVOL!)
- 2B: Systematic Delta-Hedged Short Strangle (VRP Harvest) with REAL DVOL vs Realized Vol
- 2C: Bi-Directional Perp-Perp Funding Harvest vs Spot+Perp Carry + Idle Margin T-Bill Yield

Saves:
- data/exp_v12/track2_results.json
- scripts/exp_v12/track2_crypto_native.png
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nabot.research.factor_lab import (
    ExperimentRegistry,
    block_bootstrap_compare,
    compute_perf_metrics,
)

D12 = ROOT / "data/exp_v12"
D12.mkdir(parents=True, exist_ok=True)
OUT_JSON = D12 / "track2_results.json"
OUT_PNG = ROOT / "scripts/exp_v12/track2_crypto_native.png"


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _bs_price_delta(s: float, k: float, t: float, sigma: float, is_call: bool) -> Tuple[float, float]:
    if t <= 1e-6 or sigma <= 1e-6 or s <= 0 or k <= 0:
        if is_call:
            px = max(0.0, s - k)
            delta = 1.0 if s > k else 0.0
        else:
            px = max(0.0, k - s)
            delta = -1.0 if s < k else 0.0
        return px, delta
    sqrt_t = math.sqrt(t)
    d1 = (math.log(s / k) + 0.5 * sigma * sigma * t) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    if is_call:
        return s * _norm_cdf(d1) - k * _norm_cdf(d2), _norm_cdf(d1)
    return k * _norm_cdf(-d2) - s * _norm_cdf(-d1), _norm_cdf(d1) - 1.0


def _strike_for_delta(s: float, t: float, sigma: float, abs_delta: float, is_call: bool) -> float:
    # Fast bisection/inverse-normal approx (r=0 for crypto inverse/linear options)
    # Call delta = N(d1) = abs_delta -> d1 = Phi^-1(abs_delta)
    # Put delta = N(d1) - 1 = -abs_delta -> d1 = Phi^-1(1 - abs_delta)
    lo, hi = -4.0, 4.0
    target = abs_delta if is_call else (1.0 - abs_delta)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if _norm_cdf(mid) < target:
            lo = mid
        else:
            hi = mid
    d1 = 0.5 * (lo + hi)
    return s * math.exp(-d1 * sigma * math.sqrt(t) + 0.5 * sigma * sigma * t)


def load_dvol_daily() -> pd.Series:
    rows: List[Tuple[int, float]] = []
    for p in sorted((ROOT / "data/exp_v5/public").glob("dvol-*.json")):
        obj = json.loads(p.read_text(encoding="utf-8"))
        for rec in (obj.get("result") or {}).get("data") or []:
            if len(rec) >= 5:
                rows.append((int(rec[0]), float(rec[4]) / 100.0))
    df = pd.DataFrame(rows, columns=["ts_ms", "dvol"])
    df["dt"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True).dt.normalize()
    ser = df.groupby("dt")["dvol"].last().sort_index()
    ser = ser[~ser.index.duplicated(keep="last")]
    return ser


def load_daily_close(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    ts_col = "timestamp" if "timestamp" in df.columns else df.columns[0]
    ts = pd.to_numeric(df[ts_col], errors="coerce")
    unit = "ms" if ts.dropna().iloc[0] > 1e12 else "s"
    dt = pd.to_datetime(ts, unit=unit, utc=True).dt.normalize()
    close_col = "close" if "close" in df.columns else "c"
    ser = pd.Series(df[close_col].to_numpy(dtype=np.float64), index=dt)
    ser = ser.groupby(level=0).last().sort_index()
    return ser


def simulate_tail_put_hedge(
    close: pd.Series,
    iv: pd.Series,
    base_ret: pd.Series,
    *,
    tenor_days: int = 30,
    abs_delta: float = 0.12,
    annual_budget: float = 0.03,
    spread_frac: float = 0.05,
    vol_gated: bool = False,
) -> pd.Series:
    """Rolling OTM Put tail-risk overlay on top of ``base_ret``.

    Strictly causal: enters on day t using day t-1 DVOL & spot close, sizes by
    annual_budget * (tenor/365) premium per roll.
    """
    idx = base_ret.index
    s = close.reindex(idx).ffill().to_numpy(dtype=np.float64)
    sig = iv.reindex(idx).ffill().bfill().to_numpy(dtype=np.float64)
    sig_med = iv.reindex(idx).ffill().rolling(90, min_periods=20).median().shift(1).bfill().to_numpy(dtype=np.float64)

    n = len(idx)
    hedge_pnl = np.zeros(n, dtype=np.float64)
    active = False
    strike = 0.0
    days_left = 0
    qty = 0.0
    entry_val = 0.0
    prev_val = 0.0

    for i in range(1, n):
        spot_t = s[i]
        iv_t = max(0.20, sig[i])
        if active:
            days_left -= 1
            t_rem = max(0.0, days_left / 365.0)
            cur_px, _ = _bs_price_delta(spot_t, strike, t_rem, iv_t, is_call=False)
            cur_val = qty * cur_px
            # Monetize spike early (>3x entry or expiry)
            if days_left <= 0 or (entry_val > 0 and cur_val >= 3.0 * entry_val):
                exit_val = cur_val * (1.0 - spread_frac)
                hedge_pnl[i] += exit_val - prev_val
                active = False
            else:
                hedge_pnl[i] += cur_val - prev_val
                prev_val = cur_val

        if not active and np.isfinite(spot_t) and spot_t > 0:
            if vol_gated and sig[i - 1] > sig_med[i - 1]:
                continue
            budget_roll = annual_budget * (tenor_days / 365.0)
            t0 = tenor_days / 365.0
            iv_entry = max(0.20, sig[i - 1])
            strike = _strike_for_delta(s[i - 1], t0, iv_entry, abs_delta, is_call=False)
            px0, _ = _bs_price_delta(s[i - 1], strike, t0, iv_entry, is_call=False)
            if px0 > 1e-4:
                qty = budget_roll / px0
                entry_val = qty * px0
                # Pay entry half-spread immediately
                hedge_pnl[i] -= entry_val * spread_frac
                prev_val = entry_val
                days_left = tenor_days
                active = True

    return pd.Series(base_ret.to_numpy(dtype=np.float64) + hedge_pnl, index=idx)


def simulate_short_strangle_vrp(
    close: pd.Series,
    iv: pd.Series,
    *,
    tenor_days: int = 14,
    abs_delta: float = 0.20,
    spread_frac: float = 0.04,
    hedge_fee_bps: float = 4.0,
    notional_lev: float = 0.35,
    stop_mult: float = 3.0,
) -> pd.Series:
    """Systematic Delta-Hedged Short Strangle (VRP harvest) using REAL Deribit DVOL.

    ``notional_lev`` is option underlying notional as a fraction of equity (e.g. 0.35).
    """
    idx = close.index
    s = close.to_numpy(dtype=np.float64)
    sig = iv.reindex(idx).ffill().bfill().to_numpy(dtype=np.float64)
    n = len(idx)
    rets = np.zeros(n, dtype=np.float64)

    active = False
    k_c = 0.0
    k_p = 0.0
    days_left = 0
    qty = 0.0
    entry_credit = 0.0
    prev_liab = 0.0
    hedge_pos = 0.0

    for i in range(1, n):
        spot_t = s[i]
        spot_prev = s[i - 1]
        iv_t = max(0.20, sig[i])
        day_pnl = 0.0

        if active:
            # Delta hedge PnL from yesterday's hedge position
            day_pnl += hedge_pos * (spot_t - spot_prev)
            days_left -= 1
            t_rem = max(0.0, days_left / 365.0)
            c_px, c_d = _bs_price_delta(spot_t, k_c, t_rem, iv_t, is_call=True)
            p_px, p_d = _bs_price_delta(spot_t, k_p, t_rem, iv_t, is_call=False)
            cur_liab = qty * (c_px + p_px)
            day_pnl += prev_liab - cur_liab  # short option PnL

            # Crash stop-loss or expiry
            if days_left <= 0 or cur_liab >= stop_mult * entry_credit:
                # Buy back options + flatten perp hedge
                day_pnl -= cur_liab * spread_frac
                day_pnl -= abs(hedge_pos) * spot_t * (hedge_fee_bps / 10000.0)
                active = False
                hedge_pos = 0.0
            else:
                prev_liab = cur_liab
                target_hedge = qty * (c_d + p_d)  # offset short option delta
                trade_notional = abs(target_hedge - hedge_pos) * spot_t
                day_pnl -= trade_notional * (hedge_fee_bps / 10000.0)
                hedge_pos = target_hedge

        if not active and np.isfinite(spot_t) and spot_t > 0:
            t0 = tenor_days / 365.0
            iv_e = max(0.20, sig[i - 1])
            k_c = _strike_for_delta(spot_prev, t0, iv_e, abs_delta, is_call=True)
            k_p = _strike_for_delta(spot_prev, t0, iv_e, abs_delta, is_call=False)
            c0, cd0 = _bs_price_delta(spot_prev, k_c, t0, iv_e, is_call=True)
            p0, pd0 = _bs_price_delta(spot_prev, k_p, t0, iv_e, is_call=False)
            qty = notional_lev / max(spot_prev, 1e-6)
            entry_credit = qty * (c0 + p0)
            prev_liab = entry_credit
            day_pnl -= entry_credit * spread_frac
            hedge_pos = qty * (cd0 + pd0)
            day_pnl -= abs(hedge_pos) * spot_prev * (hedge_fee_bps / 10000.0)
            days_left = tenor_days
            active = True

        rets[i] = max(-0.95, day_pnl)

    return pd.Series(rets, index=idx)


def analyze_funding_carry(v10_idx: pd.DatetimeIndex) -> Dict[str, pd.Series]:
    """Compare spot+perp positive-only carry vs bi-directional perp-perp funding harvest."""
    fdir = ROOT / "data/okx_candles/funding"
    cols: Dict[str, pd.Series] = {}
    for p in sorted(fdir.glob("*_funding_all.csv")):
        sym = p.name.split("-USDT")[0]
        df = pd.read_csv(p)
        ts_col = "fundingTime" if "fundingTime" in df.columns else ("timestamp" if "timestamp" in df.columns else df.columns[0])
        r_col = "fundingRate" if "fundingRate" in df.columns else ("rate" if "rate" in df.columns else df.columns[1])
        ts = pd.to_numeric(df[ts_col], errors="coerce")
        valid = ts.dropna()
        if valid.empty:
            continue
        unit = "ms" if valid.iloc[0] > 1e12 else "s"
        dt = pd.to_datetime(ts, unit=unit, utc=True).dt.normalize()
        # Daily total funding rate per pair
        ser = pd.Series(pd.to_numeric(df[r_col], errors="coerce").to_numpy(dtype=np.float64), index=dt)
        cols[sym] = ser.groupby(level=0).sum()

    fr_df = pd.DataFrame(cols).sort_index().reindex(v10_idx).fillna(0.0)
    # Use strictly causal t-1 trailing 3d mean funding rate for selection
    sig = fr_df.rolling(3, min_periods=1).mean().shift(1).fillna(0.0)
    # 1. Spot+Perp positive-only carry (top-3 positive, 2x capital lockup -> divide gross rate by 2)
    pos_mask = (sig > 0.0001).astype(float)
    row_cnt = pos_mask.sum(axis=1).replace(0.0, np.nan)
    w_pos = pos_mask.div(row_cnt, axis=0).fillna(0.0)
    to_pos = w_pos.diff().abs().sum(axis=1).fillna(0.0)
    r_spot_perp = 0.5 * (w_pos * fr_df).sum(axis=1) - to_pos * (4.0 / 10000.0)

    # 2. Bi-directional cross-exchange / perp-perp funding harvest (long bottom-2 negative, short top-2 positive)
    # Note: pure funding spread (price delta assumed hedged). Stress with 2x fee!
    w_bi = pd.DataFrame(0.0, index=fr_df.index, columns=fr_df.columns)
    vals = sig.to_numpy(dtype=np.float64)
    out = np.zeros_like(vals)
    for i in range(len(fr_df)):
        row = vals[i]
        order = np.argsort(row)
        # short top-2 highest positive, long bottom-2 lowest (negative)
        top_idx = [j for j in order[-2:] if row[j] > 0.00015]
        bot_idx = [j for j in order[:2] if row[j] < -0.00005]
        if top_idx and bot_idx:
            for j in top_idx:
                out[i, j] = -0.5 / len(top_idx)
            for j in bot_idx:
                out[i, j] = +0.5 / len(bot_idx)
        elif top_idx:
            for j in top_idx:
                out[i, j] = -0.5 / len(top_idx)
    w_bi.iloc[:, :] = out
    to_bi = w_bi.diff().abs().sum(axis=1).fillna(0.0)
    # Note: funding paid = position * rate; short receives positive rate (-w * fr)
    r_bi_base = -(w_bi * fr_df).sum(axis=1) - to_bi * (4.0 / 10000.0)
    r_bi_2xfee = -(w_bi * fr_df).sum(axis=1) - to_bi * (8.0 / 10000.0)

    # 3. Idle margin T-bill / Earn yield on v10 (conservative 4.0% APY on 60% idle buffer = 2.4%/yr)
    r_idle = pd.Series(0.04 * 0.60 / 365.0, index=v10_idx)
    return {
        "spot_perp_pos_carry": r_spot_perp,
        "bidir_funding_base": r_bi_base,
        "bidir_funding_2xfee": r_bi_2xfee,
        "idle_margin_yield": r_idle,
    }


def main() -> None:
    dvol = load_dvol_daily()
    btc_close = load_daily_close(ROOT / "data/okx_candles/BTC-USDT-SWAP_5m_all.csv")
    v10 = pd.read_csv(ROOT / "data/exp_v10/r2_v10_daily_returns.csv", index_col=0, parse_dates=True).sort_index()
    v10.index = pd.to_datetime(v10.index, utc=True).normalize()
    # Align strictly to overlapping real BTC + DVOL + V10 window (zero artificial padding!)
    start_dt = max(v10.index.min(), btc_close.index.min(), dvol.index.min())
    end_dt = min(v10.index.max(), btc_close.index.max(), dvol.index.max())
    idx = v10.index[(v10.index >= start_dt) & (v10.index <= end_dt)]
    base_erc = v10["v10_erc_35x"].reindex(idx).fillna(0.0)

    # Compute DVOL vs RV30 stats (the REAL crypto VRP on real overlapping window!)
    btc_ret = btc_close.reindex(idx).pct_change().dropna()
    rv30 = btc_ret.rolling(30, min_periods=20).std() * math.sqrt(365.0)
    dvol_a = dvol.reindex(rv30.dropna().index).ffill()
    rv30_a = rv30.reindex(dvol_a.index)
    vrp_spread = (dvol_a - rv30_a).dropna()
    vrp_stats = {
        "window_start": str(dvol_a.index.min().date()),
        "window_end": str(dvol_a.index.max().date()),
        "n_days": int(len(vrp_spread)),
        "dvol_mean": round(float(dvol_a.mean()), 4),
        "rv30_mean": round(float(rv30_a.mean()), 4),
        "vrp_mean_vol_pts": round(float(vrp_spread.mean()), 4),
        "vrp_pct_days_positive": round(float((vrp_spread > 0).mean()), 4),
        "dvol_max": round(float(dvol_a.max()), 4),
        "dvol_min": round(float(dvol_a.min()), 4),
    }
    print("=== REAL DERIBIT BTC DVOL vs RV30 (VRP) ===")
    print(json.dumps(vrp_stats, indent=2))

    reg = ExperimentRegistry()

    # Study 2A: Tail-Risk Put Insurance
    tail_results: Dict[str, Any] = {}
    tail_series: Dict[str, pd.Series] = {"v10_erc_35x": base_erc}
    for label, kwargs in [
        ("put_12d_2pct_always", {"abs_delta": 0.12, "annual_budget": 0.02, "vol_gated": False}),
        ("put_12d_4pct_always", {"abs_delta": 0.12, "annual_budget": 0.04, "vol_gated": False}),
        ("put_15d_2pct_volgated", {"abs_delta": 0.15, "annual_budget": 0.02, "vol_gated": True}),
        ("put_10d_3pct_volgated", {"abs_delta": 0.10, "annual_budget": 0.03, "vol_gated": True}),
    ]:
        s = simulate_tail_put_hedge(btc_close, dvol, base_erc, **kwargs)
        tail_series[label] = s
        m = compute_perf_metrics(s, periods_per_year=365.0)
        bs = block_bootstrap_compare(s, base_erc, block_size=28, n_boot=5000, seed=42, periods_per_year=365.0)
        m["p_beat_v10_erc"] = bs["p_beat_sharpe"]
        m["delta_sr_ci95"] = bs["delta_sr_ci95"]
        tail_results[label] = m
        reg.log(name=label, track="track2a_tail_put", metrics=m, params=kwargs)

    # Study 2B: Delta-Hedged Short Strangle (VRP Harvest)
    vrp_results: Dict[str, Any] = {}
    vrp_series: Dict[str, pd.Series] = {}
    for label, kwargs in [
        ("vrp_strangle_14d_20d_35pct", {"tenor_days": 14, "abs_delta": 0.20, "notional_lev": 0.35, "spread_frac": 0.04}),
        ("vrp_strangle_30d_20d_35pct", {"tenor_days": 30, "abs_delta": 0.20, "notional_lev": 0.35, "spread_frac": 0.04}),
        ("vrp_strangle_30d_15d_50pct", {"tenor_days": 30, "abs_delta": 0.15, "notional_lev": 0.50, "spread_frac": 0.04}),
        ("vrp_strangle_30d_20d_8pct_spread", {"tenor_days": 30, "abs_delta": 0.20, "notional_lev": 0.35, "spread_frac": 0.08}),
    ]:
        s = simulate_short_strangle_vrp(btc_close.reindex(idx).ffill(), dvol, **kwargs)
        vrp_series[label] = s
        m = compute_perf_metrics(s, periods_per_year=365.0)
        m["corr_vs_v10"] = round(float(s.corr(base_erc)), 4)
        # Blended with v10 (100% v10 + 100% VRP sleeve scaled down)
        blend = base_erc + s
        bm = compute_perf_metrics(blend, periods_per_year=365.0)
        bs = block_bootstrap_compare(blend, base_erc, block_size=28, n_boot=5000, seed=42, periods_per_year=365.0)
        m["blend_sr"] = bm["sharpe"]
        m["blend_cagr"] = bm["cagr"]
        m["blend_max_dd"] = bm["max_dd"]
        m["blend_p_beat"] = bs["p_beat_sharpe"]
        vrp_results[label] = m
        reg.log(name=label, track="track2b_vrp_strangle", metrics=m, params=kwargs)

    # Study 2C: Funding Carry & Idle Margin Yield
    carry_ser = analyze_funding_carry(idx)
    carry_results: Dict[str, Any] = {}
    for label, s in carry_ser.items():
        m = compute_perf_metrics(s, periods_per_year=365.0)
        m["corr_vs_v10"] = round(float(s.corr(base_erc)), 4) if s.std() > 1e-12 else 0.0
        carry_results[label] = m
        reg.log(name=label, track="track2c_funding_yield", metrics=m)

    # Best combined V10 + Idle Yield + BiDir Funding (zero extra leverage drag)
    combo_idle = base_erc + carry_ser["idle_margin_yield"]
    combo_idle_m = compute_perf_metrics(combo_idle, periods_per_year=365.0)
    bs_idle = block_bootstrap_compare(combo_idle, base_erc, block_size=28, n_boot=5000, seed=42, periods_per_year=365.0)
    combo_idle_m["p_beat_v10_erc"] = bs_idle["p_beat_sharpe"]
    carry_results["v10_plus_idle_yield"] = combo_idle_m

    out = {
        "vrp_stats": vrp_stats,
        "base_v10_erc_35x": compute_perf_metrics(base_erc, periods_per_year=365.0),
        "study_2a_tail_puts": tail_results,
        "study_2b_vrp_strangles": vrp_results,
        "study_2c_funding_and_yield": carry_results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # Chart
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.2))
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(True, color="#334155", alpha=0.4)

    axes[0].plot(dvol_a.index, dvol_a.values * 100.0, label="Deribit BTC DVOL (%)", color="#f59e0b", linewidth=1.3)
    axes[0].plot(rv30.index, rv30.values * 100.0, label="Realized Vol 30d (%)", color="#38bdf8", linewidth=1.1, alpha=0.85)
    axes[0].set_title("V12 Track 2: Real Deribit BTC DVOL vs 30d Realized Vol (VRP)", color="#f8fafc")
    axes[0].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)

    for lbl, ser, col in [
        ("v10_erc_35x", base_erc, "#94a3b8"),
        ("put_15d_2pct_volgated", tail_series["put_15d_2pct_volgated"], "#38bdf8"),
        ("vrp_strangle_30d_20d_35pct (standalone)", vrp_series["vrp_strangle_30d_20d_35pct"], "#22c55e"),
        ("v10 + vrp_30d_20d", base_erc + vrp_series["vrp_strangle_30d_20d_35pct"], "#a78bfa"),
    ]:
        eq = (1.0 + ser).cumprod()
        axes[1].plot(eq.index, eq.values, label=lbl, color=col, linewidth=1.4)
    axes[1].set_yscale("log")
    axes[1].set_title("Cumulative Equity: Tail Hedge & VRP Strangle (Log Scale)", color="#f8fafc")
    axes[1].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)

    print("\n=== 2A TAIL PUTS ===")
    for k, v in tail_results.items():
        print(f"{k:<26} SR={v['sharpe']:.2f} CAGR={v['cagr']*100:+.1f}% DD={v['max_dd']*100:.1f}% Cal={v['calmar']:.2f} P(beat)={v['p_beat_v10_erc']*100:.1f}%")
    print("\n=== 2B VRP SHORT STRANGLES ===")
    for k, v in vrp_results.items():
        print(f"{k:<34} SR={v['sharpe']:+.2f} CAGR={v['cagr']*100:+.1f}% DD={v['max_dd']*100:.1f}% corr={v['corr_vs_v10']:+.3f} | blend SR={v['blend_sr']:.2f} DD={v['blend_max_dd']*100:.1f}% P(beat)={v['blend_p_beat']*100:.1f}%")
    print("\n=== 2C FUNDING & IDLE YIELD ===")
    for k, v in carry_results.items():
        print(f"{k:<26} SR={v['sharpe']:+.2f} CAGR={v['cagr']*100:+.2f}% DD={v['max_dd']*100:.2f}%")


if __name__ == "__main__":
    main()
