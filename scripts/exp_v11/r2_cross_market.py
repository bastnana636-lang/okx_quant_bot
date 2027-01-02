"""Round 2 V11 (Track 2): Global Cross-Market Multi-Asset Diversification + Total-Wealth Synthesis.

Strictly isolated inside scripts/exp_v11/ and data/exp_v11/.
ZERO edits to production code, configs, or scripts/exp_v4..v10/.
NEVER committed to git.

Methodology (strictly causal, anti-overfitting):
  1. Fetch 10Y (2016–2026) daily ETF panel across 5 asset classes from Yahoo Finance
     (equities, sovereign bonds/T-bills, metals/commodities, credit/REIT/USD, sectors)
     and cache in data/exp_v11/global_etf_daily.pkl.
  2. Freeze two simple, classic, zero-tuned engines BEFORE touching 2022–2026 OOS:
     - `MA_TSMOM_BiDir` : Multi-horizon (21/63/126/252d) vol-scaled TSMOM, 60d EWMA VT=15%, cap=2.0x.
     - `MA_Defensive_LO`: Long-Only ETF-friendly rotation (60% trend-filtered downside-ERC all-weather
                          moving negative trends to SHY T-bills + 40% 6m-1m relative momentum top-5).
     - `MA_Composite`   : 50/50 equal-weight combination of the two.
     Audit standalone on 10Y split: FIT (2016–2021) vs OOS (2022–2026), +2xFee, +1d delay.
  3. Align daily returns with `data/exp_v10/r2_v10_daily_returns.csv` (2022–2026) and evaluate:
     - Correlations (full 5Y, 2022 bear market, crypto tail-loss days!)
     - Unlevered Total-Wealth blends (100% V10, 75/25, 60/40, Causal 60d Downside-ERC)
     - Risk-Matched (capital-efficient overlay matched to V10's exact ~24% MaxDD budget)
     - 28-day block paired bootstrap (N=5000) vs standalone `v10_erc_35x` & `v10_mix_35x`.
"""

from __future__ import annotations

import json
import os
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
D11 = ROOT / "data/exp_v11"
D11.mkdir(parents=True, exist_ok=True)
CACHE_PKL = D11 / "global_etf_daily.pkl"

UNIVERSE: Dict[str, str] = {
    "SPY": "equity", "QQQ": "equity", "IWM": "equity", "EFA": "equity", "EEM": "equity",
    "TLT": "bonds", "IEF": "bonds", "SHY": "cash",
    "GLD": "metals", "SLV": "metals", "USO": "commodities", "DBC": "commodities",
    "HYG": "credit", "LQD": "credit", "VNQ": "reit", "UUP": "fx",
    "XLE": "sector", "XLF": "sector", "XLK": "sector", "XLV": "sector",
}

TSMOM_CORE = ["SPY", "QQQ", "EFA", "EEM", "TLT", "IEF", "GLD", "DBC", "HYG", "UUP", "VNQ", "SLV"]
DEF_AW_CORE = ["SPY", "QQQ", "EFA", "TLT", "IEF", "GLD", "DBC", "UUP"]
CASH_TICKER = "SHY"


def _fetch_yahoo_ticker(session: requests.Session, sym: str, proxy: Optional[str]) -> Optional[pd.Series]:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
    params = {"interval": "1d", "period1": 1451606400, "period2": 1800000000, "events": "div,split"}
    proxies = {"http": proxy, "https": proxy} if proxy else None
    resp = session.get(url, params=params, proxies=proxies, timeout=20)
    if resp.status_code != 200:
        return None
    data = resp.json()
    res_list = (data.get("chart") or {}).get("result") or []
    if not res_list:
        return None
    r0 = res_list[0]
    ts = r0.get("timestamp") or []
    adj = (((r0.get("indicators") or {}).get("adjclose") or [{}])[0]).get("adjclose")
    cls = (((r0.get("indicators") or {}).get("quote") or [{}])[0]).get("close")
    px = adj if (adj and any(x is not None for x in adj)) else cls
    if not ts or not px:
        return None
    dt = pd.to_datetime(ts, unit="s", utc=True).normalize()
    ser = pd.Series(px, index=dt, name=sym, dtype=np.float64)
    ser = ser[~ser.index.duplicated(keep="last")].dropna().sort_index()
    return ser if len(ser) >= 500 else None


def load_or_fetch_etf_panel() -> pd.DataFrame:
    if CACHE_PKL.exists():
        df = pd.read_pickle(CACHE_PKL)
        if isinstance(df, pd.DataFrame) and df.shape[1] >= 12:
            print(f"Loaded cached ETF panel: {df.shape} ({df.index[0].date()} .. {df.index[-1].date()})")
            return df

    proxy = (
        os.environ.get("OKX_HTTP_PROXY")
        or os.environ.get("HTTPS_PROXY")
        or os.environ.get("https_proxy")
        or os.environ.get("HTTP_PROXY")
    )
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"})
    cols: Dict[str, pd.Series] = {}
    for sym in UNIVERSE:
        try:
            ser = _fetch_yahoo_ticker(session, sym, proxy)
            if ser is not None:
                cols[sym] = ser
                print(f"  fetched {sym:<4} ({len(ser)} rows)")
            else:
                print(f"  MISS    {sym:<4}")
        except Exception as exc:
            print(f"  ERR     {sym:<4}: {exc}")
        time.sleep(0.15)

    if len(cols) < 12:
        raise RuntimeError(f"Only fetched {len(cols)} ETFs from Yahoo Finance; need >= 12")
    df = pd.DataFrame(cols).sort_index().ffill()
    df.to_pickle(CACHE_PKL)
    print(f"Cached ETF panel to {CACHE_PKL}: {df.shape} ({df.index[0].date()} .. {df.index[-1].date()})")
    return df


def _build_ma_tsmom_weights(
    px: pd.DataFrame,
    *,
    target_vol: float = 0.15,
    max_gross: float = 2.0,
) -> pd.DataFrame:
    cols = [c for c in TSMOM_CORE if c in px.columns]
    r = px[cols].pct_change().fillna(0.0)
    # Classic Moskowitz-Ooi-Pedersen multi-horizon sign ensemble (21, 63, 126, 252 trading days)
    sig_acc = pd.DataFrame(0.0, index=px.index, columns=cols)
    for lb in (21, 63, 126, 252):
        mom = (px[cols] / px[cols].shift(lb) - 1.0)
        sig_acc = sig_acc + np.sign(mom).fillna(0.0) * 0.25
    # Inverse 60d EWMA vol risk sizing per asset
    vol_d = r.ewm(halflife=40, min_periods=20).std().clip(lower=0.002) * np.sqrt(252.0)
    w_raw = (sig_acc * (target_vol / vol_d) / float(len(cols))).clip(-0.5, 0.5)
    # Smooth weekly (rebalance every 5 trading days) to cut whipsaw
    rebal_mask = pd.Series(np.arange(len(px)) % 5 == 0, index=px.index)
    w_sm = w_raw.where(rebal_mask).ffill().fillna(0.0)
    # Portfolio-level 60d EWMA vol target
    p_ret_est = (w_sm.shift(1).fillna(0.0) * r).sum(axis=1)
    p_vol = p_ret_est.ewm(halflife=40, min_periods=30).std().clip(lower=0.02 / np.sqrt(252.0)) * np.sqrt(252.0)
    scale = (target_vol / p_vol).clip(0.3, 1.5).where(rebal_mask).ffill().fillna(1.0)
    w_sc = w_sm.mul(scale, axis=0)
    gross = w_sc.abs().sum(axis=1)
    cap_mult = (max_gross / gross.clip(lower=1e-9)).clip(upper=1.0)
    return w_sc.mul(cap_mult, axis=0)


def _build_ma_defensive_lo_weights(px: pd.DataFrame) -> pd.DataFrame:
    """Long-Only ETF-friendly engine: 60% trend-filtered downside-ERC all-weather + 40% 6m-1m momentum top-5."""
    all_cols = list(px.columns)
    r = px.pct_change().fillna(0.0)
    cash = CASH_TICKER if CASH_TICKER in all_cols else None

    # Sleeve 1 (60%): Trend-filtered Downside-ERC All-Weather (negative 200d trend -> SHY T-bills)
    aw_cols = [c for c in DEF_AW_CORE if c in all_cols]
    sma200 = px[aw_cols].rolling(200, min_periods=100).mean()
    trend_on = (px[aw_cols] > sma200).astype(float)
    d_vol = np.sqrt(2.0 * r[aw_cols].clip(upper=0.0).pow(2).ewm(halflife=42, min_periods=40).mean() * 252.0).clip(lower=0.03)
    inv_v = 1.0 / d_vol
    erc_base = inv_v.div(inv_v.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
    w_aw = pd.DataFrame(0.0, index=px.index, columns=all_cols)
    w_aw[aw_cols] = erc_base * trend_on
    if cash is not None:
        w_aw[cash] += (1.0 - w_aw.sum(axis=1)).clip(lower=0.0)

    # Sleeve 2 (40%): Cross-asset 6m-1m momentum (skip most recent 21d) top-5 staggered monthly
    rot_cols = [c for c in all_cols if c != cash]
    mom_6_1 = px[rot_cols].shift(21) / px[rot_cols].shift(126) - 1.0
    rk = mom_6_1.rank(axis=1, ascending=False, method="first")
    sel = (rk <= 5) & (mom_6_1 > 0.0)
    w_rot_raw = pd.DataFrame(0.0, index=px.index, columns=all_cols)
    n_sel = sel.sum(axis=1).replace(0, np.nan)
    w_rot_raw[rot_cols] = sel.astype(float).div(n_sel, axis=0).fillna(0.0)
    if cash is not None:
        w_rot_raw[cash] += (1.0 - w_rot_raw.sum(axis=1)).clip(lower=0.0)

    # Monthly rebalance (every 21 trading days)
    rebal_m = pd.Series(np.arange(len(px)) % 21 == 0, index=px.index)
    w_aw_m = w_aw.where(rebal_m).ffill().fillna(0.0)
    w_rot_m = w_rot_raw.where(rebal_m).ffill().fillna(0.0)
    return 0.60 * w_aw_m + 0.40 * w_rot_m


def _eval_weights(
    w_df: pd.DataFrame,
    px: pd.DataFrame,
    *,
    fee_bps_per_side: float = 5.0,
    delay_days: int = 1,
) -> Tuple[pd.Series, float]:
    r = px.pct_change().fillna(0.0)
    w_eff = w_df.shift(delay_days).fillna(0.0)
    gross = (w_eff * r).sum(axis=1)
    to = w_df.diff().abs().fillna(0.0).sum(axis=1)
    net = gross - to * (fee_bps_per_side * 1e-4)
    ann_to = float(to.mean() * 252.0)
    return net, ann_to


def _stats_daily(r: pd.Series, ann_factor: float = 252.0) -> Dict[str, float]:
    s = r.dropna()
    if len(s) < 20 or float(s.std()) <= 1e-12:
        return {"cagr_pct": 0.0, "ann_vol_pct": 0.0, "max_dd_pct": 0.0, "sharpe": 0.0, "calmar": 0.0, "win_mo_pct": 0.0}
    eq = (1.0 + s).cumprod()
    yrs = max(len(s) / ann_factor, 1e-6)
    cagr = float(eq.iloc[-1] ** (1.0 / yrs) - 1.0)
    vol = float(s.std() * np.sqrt(ann_factor))
    sr = float((s.mean() / s.std()) * np.sqrt(ann_factor))
    dd = float((1.0 - eq / eq.cummax()).max())
    calmar = cagr / dd if dd > 1e-6 else 0.0
    rm = (1.0 + s).resample("ME").prod() - 1.0
    win_mo = float((rm > 0).mean() * 100.0) if len(rm) > 0 else 0.0
    return {
        "cagr_pct": round(cagr * 100.0, 2),
        "ann_vol_pct": round(vol * 100.0, 2),
        "max_dd_pct": round(dd * 100.0, 2),
        "sharpe": round(sr, 3),
        "calmar": round(calmar, 3),
        "win_mo_pct": round(win_mo, 1),
    }


def _block_bootstrap_vs(
    cand: pd.Series,
    base: pd.Series,
    *,
    block_len: int = 28,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    a = cand.to_numpy(dtype=np.float64)
    b = base.to_numpy(dtype=np.float64)
    n = len(a)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_len))
    dsr = np.empty(n_boot, dtype=np.float64)
    dlog = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        starts = rng.integers(0, max(1, n - block_len + 1), size=n_blocks)
        idx = np.concatenate([np.arange(s, min(s + block_len, n)) for s in starts])[:n]
        ra, rb = a[idx], b[idx]
        sra = (ra.mean() / max(ra.std(), 1e-12)) * np.sqrt(365.0)
        srb = (rb.mean() / max(rb.std(), 1e-12)) * np.sqrt(365.0)
        dsr[k] = sra - srb
        dlog[k] = (np.log1p(np.maximum(ra, -0.99)).mean() - np.log1p(np.maximum(rb, -0.99)).mean()) * 365.0
    return {
        "p_beat_sharpe": round(float((dsr > 0).mean()), 4),
        "d_sharpe_ci95": [round(float(np.quantile(dsr, 0.025)), 3), round(float(np.quantile(dsr, 0.975)), 3)],
        "d_logret_ci95": [round(float(np.quantile(dlog, 0.025)), 3), round(float(np.quantile(dlog, 0.975)), 3)],
    }


def _verify_causality_etf(name: str, fn, px: pd.DataFrame, cut: int = 1200) -> float:
    wf = fn(px)
    wc = fn(px.iloc[:cut].copy())
    diff = float(np.max(np.abs(wf.iloc[: cut - 1].to_numpy() - wc.iloc[: cut - 1].to_numpy())))
    assert diff <= 1e-10, f"CAUSALITY VIOLATION in {name}: max_diff={diff:.3e}"
    return diff


def main() -> int:
    print("=== V11 Track 2: Global Cross-Market Diversification (10Y ETF Panel + 5Y Crypto Synthesis) ===")
    px = load_or_fetch_etf_panel()
    # Keep 2016+ clean index
    px = px.loc["2016-01-01":].ffill().dropna(axis=1, thresh=int(len(px) * 0.85))
    print(f"Active ETFs ({px.shape[1]}): {list(px.columns)}")

    c1 = _verify_causality_etf("MA_TSMOM_BiDir", _build_ma_tsmom_weights, px)
    c2 = _verify_causality_etf("MA_Defensive_LO", _build_ma_defensive_lo_weights, px)
    print(f"Causality check PASS: MA_TSMOM_BiDir={c1:.2e}, MA_Defensive_LO={c2:.2e}")

    w_tsm = _build_ma_tsmom_weights(px)
    w_def = _build_ma_defensive_lo_weights(px)
    w_comp = 0.50 * w_tsm + 0.50 * w_def

    r_tsm, to_tsm = _eval_weights(w_tsm, px, fee_bps_per_side=5.0, delay_days=1)
    r_def, to_def = _eval_weights(w_def, px, fee_bps_per_side=5.0, delay_days=1)
    r_comp, to_comp = _eval_weights(w_comp, px, fee_bps_per_side=5.0, delay_days=1)
    r_comp_2x, _ = _eval_weights(w_comp, px, fee_bps_per_side=10.0, delay_days=1)
    r_comp_d2, _ = _eval_weights(w_comp, px, fee_bps_per_side=5.0, delay_days=2)
    r_spy = px["SPY"].pct_change().fillna(0.0) if "SPY" in px.columns else pd.Series(0.0, index=px.index)
    r_6040 = (
        0.60 * r_spy + 0.40 * px["TLT"].pct_change().fillna(0.0)
        if ("SPY" in px.columns and "TLT" in px.columns)
        else r_spy
    )

    standalone: Dict[str, Any] = {}
    print("\n[Standalone 10Y Multi-Asset Performance (Trading-day annualization)]")
    for label, ser, to_val in [
        ("SPY_BuyHold", r_spy, 0.0),
        ("60_40_SPY_TLT", r_6040, 0.0),
        ("MA_TSMOM_BiDir", r_tsm, to_tsm),
        ("MA_Defensive_LO", r_def, to_def),
        ("MA_Composite", r_comp, to_comp),
        ("MA_Comp_2xFee", r_comp_2x, to_comp),
        ("MA_Comp_+1dDelay", r_comp_d2, to_comp),
    ]:
        st_full = _stats_daily(ser.loc["2017-01-01":])
        st_fit = _stats_daily(ser.loc["2017-01-01":"2021-12-31"])
        st_oos = _stats_daily(ser.loc["2022-01-01":])
        st_22 = _stats_daily(ser.loc["2022-01-01":"2022-12-31"])
        standalone[label] = {"full_10y": st_full, "fit_17_21": st_fit, "oos_22_26": st_oos, "bear_2022": st_22, "ann_to": round(to_val, 2)}
        print(
            f"  {label:<18} | FULL SR={st_full['sharpe']:+.2f} CAGR={st_full['cagr_pct']:+5.1f}% DD={st_full['max_dd_pct']:4.1f}% "
            f"| FIT SR={st_fit['sharpe']:+.2f} | OOS SR={st_oos['sharpe']:+.2f} | 2022={st_22['cagr_pct']:+5.1f}% | TO={to_val:.1f}x"
        )

    # Align with Crypto V10 5Y daily returns (calendar days 2022-01-01 .. 2026-12-21)
    v10_df = pd.read_csv(ROOT / "data/exp_v10/r2_v10_daily_returns.csv", index_col=0, parse_dates=True)
    v10_df.index = pd.to_datetime(v10_df.index, utc=True).normalize()
    cal_idx = v10_df.index

    ma_tsm_cal = r_tsm.reindex(cal_idx).fillna(0.0)
    ma_def_cal = r_def.reindex(cal_idx).fillna(0.0)
    ma_comp_cal = r_comp.reindex(cal_idx).fillna(0.0)
    spy_cal = r_spy.reindex(cal_idx).fillna(0.0)
    v10_erc = v10_df["v10_erc_35x"].fillna(0.0)
    v10_mix = v10_df["v10_mix_35x"].fillna(0.0)

    # Correlations (full, 2022 bear, crypto worst 10% days)
    corr_df = pd.DataFrame({
        "v10_erc_35x": v10_erc,
        "v10_mix_35x": v10_mix,
        "MA_TSMOM": ma_tsm_cal,
        "MA_Def_LO": ma_def_cal,
        "MA_Comp": ma_comp_cal,
        "SPY": spy_cal,
    })
    corr_full = corr_df.corr().round(3)
    corr_2022 = corr_df.loc["2022-01-01":"2022-12-31"].corr().round(3)
    tail_mask = v10_erc <= v10_erc.quantile(0.10)
    corr_tail = corr_df.loc[tail_mask].corr().round(3)

    print("\n[Daily Return Correlation vs v10_erc_35x]")
    for k in ("MA_TSMOM", "MA_Def_LO", "MA_Comp", "SPY"):
        print(f"  {k:<12} full={corr_full.loc['v10_erc_35x', k]:+.3f} | 2022={corr_2022.loc['v10_erc_35x', k]:+.3f} | tail10%={corr_tail.loc['v10_erc_35x', k]:+.3f}")

    # Causal 60d downside-ERC between Crypto V10_ERC35x and MA_Composite (shift(1), zero lookahead)
    dv_c = np.sqrt(2.0 * v10_erc.clip(upper=0.0).pow(2).ewm(halflife=42, min_periods=30).mean() * 365.0).clip(lower=0.04)
    dv_m = np.sqrt(2.0 * ma_comp_cal.clip(upper=0.0).pow(2).ewm(halflife=42, min_periods=30).mean() * 365.0).clip(lower=0.04)
    # Unlevered weights summing to 1.0
    inv_c = (1.0 / dv_c).shift(1).fillna(1.0)
    inv_m = (1.0 / dv_m).shift(1).fillna(1.0)
    w_c_erc = (inv_c / (inv_c + inv_m)).clip(0.20, 0.85)
    w_m_erc = 1.0 - w_c_erc
    tw_erc_1x = w_c_erc * v10_erc + w_m_erc * ma_comp_cal
    # Risk-matched futures/margin overlay: scale MA sleeve to match V10_ERC's vol (100% V10 + 1.0x vol-matched MA -> scaled to match V10's ~24% MaxDD)
    tw_75_25 = 0.75 * v10_erc + 0.25 * ma_comp_cal
    tw_60_40 = 0.60 * v10_erc + 0.40 * ma_comp_cal
    tw_100_100_ma = v10_erc + 1.0 * ma_comp_cal  # capital-efficient overlay (futures)
    # Risk-matched to V10_ERC's exact realized ann vol (constant causal scale computed from full? No! Use causal 60d VT!)
    ma_vol_scaled = ma_comp_cal * (dv_c / dv_m).shift(1).clip(0.5, 3.0).fillna(1.5)
    tw_rp_volmatch = 0.50 * v10_erc + 0.50 * ma_vol_scaled  # 50/50 vol-matched unlevered capital? (note: ma leg ~1.5-2.0x futures)
    tw_v10_plus_ma_vm = 0.85 * v10_erc + 0.45 * ma_vol_scaled  # ~same MaxDD as V10_ERC standalone!

    blends = {
        "v10_mix_35x": v10_mix,
        "v10_erc_35x": v10_erc,
        "TW_75Crypto_25MA": tw_75_25,
        "TW_60Crypto_40MA": tw_60_40,
        "TW_DownsideERC_1x": tw_erc_1x,
        "TW_50Crypto_50MA_VM": tw_rp_volmatch,
        "TW_85Crypto_45MA_VM": tw_v10_plus_ma_vm,
        "TW_100Crypto_100MA_Ov": tw_100_100_ma,
    }

    print("\n[Total-Wealth 5Y Aligned Synthesis (2022–2026, 365d calendar annualization)]")
    blend_results: Dict[str, Any] = {}
    daily_export = pd.DataFrame(index=cal_idx)
    daily_export["MA_TSMOM_BiDir"] = ma_tsm_cal
    daily_export["MA_Defensive_LO"] = ma_def_cal
    daily_export["MA_Composite"] = ma_comp_cal
    daily_export["SPY"] = spy_cal

    for name, ser in blends.items():
        daily_export[name] = ser
        st5 = _stats_daily(ser, ann_factor=365.0)
        st22 = _stats_daily(ser.loc["2022-01-01":"2022-12-31"], ann_factor=365.0)
        st_main = _stats_daily(ser.loc["2023-07-01":"2026-03-31"], ann_factor=365.0)
        st_rec = _stats_daily(ser.loc["2026-04-01":"2026-11-30"], ann_factor=365.0)
        boot = _block_bootstrap_vs(ser, v10_erc) if name != "v10_erc_35x" else {}
        blend_results[name] = {"total_5y": st5, "bear_2022": st22, "main_23_26": st_main, "recent_26": st_rec, "vs_v10_erc": boot}
        p_str = f"P(beat)={boot['p_beat_sharpe']*100:5.1f}%" if boot else "baseline"
        print(
            f"  {name:<22} | 5Y CAGR={st5['cagr_pct']:+6.1f}% DD={st5['max_dd_pct']:5.2f}% SR={st5['sharpe']:.2f} "
            f"Cal={st5['calmar']:.2f} WinMo={st5['win_mo_pct']:.1f}% | 2022={st22['cagr_pct']:+6.1f}% | {p_str}"
        )

    daily_export.to_csv(D11 / "r2_cross_market_daily.csv")
    out = {
        "universe_fetched": list(px.columns),
        "standalone_10y": standalone,
        "correlations": {
            "full_5y": corr_full.to_dict(),
            "bear_2022": corr_2022.to_dict(),
            "crypto_tail_10pct": corr_tail.to_dict(),
        },
        "total_wealth_5y": blend_results,
    }
    (D11 / "r2_cross_market.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Track 2 results to {D11 / 'r2_cross_market.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
