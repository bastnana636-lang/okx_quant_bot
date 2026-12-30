"""Track 1 (V12): Cross-Market Multi-Asset Enhancements & Realistic Portable Alpha Audit.

Strictly local research script. Uses:
- data/exp_v11/global_etf_daily.pkl (20 ETFs, 2016-2026)
- data/exp_v10/r2_v10_daily_returns.csv (V10 crypto sleeve daily returns, 2022-2026)

Saves:
- data/exp_v12/track1_results.json
- scripts/exp_v12/track1_multi_asset.png
- logs runs to data/exp_v12/registry.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nabot.portfolio.multi_asset import MultiAssetEngine
from nabot.research.factor_lab import (
    ExperimentRegistry,
    assert_causal_truncation,
    block_bootstrap_compare,
    compute_perf_metrics,
)

D12 = ROOT / "data/exp_v12"
D12.mkdir(parents=True, exist_ok=True)
OUT_JSON = D12 / "track1_results.json"
OUT_PNG = ROOT / "scripts/exp_v12/track1_multi_asset.png"


def _bt_weights(
    px: pd.DataFrame,
    w: pd.DataFrame,
    *,
    fee_bps: float = 4.0,
    delay_days: int = 1,
    cash_yield_series: pd.Series | None = None,
) -> Tuple[pd.Series, float]:
    r = px.pct_change().fillna(0.0)
    w_exec = w.shift(delay_days).fillna(0.0)
    gross_ret = (w_exec * r).sum(axis=1)
    turnover = w_exec.diff().abs().sum(axis=1).fillna(0.0)
    cost = turnover * (fee_bps / 10000.0)
    net = gross_ret - cost
    if cash_yield_series is not None:
        # Credit uninvested collateral cash with SHY daily return (realistic T-bill collateral)
        uninvested = (1.0 - w_exec.abs().sum(axis=1).clip(upper=1.0)).clip(lower=0.0)
        net = net + uninvested * cash_yield_series.reindex(net.index).fillna(0.0)
    ann_to = float(turnover.mean() * 252.0)
    return net, ann_to


def _summary_row(name: str, ret: pd.Series, ppy: float = 252.0, ann_to: float | None = None) -> Dict[str, Any]:
    m = compute_perf_metrics(ret, periods_per_year=ppy)
    if ann_to is not None:
        m["ann_turnover"] = round(ann_to, 2)
    m["name"] = name
    return m


def main() -> None:
    etf_pkl = ROOT / "data/exp_v11/global_etf_daily.pkl"
    v10_csv = ROOT / "data/exp_v10/r2_v10_daily_returns.csv"
    px = pd.read_pickle(etf_pkl).sort_index().ffill()
    v10 = pd.read_csv(v10_csv, index_col=0, parse_dates=True).sort_index()
    v10.index = pd.to_datetime(v10.index, utc=True).normalize()

    # Use data starting 2017-01-01 after warmup
    shy_ret = px["SHY"].pct_change().fillna(0.0) if "SHY" in px.columns else pd.Series(0.0, index=px.index)
    engine = MultiAssetEngine()

    # Strict causality audit via truncation
    cut = int(len(px) * 0.7)
    causal_checks: Dict[str, float] = {}
    for m_name in ("MA_TSMOM_BiDir", "MA_Defensive_LO", "MA_V12_CorrRegime", "MA_Composite", "MA_V12_Composite"):
        diff = assert_causal_truncation(lambda d, mm=m_name: engine.compute_weights(d, mode=mm), px, cut_idx=cut, atol=1e-10)
        causal_checks[m_name] = diff
        print(f"[CAUSAL PASS] {m_name}: max_diff={diff:.2e}")

    # Standalone 10Y (2017-2026) evaluation
    w_tsmom = engine.compute_weights(px, mode="MA_TSMOM_BiDir")
    w_def_v11 = engine.compute_weights(px, mode="MA_Defensive_LO")
    w_def_v12 = engine.compute_weights(px, mode="MA_V12_CorrRegime")
    w_comp_v11 = 0.5 * w_tsmom + 0.5 * w_def_v11
    w_comp_v12 = 0.5 * w_tsmom + 0.5 * w_def_v12

    r_tsmom, to_tsmom = _bt_weights(px, w_tsmom, fee_bps=4.0, delay_days=1)
    r_tsmom_yf, _ = _bt_weights(px, w_tsmom, fee_bps=4.0, delay_days=1, cash_yield_series=shy_ret)
    r_def_v11, to_def11 = _bt_weights(px, w_def_v11, fee_bps=4.0, delay_days=1)
    r_def_v12, to_def12 = _bt_weights(px, w_def_v12, fee_bps=4.0, delay_days=1)
    r_comp_v11, to_c11 = _bt_weights(px, w_comp_v11, fee_bps=4.0, delay_days=1)
    r_comp_v12, to_c12 = _bt_weights(px, w_comp_v12, fee_bps=4.0, delay_days=1)
    r_comp_v12_yf = 0.5 * r_tsmom_yf + 0.5 * r_def_v12
    r_comp_v12_2xfee, _ = _bt_weights(px, w_comp_v12, fee_bps=8.0, delay_days=1)
    r_comp_v12_d2, _ = _bt_weights(px, w_comp_v12, fee_bps=4.0, delay_days=2)
    r_spy = px["SPY"].pct_change().fillna(0.0)

    def _sl(s: pd.Series, start: str = "2017-01-01", end: str | None = None) -> pd.Series:
        out = s[s.index >= pd.Timestamp(start, tz="UTC")]
        if end:
            out = out[out.index <= pd.Timestamp(end, tz="UTC")]
        return out

    standalone_10y: Dict[str, Any] = {}
    for label, ser, to_val in [
        ("SPY_BuyHold", r_spy, 0.0),
        ("MA_TSMOM_BiDir", r_tsmom, to_tsmom),
        ("MA_TSMOM_YieldFloor", r_tsmom_yf, to_tsmom),
        ("MA_Defensive_LO_V11", r_def_v11, to_def11),
        ("MA_V12_CorrRegime", r_def_v12, to_def12),
        ("MA_Composite_V11", r_comp_v11, to_c11),
        ("MA_V12_Composite", r_comp_v12, to_c12),
        ("MA_V12_Comp_YieldFloor", r_comp_v12_yf, to_c12),
        ("MA_V12_Comp_2xFee", r_comp_v12_2xfee, to_c12),
        ("MA_V12_Comp_+1dDelay", r_comp_v12_d2, to_c12),
    ]:
        full = _summary_row(label, _sl(ser, "2017-01-01"), ppy=252.0, ann_to=to_val)
        fit = compute_perf_metrics(_sl(ser, "2017-01-01", "2021-12-31"), periods_per_year=252.0)
        oos = compute_perf_metrics(_sl(ser, "2022-01-01"), periods_per_year=252.0)
        full["fit_17_21_sr"] = fit["sharpe"]
        full["oos_22_26_sr"] = oos["sharpe"]
        standalone_10y[label] = full

    # Align to crypto calendar days (2022-2026)
    idx = v10.index
    base_erc = v10["v10_erc_35x"].reindex(idx).fillna(0.0)
    base_mix = v10["v10_mix_35x"].reindex(idx).fillna(0.0)
    ma11_d = r_comp_v11.reindex(idx).fillna(0.0)
    ma12_d = r_comp_v12.reindex(idx).fillna(0.0)
    ma12_yf_d = r_comp_v12_yf.reindex(idx).fillna(0.0)
    shy_d = shy_ret.reindex(idx).fillna(0.0)
    # Realistic margin financing cost on leveraged overlay notional: SHY + 50bp/yr spread
    fin_daily = shy_d.clip(lower=0.0) + (0.0050 / 365.0)

    # Correlations
    tail_mask = base_erc <= base_erc.quantile(0.10)
    bear_2022 = idx.year == 2022
    correlations = {
        "v10_erc_vs_ma11": {
            "full_5y": round(float(base_erc.corr(ma11_d)), 4),
            "bear_2022": round(float(base_erc[bear_2022].corr(ma11_d[bear_2022])), 4),
            "crypto_worst_10pct": round(float(base_erc[tail_mask].corr(ma11_d[tail_mask])), 4),
        },
        "v10_erc_vs_ma12_yf": {
            "full_5y": round(float(base_erc.corr(ma12_yf_d)), 4),
            "bear_2022": round(float(base_erc[bear_2022].corr(ma12_yf_d[bear_2022])), 4),
            "crypto_worst_10pct": round(float(base_erc[tail_mask].corr(ma12_yf_d[tail_mask])), 4),
        },
    }

    # Causal 60d downside-ERC weight between crypto & MA_V12
    dv_c = np.sqrt(2.0 * base_erc.clip(upper=0.0).pow(2).ewm(halflife=42, min_periods=20).mean()).clip(lower=0.001)
    dv_m = np.sqrt(2.0 * ma12_yf_d.clip(upper=0.0).pow(2).ewm(halflife=42, min_periods=20).mean()).clip(lower=0.001)
    wc_raw = (1.0 / dv_c) / ((1.0 / dv_c) + (1.0 / dv_m))
    wc_erc = wc_raw.shift(1).fillna(0.5)

    # Total-Wealth blends (including realistic financing cost on Portable Alpha overlays!)
    blends: Dict[str, pd.Series] = {
        "v10_mix_35x": base_mix,
        "v10_erc_35x": base_erc,
        "TW_75Crypto_25MA_V11": 0.75 * base_erc + 0.25 * ma11_d,
        "TW_75Crypto_25MA_V12": 0.75 * base_erc + 0.25 * ma12_yf_d,
        "TW_60Crypto_40MA_V12": 0.60 * base_erc + 0.40 * ma12_yf_d,
        "TW_DownsideERC_V12": wc_erc * base_erc + (1.0 - wc_erc) * ma12_yf_d,
        "TW_85Crypto_45MA_V12_Raw": 0.85 * base_erc + 0.45 * ma12_yf_d,
        "TW_85Crypto_45MA_V12_Fin": 0.85 * base_erc + 0.45 * ma12_yf_d - 0.30 * fin_daily,
        "TW_100Crypto_100MA_V11_Raw": base_erc + 1.00 * ma11_d,
        "TW_100Crypto_100MA_V11_Fin": base_erc + 1.00 * ma11_d - 1.00 * fin_daily,
        "TW_100Crypto_100MA_V12_Fin": base_erc + 1.00 * ma12_yf_d - 1.00 * fin_daily,
        "TW_100Crypto_50MA_V12_Fin": base_erc + 0.50 * ma12_yf_d - 0.50 * fin_daily,
    }

    total_wealth: Dict[str, Any] = {}
    registry = ExperimentRegistry()
    for name, ser in blends.items():
        m = _summary_row(name, ser, ppy=365.0)
        if name != "v10_erc_35x":
            bs = block_bootstrap_compare(ser, base_erc, block_size=28, n_boot=5000, seed=42, periods_per_year=365.0)
            m["p_beat_v10_erc"] = bs["p_beat_sharpe"]
            m["delta_sr_ci95"] = bs["delta_sr_ci95"]
            m["p_beat_calmar"] = bs["p_beat_calmar"]
        else:
            m["p_beat_v10_erc"] = None
            m["delta_sr_ci95"] = None
            m["p_beat_calmar"] = None
        total_wealth[name] = m
        registry.log(
            name=name,
            track="track1_multi_asset",
            metrics=m,
            causal_max_diff=causal_checks.get("MA_V12_Composite", 0.0),
        )

    out = {
        "causal_checks": causal_checks,
        "standalone_10y": standalone_10y,
        "correlations": correlations,
        "total_wealth_5y": total_wealth,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # Plot comparison chart
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), gridspec_kw={"height_ratios": [2.2, 1]})
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(True, color="#334155", alpha=0.4)

    plot_series = [
        ("v10_erc_35x", "#94a3b8", "--"),
        ("TW_75Crypto_25MA_V12", "#38bdf8", "-"),
        ("TW_100Crypto_100MA_V12_Fin", "#22c55e", "-"),
        ("TW_100Crypto_50MA_V12_Fin", "#f59e0b", "-"),
    ]
    for label, col, ls in plot_series:
        s = blends[label]
        eq = (1.0 + s).cumprod()
        axes[0].plot(eq.index, eq.values, label=f"{label} (SR={total_wealth[label]['sharpe']:.2f}, DD={total_wealth[label]['max_dd']*100:.1f}%)", color=col, linestyle=ls, linewidth=1.6)
        dd = (eq / eq.cummax() - 1.0) * 100.0
        axes[1].plot(dd.index, dd.values, label=label, color=col, linestyle=ls, linewidth=1.2)

    axes[0].set_yscale("log")
    axes[0].set_title("V12 Track 1: Total-Wealth Blends (incl. SHY+50bp Margin Financing)", color="#f8fafc", fontsize=12)
    axes[0].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)
    axes[1].set_ylabel("Drawdown (%)", color="#cbd5e1")
    axes[1].set_title("Drawdown Comparison", color="#f8fafc", fontsize=10)
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)

    print("\n=== STANDALONE 10Y (2017-2026) ===")
    for k, v in standalone_10y.items():
        r22 = "n/a" if v["ret_2022"] is None else f"{v['ret_2022']*100:+.1f}%"
        print(f"{k:<24} SR={v['sharpe']:+.2f} FIT={v['fit_17_21_sr']:+.2f} OOS={v['oos_22_26_sr']:+.2f} CAGR={v['cagr']*100:+.1f}% DD={v['max_dd']*100:.1f}% 2022={r22}")

    print("\n=== CORRELATIONS ===")
    print(json.dumps(correlations, indent=2))

    print("\n=== TOTAL WEALTH 5Y (2022-2026) ===")
    for k, v in total_wealth.items():
        pb = "--" if v["p_beat_v10_erc"] is None else f"{v['p_beat_v10_erc']*100:.1f}%"
        r22 = "n/a" if v["ret_2022"] is None else f"{v['ret_2022']*100:+.1f}%"
        print(f"{k:<28} SR={v['sharpe']:.2f} CAGR={v['cagr']*100:+.1f}% DD={v['max_dd']*100:.1f}% Cal={v['calmar']:.2f} 2022={r22} P(beat)={pb}")


if __name__ == "__main__":
    main()
