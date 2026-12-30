"""Causal Global Multi-Asset Engine & Total-Wealth Orchestrator (V12 Track 1).

Implements:
- ``MultiAssetEngine``: computes strictly causal daily target weights across the
  20-ETF global universe for:
  - ``MA_Composite`` (V11 baseline: 50% TSMOM + 50% Defensive LO)
  - ``MA_V12_CorrRegime`` (Defensive LO with causal 60d SPY-TLT correlation switch:
    when corr(SPY, TLT) > 0.20, rotates TLT weight into SHY/GLD/UUP/DBC)
  - ``MA_V12_Composite`` (50% TSMOM + 50% CorrRegime Defensive LO)
- ``TotalWealthOrchestrator``: combines OKX crypto equity with external ETF holdings
  and latest prices to compute combined NAV, allocation drift, exact buy/sell share
  rebalance orders (with deadband), and a compact Telegram HTML summary card.
"""

from __future__ import annotations

import html
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

DEFAULT_MULTI_ASSET_UNIVERSE: Dict[str, str] = {
    "SPY": "equity", "QQQ": "equity", "IWM": "equity", "EFA": "equity", "EEM": "equity",
    "TLT": "bonds", "IEF": "bonds", "SHY": "cash",
    "GLD": "metals", "SLV": "metals", "USO": "commodities", "DBC": "commodities",
    "HYG": "credit", "LQD": "credit", "VNQ": "reit", "UUP": "fx",
    "XLE": "sector", "XLF": "sector", "XLK": "sector", "XLV": "sector",
}

TSMOM_CORE: Tuple[str, ...] = (
    "SPY", "QQQ", "EFA", "EEM", "TLT", "IEF", "GLD", "DBC", "HYG", "UUP", "VNQ", "SLV"
)
DEF_AW_CORE: Tuple[str, ...] = ("SPY", "QQQ", "EFA", "TLT", "IEF", "GLD", "DBC", "UUP")
CORR_SWITCH_SAFE_ASSETS: Tuple[str, ...] = ("SHY", "GLD", "UUP", "DBC")
CASH_TICKER = "SHY"


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=False)


class MultiAssetEngine:
    """Strictly causal daily ETF weight generator."""

    def __init__(
        self,
        *,
        mode: str = "MA_V12_Composite",
        target_vol: float = 0.15,
        max_gross: float = 2.0,
        corr_window: int = 60,
        corr_thresh: float = 0.20,
        rebal_every_days: int = 5,
    ) -> None:
        self.mode = mode
        self.target_vol = float(target_vol)
        self.max_gross = float(max_gross)
        self.corr_window = int(corr_window)
        self.corr_thresh = float(corr_thresh)
        self.rebal_every_days = max(1, int(rebal_every_days))

    def build_tsmom_weights(self, px: pd.DataFrame) -> pd.DataFrame:
        cols = [c for c in TSMOM_CORE if c in px.columns]
        if not cols:
            return pd.DataFrame(0.0, index=px.index, columns=px.columns)
        r = px[cols].pct_change().fillna(0.0)
        sig_acc = pd.DataFrame(0.0, index=px.index, columns=cols)
        for lb in (21, 63, 126, 252):
            mom = px[cols] / px[cols].shift(lb) - 1.0
            sig_acc = sig_acc + np.sign(mom).fillna(0.0) * 0.25
        vol_d = r.ewm(halflife=40, min_periods=20).std().clip(lower=0.002) * math.sqrt(252.0)
        w_raw = (sig_acc * (self.target_vol / vol_d) / float(len(cols))).clip(-0.5, 0.5)
        rebal_mask = pd.Series(np.arange(len(px)) % self.rebal_every_days == 0, index=px.index)
        w_sm = w_raw.where(rebal_mask).ffill().fillna(0.0)
        p_ret_est = (w_sm.shift(1).fillna(0.0) * r).sum(axis=1)
        p_vol = p_ret_est.ewm(halflife=40, min_periods=30).std().clip(lower=0.02 / math.sqrt(252.0)) * math.sqrt(252.0)
        scale = (self.target_vol / p_vol).clip(0.3, 1.5).where(rebal_mask).ffill().fillna(1.0)
        w_sc = w_sm.mul(scale, axis=0)
        gross = w_sc.abs().sum(axis=1)
        cap_mult = (self.max_gross / gross.clip(lower=1e-9)).clip(upper=1.0)
        out = pd.DataFrame(0.0, index=px.index, columns=px.columns)
        out[cols] = w_sc.mul(cap_mult, axis=0)
        return out

    def build_defensive_lo_weights(
        self,
        px: pd.DataFrame,
        *,
        use_corr_regime: bool = False,
    ) -> pd.DataFrame:
        all_cols = list(px.columns)
        r = px.pct_change().fillna(0.0)
        cash = CASH_TICKER if CASH_TICKER in all_cols else None

        aw_cols = [c for c in DEF_AW_CORE if c in all_cols]
        w_aw = pd.DataFrame(0.0, index=px.index, columns=all_cols)
        if aw_cols:
            sma200 = px[aw_cols].rolling(200, min_periods=100).mean()
            trend_on = (px[aw_cols] > sma200).astype(float)
            d_vol = np.sqrt(
                2.0 * r[aw_cols].clip(upper=0.0).pow(2).ewm(halflife=42, min_periods=40).mean() * 252.0
            ).clip(lower=0.03)
            inv_v = 1.0 / d_vol
            erc_base = inv_v.div(inv_v.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
            w_aw_core = erc_base * trend_on

            if use_corr_regime and "SPY" in all_cols and "TLT" in all_cols:
                corr_sb = r["SPY"].rolling(self.corr_window, min_periods=max(20, self.corr_window // 2)).corr(r["TLT"])
                stress = (corr_sb > self.corr_thresh).fillna(False)
                tlt_w = w_aw_core["TLT"].where(stress, 0.0)
                w_aw_core.loc[stress, "TLT"] = 0.0
                safe_cols = [c for c in CORR_SWITCH_SAFE_ASSETS if c in all_cols]
                if safe_cols:
                    share = tlt_w / float(len(safe_cols))
                    for sc in safe_cols:
                        if sc in w_aw_core.columns:
                            w_aw_core[sc] = w_aw_core[sc] + share
                        else:
                            w_aw[sc] = w_aw[sc] + share

            w_aw[aw_cols] = w_aw[aw_cols] + w_aw_core
            if cash is not None:
                w_aw[cash] = w_aw[cash] + (1.0 - w_aw.sum(axis=1)).clip(lower=0.0)

        # Sleeve 2 (40%): 6m-1m relative momentum top-5 (long-only)
        mom_cols = [c for c in all_cols if c != cash]
        w_mom = pd.DataFrame(0.0, index=px.index, columns=all_cols)
        if mom_cols:
            mom_126_21 = px[mom_cols].shift(21) / px[mom_cols].shift(126) - 1.0
            vol_60 = r[mom_cols].rolling(60, min_periods=30).std().clip(lower=0.003) * math.sqrt(252.0)
            top_k = min(5, len(mom_cols))
            # Assign equal-risk-ish top-k weights causally
            vals = mom_126_21.to_numpy(dtype=np.float64)
            vols = vol_60.to_numpy(dtype=np.float64)
            out_arr = np.zeros_like(vals)
            for i in range(len(px)):
                row = vals[i]
                valid = np.isfinite(row) & (row > 0.0)
                if not np.any(valid):
                    continue
                valid_idx = np.where(valid)[0]
                order = valid_idx[np.argsort(row[valid_idx])[::-1][:top_k]]
                inv = 1.0 / np.maximum(vols[i, order], 0.03)
                inv_sum = float(np.sum(inv))
                if inv_sum > 0:
                    out_arr[i, order] = inv / inv_sum
            w_mom[mom_cols] = out_arr
            if cash is not None:
                w_mom[cash] = (1.0 - w_mom.sum(axis=1)).clip(lower=0.0)

        w_raw = 0.60 * w_aw + 0.40 * w_mom
        rebal_mask = pd.Series(np.arange(len(px)) % self.rebal_every_days == 0, index=px.index)
        w_sm = w_raw.where(rebal_mask).ffill().fillna(0.0)
        if cash is not None:
            zero_rows = w_sm.sum(axis=1) <= 1e-9
            w_sm.loc[zero_rows, cash] = 1.0
        return w_sm

    def compute_weights(self, px: pd.DataFrame, mode: Optional[str] = None) -> pd.DataFrame:
        m = mode or self.mode
        if m == "MA_TSMOM_BiDir":
            return self.build_tsmom_weights(px)
        if m == "MA_Defensive_LO":
            return self.build_defensive_lo_weights(px, use_corr_regime=False)
        if m == "MA_V12_CorrRegime":
            return self.build_defensive_lo_weights(px, use_corr_regime=True)
        if m == "MA_Composite":
            return 0.5 * self.build_tsmom_weights(px) + 0.5 * self.build_defensive_lo_weights(px, use_corr_regime=False)
        if m == "MA_V12_Composite":
            return 0.5 * self.build_tsmom_weights(px) + 0.5 * self.build_defensive_lo_weights(px, use_corr_regime=True)
        raise ValueError(f"Unknown MultiAssetEngine mode: {m}")

    def compute_latest_weights(self, px: pd.DataFrame, mode: Optional[str] = None) -> Dict[str, float]:
        w_df = self.compute_weights(px, mode=mode)
        if w_df.empty:
            return {}
        last = w_df.iloc[-1]
        return {str(k): round(float(v), 6) for k, v in last.items() if abs(float(v)) >= 1e-6}


class TotalWealthOrchestrator:
    """Combines OKX crypto equity + external ETF portfolio into a unified wealth plan."""

    def __init__(
        self,
        *,
        target_crypto_weight: float = 0.75,
        target_ma_weight: float = 0.25,
        min_trade_usd: float = 100.0,
        allow_fractional: bool = False,
    ) -> None:
        self.target_crypto_weight = float(target_crypto_weight)
        self.target_ma_weight = float(target_ma_weight)
        self.min_trade_usd = float(min_trade_usd)
        self.allow_fractional = bool(allow_fractional)

    def build_plan(
        self,
        *,
        okx_equity_usd: float,
        etf_holdings: Dict[str, float],
        latest_prices: Dict[str, float],
        target_ma_weights: Dict[str, float],
        cash_usd: float = 0.0,
    ) -> Dict[str, Any]:
        okx_eq = max(0.0, float(okx_equity_usd))
        ext_cash = max(0.0, float(cash_usd))

        holding_values: Dict[str, float] = {}
        for sym, shares in (etf_holdings or {}).items():
            px = float(latest_prices.get(sym, 0.0) or 0.0)
            if px > 0 and shares:
                holding_values[sym] = float(shares) * px

        etf_nav = sum(holding_values.values()) + ext_cash
        total_nav = okx_eq + etf_nav

        cur_crypto_w = okx_eq / total_nav if total_nav > 0 else 0.0
        cur_ma_w = etf_nav / total_nav if total_nav > 0 else 0.0

        target_crypto_usd = total_nav * self.target_crypto_weight
        target_ma_usd = total_nav * self.target_ma_weight
        crypto_delta_usd = target_crypto_usd - okx_eq

        orders: List[Dict[str, Any]] = []
        all_syms = sorted(set(holding_values.keys()) | set(target_ma_weights.keys()))
        for sym in all_syms:
            px = float(latest_prices.get(sym, 0.0) or 0.0)
            if px <= 0:
                continue
            cur_val = holding_values.get(sym, 0.0)
            tgt_val = target_ma_usd * float(target_ma_weights.get(sym, 0.0))
            delta_usd = tgt_val - cur_val
            if abs(delta_usd) < self.min_trade_usd:
                continue
            raw_shares = delta_usd / px
            shares = round(raw_shares, 4) if self.allow_fractional else int(math.trunc(raw_shares))
            if shares == 0:
                continue
            orders.append(
                {
                    "symbol": sym,
                    "side": "BUY" if shares > 0 else "SELL",
                    "shares": abs(shares),
                    "price": round(px, 4),
                    "notional_usd": round(abs(shares) * px, 2),
                    "current_usd": round(cur_val, 2),
                    "target_usd": round(tgt_val, 2),
                }
            )
        orders.sort(key=lambda x: x["notional_usd"], reverse=True)

        return {
            "total_nav_usd": round(total_nav, 2),
            "okx_equity_usd": round(okx_eq, 2),
            "etf_nav_usd": round(etf_nav, 2),
            "cash_usd": round(ext_cash, 2),
            "current_weights": {
                "crypto": round(cur_crypto_w, 4),
                "multi_asset": round(cur_ma_w, 4),
            },
            "target_weights": {
                "crypto": round(self.target_crypto_weight, 4),
                "multi_asset": round(self.target_ma_weight, 4),
            },
            "drift": {
                "crypto": round(cur_crypto_w - self.target_crypto_weight, 4),
                "multi_asset": round(cur_ma_w - self.target_ma_weight, 4),
            },
            "crypto_transfer_usd": round(crypto_delta_usd, 2),
            "etf_orders": orders,
        }

    @staticmethod
    def format_telegram_html(plan: Dict[str, Any]) -> str:
        cw = plan["current_weights"]
        tw = plan["target_weights"]
        dr = plan["drift"]
        lines = [
            "<b>🌐 Total-Wealth Snapshot (V12)</b>",
            f"总净值: <b>${plan['total_nav_usd']:,.2f}</b>",
            f"OKX 加密: ${plan['okx_equity_usd']:,.2f} ({cw['crypto']*100:.1f}% / 目标 {tw['crypto']*100:.1f}%, 偏离 {dr['crypto']*100:+.1f}%)",
            f"多资产 ETF: ${plan['etf_nav_usd']:,.2f} ({cw['multi_asset']*100:.1f}% / 目标 {tw['multi_asset']*100:.1f}%, 偏离 {dr['multi_asset']*100:+.1f}%)",
        ]
        if abs(plan["crypto_transfer_usd"]) >= 100.0:
            action = "转入 OKX" if plan["crypto_transfer_usd"] > 0 else "转出 OKX"
            lines.append(f"跨账户调拨建议: <b>{action} ${abs(plan['crypto_transfer_usd']):,.2f}</b>")
        orders = plan.get("etf_orders") or []
        if orders:
            lines.append("\n<b>ETF 再平衡订单</b>")
            lines.append("<pre>")
            lines.append(f"{'SYM':<5} {'SIDE':<4} {'SH':>6} {'USD':>9}")
            for o in orders[:10]:
                lines.append(
                    f"{_esc(o['symbol']):<5} {_esc(o['side']):<4} {o['shares']:>6} ${o['notional_usd']:>8,.0f}"
                )
            lines.append("</pre>")
        else:
            lines.append("\nETF 仓位在阈值内，无需调仓。")
        return "\n".join(lines)
