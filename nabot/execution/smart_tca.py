"""Adaptive Execution Advisor & Square-Root Capacity Model (V12 Track 3).

Pure, deterministic helpers designed to consume live ``BookTicker`` / depth
snapshots and historical 1H USD volume to:
1. Recommend order placement strategy (``maker_improve``, ``maker_bbo``,
   ``twap``, or ``market``) using Order Book Imbalance (OBI), spread bps,
   relative order size, and urgency.
2. Estimate slippage and annual impact drag across AUM tiers using a
   conservative square-root market-impact model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class ExecutionAdvice:
    mode: str  # "maker_improve" | "maker_bbo" | "twap" | "market"
    improve_ticks: int
    timeout_s: int
    slices: int
    spread_bps: float
    obi: float
    reason: str


class AdaptiveExecutionAdvisor:
    """Recommends execution style from live top-of-book state and urgency."""

    def __init__(
        self,
        *,
        improve_min_spread_bps: float = 4.0,
        wide_spread_bps: float = 18.0,
        base_timeout_s: int = 12,
        adverse_obi_thresh: float = 0.55,
        twap_notional_pct_depth: float = 0.35,
        twap_min_notional_usd: float = 2500.0,
    ) -> None:
        self.improve_min_spread_bps = float(improve_min_spread_bps)
        self.wide_spread_bps = float(wide_spread_bps)
        self.base_timeout_s = int(base_timeout_s)
        self.adverse_obi_thresh = float(adverse_obi_thresh)
        self.twap_notional_pct_depth = float(twap_notional_pct_depth)
        self.twap_min_notional_usd = float(twap_min_notional_usd)

    @staticmethod
    def compute_obi(bid_qty: float, ask_qty: float) -> float:
        b = max(0.0, float(bid_qty))
        a = max(0.0, float(ask_qty))
        denom = b + a
        if denom <= 1e-12:
            return 0.0
        return (b - a) / denom

    @staticmethod
    def compute_spread_bps(bid_px: float, ask_px: float) -> float:
        if bid_px <= 0 or ask_px <= 0 or ask_px < bid_px:
            return 0.0
        mid = 0.5 * (bid_px + ask_px)
        return ((ask_px - bid_px) / mid) * 10000.0

    def advise(
        self,
        *,
        side: str,
        notional_usd: float,
        bid_px: float,
        ask_px: float,
        bid_qty: float = 1.0,
        ask_qty: float = 1.0,
        top_depth_usd: Optional[float] = None,
        urgency: str = "normal",  # "low" | "normal" | "high" | "stop_loss"
    ) -> ExecutionAdvice:
        s = side.upper()
        spread_bps = self.compute_spread_bps(bid_px, ask_px)
        obi = self.compute_obi(bid_qty, ask_qty)
        # Signed OBI: positive favors our side filling passively or moving with us
        # If BUY and bid_qty >> ask_qty (obi > 0), price tends to drift UP (adverse for passive buy)
        adverse_obi = obi if s == "BUY" else -obi

        if urgency == "stop_loss":
            return ExecutionAdvice(
                mode="market",
                improve_ticks=0,
                timeout_s=0,
                slices=1,
                spread_bps=round(spread_bps, 2),
                obi=round(obi, 3),
                reason="hard_stop_loss",
            )

        if (
            top_depth_usd is not None
            and top_depth_usd > 0
            and notional_usd >= self.twap_min_notional_usd
            and notional_usd >= self.twap_notional_pct_depth * top_depth_usd
        ):
            slices = max(2, min(10, int(math.ceil(notional_usd / max(top_depth_usd * 0.25, 1.0)))))
            return ExecutionAdvice(
                mode="twap",
                improve_ticks=1 if spread_bps >= self.improve_min_spread_bps else 0,
                timeout_s=max(self.base_timeout_s, 15),
                slices=slices,
                spread_bps=round(spread_bps, 2),
                obi=round(obi, 3),
                reason=f"large_order_vs_depth({notional_usd:.0f}/{top_depth_usd:.0f})",
            )

        if urgency == "high":
            if spread_bps <= 6.0 and adverse_obi >= self.adverse_obi_thresh:
                return ExecutionAdvice(
                    mode="market",
                    improve_ticks=0,
                    timeout_s=0,
                    slices=1,
                    spread_bps=round(spread_bps, 2),
                    obi=round(obi, 3),
                    reason="high_urgency_adverse_obi_tight_spread",
                )
            return ExecutionAdvice(
                mode="maker_improve" if spread_bps >= self.improve_min_spread_bps else "maker_bbo",
                improve_ticks=1 if spread_bps >= self.improve_min_spread_bps else 0,
                timeout_s=max(4, self.base_timeout_s // 2),
                slices=1,
                spread_bps=round(spread_bps, 2),
                obi=round(obi, 3),
                reason="high_urgency_fast_maker",
            )

        if spread_bps >= self.improve_min_spread_bps:
            timeout = self.base_timeout_s + (6 if spread_bps >= self.wide_spread_bps else 0)
            if adverse_obi >= self.adverse_obi_thresh:
                timeout = max(5, timeout // 2)
            return ExecutionAdvice(
                mode="maker_improve",
                improve_ticks=1,
                timeout_s=timeout,
                slices=1,
                spread_bps=round(spread_bps, 2),
                obi=round(obi, 3),
                reason="wide_spread_passive_improve",
            )

        return ExecutionAdvice(
            mode="maker_bbo",
            improve_ticks=0,
            timeout_s=max(6, self.base_timeout_s - (4 if adverse_obi >= self.adverse_obi_thresh else 0)),
            slices=1,
            spread_bps=round(spread_bps, 2),
            obi=round(obi, 3),
            reason="tight_spread_join_bbo",
        )


class CapacityModel:
    """Square-root market impact estimator for crypto perp rebalancing."""

    def __init__(
        self,
        *,
        impact_coeff_k: float = 0.25,
        default_daily_vol_pct: float = 0.045,
        half_spread_bps: float = 1.5,
    ) -> None:
        self.impact_coeff_k = float(impact_coeff_k)
        self.default_daily_vol_pct = float(default_daily_vol_pct)
        self.half_spread_bps = float(half_spread_bps)

    def estimate_order_slippage_bps(
        self,
        *,
        order_notional_usd: float,
        adv_usd: float,
        daily_vol_pct: Optional[float] = None,
    ) -> float:
        """Square-root impact: half_spread + k * sigma_d * sqrt(Q / ADV) in bps."""
        if order_notional_usd <= 0:
            return 0.0
        adv = max(float(adv_usd), 1.0)
        sigma = float(daily_vol_pct if daily_vol_pct is not None else self.default_daily_vol_pct)
        participation = max(0.0, float(order_notional_usd) / adv)
        impact_bps = self.impact_coeff_k * sigma * math.sqrt(participation) * 10000.0
        return round(self.half_spread_bps + impact_bps, 3)

    def evaluate_aum_tiers(
        self,
        *,
        adv_by_symbol: Dict[str, float],
        aum_tiers_usd: List[float],
        xsec_gross_lev: float = 1.30,
        daily_turnover_mult: float = 0.35,
    ) -> List[Dict[str, Any]]:
        """Simulate weighted slippage & annual impact drag across AUM tiers."""
        n = max(1, len(adv_by_symbol))
        rows: List[Dict[str, Any]] = []
        for aum in aum_tiers_usd:
            daily_trade_total = aum * xsec_gross_lev * daily_turnover_mult
            per_coin_order = daily_trade_total / n
            slips: List[tuple[str, float]] = []
            for sym, adv in adv_by_symbol.items():
                sl = self.estimate_order_slippage_bps(order_notional_usd=per_coin_order, adv_usd=adv)
                slips.append((sym, sl))
            slips.sort(key=lambda x: x[1], reverse=True)
            avg_slip = sum(s for _, s in slips) / len(slips) if slips else 0.0
            ann_to = xsec_gross_lev * daily_turnover_mult * 365.0
            ann_drag_pct = ann_to * (avg_slip / 10000.0) * 100.0
            rows.append(
                {
                    "aum_usd": float(aum),
                    "per_coin_daily_order_usd": round(per_coin_order, 2),
                    "avg_slippage_bps": round(avg_slip, 2),
                    "worst_symbol": slips[0][0] if slips else None,
                    "worst_slippage_bps": round(slips[0][1], 2) if slips else 0.0,
                    "est_annual_impact_drag_pct": round(ann_drag_pct, 2),
                }
            )
        return rows
