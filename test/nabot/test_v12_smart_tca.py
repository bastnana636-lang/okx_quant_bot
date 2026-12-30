"""Unit tests for V12 Track 3 AdaptiveExecutionAdvisor and CapacityModel."""

from __future__ import annotations

from nabot.execution.smart_tca import AdaptiveExecutionAdvisor, CapacityModel


def test_advisor_modes():
    adv = AdaptiveExecutionAdvisor(improve_min_spread_bps=4.0, twap_min_notional_usd=2000.0)
    # Hard stop loss always market
    r_sl = adv.advise(side="SELL", notional_usd=500.0, bid_px=100.0, ask_px=100.2, urgency="stop_loss")
    assert r_sl.mode == "market"

    # Wide spread passive improve
    r_imp = adv.advise(side="BUY", notional_usd=500.0, bid_px=100.0, ask_px=100.1, bid_qty=10, ask_qty=10)
    assert r_imp.mode == "maker_improve"
    assert r_imp.improve_ticks == 1

    # Tight spread join BBO
    r_bbo = adv.advise(side="BUY", notional_usd=500.0, bid_px=100.0, ask_px=100.01, bid_qty=10, ask_qty=10)
    assert r_bbo.mode == "maker_bbo"

    # Large order vs book depth triggers TWAP
    r_twap = adv.advise(side="BUY", notional_usd=5000.0, bid_px=100.0, ask_px=100.05, top_depth_usd=8000.0)
    assert r_twap.mode == "twap"
    assert r_twap.slices >= 2


def test_capacity_model_monotonic():
    cm = CapacityModel()
    adv = {"BTC": 500_000_000.0, "SMALL": 5_000_000.0}
    rows = cm.evaluate_aum_tiers(adv_by_symbol=adv, aum_tiers_usd=[10_000, 100_000, 1_000_000, 5_000_000])
    assert len(rows) == 4
    assert rows[0]["avg_slippage_bps"] < rows[-1]["avg_slippage_bps"]
    assert rows[-1]["worst_symbol"] == "SMALL"
