"""Unit tests for V12 Track 1 MultiAssetEngine and TotalWealthOrchestrator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nabot.portfolio.multi_asset import (
    DEFAULT_MULTI_ASSET_UNIVERSE,
    MultiAssetEngine,
    TotalWealthOrchestrator,
)
from nabot.research.factor_lab import assert_causal_truncation


def _make_synthetic_etfs(n: int = 350, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq="B", tz="UTC")
    cols = {}
    for sym in DEFAULT_MULTI_ASSET_UNIVERSE:
        drift = 0.0002 if sym != "SHY" else 0.0001
        vol = 0.012 if sym not in ("SHY", "IEF") else (0.0005 if sym == "SHY" else 0.005)
        rets = rng.normal(drift, vol, size=n)
        cols[sym] = 100.0 * np.cumprod(1.0 + rets)
    return pd.DataFrame(cols, index=idx)


def test_multi_asset_engine_causality_and_bounds():
    px = _make_synthetic_etfs()
    engine = MultiAssetEngine()
    for mode in ("MA_TSMOM_BiDir", "MA_Defensive_LO", "MA_V12_CorrRegime", "MA_Composite", "MA_V12_Composite"):
        max_diff = assert_causal_truncation(lambda d, m=mode: engine.compute_weights(d, mode=m), px, cut_idx=260, atol=1e-10)
        assert max_diff <= 1e-10
    w_def = engine.compute_weights(px, mode="MA_V12_CorrRegime")
    assert (w_def.to_numpy() >= -1e-9).all()
    assert np.allclose(w_def.sum(axis=1).to_numpy(), 1.0, atol=1e-6)
    latest = engine.compute_latest_weights(px, mode="MA_V12_Composite")
    assert len(latest) > 0


def test_total_wealth_orchestrator_plan_and_html():
    orch = TotalWealthOrchestrator(target_crypto_weight=0.75, target_ma_weight=0.25, min_trade_usd=50.0)
    plan = orch.build_plan(
        okx_equity_usd=80000.0,
        etf_holdings={"SPY": 20, "SHY": 100},
        latest_prices={"SPY": 500.0, "SHY": 82.0, "GLD": 220.0},
        target_ma_weights={"SPY": 0.4, "GLD": 0.3, "SHY": 0.3},
        cash_usd=1800.0,
    )
    assert plan["total_nav_usd"] == 100000.0
    assert plan["current_weights"]["crypto"] == 0.8
    assert plan["crypto_transfer_usd"] == -5000.0
    sides = {o["symbol"]: o["side"] for o in plan["etf_orders"]}
    assert sides["GLD"] == "BUY"
    html_out = orch.format_telegram_html(plan)
    assert "Total-Wealth Snapshot" in html_out
    assert "<pre>" in html_out
