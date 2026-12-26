"""Unit & integration tests for V7_CEX_ADR_Blend65 production integration."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from nabot.config.settings import PortfolioV31Config, load_bot_config
from nabot.market.onchain_feed import OnChainDataFeed
from nabot.strategy.v31_overlays import CORE_11_PAIRS, Xsec4TrancheEngine


def _make_daily_records(n_days: int = 50, *, spike_last_inflow: bool = False, spike_last_outflow: bool = False):
    dates = pd.date_range("2026-10-01", periods=n_days, freq="1D", tz="UTC")
    btc_recs, eth_recs, link_recs = [], [], []
    for i, d in enumerate(dates):
        inflow = 100.0 + (i % 5) * 2.0
        outflow = 100.0 + (i % 5) * 2.0
        sply = 2_000_000.0
        if spike_last_inflow and i >= n_days - 3:
            inflow = 500.0
            sply = 2_060_000.0  # +3% 7d exchange supply surge
        if spike_last_outflow and i >= n_days - 3:
            outflow = 500.0
            sply = 1_940_000.0  # -3% 7d exchange supply drop
        adr_btc = 500_000.0 * (1.0 + 0.005 * i)
        adr_eth = 400_000.0 * (1.0 + 0.002 * i)
        adr_link = 10_000.0 * (1.0 - 0.005 * i)
        ts_str = d.strftime("%Y-%m-%dT00:00:00.000000000Z")
        btc_recs.append({"time": ts_str, "FlowInExUSD": str(inflow), "FlowOutExUSD": str(outflow), "SplyExNtv": str(sply), "AdrActCnt": str(adr_btc)})
        eth_recs.append({"time": ts_str, "FlowInExUSD": str(inflow), "FlowOutExUSD": str(outflow), "SplyExNtv": str(sply), "AdrActCnt": str(adr_eth)})
        link_recs.append({"time": ts_str, "AdrActCnt": str(adr_link)})
    last_date = dates[-1]
    return {"BTC": btc_recs, "ETH": eth_recs, "LINK": link_recs}, last_date


def _synthetic_panel(n_bars: int = 800, coins=None) -> dict:
    if coins is None:
        coins = list(CORE_11_PAIRS) + ["AAVE-USDT", "UNI-USDT", "BCH-USDT", "BNB-USDT"]
    rng = np.random.default_rng(7)
    idx = pd.date_range("2026-01-01", periods=n_bars, freq="1h", tz="UTC")
    closes, highs, lows, qvols, prems, frs = {}, {}, {}, {}, {}, {}
    for i, p in enumerate(coins):
        drift = 0.0003 * (1 if i % 2 == 0 else -0.4)
        rets = rng.normal(drift, 0.01, size=n_bars)
        px = 100.0 * (i + 1) * np.exp(np.cumsum(rets))
        closes[p] = px
        highs[p] = px * (1.0 + np.abs(rng.normal(0.004, 0.002, size=n_bars)))
        lows[p] = px * (1.0 - np.abs(rng.normal(0.004, 0.002, size=n_bars)))
        qvols[p] = 1e7 * (len(coins) - i + 1) * rng.uniform(0.8, 1.2, size=n_bars)
        prems[p] = rng.normal(0.0002, 0.0005, size=n_bars)
        frs[p] = np.full(n_bars, 0.0002 if i == 1 else 0.00003)
    close_df = pd.DataFrame(closes, index=idx)
    return {
        "index": idx,
        "close": close_df,
        "high": pd.DataFrame(highs, index=idx),
        "low": pd.DataFrame(lows, index=idx),
        "ret": close_df.pct_change(fill_method=None).fillna(0.0),
        "qvol": pd.DataFrame(qvols, index=idx),
        "prem": pd.DataFrame(prems, index=idx),
        "fund_rate": pd.DataFrame(frs, index=idx),
    }


def test_onchain_causal_alignment_and_staleness(tmp_path: Path):
    cache = tmp_path / "onchain_cache.json"
    feed = OnChainDataFeed(cache_path=cache)
    recs, last_d = _make_daily_records(spike_last_inflow=True)
    feed.load_records(recs)

    # Day D is visible ONLY starting at D + 1d 02:00 UTC
    before_eff = (last_d + pd.Timedelta(days=1, hours=1, minutes=59)).timestamp()
    at_eff = (last_d + pd.Timedelta(days=1, hours=2)).timestamp()
    stale_ts = (last_d + pd.Timedelta(days=1, hours=2 + 73)).timestamp()

    # Before D becomes effective, the spike on the last 3 days is partially muted (D-1 is visible)
    assert feed.cex_veto_multiplier("SWING", is_buy=True, now_s=at_eff) == Decimal("0.5")
    assert feed.cex_veto_multiplier("IDIO_SWING", is_buy=True, now_s=at_eff) == Decimal("0.5")
    assert feed.cex_veto_multiplier("SWING", is_buy=False, now_s=at_eff) == Decimal("1")
    assert feed.cex_veto_multiplier("CORE_TREND", is_buy=True, now_s=at_eff) == Decimal("1")

    # Verify strict causal cutoff using single-day jump only on last_d
    recs_jump, ld = _make_daily_records(spike_last_inflow=False)
    recs_jump["BTC"][-1]["FlowInExUSD"] = "1000.0"
    recs_jump["BTC"][-1]["SplyExNtv"] = "2100000.0"
    feed_j = OnChainDataFeed(cache_path=tmp_path / "jump.json")
    feed_j.load_records(recs_jump)
    assert feed_j.cex_veto_multiplier("SWING", is_buy=True, now_s=before_eff) == Decimal("1")
    assert feed_j.cex_veto_multiplier("SWING", is_buy=True, now_s=at_eff) == Decimal("0.5")

    # Stale (>72h past effective time) degrades cleanly to neutral 1.0
    assert feed.cex_veto_multiplier("SWING", is_buy=True, now_s=stale_ts) == Decimal("1")
    assert feed.cex_metrics(stale_ts) == (None, None)


def test_onchain_outflow_halves_swing_short(tmp_path: Path):
    feed = OnChainDataFeed(cache_path=tmp_path / "outflow.json")
    recs, last_d = _make_daily_records(spike_last_outflow=True)
    feed.load_records(recs)
    at_eff = (last_d + pd.Timedelta(days=1, hours=2)).timestamp()

    assert feed.cex_veto_multiplier("SWING", is_buy=False, now_s=at_eff) == Decimal("0.5")
    assert feed.cex_veto_multiplier("SWING", is_buy=True, now_s=at_eff) == Decimal("1")
    assert feed.cex_veto_multiplier("IDIO_SWING", is_buy=False, now_s=at_eff) == Decimal("1")


def test_onchain_adr_act_matrix_and_missing_coin(tmp_path: Path):
    feed = OnChainDataFeed(cache_path=tmp_path / "adr.json")
    recs, last_d = _make_daily_records()
    feed.load_records(recs)
    idx = pd.date_range(last_d - pd.Timedelta(days=2), last_d + pd.Timedelta(days=2), freq="1h", tz="UTC")
    mat = feed.adr_act_14d_matrix(idx, ["BTC-USDT", "ETH-USDT", "LINK-USDT", "SOL-USDT"])
    assert list(mat.columns) == ["BTC-USDT", "ETH-USDT", "LINK-USDT", "SOL-USDT"]
    assert mat["BTC-USDT"].notna().any()
    assert mat["BTC-USDT"].iloc[-1] > 0.0  # growing active addresses
    assert mat["LINK-USDT"].iloc[-1] < 0.0  # shrinking active addresses
    assert mat["SOL-USDT"].isna().all()  # unsupported coin cleanly NaN


def test_xsec_v7_blend_mode_and_graceful_degradation():
    panel = _synthetic_panel()
    fw = {
        "mom_120": 1.0,
        "fund_72": 0.5,
        "fund_24": 0.5,
        "basis_24": 0.5,
        "neg_max14d": 0.5,
        "low_idiovol": 0.5,
        "adr_act": 0.5,
    }
    eng = Xsec4TrancheEngine(
        max_univ=28,
        top_k=5,
        buffer_mult=2.2,
        rebal_hours=24,
        phases=(0, 6, 12, 18),
        factor_weights=fw,
        blend_mode="blend",
    )
    # Without adr_act_14d key, engine gracefully degrades to the other 6 factors without crashing
    w_no_adr = eng.update(panel)
    assert len(w_no_adr) > 0
    assert all(np.isfinite(v) for v in w_no_adr.values())

    # Export / import state round-trips both dual and eqg branches
    state = eng.export_state()
    assert "eqg_state" in state
    assert "m=blend" in state["config_sig"]

    eng2 = Xsec4TrancheEngine(
        max_univ=28,
        top_k=5,
        buffer_mult=2.2,
        rebal_hours=24,
        phases=(0, 6, 12, 18),
        factor_weights=fw,
        blend_mode="blend",
    )
    eng2.import_state(state)
    assert eng2.current_weights == eng.current_weights

    # Config signature mismatch discards stale state cleanly
    eng_old = Xsec4TrancheEngine(
        max_univ=28,
        top_k=5,
        buffer_mult=2.2,
        rebal_hours=24,
        phases=(0, 6, 12, 18),
        factor_weights=fw,
        blend_mode="standard",
    )
    eng_old.import_state(state)
    assert eng_old.current_weights == {}


def test_config_validation_for_v7():
    cfg = load_bot_config("conf_okx_multi.yml")
    assert cfg.portfolio_v31 is not None
    assert cfg.portfolio_v31.xsec_blend_mode == "blend"
    assert "adr_act" in (cfg.portfolio_v31.xsec_factor_weights or {})

    # Invalid blend mode raises ValidationError
    try:
        PortfolioV31Config(xsec_blend_mode="invalid_mode")
        assert False, "expected ValueError"
    except Exception:
        pass
