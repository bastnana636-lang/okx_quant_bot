"""Unit tests for V12 Track 4 Factor Lab, EventRiskGuard, and Offline NL Ledger QA."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nabot.research.factor_lab import (
    ExperimentRegistry,
    assert_causal_truncation,
    block_bootstrap_compare,
    compute_perf_metrics,
)
from nabot.risk.event_guard import EventRiskGuard, RiskEvent, RiskSeverity
from nabot.runtime.tg_qa import LedgerQueryAssistant
from nabot.storage.db import LedgerDB


def test_factor_lab_causality_catches_lookahead():
    df = pd.DataFrame({"c": np.linspace(100, 150, 100)})
    # Causal rolling mean passes
    diff = assert_causal_truncation(lambda d: d["c"].rolling(5).mean(), df, cut_idx=70)
    assert diff == 0.0
    # Centered rolling mean (future leak) MUST raise
    with pytest.raises(AssertionError):
        assert_causal_truncation(lambda d: d["c"].rolling(5, center=True).mean(), df, cut_idx=70)


def test_factor_lab_metrics_bootstrap_and_registry(tmp_path):
    rng = np.random.default_rng(1)
    idx = pd.date_range("2022-01-01", periods=400, freq="D", tz="UTC")
    base = pd.Series(rng.normal(0.0005, 0.01, size=400), index=idx)
    cand = base + 0.003  # strictly dominant
    m = compute_perf_metrics(cand, periods_per_year=365.0)
    assert m["sharpe"] > 1.0
    bs = block_bootstrap_compare(cand, base, block_size=28, n_boot=500, seed=42)
    assert bs["p_beat_sharpe"] > 0.99

    reg = ExperimentRegistry(tmp_path / "reg.jsonl")
    reg.log(name="exp1", track="t4", metrics=m, causal_max_diff=0.0)
    assert len(reg.load_all("t4")) == 1


def test_event_risk_guard_reduce_only_and_ttl(tmp_path):
    g = EventRiskGuard(basis_blowout_bps=100.0, spread_blowout_bps=50.0, events_path=tmp_path / "ev.json")
    g.add_event(RiskEvent(symbol="SOL-USDT", severity=RiskSeverity.REDUCE_ONLY, reason="exploit rumor", expires_at=2000.0))
    g.add_event(RiskEvent(symbol="DOGE-USDT", severity=RiskSeverity.FLATTEN_SYMBOL, reason="delist", expires_at=2000.0))
    g.add_event(RiskEvent(symbol="OLD-USDT", severity=RiskSeverity.BLOCK_ENTRY, reason="expired", expires_at=500.0))

    # Auto anomaly check
    found = g.check_market_anomalies(symbol="AVAX-USDT", mark_px=102.0, index_px=100.0, spread_bps=10.0, now=1000.0)
    assert len(found) == 1
    assert found[0].severity == RiskSeverity.REDUCE_ONLY

    filtered = g.filter_targets(
        {"SOL-USDT": 5000.0, "DOGE-USDT": 2000.0, "OLD-USDT": 1000.0, "BTC-USDT": 3000.0},
        current_usd={"SOL-USDT": 1000.0, "DOGE-USDT": 2000.0},
        now=1000.0,
    )
    assert filtered["SOL-USDT"] == 1000.0  # capped to current (no adding!)
    assert filtered["DOGE-USDT"] == 0.0     # flattened
    assert filtered["OLD-USDT"] == 1000.0   # expired event ignored
    assert filtered["BTC-USDT"] == 3000.0   # untouched

    # Global deleverage
    g.add_event(RiskEvent(symbol="*", severity=RiskSeverity.GLOBAL_DELEVERAGE, reason="macro", scale_factor=0.5, expires_at=2000.0))
    f2 = g.filter_targets({"BTC-USDT": 3000.0}, now=1000.0)
    assert f2["BTC-USDT"] == 1500.0

    # Test persistence with real future TTL so purge_expired() keeps them
    import time as _t
    fut = _t.time() + 3600.0
    g.add_event(RiskEvent(symbol="BTC-USDT", severity=RiskSeverity.WARN, reason="persist", expires_at=fut))
    g.add_event(RiskEvent(symbol="ETH-USDT", severity=RiskSeverity.BLOCK_ENTRY, reason="persist2", expires_at=fut))
    g.add_event(RiskEvent(symbol="SOL-USDT", severity=RiskSeverity.REDUCE_ONLY, reason="persist3", expires_at=fut))
    saved = g.save()
    g2 = EventRiskGuard(events_path=saved)
    assert len(g2.active_events(now=fut - 10.0)) >= 3


def test_offline_ledger_qa(tmp_path):
    db_path = str(tmp_path / "qa.sqlite")
    db = LedgerDB(db_path=db_path)
    db.close()
    qa = LedgerQueryAssistant(db_path)
    for q in ("过去7天哪个sleeve亏钱最多?", "滑点怎么样", "ERC如果切实盘怎么样", "最近手续费和资金费", "总览"):
        ans = qa.answer(q)
        assert isinstance(ans, str) and "<b>" in ans
