"""Comprehensive Champion C11-ONEWAY parity & SRE operational hardening tests for Nabot 2.0."""

from __future__ import annotations

import asyncio
import json
import os
import time
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from aioresponses import aioresponses
from typer.testing import CliRunner

from nabot.cli.main import ExitCode, _snapshot_health_issues, app
from nabot.config.secrets import save_okx_credentials
from nabot.config.settings import BotConfig, PairConfig, load_bot_config
from nabot.execution.models import ManagedPosition, PositionSpec, TripleBarrierConfig
from nabot.execution.position_manager import OKXPositionManager
from nabot.market.candles import CandleSeries, SharedCandleStore
from nabot.market.store import MarketDataStore
from nabot.okx import constants as C
from nabot.okx.client import OKXPerpClient, get_position_side
from nabot.runtime import state as bot_state
from nabot.runtime.engine import COOLDOWN_STATE_KEY, DRAWDOWN_STATE_KEY, TradingEngine
from nabot.storage.db import LedgerDB
from nabot.strategy.coordinator import PairController, StrategyCoordinator, required_candles_configs
from nabot.types import (
    CandlesConfig,
    CloseType,
    ExchangePosition,
    FundingInfo,
    OrderState,
    OrderType,
    PositionAction,
    PositionMode,
    PositionSide,
    PositionStatus,
    PriceType,
    TrackedOrder,
    TradeFillEvent,
    TradeType,
    TradingRule,
)


def _make_pair_cfg(pair: str = "BTC-USDT", **kwargs) -> PairConfig:
    defaults = dict(
        id=f"okx_pmm_{pair.split('-')[0].lower()}",
        trading_pair=pair,
        total_amount_quote=Decimal("300000"),
        leverage=15,
        position_mode=PositionMode.ONEWAY,
        signal_mode="human_swing",
        long_only=False,
        cooldown_time=3600,
        stop_loss_cooldown_time=43200,
        time_limit=259200,
        executor_refresh_time=300,
        chop_mr_enabled=True,
        chop_funding_enabled=True,
        enable_core_trend=True,
        enable_xsec_mom=False,
        max_nominal_equity_mult=Decimal("1.5"),
        swing_crowd_fr_thresh=Decimal("0.0001"),
        swing_crowd_fr_scale=Decimal("0.5"),
        long_require_er_min=Decimal("0.25"),
        soft_mult_floor=Decimal("0.30"),
        mr_min_net_edge_bps=Decimal("30.0"),
        mr_est_friction_bps=Decimal("9.0"),
    )
    defaults.update(kwargs)
    return PairConfig(**defaults)


def _make_client(pair: str = "BTC-USDT") -> OKXPerpClient:
    client = OKXPerpClient(
        api_key="ak",
        secret_key="sk",
        passphrase="pp",
        trading_pairs=[pair],
    )
    client.rest_retry_base_delay_s = 0.001
    client.ambiguous_retry_delay_s = 0.001
    client._contract_sizes[pair] = Decimal("0.01")
    client.trading_rules[pair] = TradingRule(
        trading_pair=pair,
        inst_id=f"{pair}-SWAP",
        contract_size=Decimal("0.01"),
        min_order_size=Decimal("0.01"),
        min_price_increment=Decimal("0.1"),
        min_base_amount_increment=Decimal("0.01"),
    )
    return client


def _make_candles_rows(n: int, interval_s: int, base_px: float = 100.0, end_ts: float = 1_700_000_000.0):
    start_ts = end_ts - n * interval_s
    return [
        [start_ts + i * interval_s, base_px, base_px + 1.0, base_px - 1.0, base_px + 0.2, 100.0, 10000.0, 0.0, 0.0, 0.0]
        for i in range(n)
    ]


# --- 1. CandleSeries.ready & last_timestamp & BUG-01 (_build_health) ---

def test_candle_series_ready_requires_full_window_and_last_timestamp():
    ser = CandleSeries("BTC-USDT", "5m", max_records=310)
    assert ser.last_timestamp is None
    assert not ser.ready
    ser.load_bulk(_make_candles_rows(30, 300))
    assert not ser.ready  # Previously falsely True at min(310, 30)
    assert ser.last_timestamp is not None
    ser.load_bulk(_make_candles_rows(308, 300))
    assert ser.ready
    assert ser.last_timestamp == _make_candles_rows(308, 300)[-1][0]


def test_trading_engine_build_health_with_real_candle_series(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("OKX_TRADER_ROOT", str(tmp_path))
    save_okx_credentials("secretpw", "ak", "sk", "pp", conf_dir=tmp_path / "conf")
    cfg = BotConfig(
        config_file_name="conf_test.yml",
        pairs=[_make_pair_cfg("BTC-USDT")],
    )
    ledger = LedgerDB(db_path=tmp_path / "data" / "test.sqlite")
    try:
        engine = TradingEngine(cfg, password="secretpw", ledger=ledger)
        ser = engine.market_data.candles.get("BTC-USDT", "5m")
        assert ser is not None
        now = time.time()
        ser.load_bulk(_make_candles_rows(10, 300, end_ts=now))
        snap = engine.build_snapshot(running=True)
        assert snap["health"]["candles_max_age_s"] is not None
        assert snap["health"]["candles_max_age_s"] >= 0.0
    finally:
        ledger.close()


@pytest.mark.asyncio
async def test_candle_store_backfill_stale_or_incomplete():
    client = _make_client("BTC-USDT")
    store = SharedCandleStore(client, [CandlesConfig(trading_pair="BTC-USDT", interval="5m", max_records=5)])
    try:
        now = 1_700_000_000.0
        rows = [
            [str(int((now - (5 - i) * 300) * 1000)), "100", "101", "99", "100", "1", "10", "1000", "1"]
            for i in range(5)
        ]
        with aioresponses() as mocked:
            mocked.get(
                "https://www.okx.com/api/v5/market/candles?bar=5m&instId=BTC-USDT-SWAP&limit=10",
                payload={"code": "0", "data": list(reversed(rows))},
            )
            healed = await store.backfill_stale_or_incomplete(now=now)
            assert healed == 1
            assert store.get("BTC-USDT", "5m").ready
    finally:
        await client.stop()


# --- 2. BUG-02 empty pos / ticker parsing / OPS-09 synthetic+real fill dedup ---

def test_get_position_side_handles_empty_pos_string():
    assert get_position_side({"posSide": "net", "pos": ""}) == PositionSide.SHORT
    assert get_position_side({"posSide": "net", "pos": None}) == PositionSide.SHORT
    assert get_position_side({"posSide": "net", "pos": "0"}) == PositionSide.SHORT
    assert get_position_side({"posSide": "net", "pos": "1.5"}) == PositionSide.LONG


@pytest.mark.asyncio
async def test_fetch_all_swap_tickers_skips_empty_last():
    client = _make_client("BTC-USDT")
    try:
        with aioresponses() as mocked:
            mocked.get(
                "https://www.okx.com/api/v5/market/tickers?instType=SWAP",
                payload={
                    "code": "0",
                    "data": [
                        {"instId": "BTC-USDT-SWAP", "last": "95000.5"},
                        {"instId": "EMPTY-USDT-SWAP", "last": ""},
                        {"instId": "NONE-USDT-SWAP", "last": None},
                        {"instId": "BAD-USDT-SWAP", "last": "NaN"},
                    ],
                },
            )
            prices = await client.get_last_traded_prices()
            assert prices == {"BTC-USDT": Decimal("95000.5")}
    finally:
        await client.stop()


@pytest.mark.asyncio
async def test_market_store_ws_handles_empty_numeric_fields():
    client = _make_client("BTC-USDT")
    store = MarketDataStore(client, [])
    try:
        await store._handle_public_ws_message(
            {"arg": {"channel": "mark-price", "instId": "BTC-USDT-SWAP"}, "data": [{"markPx": ""}]}
        )
        await store._handle_public_ws_message(
            {"arg": {"channel": "funding-rate", "instId": "BTC-USDT-SWAP"}, "data": [{"fundingRate": "", "nextFundingTime": "0"}]}
        )
        assert store.funding_info["BTC-USDT"].rate == Decimal("0")
    finally:
        await client.stop()


def test_tracked_order_reconciles_synthetic_fill_with_real_fill():
    order = TrackedOrder(
        client_order_id="bnt1",
        trading_pair="BTC-USDT",
        trade_type=TradeType.BUY,
        order_type=OrderType.LIMIT_MAKER,
        amount=Decimal("0.10"),
        price=Decimal("100"),
    )
    synth = TradeFillEvent(
        trade_id="rest_sync_ord1_0.06",
        client_order_id="bnt1",
        exchange_order_id="ord1",
        trading_pair="BTC-USDT",
        trade_type=TradeType.BUY,
        order_type=OrderType.LIMIT_MAKER,
        fill_price=Decimal("100"),
        fill_base_amount=Decimal("0.06"),
        fill_quote_amount=Decimal("6.0"),
        fee_quote=Decimal("0.006"),
        fee_asset="USDT",
        timestamp=1000.0,
    )
    assert order.apply_fill(synth) is True
    assert order.executed_amount_base == Decimal("0.06")

    real1 = TradeFillEvent(
        trade_id="tr_1",
        client_order_id="bnt1",
        exchange_order_id="ord1",
        trading_pair="BTC-USDT",
        trade_type=TradeType.BUY,
        order_type=OrderType.LIMIT_MAKER,
        fill_price=Decimal("100"),
        fill_base_amount=Decimal("0.06"),
        fill_quote_amount=Decimal("6.0"),
        fee_quote=Decimal("0.006"),
        fee_asset="USDT",
        timestamp=1001.0,
    )
    assert order.apply_fill(real1) is True
    assert order.executed_amount_base == Decimal("0.06")
    assert order.executed_amount_quote == Decimal("6.0")
    assert order.cumulative_fee_paid_quote == Decimal("0.006")
    assert order.synthetic_filled_base == Decimal("0")

    real2 = TradeFillEvent(
        trade_id="tr_2",
        client_order_id="bnt1",
        exchange_order_id="ord1",
        trading_pair="BTC-USDT",
        trade_type=TradeType.BUY,
        order_type=OrderType.LIMIT_MAKER,
        fill_price=Decimal("100"),
        fill_base_amount=Decimal("0.04"),
        fill_quote_amount=Decimal("4.0"),
        fee_quote=Decimal("0.004"),
        fee_asset="USDT",
        timestamp=1002.0,
    )
    assert order.apply_fill(real2) is True
    assert order.executed_amount_base == Decimal("0.10")
    assert order.state == OrderState.FILLED


@pytest.mark.asyncio
async def test_fetch_open_orders_filters_nabot_prefix():
    client = _make_client("BTC-USDT")
    try:
        with aioresponses() as mocked:
            mocked.get(
                "https://www.okx.com/api/v5/trade/orders-pending?instType=SWAP",
                payload={
                    "code": "0",
                    "data": [
                        {"instId": "BTC-USDT-SWAP", "clOrdId": "bntabc123", "ordId": "1"},
                        {"instId": "PEPE-USDT-SWAP", "clOrdId": "manual999", "ordId": "2"},
                    ],
                },
            )
            only_nabot = await client.fetch_open_orders(nabot_only=True)
            assert [r["clOrdId"] for r in only_nabot] == ["bntabc123"]
    finally:
        await client.stop()


# --- 3. Champion C11 cooldowns, TP1/BE stop classification, BestBid/BestAsk ---

def test_c11_per_sleeve_and_profit_stop_cooldowns():
    cfg = _make_pair_cfg("BTC-USDT", cooldown_time=3600, stop_loss_cooldown_time=43200)
    ctrl = PairController(cfg)

    def _run_close(mode: str, close_type: CloseType, *, tp1_done=False, sl_floor=Decimal("-0.02"), close_px=Decimal("100"), closed_at=10_000.0):
        ctrl.cooldown_until = 0.0
        spec = PositionSpec(
            controller_id=cfg.id,
            trading_pair="BTC-USDT",
            side=TradeType.BUY,
            amount=Decimal("1"),
            entry_price=Decimal("100"),
            leverage=15,
            exit_plan=TripleBarrierConfig(stop_loss=Decimal("0.02")),
            mode=mode,
        )
        pos = ManagedPosition(
            spec=spec,
            status=PositionStatus.CLOSED,
            close_type=close_type,
            closed_at=closed_at,
            cum_open_filled=Decimal("1"),
            cum_open_quote=Decimal("100"),
            cum_close_filled=Decimal("1"),
            cum_close_quote=close_px,
            tp1_done=tp1_done,
            effective_sl_floor_pct=sl_floor,
        )
        ctrl.on_position_closed(pos)
        return int(ctrl.cooldown_until - closed_at)

    assert _run_close("SWING", CloseType.STOP_LOSS, tp1_done=False, sl_floor=Decimal("-0.02"), close_px=Decimal("98")) == 43200
    assert _run_close("SWING", CloseType.STOP_LOSS, tp1_done=True, sl_floor=Decimal("0.005"), close_px=Decimal("100.5")) == 3600
    assert _run_close("SWING", CloseType.STOP_LOSS, tp1_done=False, sl_floor=Decimal("0.001"), close_px=Decimal("100.1")) == 3600
    assert _run_close("SWING", CloseType.TRAILING_STOP, tp1_done=True, sl_floor=Decimal("0.005"), close_px=Decimal("101")) == 3600
    assert _run_close("CHOP_MR", CloseType.STOP_LOSS, close_px=Decimal("98")) == 7200
    assert _run_close("CHOP_MR", CloseType.TAKE_PROFIT, close_px=Decimal("102")) == 3600
    assert _run_close("CHOP_B3", CloseType.STOP_LOSS, close_px=Decimal("98")) == 21600
    assert _run_close("CHOP_B3", CloseType.TAKE_PROFIT, close_px=Decimal("102")) == 10800
    assert _run_close("CORE_TREND", CloseType.STOP_LOSS, close_px=Decimal("95")) == 14400
    assert _run_close("XSEC_MOM", CloseType.STOP_LOSS, close_px=Decimal("90")) == 3600
    assert _run_close("XSEC_MOM", CloseType.EARLY_STOP, close_px=Decimal("100")) == 10


def test_position_manager_market_price_uses_bid_for_long_ask_for_short():
    client = _make_client("BTC-USDT")
    md = MagicMock()

    def _get_price(_conn, _pair, price_type):
        return {
            PriceType.BestBid: Decimal("99.5"),
            PriceType.BestAsk: Decimal("100.5"),
            PriceType.MidPrice: Decimal("100.0"),
        }[price_type]

    md.get_price_by_type.side_effect = _get_price
    pm = OKXPositionManager(client, md)
    assert pm._market_price("BTC-USDT", TradeType.BUY) == Decimal("99.5")
    assert pm._market_price("BTC-USDT", TradeType.SELL) == Decimal("100.5")


@pytest.mark.asyncio
async def test_tp1_profit_locked_stop_emits_trailing_stop_close_type():
    client = _make_client("BTC-USDT")
    client.place_order = AsyncMock(
        return_value=TrackedOrder(
            client_order_id="bnt_close",
            trading_pair="BTC-USDT",
            trade_type=TradeType.SELL,
            order_type=OrderType.MARKET,
            amount=Decimal("1"),
            price=Decimal("0"),
            state=OrderState.FILLED,
        )
    )
    client.account_positions["BTC-USDT:long"] = ExchangePosition(
        trading_pair="BTC-USDT",
        position_side=PositionSide.LONG,
        amount=Decimal("1"),
        entry_price=Decimal("100"),
    )
    md = MagicMock()
    md.get_price_by_type.return_value = Decimal("100.4")  # below 0.5% lock
    pm = OKXPositionManager(client, md, disaster_stop_multiplier=Decimal("0"))
    spec = PositionSpec(
        controller_id="okx_pmm_btc",
        trading_pair="BTC-USDT",
        side=TradeType.BUY,
        amount=Decimal("1"),
        entry_price=Decimal("100"),
        leverage=15,
        exit_plan=TripleBarrierConfig(stop_loss=Decimal("0.02"), use_gross_pnl_triggers=True),
        mode="SWING",
    )
    pos = ManagedPosition(
        spec=spec,
        status=PositionStatus.ACTIVE,
        cum_open_filled=Decimal("1"),
        cum_open_quote=Decimal("100"),
        tp1_done=True,
        effective_sl_floor_pct=Decimal("0.005"),
    )
    pm.active_positions["BTC-USDT"] = pos
    triggered = await pm._check_risk_barriers(pos, time.time())
    assert triggered is True
    assert pos.close_type == CloseType.TRAILING_STOP


@pytest.mark.asyncio
async def test_reconcile_startup_orders_cancels_only_nabot_orders():
    client = _make_client("BTC-USDT")
    client.fetch_open_orders = AsyncMock(
        return_value=[{"instId": "BTC-USDT-SWAP", "clOrdId": "bnt_orphan_1"}]
    )
    client.cancel_order = AsyncMock(return_value=True)
    pm = OKXPositionManager(client, MagicMock())
    count = await pm.reconcile_startup_orders()
    assert count == 1
    client.fetch_open_orders.assert_awaited_once_with(nabot_only=True)
    client.cancel_order.assert_awaited_once_with("BTC-USDT", "bnt_orphan_1")


def test_recover_from_db_rejects_side_mismatch(tmp_path: Path):
    ledger = LedgerDB(db_path=tmp_path / "rec.sqlite")
    try:
        spec = PositionSpec(
            controller_id="okx_pmm_btc",
            trading_pair="BTC-USDT",
            side=TradeType.BUY,
            amount=Decimal("1"),
            entry_price=Decimal("100"),
            leverage=15,
            exit_plan=TripleBarrierConfig(stop_loss=Decimal("0.02")),
        )
        pos = ManagedPosition(spec=spec, status=PositionStatus.ACTIVE, cum_open_filled=Decimal("1"), cum_open_quote=Decimal("100"))
        ledger.save_active_position("BTC-USDT", pos.id, pos.to_recovery_dict())

        client = _make_client("BTC-USDT")
        client.account_positions["BTC-USDT:short"] = ExchangePosition(
            trading_pair="BTC-USDT",
            position_side=PositionSide.SHORT,
            amount=Decimal("-1"),
            entry_price=Decimal("100"),
        )
        pm = OKXPositionManager(client, MagicMock(), ledger=ledger)
        assert pm.recover_from_db() == 0
        assert "BTC-USDT" not in pm.active_positions
    finally:
        ledger.close()


# --- 4. OPS-07 drawdown persistence across restart + cooldown persistence ---

@pytest.mark.asyncio
async def test_drawdown_base_realized_pnl_persists_across_restart(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("OKX_TRADER_ROOT", str(tmp_path))
    save_okx_credentials("secretpw", "ak", "sk", "pp", conf_dir=tmp_path / "conf")
    cfg = BotConfig(
        config_file_name="conf_test.yml",
        max_global_drawdown_quote=50.0,
        pairs=[_make_pair_cfg("BTC-USDT")],
    )
    db_file = tmp_path / "data" / "dd.sqlite"
    ledger = LedgerDB(db_path=db_file)
    try:
        # Simulate prior session that realized +100 USDT and set peak=100
        ledger.set_runtime_state(
            DRAWDOWN_STATE_KEY,
            {
                "max_global_pnl": "100",
                "global_halted": False,
                "controllers": {
                    "okx_pmm_btc": {
                        "max_pnl_quote": "100",
                        "base_realized_pnl": "100",
                        "halted": False,
                    }
                },
            },
        )
        engine = TradingEngine(cfg, password="secretpw", ledger=ledger)
        engine._load_drawdown_state()
        await engine._check_drawdown_limits()
        # Must NOT false-halt on restart with 0 session PnL because base_realized_pnl=100 restores global_pnl=100!
        assert not engine._drawdown_halted
        assert not engine._stop_event.is_set()
    finally:
        ledger.close()


def test_cooldown_export_import_roundtrip(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("OKX_TRADER_ROOT", str(tmp_path))
    save_okx_credentials("secretpw", "ak", "sk", "pp", conf_dir=tmp_path / "conf")
    cfg = BotConfig(config_file_name="conf_test.yml", pairs=[_make_pair_cfg("BTC-USDT")])
    ledger = LedgerDB(db_path=tmp_path / "cd.sqlite")
    try:
        engine1 = TradingEngine(cfg, password="secretpw", ledger=ledger)
        future_ts = time.time() + 40_000
        engine1.coordinator.controllers["BTC-USDT"].cooldown_until = future_ts
        engine1._save_cooldown_state()

        engine2 = TradingEngine(cfg, password="secretpw", ledger=ledger)
        engine2._load_cooldown_state()
        assert engine2.coordinator.controllers["BTC-USDT"].cooldown_until == pytest.approx(future_ts)
        assert ledger.get_runtime_state(COOLDOWN_STATE_KEY) is not None
    finally:
        ledger.close()


# --- 5. Coordinator C11 config loading, BTC 4h requirement, stale candle health, doctor & run password scrub ---

def test_all_11_c11_production_configs_load_in_nabot():
    cfg = load_bot_config("conf_okx_multi.yml")
    assert len(cfg.pairs) == 11
    for p in cfg.pairs:
        assert p.stop_loss_cooldown_time == 43200
        assert p.enable_xsec_mom is False
        assert p.soft_mult_floor == Decimal("0.30")
        assert p.mr_min_net_edge_bps == Decimal("30.0")
        assert p.max_nominal_equity_mult == Decimal("1.5")
        assert p.swing_crowd_fr_thresh == Decimal("0.0001")
        assert p.swing_crowd_fr_scale == Decimal("0.5")
        assert p.long_require_er_min == Decimal("0.25")
    cc = required_candles_configs(cfg.pairs)
    assert any(c.trading_pair == "BTC-USDT" and c.interval == "1d_utc" for c in cc)
    assert any(c.trading_pair == "BTC-USDT" and c.interval == "4h" and c.max_records == 210 for c in cc)


def test_required_candles_includes_btc_4h_for_core_trend():
    cfg = _make_pair_cfg(
        "ETH-USDT",
        require_btc_4h=False,
        chop_mr_enabled=False,
        chop_funding_enabled=False,
        enable_core_trend=True,
    )
    cc = required_candles_configs([cfg])
    assert any(c.trading_pair == "BTC-USDT" and c.interval == "4h" for c in cc)


def test_snapshot_health_flags_stale_candles():
    now = time.time()
    snap = {
        "updated_at": now,
        "health": {
            "ws": {"private": {"connected": True, "last_recv_age_s": 1.0}},
            "reconcile_ok": True,
            "candles_max_age_s": 900.0,
            "drawdown_halted": False,
        },
    }
    issues = _snapshot_health_issues(snap, now=now)
    assert any("candles stale" in x for x in issues)


def test_doctor_reports_writability_and_disk_space(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("OKX_TRADER_ROOT", str(tmp_path))
    runner = CliRunner()
    res = runner.invoke(app, ["doctor", "--config", "conf_okx_multi.yml"])
    assert "Data writability" in res.output
    assert "Disk space" in res.output


def test_run_foreground_scrubs_password_env(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("OKX_TRADER_ROOT", str(tmp_path))
    monkeypatch.setenv("HBOT_PASSWORD", "testpw123")
    monkeypatch.setenv("CONFIG_PASSWORD", "testpw123")
    save_okx_credentials("testpw123", "ak", "sk", "pp", conf_dir=tmp_path / "conf")
    # Write minimal invalid-config-free setup using a temp script yaml
    (tmp_path / "conf" / "scripts").mkdir(parents=True, exist_ok=True)
    (tmp_path / "conf" / "controllers").mkdir(parents=True, exist_ok=True)
    (tmp_path / "conf" / "scripts" / "t.yml").write_text("controllers_config:\n  - c.yml\n", encoding="utf-8")
    (tmp_path / "conf" / "controllers" / "c.yml").write_text("id: c1\ntrading_pair: BTC-USDT\n", encoding="utf-8")

    observed = {}

    class _FakeEngine:
        def __init__(self, *args, **kwargs):
            observed["HBOT_PASSWORD"] = os.environ.get("HBOT_PASSWORD")
            observed["CONFIG_PASSWORD"] = os.environ.get("CONFIG_PASSWORD")

        async def run_forever(self):
            return 0

    monkeypatch.setattr("nabot.cli.main.TradingEngine", _FakeEngine)
    runner = CliRunner()
    res = runner.invoke(app, ["run", "t.yml"])
    assert res.exit_code == 0, res.output
    assert observed["HBOT_PASSWORD"] is None
    assert observed["CONFIG_PASSWORD"] is None


@pytest.mark.asyncio
async def test_step_closing_waits_for_resting_order_and_caps_close_qty_to_exchange():
    client = _make_client("BTC-USDT")
    placed = []

    async def _fake_cancel(_pair, cid):
        return True

    async def _fake_place(**kwargs):
        placed.append(kwargs)
        return TrackedOrder(
            client_order_id="bnt_close_1",
            trading_pair="BTC-USDT",
            trade_type=kwargs["side"],
            order_type=kwargs["order_type"],
            amount=kwargs["amount"],
            price=Decimal("0"),
            state=OrderState.OPEN,
        )

    client.cancel_order = AsyncMock(side_effect=_fake_cancel)
    client.place_order = AsyncMock(side_effect=_fake_place)
    client.account_positions["BTC-USDT:long"] = ExchangePosition(
        trading_pair="BTC-USDT",
        position_side=PositionSide.LONG,
        amount=Decimal("0.40"),
        entry_price=Decimal("100"),
    )
    pm = OKXPositionManager(client, MagicMock(), disaster_stop_multiplier=Decimal("0"))
    spec = PositionSpec(
        controller_id="okx_pmm_btc",
        trading_pair="BTC-USDT",
        side=TradeType.BUY,
        amount=Decimal("1.0"),
        entry_price=Decimal("100"),
        leverage=15,
        exit_plan=TripleBarrierConfig(stop_loss=Decimal("0.02")),
    )
    resting_tp1 = TrackedOrder(
        client_order_id="bnt_tp1",
        trading_pair="BTC-USDT",
        trade_type=TradeType.SELL,
        order_type=OrderType.LIMIT,
        amount=Decimal("0.40"),
        price=Decimal("102"),
        state=OrderState.OPEN,
    )
    pos = ManagedPosition(
        spec=spec,
        status=PositionStatus.CLOSING,
        close_type=CloseType.STOP_LOSS,
        cum_open_filled=Decimal("1.0"),
        cum_open_quote=Decimal("100.0"),
        tp1_order=resting_tp1,
    )
    pm.active_positions["BTC-USDT"] = pos

    # While resting TP1 is still open, _step_closing must NOT race a MARKET close
    await pm._step_closing(pos, time.time())
    assert len(placed) == 0

    # Once TP1 cancels/finishes, close qty must be capped to exchange position (0.40)
    resting_tp1.transition_state(OrderState.CANCELED, time.time())
    await pm._step_closing(pos, time.time())
    assert len(placed) == 1
    assert placed[0]["amount"] == Decimal("0.40")


@pytest.mark.asyncio
async def test_xsec_min_hold_preemption_guard_and_side_cap():
    client = _make_client("ETH-USDT")
    client._leverage_by_pair["ETH-USDT"] = 10
    client.get_balance = MagicMock(return_value=Decimal("1000"))
    client.get_available_balance = MagicMock(return_value=Decimal("1000"))
    md = MagicMock()
    md.ready = True
    md.regime_cache = {"pair_corrs": {"ETH-USDT": 0.8}}
    md.open_risk_meta = {}
    md.get_price_by_type.return_value = Decimal("3000")
    pm = OKXPositionManager(client, md, disaster_stop_multiplier=Decimal("0"))
    pm.stop_position = AsyncMock()
    cfg = _make_pair_cfg(
        "ETH-USDT",
        leverage=10,
        enable_xsec_mom=True,
        xsec_top_k=1,
        xsec_rebal_hours=48,
        xsec_min_hold_hours=48,
        max_positions=1,
        recycle_tp1_slots=False,
    )
    coord = StrategyCoordinator([cfg], client, md, pm)
    ctrl = coord.controllers["ETH-USDT"]

    now = 1_700_200_000.0
    spec = PositionSpec(
        controller_id=cfg.id,
        trading_pair="ETH-USDT",
        side=TradeType.BUY,
        amount=Decimal("0.1"),
        entry_price=Decimal("3000"),
        leverage=10,
        exit_plan=TripleBarrierConfig(stop_loss=Decimal("0.35")),
        mode="XSEC_MOM",
        created_at=now - 3600.0,  # only 1h old (< 48h min_hold)
    )
    pos = ManagedPosition(spec=spec, status=PositionStatus.ACTIVE, cum_open_filled=Decimal("0.1"), cum_open_quote=Decimal("300"))
    pm.active_positions["ETH-USDT"] = pos

    # 1. Rebalance signal rotated out, but min_hold_hours=48 blocks early rotation exit
    ctrl.processed_data = {"signal": 0, "xsec_mom_signal": 0, "regime_dir": 0}
    assert await coord._evaluate_stops(ctrl, now) is False
    pm.stop_position.assert_not_awaited()

    # 2. SWING signal fires, but another unprotected position fills max_positions=1 -> must NOT churn XSEC_MOM
    other_spec = PositionSpec(
        controller_id="okx_pmm_btc",
        trading_pair="BTC-USDT",
        side=TradeType.BUY,
        amount=Decimal("0.01"),
        entry_price=Decimal("90000"),
        leverage=15,
        exit_plan=TripleBarrierConfig(stop_loss=Decimal("0.02")),
        mode="SWING",
    )
    pm.active_positions["BTC-USDT"] = ManagedPosition(spec=other_spec, status=PositionStatus.ACTIVE)
    ctrl.processed_data = {"signal": 1, "xsec_mom_signal": 1, "regime_dir": 1}
    assert await coord._evaluate_stops(ctrl, now) is False
    pm.stop_position.assert_not_awaited()

    # 3. Once slot clears, SWING can preempt XSEC_MOM
    pm.active_positions.pop("BTC-USDT")
    assert await coord._evaluate_stops(ctrl, now) is True
    pm.stop_position.assert_awaited_once_with("ETH-USDT", close_type=CloseType.EARLY_STOP)


@pytest.mark.asyncio
async def test_coordinator_passes_c11_funding_rate_and_equity_cap():
    from controllers.market_making.human_swing import HumanSwingSnapshot

    client = _make_client("BTC-USDT")
    client._leverage_by_pair["BTC-USDT"] = 15
    client._account_balances["USDT"] = Decimal("1000")
    client._account_available_balances["USDT"] = Decimal("1000")
    store = MarketDataStore(client, [CandlesConfig(trading_pair="BTC-USDT", interval="5m", max_records=5)])
    store.funding_info["BTC-USDT"] = FundingInfo(trading_pair="BTC-USDT", rate=Decimal("0.00025"))
    pm = OKXPositionManager(client, store, disaster_stop_multiplier=Decimal("0"))
    pm.open_position = AsyncMock()
    cfg = _make_pair_cfg("BTC-USDT")
    coord = StrategyCoordinator([cfg], client, store, pm)

    captured_fr = {}
    captured_nom = {}

    def _fake_snap(*args, **kwargs):
        captured_fr["funding_rate"] = kwargs.get("funding_rate")
        return HumanSwingSnapshot(
            candle_timestamp=1_700_000_000.0,
            signal=1,
            rsi9=Decimal("25"),
            er4h=Decimal("0.40"),
            regime_dir=1,
            atr15=Decimal("500"),
            atr1h=Decimal("1000"),
            atr4h=Decimal("2000"),
            stop_pct=Decimal("0.01"),
            trail_trig=Decimal("0.015"),
            trail_pb=Decimal("0.006"),
            eff_risk_frac=Decimal("0.015"),
            reason="ok",
            mode="SWING",
        )

    def _fake_notional(*args, **kwargs):
        captured_nom["max_nominal_equity_mult"] = kwargs.get("max_nominal_equity_mult")
        return Decimal("500")

    import nabot.strategy.coordinator as coord_mod

    orig_snap = coord_mod.human_swing_snapshot
    orig_notional = coord_mod.human_swing_notional
    coord_mod.human_swing_snapshot = _fake_snap
    coord_mod.human_swing_notional = _fake_notional
    try:
        from nabot.types import BookTicker

        store.tickers["BTC-USDT"] = BookTicker(
            trading_pair="BTC-USDT",
            best_bid=Decimal("99990"),
            best_ask=Decimal("100010"),
        )
        store.candles.get("BTC-USDT", "5m").load_bulk(_make_candles_rows(5, 300, base_px=100000.0))
        client._ready_flags.update({"trading_rules": True, "balances": True, "positions": True})
        fake_ws = MagicMock()
        fake_ws.is_connected = True
        client._private_ws = fake_ws

        await coord.on_tick(time.time())
        assert captured_fr["funding_rate"] == pytest.approx(0.00025)
        assert captured_nom["max_nominal_equity_mult"] == Decimal("1.5")
    finally:
        coord_mod.human_swing_snapshot = orig_snap
        coord_mod.human_swing_notional = orig_notional


# --- 6. Systemd sd_notify / Watchdog & Exponential Restart Backoff ---

def test_sd_notify_sends_datagram_over_unix_socket(monkeypatch):
    import socket as sock_mod
    import tempfile

    from nabot.runtime.systemd import notify_ready, notify_stopping, notify_watchdog

    with tempfile.TemporaryDirectory(dir="/tmp") as short_dir:
        sock_path = Path(short_dir) / "n.sock"
        with sock_mod.socket(sock_mod.AF_UNIX, sock_mod.SOCK_DGRAM) as srv:
            srv.bind(str(sock_path))
            srv.settimeout(2.0)
            monkeypatch.setenv("NOTIFY_SOCKET", str(sock_path))

            assert notify_ready("running conf_okx_multi") is True
            assert srv.recv(1024).decode("utf-8") == "READY=1\nSTATUS=running conf_okx_multi"

            assert notify_watchdog() is True
            assert srv.recv(1024).decode("utf-8") == "WATCHDOG=1"

            assert notify_stopping() is True
            assert srv.recv(1024).decode("utf-8") == "STOPPING=1"


def test_sd_notify_noop_without_env_and_watchdog_interval(monkeypatch):
    from nabot.runtime.systemd import sd_notify, watchdog_interval_s

    monkeypatch.delenv("NOTIFY_SOCKET", raising=False)
    monkeypatch.delenv("WATCHDOG_USEC", raising=False)
    monkeypatch.delenv("WATCHDOG_PID", raising=False)

    assert sd_notify("READY=1") is False
    assert watchdog_interval_s() is None

    monkeypatch.setenv("WATCHDOG_USEC", "60000000")
    assert watchdog_interval_s() == pytest.approx(30.0)

    monkeypatch.setenv("WATCHDOG_PID", str(os.getpid()))
    assert watchdog_interval_s() == pytest.approx(30.0)

    monkeypatch.setenv("WATCHDOG_PID", str(os.getpid() + 99999))
    assert watchdog_interval_s() is None


def test_nabot_service_has_watchdog_and_backoff_directives():
    unit_path = Path(__file__).resolve().parents[2] / "deploy" / "nabot.service"
    kv = {}
    for line in unit_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("[") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        kv[k.strip()] = v.strip()

    assert kv["Type"] == "notify"
    assert kv["NotifyAccess"] == "main"
    assert kv["WatchdogSec"] == "60"
    assert kv["TimeoutStartSec"] == "120"
    assert kv["StartLimitIntervalSec"] == "0"
    assert kv["Restart"] == "on-failure"
    assert kv["RestartSec"] == "5"
    assert kv["RestartSteps"] == "5"
    assert kv["RestartMaxDelaySec"] == "120"
    assert kv["RestartPreventExitStatus"] == "4 10"

