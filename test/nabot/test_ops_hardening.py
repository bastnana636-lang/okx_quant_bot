"""Operational hardening tests: ambiguous order resolution, retries, disaster stops,
FundingPayment migration, drawdown persistence, health checks, alerts, and credentials.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest
from aioresponses import aioresponses

from nabot.cli.main import ExitCode, _snapshot_health_issues, app
from nabot.execution.models import PositionSpec, TripleBarrierConfig
from nabot.execution.position_manager import OKXPositionManager
from nabot.okx import constants as C
from nabot.okx.client import OKXPerpClient
from nabot.okx.errors import OKXAmbiguousError, OKXRequestError
from nabot.runtime import state as bot_state
from nabot.runtime.alerts import AlertDispatcher
from nabot.runtime.engine import DRAWDOWN_STATE_KEY, EXIT_DRAWDOWN_HALT, read_password_from_credential_dir
from nabot.runtime.logging_setup import rotate_child_log_if_needed
from nabot.storage.db import FundingPaymentRow, LedgerDB
from nabot.types import (
    CloseType,
    ExchangePosition,
    OrderState,
    OrderType,
    PositionAction,
    PositionSide,
    PriceType,
    TrackedOrder,
    TradeFillEvent,
    TradeType,
    TradingRule,
)
from typer.testing import CliRunner


def _make_client() -> OKXPerpClient:
    client = OKXPerpClient(
        api_key="ak",
        secret_key="sk",
        passphrase="pp",
        trading_pairs=["BTC-USDT"],
    )
    client.rest_retry_base_delay_s = 0.001
    client.ambiguous_retry_delay_s = 0.001
    client._contract_sizes["BTC-USDT"] = Decimal("0.01")
    client.trading_rules["BTC-USDT"] = TradingRule(
        trading_pair="BTC-USDT",
        inst_id="BTC-USDT-SWAP",
        contract_size=Decimal("0.01"),
        min_order_size=Decimal("0.01"),
        min_price_increment=Decimal("0.1"),
        min_base_amount_increment=Decimal("0.01"),
    )
    return client


@pytest.mark.asyncio
async def test_place_order_timeout_queries_exchange_and_recovers_open_order():
    client = _make_client()
    try:
        with aioresponses() as mocked:
            mocked.post("https://www.okx.com/api/v5/trade/order", exception=asyncio.TimeoutError())
            mocked.get(
                "https://www.okx.com/api/v5/trade/order?instId=BTC-USDT-SWAP&clOrdId=bnttest1",
                payload={
                    "code": "0",
                    "data": [
                        {
                            "instId": "BTC-USDT-SWAP",
                            "clOrdId": "bnttest1",
                            "ordId": "okx_live_99",
                            "state": "live",
                            "uTime": "1700000000000",
                        }
                    ],
                },
            )
            order = await client.place_order(
                trading_pair="BTC-USDT",
                side=TradeType.BUY,
                order_type=OrderType.LIMIT_MAKER,
                amount=Decimal("0.05"),
                price=Decimal("95000.0"),
                client_order_id="bnttest1",
            )
            assert order.state == OrderState.OPEN
            assert order.exchange_order_id == "okx_live_99"
            assert not order.is_failure
    finally:
        await client.stop()


@pytest.mark.asyncio
async def test_place_order_timeout_confirmed_missing_marks_failed():
    client = _make_client()
    try:
        with aioresponses() as mocked:
            mocked.post("https://www.okx.com/api/v5/trade/order", exception=asyncio.TimeoutError())
            for _ in range(3):
                mocked.get(
                    "https://www.okx.com/api/v5/trade/order?instId=BTC-USDT-SWAP&clOrdId=bntmiss1",
                    payload={"code": "51603", "msg": "Order does not exist", "data": []},
                )
            with pytest.raises(OKXRequestError):
                await client.place_order(
                    trading_pair="BTC-USDT",
                    side=TradeType.BUY,
                    order_type=OrderType.LIMIT_MAKER,
                    amount=Decimal("0.05"),
                    price=Decimal("95000.0"),
                    client_order_id="bntmiss1",
                )
            tracked = client.order_tracker.get("bntmiss1")
            assert tracked is not None
            assert tracked.state == OrderState.FAILED
    finally:
        await client.stop()


@pytest.mark.asyncio
async def test_rest_retry_429_50102_and_write_5xx_classification():
    client = _make_client()
    try:
        with aioresponses() as mocked:
            # 1) 429 retries even for POST
            mocked.post("https://www.okx.com/api/v5/trade/order", status=429, body="rate limited")
            mocked.post(
                "https://www.okx.com/api/v5/trade/order",
                payload={"code": "0", "data": [{"ordId": "okx_429_ok", "sCode": "0", "sMsg": ""}]},
            )
            order = await client.place_order(
                trading_pair="BTC-USDT",
                side=TradeType.BUY,
                order_type=OrderType.LIMIT_MAKER,
                amount=Decimal("0.02"),
                price=Decimal("95000.0"),
                client_order_id="bnt429",
            )
            assert order.exchange_order_id == "okx_429_ok"

            # 2) 50102 triggers server-time resync and retries
            mocked.get(
                "https://www.okx.com/api/v5/account/balance?ccy=USDT%2CUSDC",
                payload={"code": "50102", "msg": "Timestamp request expired", "data": []},
            )
            mocked.get(
                "https://www.okx.com/api/v5/public/time",
                payload={"code": "0", "data": [{"ts": str(int(time.time() * 1000))}]},
            )
            mocked.get(
                "https://www.okx.com/api/v5/account/balance?ccy=USDT%2CUSDC",
                payload={"code": "0", "data": [{"details": [{"ccy": "USDT", "eq": "500", "availEq": "500"}]}]},
            )
            bals = await client.fetch_balances()
            assert bals["USDT"] == Decimal("500")

            # 3) 500 on POST is ambiguous and NOT blindly retried
            mocked.post("https://www.okx.com/api/v5/trade/cancel-order", status=502, body="bad gateway")
            with pytest.raises(OKXAmbiguousError):
                await client.rest_request("POST", C.EP_CANCEL_ORDER, data={"instId": "BTC-USDT-SWAP"}, auth_required=True)

            # 4) Rate limiter buckets are keyed by METHOD + path
            assert f"POST {C.EP_PLACE_ORDER}" in client.rate_limiter._limits
            assert f"GET {C.EP_ORDER_INFO}" in client.rate_limiter._limits
            assert f"POST {C.EP_PLACE_ORDER}" != f"GET {C.EP_ORDER_INFO}"
    finally:
        await client.stop()


@pytest.mark.asyncio
async def test_disaster_stop_rest_methods():
    client = _make_client()
    try:
        with aioresponses() as mocked:
            mocked.post(
                "https://www.okx.com/api/v5/trade/order-algo",
                payload={"code": "0", "data": [{"algoId": "algo_123", "sCode": "0", "sMsg": ""}]},
            )
            algo_id = await client.place_disaster_stop(
                trading_pair="BTC-USDT",
                position_side=TradeType.BUY,
                trigger_price=Decimal("88000.05"),
            )
            assert algo_id == "algo_123"
            req = mocked.requests[("POST", __import__("yarl").URL("https://www.okx.com/api/v5/trade/order-algo"))][0]
            body = json.loads(req.kwargs["data"])
            assert body["ordType"] == "conditional"
            assert body["slTriggerPx"] == "88000.0"
            assert body["slOrdPx"] == "-1"
            assert body["slTriggerPxType"] == "mark"
            assert body["closeFraction"] == "1"
            assert body["algoClOrdId"].startswith(C.DISASTER_ALGO_PREFIX)

            mocked.get(
                "https://www.okx.com/api/v5/trade/orders-algo-pending?ordType=conditional&instType=SWAP",
                payload={
                    "code": "0",
                    "data": [
                        {"algoId": "algo_123", "instId": "BTC-USDT-SWAP", "slTriggerPx": "88000.0", "algoClOrdId": "bnds_abc"},
                        {"algoId": "user_algo", "instId": "BTC-USDT-SWAP", "slTriggerPx": "85000.0", "algoClOrdId": "manual"},
                    ],
                },
            )
            pending = await client.fetch_pending_disaster_stops()
            assert len(pending) == 1
            assert pending[0]["algo_id"] == "algo_123"

            mocked.post(
                "https://www.okx.com/api/v5/trade/cancel-algos",
                payload={"code": "0", "data": [{"algoId": "algo_123", "sCode": "0"}]},
            )
            await client.cancel_algo_orders([("BTC-USDT", "algo_123")])
    finally:
        await client.stop()


class _DisasterStopFakeOKX:
    def __init__(self):
        self.name = "okx_perpetual"
        self.trading_pairs = ["BTC-USDT"]
        self.trading_rules = {
            "BTC-USDT": TradingRule(
                trading_pair="BTC-USDT",
                inst_id="BTC-USDT-SWAP",
                contract_size=Decimal("0.01"),
                min_order_size=Decimal("0.01"),
                min_price_increment=Decimal("0.1"),
                min_base_amount_increment=Decimal("0.01"),
                min_notional_size=Decimal("5"),
            )
        }
        self.account_positions: Dict[str, ExchangePosition] = {}
        self.placed_algos: List[Tuple[str, TradeType, Decimal]] = []
        self.cancelled_algos: List[Tuple[str, str]] = []
        self.pending_algos: List[Dict[str, Any]] = []
        self._seq = 0

    def get_trading_rule(self, pair: str) -> TradingRule:
        return self.trading_rules[pair]

    def get_position(self, pair: str) -> Optional[ExchangePosition]:
        return self.account_positions.get(pair)

    def quantize_order_price(self, pair: str, price: Decimal) -> Decimal:
        step = self.trading_rules[pair].min_price_increment
        return (price / step).to_integral_value() * step

    def quantize_order_amount(self, pair: str, amount: Decimal) -> Decimal:
        rule = self.trading_rules[pair]
        q = (amount // rule.min_base_amount_increment) * rule.min_base_amount_increment
        return q if q >= rule.min_order_size else Decimal("0")

    async def place_order(self, **kwargs) -> TrackedOrder:
        self._seq += 1
        return TrackedOrder(
            client_order_id=f"ord_{self._seq}",
            trading_pair=kwargs["trading_pair"],
            trade_type=kwargs["side"],
            order_type=kwargs["order_type"],
            amount=kwargs["amount"],
            price=kwargs.get("price") or Decimal("0"),
            position_action=kwargs.get("position_action", PositionAction.OPEN),
            state=OrderState.OPEN,
        )

    async def cancel_order(self, trading_pair: str, client_order_id: str) -> bool:
        return True

    async def place_disaster_stop(
        self,
        *,
        trading_pair: str,
        position_side: TradeType,
        trigger_price: Decimal,
        algo_client_id: Optional[str] = None,
    ) -> str:
        self._seq += 1
        algo_id = f"ds_{self._seq}"
        self.placed_algos.append((trading_pair, position_side, trigger_price))
        return algo_id

    async def cancel_algo_orders(self, orders: List[Tuple[str, str]]) -> None:
        self.cancelled_algos.extend(orders)

    async def fetch_pending_disaster_stops(self) -> List[Dict[str, Any]]:
        return list(self.pending_algos)


class _SimpleMarketData:
    def __init__(self, px: Decimal):
        self.px = px

    def get_price_by_type(self, _conn: str, _pair: str, _pt: PriceType) -> Decimal:
        return self.px


@pytest.mark.asyncio
async def test_position_manager_places_persists_and_cancels_disaster_stop(tmp_path: Path):
    okx = _DisasterStopFakeOKX()
    md = _SimpleMarketData(Decimal("100000"))
    db = LedgerDB(db_path=tmp_path / "ds.sqlite")
    try:
        pm = OKXPositionManager(okx, md, ledger=db, disaster_stop_multiplier=Decimal("1.5"))
        spec = PositionSpec(
            controller_id="btc",
            trading_pair="BTC-USDT",
            side=TradeType.BUY,
            amount=Decimal("0.10"),
            entry_price=Decimal("100000"),
            leverage=5,
            exit_plan=TripleBarrierConfig(stop_loss=Decimal("0.04"), take_profit=Decimal("0.08")),
        )
        pos = await pm.open_position(spec)
        assert pos.open_order is not None
        # Fill entry order -> becomes ACTIVE on tick
        pos.open_order.apply_fill(
            TradeFillEvent(
                trade_id="t1",
                client_order_id=pos.open_order.client_order_id,
                exchange_order_id="e1",
                trading_pair="BTC-USDT",
                trade_type=TradeType.BUY,
                order_type=OrderType.LIMIT_MAKER,
                fill_price=Decimal("100000"),
                fill_base_amount=Decimal("0.10"),
                fill_quote_amount=Decimal("10000"),
                fee_quote=Decimal("2"),
                fee_asset="USDT",
                timestamp=time.time(),
            )
        )
        okx.account_positions["BTC-USDT"] = ExchangePosition(
            trading_pair="BTC-USDT",
            position_side=PositionSide.LONG,
            amount=Decimal("0.10"),
            entry_price=Decimal("100000"),
        )
        await pm.on_tick(time.time())

        # Strategy SL is 4%, disaster stop is 1.5 * 4% = 6% below entry -> 94000
        assert len(okx.placed_algos) == 1
        assert okx.placed_algos[0] == ("BTC-USDT", TradeType.BUY, Decimal("94000.0"))
        assert pos.disaster_stop_algo_id is not None

        # Simulate restart recovery: disaster_stop_algo_id is restored from SQLite
        pm2 = OKXPositionManager(okx, md, ledger=db, disaster_stop_multiplier=Decimal("1.5"))
        assert pm2.recover_from_db() == 1
        rec = pm2.get_active("BTC-USDT")
        assert rec is not None
        assert rec.disaster_stop_algo_id == pos.disaster_stop_algo_id

        # Orphan disaster stop cleanup on sync_disaster_stops
        okx.pending_algos = [
            {"algo_id": rec.disaster_stop_algo_id, "trading_pair": "BTC-USDT", "trigger_price": Decimal("94000.0")},
            {"algo_id": "orphan_1", "trading_pair": "ETH-USDT", "trigger_price": Decimal("2000.0")},
        ]
        await pm2.sync_disaster_stops()
        assert ("ETH-USDT", "orphan_1") in okx.cancelled_algos

        # When position closes, disaster stop is cancelled
        await pm2.stop_position("BTC-USDT", close_type=CloseType.EARLY_STOP)
        assert rec.close_order is not None
        rec.close_order.apply_fill(
            TradeFillEvent(
                trade_id="t2",
                client_order_id=rec.close_order.client_order_id,
                exchange_order_id="e2",
                trading_pair="BTC-USDT",
                trade_type=TradeType.SELL,
                order_type=OrderType.MARKET,
                fill_price=Decimal("100100"),
                fill_base_amount=Decimal("0.10"),
                fill_quote_amount=Decimal("10010"),
                fee_quote=Decimal("2"),
                fee_asset="USDT",
                timestamp=time.time(),
            )
        )
        await pm2.on_tick(time.time())
        assert ("BTC-USDT", pos.disaster_stop_algo_id) in okx.cancelled_algos
    finally:
        db.close()


def test_funding_payment_legacy_pk_migration_and_multi_pair_same_ts(tmp_path: Path):
    db_file = tmp_path / "legacy.sqlite"
    # Create legacy FundingPayment table with single-column PK (timestamp)
    con = sqlite3.connect(db_file)
    con.execute(
        'CREATE TABLE "FundingPayment" ('
        "timestamp BIGINT NOT NULL, config_file_path TEXT NOT NULL, market TEXT NOT NULL, "
        "rate FLOAT NOT NULL, symbol TEXT NOT NULL, amount FLOAT NOT NULL, PRIMARY KEY (timestamp))"
    )
    con.execute(
        'INSERT INTO "FundingPayment" VALUES (1700000000000, "conf_okx_multi.yml", "okx_perpetual", 0.0001, "BTC-USDT", -1.25)'
    )
    con.commit()
    con.close()

    # Opening LedgerDB migrates PK to (timestamp, market, symbol) and preserves legacy rows
    db = LedgerDB(db_path=db_file)
    try:
        ts = 1700000000.0
        # Same timestamp for ETH-USDT and SOL-USDT must all be stored, while duplicate BTC-USDT is ignored
        db.record_funding_payment(trading_pair="BTC-USDT", rate=0.0001, amount=-1.25, timestamp_s=ts)
        db.record_funding_payment(trading_pair="ETH-USDT", rate=0.0002, amount=-0.80, timestamp_s=ts)
        db.record_funding_payment(trading_pair="SOL-USDT", rate=-0.0001, amount=0.45, timestamp_s=ts)
        with db.session() as sess:
            rows = sess.query(FundingPaymentRow).order_by(FundingPaymentRow.symbol.asc()).all()
            assert [r.symbol for r in rows] == ["BTC-USDT", "ETH-USDT", "SOL-USDT"]
    finally:
        db.close()


def test_runtime_state_drawdown_persistence_and_reset_cli(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("OKX_TRADER_ROOT", str(tmp_path))
    db = LedgerDB(db_name="conf_okx_multi")
    try:
        db.set_runtime_state(
            DRAWDOWN_STATE_KEY,
            {"max_global_pnl": "250.5", "global_halted": True, "controllers": {"btc": {"max_pnl_quote": "100", "halted": True}}},
        )
        loaded = db.get_runtime_state(DRAWDOWN_STATE_KEY)
        assert loaded is not None
        assert loaded["global_halted"] is True
        assert EXIT_DRAWDOWN_HALT == 10
    finally:
        db.close()

    runner = CliRunner()
    res = runner.invoke(app, ["reset-drawdown", "conf_okx_multi"])
    assert res.exit_code == 0
    db2 = LedgerDB(db_name="conf_okx_multi")
    try:
        assert db2.get_runtime_state(DRAWDOWN_STATE_KEY) is None
    finally:
        db2.close()


def test_health_issues_credentials_alerts_and_log_rotation(tmp_path: Path, monkeypatch):
    now = 1_700_000_100.0
    healthy_snap = {
        "updated_at": now - 2.0,
        "health": {
            "ws": {
                "private": {"connected": True, "last_recv_age_s": 5.0, "reconnects": 0},
                "public": {"connected": True, "last_recv_age_s": 1.0, "reconnects": 0},
            },
            "reconcile_ok": True,
            "drawdown_halted": False,
        },
    }
    assert _snapshot_health_issues(healthy_snap, now=now) == []

    degraded_snap = {
        "updated_at": now - 45.0,
        "health": {
            "ws": {"private": {"connected": False, "last_recv_age_s": 90.0, "reconnects": 3}},
            "reconcile_ok": False,
            "last_reconcile_error": "timeout",
            "drawdown_halted": True,
        },
    }
    issues = _snapshot_health_issues(degraded_snap, now=now)
    assert any("stale" in x for x in issues)
    assert any("ws:private disconnected" in x for x in issues)
    assert any("reconcile failing" in x for x in issues)
    assert any("drawdown halted" in x for x in issues)
    assert ExitCode.DEGRADED == 5

    # systemd LoadCredential support
    cred_dir = tmp_path / "creds"
    cred_dir.mkdir()
    (cred_dir / "hbot_password").write_text("secret-from-systemd\n", encoding="utf-8")
    monkeypatch.setenv("CREDENTIALS_DIRECTORY", str(cred_dir))
    assert read_password_from_credential_dir() == "secret-from-systemd"

    # Alert payload formatting (Feishu vs generic)
    feishu = AlertDispatcher(bot_name="b", webhook_url="https://open.feishu.cn/open-apis/bot/v2/hook/xyz")
    assert feishu._build_webhook_payload("ERROR", "T", "M", "FULL")["msg_type"] == "text"
    generic = AlertDispatcher(bot_name="b", webhook_url="https://example.com/hook")
    assert generic._build_webhook_payload("ERROR", "T", "M", "FULL")["level"] == "ERROR"

    # Cross-platform stop sentinel & child log rotation
    monkeypatch.setenv("OKX_TRADER_ROOT", str(tmp_path))
    assert not bot_state.has_stop_request()
    bot_state.request_stop_file(12345)
    assert bot_state.has_stop_request()
    bot_state.clear_stop_request()
    assert not bot_state.has_stop_request()

    child_log = tmp_path / "bot.log"
    child_log.write_bytes(b"x" * 2048)
    rotate_child_log_if_needed(child_log, max_bytes=1024, backups=2)
    assert not child_log.exists()
    assert (tmp_path / "bot.log.1").is_file()
