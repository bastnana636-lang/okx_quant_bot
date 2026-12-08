"""Phase 2 unit tests: OKX auth, client REST/WS, ctVal precision, candles, and MarketDataStore."""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal

import pytest
from aioresponses import aioresponses

from banot.market.candles import SharedCandleStore, parse_okx_candle_row
from banot.market.store import MarketDataStore
from banot.okx import constants as C
from banot.okx.auth import OKXAuth
from banot.okx.client import OKXPerpClient, get_position_amount, inst_id_to_pair
from banot.types import (
    CandlesConfig,
    OrderState,
    OrderType,
    PositionAction,
    PositionMode,
    PriceType,
    TradeType,
)


def test_okx_auth_headers_and_demo_flag():
    auth = OKXAuth("k", "s", "p", is_demo=True)
    headers = auth.rest_headers("GET", C.EP_ACCOUNT_BALANCE, params={"ccy": "USDT,USDC"})
    assert headers["OK-ACCESS-KEY"] == "k"
    assert headers["OK-ACCESS-PASSPHRASE"] == "p"
    assert headers["OK-ACCESS-SIGN"]
    assert headers["OK-ACCESS-TIMESTAMP"].endswith("Z")
    assert headers["x-simulated-trading"] == "1"

    ws_args = auth.ws_login_args()
    assert len(ws_args) == 1
    assert ws_args[0]["apiKey"] == "k"
    assert ws_args[0]["sign"]


def test_inst_id_to_pair_and_exact_ctval_amount():
    assert inst_id_to_pair("BTC-USDT-SWAP") == "BTC-USDT"
    assert inst_id_to_pair("AVAX-USDT-SWAP") == "AVAX-USDT"
    assert inst_id_to_pair("SUI-USDT-SWAP") == "SUI-USDT"

    # Regression: 60 contracts * 0.01 ctVal must be exact Decimal("0.6"), never truncated to integer
    msg = {
        "instId": "BTC-USDT-SWAP",
        "pos": "60",
        "ctVal": "0.01",
        "notionalUsd": "66000",
        "avgPx": "100000",
        "markPx": "110000",
    }
    assert get_position_amount(msg, {"BTC-USDT": Decimal("0.01")}, "BTC-USDT") == Decimal("0.6")


@pytest.mark.asyncio
async def test_okx_client_rules_balance_positions_orders_and_batch_fills():
    client = OKXPerpClient(
        api_key="ak",
        secret_key="sk",
        passphrase="pp",
        trading_pairs=["BTC-USDT", "ETH-USDT"],
    )
    try:
        with aioresponses() as mocked:
            mocked.get(
                "https://www.okx.com/api/v5/public/instruments?instType=SWAP",
                payload={
                    "code": "0",
                    "data": [
                        {
                            "instType": "SWAP",
                            "ctType": "linear",
                            "state": "live",
                            "instId": "BTC-USDT-SWAP",
                            "ctValCcy": "BTC",
                            "settleCcy": "USDT",
                            "ctVal": "0.01",
                            "minSz": "1",
                            "lotSz": "1",
                            "tickSz": "0.1",
                        },
                        {
                            "instType": "SWAP",
                            "ctType": "linear",
                            "state": "live",
                            "instId": "ETH-USDT-SWAP",
                            "ctValCcy": "ETH",
                            "settleCcy": "USDT",
                            "ctVal": "0.1",
                            "minSz": "1",
                            "lotSz": "1",
                            "tickSz": "0.01",
                        },
                    ],
                },
            )
            rules = await client.load_trading_rules()
            assert "BTC-USDT" in rules
            assert client.quantize_order_price("BTC-USDT", Decimal("100000.19")) == Decimal("100000.1")
            assert client.quantize_order_amount("BTC-USDT", Decimal("0.056")) == Decimal("0.05")
            assert client.format_amount_to_size("BTC-USDT", Decimal("0.05")) == Decimal("5")

            mocked.get(
                "https://www.okx.com/api/v5/account/balance?ccy=USDT%2CUSDC",
                payload={
                    "code": "0",
                    "data": [{"details": [{"ccy": "USDT", "eq": "10500.5", "availEq": "9200.25"}]}],
                },
            )
            await client.fetch_balances()
            assert client.get_balance("USDT") == Decimal("10500.5")
            assert client.get_available_balance("USDT") == Decimal("9200.25")

            mocked.get(
                "https://www.okx.com/api/v5/account/positions?instType=SWAP",
                payload={
                    "code": "0",
                    "data": [
                        {
                            "instId": "BTC-USDT-SWAP",
                            "posSide": "net",
                            "pos": "-15",
                            "avgPx": "98000",
                            "upl": "120.5",
                            "lever": "15",
                            "markPx": "97200",
                        }
                    ],
                },
            )
            await client.fetch_positions()
            pos = client.get_position("BTC-USDT")
            assert pos is not None
            assert pos.amount == Decimal("-0.15")
            assert pos.entry_price == Decimal("98000")

            # Place order (post_only)
            mocked.post(
                "https://www.okx.com/api/v5/trade/order",
                payload={"code": "0", "data": [{"ordId": "okx_ord_1", "sCode": "0", "sMsg": ""}]},
            )
            order = await client.place_order(
                trading_pair="BTC-USDT",
                side=TradeType.BUY,
                order_type=OrderType.LIMIT_MAKER,
                amount=Decimal("0.05"),
                price=Decimal("97000.1"),
                position_action=PositionAction.OPEN,
                leverage=15,
            )
            assert order.client_order_id.startswith("bnt")
            assert len(order.client_order_id) <= 32
            assert order.exchange_order_id == "okx_ord_1"
            assert order.state == OrderState.OPEN

            # Verify payload had post_only, net, sz="5", no Hummingbot referer
            req_calls = mocked.requests[("POST", __import__("yarl").URL("https://www.okx.com/api/v5/trade/order"))]
            sent_body = json.loads(req_calls[0].kwargs["data"])
            assert sent_body["ordType"] == "post_only"
            assert sent_body["posSide"] == "net"
            assert sent_body["sz"] == "5"
            assert "referer" not in req_calls[0].kwargs["headers"]

            # Simulate private WS fill event
            await client._handle_private_ws_message(
                {
                    "arg": {"channel": "orders", "instType": "SWAP"},
                    "data": [
                        {
                            "clOrdId": order.client_order_id,
                            "ordId": "okx_ord_1",
                            "state": "filled",
                            "fillSz": "5",
                            "fillPx": "97000.1",
                            "fillFee": "-0.97",
                            "fillFeeCcy": "USDT",
                            "tradeId": "tr_1",
                            "uTime": "1700000001000",
                        }
                    ],
                }
            )
            assert order.state == OrderState.FILLED
            assert order.executed_amount_base == Decimal("0.05")
            assert order.cumulative_fee_paid_quote == Decimal("0.97")

            # Concurrent get_last_traded_prices should deduplicate into ONE REST call
            mocked.get(
                "https://www.okx.com/api/v5/market/tickers?instType=SWAP",
                payload={
                    "code": "0",
                    "data": [
                        {"instId": "BTC-USDT-SWAP", "last": "97100"},
                        {"instId": "ETH-USDT-SWAP", "last": "3200"},
                    ],
                },
            )
            r1, r2 = await asyncio.gather(
                client.get_last_traded_prices(),
                client.get_last_traded_prices(),
            )
            assert r1["BTC-USDT"] == Decimal("97100")
            assert r2["ETH-USDT"] == Decimal("3200")
    finally:
        await client.stop()


@pytest.mark.asyncio
async def test_candles_store_and_market_data_store():
    client = OKXPerpClient(
        api_key="ak",
        secret_key="sk",
        passphrase="pp",
        trading_pairs=["BTC-USDT"],
    )
    configs = [CandlesConfig(trading_pair="BTC-USDT", interval="5m", max_records=50)]
    store = MarketDataStore(client, configs)
    try:
        with aioresponses() as mocked:
            # OKX returns newest-first candles
            raw_candles = [
                [str((1700000000 + i * 300) * 1000), "100", "105", "95", "102", "10", "10", "1000", "1"]
                for i in reversed(range(35))
            ]
            mocked.get(
                "https://www.okx.com/api/v5/market/candles?bar=5m&instId=BTC-USDT-SWAP&limit=52",
                payload={"code": "0", "data": raw_candles},
            )
            await store.candles.preload_all()
            ser = store.candles.get("BTC-USDT", "5m")
            assert ser is not None
            assert len(ser) == 35
            arr = store.get_candles_array("BTC-USDT", "5m")
            assert arr.shape == (35, 5)
            assert arr[0, 0] < arr[-1, 0]  # chronological ascending

            # WS update on same candle updates in place; newer candle appends
            await store.candles._handle_ws_message(
                {
                    "arg": {"channel": "candle5m", "instId": "BTC-USDT-SWAP"},
                    "data": [[str((1700000000 + 35 * 300) * 1000), "102", "108", "101", "107", "20", "20", "2000", "0"]],
                }
            )
            assert len(ser) == 36
            assert ser.as_array()[-1, 4] == 107.0

            # Public WS BBO, mark-price, funding-rate
            await store._handle_public_ws_message(
                {
                    "arg": {"channel": "bbo-tbt", "instId": "BTC-USDT-SWAP"},
                    "data": [{"bids": [["99990", "5"]], "asks": [["100010", "3"]]}],
                }
            )
            assert store.get_price_by_type("okx_perpetual", "BTC-USDT", PriceType.MidPrice) == Decimal("100000")

            await store._handle_public_ws_message(
                {
                    "arg": {"channel": "funding-rate", "instId": "BTC-USDT-SWAP"},
                    "data": [{"fundingRate": "0.0002", "nextFundingTime": "1700028800000"}],
                }
            )
            mocked.get(
                "https://www.okx.com/api/v5/public/funding-rate-history?instId=BTC-USDT-SWAP&limit=90",
                payload={
                    "code": "0",
                    "data": [{"fundingRate": "0.00005"} for _ in range(15)]
                    + [{"fundingRate": "0.00010"} for _ in range(15)],
                },
            )
            fr, fz = await store.get_funding_rate_and_z("BTC-USDT", now=1700005000.0)
            assert fr == pytest.approx(0.0002)
            assert fz > 4.0
    finally:
        await client.stop()
