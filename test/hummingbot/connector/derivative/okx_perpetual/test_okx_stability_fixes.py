import asyncio
import sys
import types
from collections import deque
from decimal import Decimal
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
from bidict import bidict

import hummingbot.connector.derivative.okx_perpetual.okx_perpetual_constants as CONSTANTS
from hummingbot.connector.derivative.okx_perpetual.okx_perpetual_api_order_book_data_source import (
    OkxPerpetualAPIOrderBookDataSource,
)
from hummingbot.connector.derivative.okx_perpetual.okx_perpetual_derivative import OkxPerpetualDerivative
from hummingbot.connector.derivative.okx_perpetual.okx_perpetual_user_stream_data_source import (
    OkxPerpetualUserStreamDataSource,
)
from hummingbot.connector.derivative.position import Position
from hummingbot.core.data_type.common import PositionSide
from hummingbot.core.event.events import MarketEvent
from hummingbot.core.web_assistant.connections.data_types import WSPlainTextRequest
from hummingbot.data_feed.market_data_provider import MarketDataProvider
from hummingbot.strategy_v2.executors.data_types import ConnectorPair


def _make_ohlcv_deque(n: int, interval_s: int, now: float, base: float = 100.0) -> deque:
    end_ts = int(now // interval_s) * interval_s - interval_s
    rows = []
    for i in range(n):
        ts = float(end_ts - (n - 1 - i) * interval_s)
        c = base + i * 0.25
        rows.append([ts, c - 0.1, c + 0.3, c - 0.3, c, 10.0, 0.0, 0.0, 0.0, 0.0])
    return deque(rows)


class OkxStabilityFixesTest(IsolatedAsyncioTestCase):
    def _build_connector(self, pairs=None) -> OkxPerpetualDerivative:
        pairs = pairs or ["BTC-USDT", "ETH-USDT", "SOL-USDT"]
        connector = OkxPerpetualDerivative(
            okx_perpetual_api_key="test_key",
            okx_perpetual_secret_key="test_secret",
            okx_perpetual_passphrase="test_passphrase",
            trading_pairs=pairs,
            trading_required=False,
        )
        connector._set_trading_pair_symbol_map(bidict({f"{pair}-SWAP": pair for pair in pairs}))
        return connector

    async def test_update_all_funding_payments_batches_single_bills_call_and_uses_per_pair_rate(self):
        connector = self._build_connector(["BTC-USDT", "ETH-USDT", "SOL-USDT"])
        connector._last_funding_fee_payment_ts = {
            "BTC-USDT": 1000,
            "ETH-USDT": 1000,
            "SOL-USDT": 1000,
        }
        connector._orderbook_ds._last_rates["BTC-USDT"] = Decimal("0.00012")
        connector._orderbook_ds._last_rates["ETH-USDT"] = Decimal("-0.00008")

        events = []
        connector.trigger_event = MagicMock(side_effect=lambda event_type, ev: events.append((event_type, ev)))

        poll_ts = [2000]

        async def fake_api_get(**kwargs):
            ts_str = str(poll_ts[0])
            return {
                "data": [
                    {"instId": "BTC-USDT-SWAP", "ts": ts_str, "type": "8", "pnl": "0.15"},
                    {"instId": "ETH-USDT-SWAP", "ts": ts_str, "type": "8", "pnl": "-0.05"},
                ]
            }

        connector._api_get = AsyncMock(side_effect=fake_api_get)

        await connector._update_all_funding_payments(fire_event_on_new=True)
        self.assertEqual(1, connector._api_get.call_count)
        self.assertEqual(2, len(events))
        self.assertEqual(MarketEvent.FundingPaymentCompleted, events[0][0])
        rates_by_pair = {ev.trading_pair: ev.funding_rate for _, ev in events}
        self.assertEqual(Decimal("0.00012"), rates_by_pair["BTC-USDT"])
        self.assertEqual(Decimal("-0.00008"), rates_by_pair["ETH-USDT"])

        # Second poll must issue a fresh REST call (no stale multi-second cache).
        poll_ts[0] = 3000
        await connector._update_all_funding_payments(fire_event_on_new=True)
        self.assertEqual(2, connector._api_get.call_count)
        self.assertEqual(4, len(events))

    def test_emit_funding_payment_event_baselines_missing_timestamp_without_emitting(self):
        connector = self._build_connector(["SOL-USDT"])
        events = []
        connector.trigger_event = MagicMock(side_effect=lambda event_type, ev: events.append((event_type, ev)))

        connector._emit_funding_payment_event(
            trading_pair="SOL-USDT",
            timestamp=1795593601812,
            funding_rate=Decimal("0.0001"),
            payment_amount=Decimal("0.00075"),
            fire_event_on_new=True,
        )
        self.assertEqual(0, len(events))
        self.assertEqual(1795593601812, connector._last_funding_fee_payment_ts["SOL-USDT"])

        # Duplicate historical poll does nothing.
        connector._emit_funding_payment_event(
            trading_pair="SOL-USDT",
            timestamp=1795593601812,
            funding_rate=Decimal("0.0001"),
            payment_amount=Decimal("0.00075"),
            fire_event_on_new=True,
        )
        self.assertEqual(0, len(events))

        # Newer settlement emits normally.
        connector._emit_funding_payment_event(
            trading_pair="SOL-USDT",
            timestamp=1795622400000,
            funding_rate=Decimal("0.00015"),
            payment_amount=Decimal("0.0012"),
            fire_event_on_new=True,
        )
        self.assertEqual(1, len(events))
        self.assertEqual(Decimal("0.00015"), events[0][1].funding_rate)

    async def test_update_positions_multi_pair_uses_single_swap_call_and_filters_unknown(self):
        connector = self._build_connector(["BTC-USDT", "ETH-USDT"])
        eth_key = connector._perpetual_trading.position_key("ETH-USDT", PositionSide.LONG)
        connector._perpetual_trading.set_position(
            eth_key,
            Position("ETH-USDT", PositionSide.LONG, Decimal("0"), Decimal("2000"), Decimal("1"), Decimal("3")),
        )
        connector._api_get = AsyncMock(
            return_value={
                "data": [
                    {
                        "instId": "BTC-USDT-SWAP",
                        "posSide": "net",
                        "pos": "2",
                        "ctVal": "0.01",
                        "avgPx": "90000",
                        "lever": "3",
                        "upl": "12.5",
                    },
                    {
                        "instId": "UNKNOWN-USDT-SWAP",
                        "posSide": "net",
                        "pos": "5",
                        "ctVal": "1",
                        "avgPx": "10",
                        "lever": "3",
                        "upl": "0",
                    },
                ]
            }
        )

        await connector._update_positions()
        self.assertEqual(1, connector._api_get.call_count)
        self.assertEqual({"instType": "SWAP"}, connector._api_get.call_args.kwargs["params"])
        self.assertNotIn(eth_key, connector._perpetual_trading.account_positions)
        btc_key = connector._perpetual_trading.position_key("BTC-USDT", PositionSide.LONG)
        self.assertIn(btc_key, connector._perpetual_trading.account_positions)
        self.assertEqual(1, len(connector._perpetual_trading.account_positions))

    async def test_update_trade_history_multi_pair_batches_and_keeps_last_timestamp(self):
        connector = self._build_connector(["BTC-USDT", "ETH-USDT"])
        connector._last_trade_history_timestamp = 1795600000.0
        connector._api_get = AsyncMock(return_value={"data": []})

        await connector._update_trade_history()
        self.assertEqual(1, connector._api_get.call_count)
        self.assertEqual(
            {"instType": "SWAP", "limit": 100, "begin": 1795600000000},
            connector._api_get.call_args.kwargs["params"],
        )
        self.assertEqual(1795600000.0, connector._last_trade_history_timestamp)

    async def test_get_last_traded_price_coalesces_concurrent_multi_pair_calls(self):
        connector = self._build_connector(["BTC-USDT", "ETH-USDT"])

        async def slow_tickers(**kwargs):
            await asyncio.sleep(0.01)
            return {
                "data": [
                    {"instId": "BTC-USDT-SWAP", "last": "95000.5"},
                    {"instId": "ETH-USDT-SWAP", "last": "3200.25"},
                ]
            }

        connector._api_get = AsyncMock(side_effect=slow_tickers)

        prices = await asyncio.gather(
            connector._get_last_traded_price("BTC-USDT"),
            connector._get_last_traded_price("ETH-USDT"),
        )
        self.assertEqual([95000.5, 3200.25], prices)
        self.assertEqual(1, connector._api_get.call_count)

    async def test_orderbook_and_user_stream_ws_fixes(self):
        connector = self._build_connector(["BTC-USDT", "ETH-USDT"])
        ob_ds = OkxPerpetualAPIOrderBookDataSource(
            trading_pairs=["BTC-USDT", "ETH-USDT"],
            connector=connector,
            api_factory=connector._web_assistants_factory,
        )
        channel = ob_ds._channel_originating_message(
            {"arg": {"channel": CONSTANTS.WS_FUNDING_INFO_CHANNEL}, "data": [{}]}
        )
        self.assertEqual(ob_ds._funding_info_messages_queue_key, channel)

        out_q = asyncio.Queue()
        await ob_ds._parse_funding_info_message(
            {
                "arg": {"channel": CONSTANTS.WS_FUNDING_INFO_CHANNEL, "instId": "ETH-USDT-SWAP"},
                "data": [{"nextFundingTime": "1795622400000", "fundingRate": "0.00021"}],
            },
            out_q,
        )
        self.assertEqual(Decimal("0.00021"), ob_ds._last_rates["ETH-USDT"])

        sent_ob = []

        class _DoneLoop(Exception):
            pass

        ws_ob = MagicMock()
        ws_ob.send = AsyncMock(side_effect=lambda req: (sent_ob.append(req), (_ for _ in ()).throw(_DoneLoop())))
        with patch.object(
            OkxPerpetualAPIOrderBookDataSource.__mro__[1],
            "_process_websocket_messages",
            new=AsyncMock(side_effect=asyncio.TimeoutError),
        ):
            with self.assertRaises(_DoneLoop):
                await ob_ds._process_websocket_messages(ws_ob)
        self.assertIsInstance(sent_ob[0], WSPlainTextRequest)
        self.assertEqual(CONSTANTS.WS_PING_REQUEST, sent_ob[0].payload)

        user_ds = OkxPerpetualUserStreamDataSource(
            auth=connector.authenticator,
            api_factory=connector._web_assistants_factory,
        )
        sent_user = []
        ws_user = MagicMock()
        ws_user.send = AsyncMock(side_effect=lambda req: (sent_user.append(req), (_ for _ in ()).throw(_DoneLoop())))
        with patch.object(
            OkxPerpetualUserStreamDataSource.__mro__[1],
            "_process_websocket_messages",
            new=AsyncMock(side_effect=asyncio.TimeoutError),
        ):
            with self.assertRaises(_DoneLoop):
                await user_ds._process_websocket_messages(ws_user, asyncio.Queue())
        self.assertIsInstance(sent_user[0], WSPlainTextRequest)
        self.assertEqual(CONSTANTS.WS_PING_REQUEST, sent_user[0].payload)

    async def test_mark_and_index_price_queues_stay_bounded_when_unconsumed(self):
        connector = self._build_connector(["BTC-USDT"])
        ob_ds = OkxPerpetualAPIOrderBookDataSource(
            trading_pairs=["BTC-USDT"],
            connector=connector,
            api_factory=connector._web_assistants_factory,
        )
        cap = ob_ds._UNCONSUMED_PRICE_QUEUE_MAXSIZE
        mark_q = ob_ds._message_queue[ob_ds._mark_price_queue_key]
        index_q = ob_ds._message_queue[ob_ds._index_price_queue_key]

        for i in range(cap * 5):
            mark_msg = {"arg": {"channel": CONSTANTS.WS_MARK_PRICE_CHANNEL}, "data": [{"markPx": str(60000 + i)}]}
            index_msg = {"arg": {"channel": CONSTANTS.WS_INDEX_TICKERS_CHANNEL}, "data": [{"idxPx": str(60000 + i)}]}
            mark_q.put_nowait(mark_msg)
            index_q.put_nowait(index_msg)

        self.assertEqual(cap, mark_q.qsize())
        self.assertEqual(cap, index_q.qsize())
        # Oldest entries were evicted; the newest tail remains available.
        items = [mark_q.get_nowait()["data"][0]["markPx"] for _ in range(cap)]
        self.assertEqual(str(60000 + cap * 5 - 1), items[-1])
        self.assertEqual(str(60000 + cap * 4), items[0])

    async def test_market_data_provider_safe_prices_logs_exception_type_and_routes_existing_connector(self):
        provider = MarketDataProvider(connectors={})
        connector = MagicMock()

        async def slow_price(**kwargs):
            await asyncio.sleep(1.0)
            return "95000.0"

        connector._get_last_traded_price = AsyncMock(side_effect=slow_price)
        provider.connectors["okx_perpetual"] = connector
        provider._rates_required.add_or_update(
            "okx_perpetual",
            ConnectorPair(connector_name="okx_perpetual", trading_pair="BTC-USDT"),
        )

        with patch("hummingbot.data_feed.market_data_provider.logging.error") as mock_log_err:
            res = await provider._safe_get_last_traded_prices(connector, ["BTC-USDT"], timeout=0.02)
        self.assertEqual({}, res)
        logged = mock_log_err.call_args[0][0]
        self.assertIn("TimeoutError", logged)

        # Verify update_rates_task uses get_connector_with_fallback (does not create duplicate _non_trading_connectors).
        connector._get_last_traded_price = AsyncMock(return_value="95000.0")
        provider.get_connector_with_fallback = MagicMock(wraps=provider.get_connector_with_fallback)
        sleep_calls = 0

        async def stop_after_one_tick(_delay):
            nonlocal sleep_calls
            sleep_calls += 1
            if sleep_calls >= 1:
                raise asyncio.CancelledError

        with patch("hummingbot.data_feed.market_data_provider.RateOracle.get_instance", return_value=MagicMock()), \
                patch("asyncio.sleep", side_effect=stop_after_one_tick):
            with self.assertRaises(asyncio.CancelledError):
                await provider.update_rates_task()

        provider.get_connector_with_fallback.assert_called_with("okx_perpetual")
        self.assertEqual(0, len(provider._non_trading_connectors))

    def test_pmm_simple_shared_regime_cache_reuses_calculation_across_controllers(self):
        from controllers.market_making import human_swing as hs_mod
        from controllers.market_making.pmm_simple import PMMSimpleConfig, PMMSimpleController

        now = 1800000000.0

        def make_feed(interval_s):
            feed = types.SimpleNamespace(_candles=_make_ohlcv_deque(80, interval_s, now))
            return feed

        provider = types.SimpleNamespace(
            candles_feeds={
                "okx_perpetual_BTC-USDT_1h": make_feed(3600),
                "okx_perpetual_BTC-USDT_4h": make_feed(14400),
                "okx_perpetual_ETH-USDT_1h": make_feed(3600),
                "okx_perpetual_ETH-USDT_4h": make_feed(14400),
            }
        )

        c1 = PMMSimpleController.__new__(PMMSimpleController)
        c1.config = PMMSimpleConfig(id="btc", trading_pair="BTC-USDT", signal_mode="human_swing")
        c1.market_data_provider = provider

        c2 = PMMSimpleController.__new__(PMMSimpleController)
        c2.config = PMMSimpleConfig(id="eth", trading_pair="ETH-USDT", signal_mode="human_swing")
        c2.market_data_provider = provider

        with patch.object(hs_mod, "compute_market_breadth_with_prev", wraps=hs_mod.compute_market_breadth_with_prev) as spy_breadth:
            b1 = c1._get_shared_human_swing_regime(now)
            b2 = c2._get_shared_human_swing_regime(now)
            self.assertEqual(b1, b2)
            self.assertEqual(1, spy_breadth.call_count)

            # Mutating latest candle timestamp invalidates the shared cache.
            provider.candles_feeds["okx_perpetual_ETH-USDT_1h"]._candles[-1][0] += 3600
            _ = c2._get_shared_human_swing_regime(now)
            self.assertEqual(2, spy_breadth.call_count)

    async def test_fetch_all_swap_last_traded_prices_skips_empty_last(self):
        connector = self._build_connector(["BTC-USDT", "ETH-USDT"])
        connector._api_get = AsyncMock(return_value={
            "data": [
                {"instId": "BTC-USDT-SWAP", "last": "46500.5"},
                {"instId": "NEWCOIN-USDT-SWAP", "last": ""},
                {"instId": "NONECOIN-USDT-SWAP", "last": None},
                {"instId": "ETH-USDT-SWAP", "last": "1540.25"},
            ]
        })
        prices = await connector._fetch_all_swap_last_traded_prices()
        self.assertEqual({"BTC-USDT": 46500.5, "ETH-USDT": 1540.25}, prices)
