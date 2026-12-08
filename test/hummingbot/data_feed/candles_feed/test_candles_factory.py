import importlib
import os
import unittest
from types import SimpleNamespace

import hummingbot.data_feed.candles_feed as candles_feed_pkg
from hummingbot.connector.derivative.okx_perpetual import okx_perpetual_web_utils
from hummingbot.core.api_throttler.async_throttler import AsyncThrottler
from hummingbot.data_feed.candles_feed.candles_factory import CandlesFactory
from hummingbot.data_feed.candles_feed.data_types import CandlesConfig
from hummingbot.data_feed.candles_feed.okx_perpetual_candles import (
    OKXPerpetualCandles,
    constants as okx_candles_constants,
)


class TestCandlesFactory(unittest.TestCase):
    def test_get_okx_candles_perpetuals(self):
        candles = CandlesFactory.get_candle(CandlesConfig(
            connector="okx_perpetual",
            trading_pair="BTC-USDT",
            interval="1m"
        ))
        self.assertIsInstance(candles, OKXPerpetualCandles)
        candles.stop()

    def test_get_non_existing_candles(self):
        with self.assertRaises(Exception):
            CandlesFactory.get_candle(CandlesConfig(
                connector="hbot",
                trading_pair="BTC-USDT",
                interval="1m"
            ))

    def test_get_candle_without_connector_creates_own_throttler(self):
        candles = CandlesFactory.get_candle(CandlesConfig(
            connector="okx_perpetual",
            trading_pair="BTC-USDT",
            interval="1m"
        ))
        self.assertIsInstance(candles._api_factory._throttler, AsyncThrottler)
        candles.stop()

    def test_get_candle_with_connector_reuses_its_throttler(self):
        shared_throttler = AsyncThrottler(rate_limits=[])
        connector = SimpleNamespace(throttler=shared_throttler)
        candles = CandlesFactory.get_candle(
            CandlesConfig(connector="okx_perpetual", trading_pair="BTC-USDT", interval="1m"),
            connector=connector,
        )
        self.assertIsInstance(candles, OKXPerpetualCandles)
        self.assertIs(candles._api_factory._throttler, shared_throttler)
        for rate_limit in candles.rate_limits:
            self.assertIn(rate_limit.limit_id, shared_throttler._id_to_limit_map)
        candles.stop()

    def test_no_candle_feed_links_to_undefined_pool(self):
        base = os.path.dirname(candles_feed_pkg.__file__)
        unresolved = []
        for name in sorted(os.listdir(base)):
            constants_path = os.path.join(base, name, "constants.py")
            if not os.path.isfile(constants_path):
                continue
            module = importlib.import_module(f"hummingbot.data_feed.candles_feed.{name}.constants")
            rate_limits = getattr(module, "RATE_LIMITS", None)
            if not rate_limits:
                continue
            defined = {rl.limit_id for rl in rate_limits}
            for rl in rate_limits:
                for pair in rl.linked_limits or []:
                    if pair.limit_id not in defined:
                        unresolved.append(f"{name}: {rl.limit_id} -> {pair.limit_id}")
        self.assertEqual(unresolved, [], f"Candle feeds link to undefined pools: {unresolved}")

    def test_klines_register_on_shared_connector_throttler(self):
        connector_throttler = okx_perpetual_web_utils.create_throttler()
        connector = SimpleNamespace(throttler=connector_throttler)
        candles = CandlesFactory.get_candle(
            CandlesConfig(connector="okx_perpetual", trading_pair="BTC-USDT", interval="1m"),
            connector=connector,
        )
        self.assertIn(okx_candles_constants.CANDLES_ENDPOINT, connector_throttler._id_to_limit_map)
        candles.stop()
