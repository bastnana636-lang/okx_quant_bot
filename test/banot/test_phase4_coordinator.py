"""Phase 4 integration tests: StrategyCoordinator wiring untouched human_swing/regime/chop engines."""

from __future__ import annotations

from decimal import Decimal
from typing import Dict, Optional

import numpy as np
import pytest

from banot.config.settings import PairConfig, load_bot_config
from banot.execution.models import PositionSpec, TripleBarrierConfig
from banot.execution.position_manager import OKXPositionManager
from banot.market.candles import CandleSeries
from banot.market.store import MarketDataStore
from banot.okx.client import OKXPerpClient
from banot.strategy.coordinator import StrategyCoordinator, required_candles_configs
from banot.types import BookTicker, CloseType, OrderState, OrderType, PositionAction, PositionStatus, TrackedOrder, TradeType, TradingRule


def test_required_candles_deduplicates_44_feeds():
    bot_cfg = load_bot_config("conf_okx_multi.yml")
    configs = required_candles_configs(bot_cfg.pairs)
    # 11 pairs x 4 timeframes (5m, 15m, 1h, 4h) = 44 unique feeds
    assert len(configs) == 44
    keys = {(c.trading_pair, c.interval) for c in configs}
    assert len(keys) == 44


@pytest.mark.asyncio
async def test_coordinator_chop_regime_recovery_early_stop_and_status():
    cfg = PairConfig(
        id="okx_pmm_btc",
        trading_pair="BTC-USDT",
        total_amount_quote=Decimal("10000"),
        leverage=15,
        signal_mode="human_swing",
        chop_mr_enabled=True,
    )
    client = OKXPerpClient(api_key="k", secret_key="s", passphrase="p", trading_pairs=["BTC-USDT"])
    client.trading_rules["BTC-USDT"] = TradingRule(
        trading_pair="BTC-USDT",
        inst_id="BTC-USDT-SWAP",
        contract_size=Decimal("0.01"),
        min_order_size=Decimal("0.01"),
        min_price_increment=Decimal("0.1"),
        min_base_amount_increment=Decimal("0.01"),
    )
    client._contract_sizes["BTC-USDT"] = Decimal("0.01")
    client._leverage_by_pair["BTC-USDT"] = 15
    client._account_balances["USDT"] = Decimal("10000")
    client._account_available_balances["USDT"] = Decimal("10000")
    client._ready_flags.update({"trading_rules": True, "balances": True, "positions": True})

    store = MarketDataStore(client, required_candles_configs([cfg]))
    store.tickers["BTC-USDT"] = BookTicker(
        trading_pair="BTC-USDT",
        best_bid=Decimal("99995"),
        best_ask=Decimal("100005"),
        updated_at=1000.0,
    )

    # Mock place_order/cancel_order on client
    async def fake_place(**kwargs):
        return TrackedOrder(
            client_order_id="bnt_mock_1",
            trading_pair=kwargs["trading_pair"],
            trade_type=kwargs["side"],
            order_type=kwargs["order_type"],
            amount=kwargs["amount"],
            price=kwargs.get("price") or Decimal("0"),
            position_action=kwargs.get("position_action", PositionAction.OPEN),
            state=OrderState.FILLED,
            executed_amount_base=kwargs["amount"],
            executed_amount_quote=kwargs["amount"] * Decimal("100000"),
        )

    async def fake_cancel(pair, cid):
        return True

    client.place_order = fake_place  # type: ignore[assignment]
    client.cancel_order = fake_cancel  # type: ignore[assignment]

    pm = OKXPositionManager(client, store)
    coord = StrategyCoordinator([cfg], client, store, pm)

    # Open a CHOP_MR position and advance to ACTIVE
    spec = PositionSpec(
        controller_id=cfg.id,
        trading_pair="BTC-USDT",
        side=TradeType.BUY,
        amount=Decimal("0.05"),
        entry_price=Decimal("100000"),
        leverage=3,
        mode="CHOP_MR",
        level_id="chop_mr_buy",
        exit_plan=TripleBarrierConfig(stop_loss=Decimal("0.02"), take_profit=Decimal("0.01"), time_limit=28800),
    )
    pos = await pm.open_position(spec)
    pos.status = PositionStatus.ACTIVE
    pos.open_order = None
    pos.cum_open_filled = Decimal("0.05")
    pos.cum_open_quote = Decimal("5000")

    # Simulate trend regime resuming (regime_dir = +1) -> coordinator must stop CHOP_MR immediately
    ctrl = coord.controllers["BTC-USDT"]
    ctrl.processed_data["regime_dir"] = 1
    stopped = await coord._evaluate_stops(ctrl, now=1050.0)
    assert stopped is True
    assert pos.close_type == CloseType.EARLY_STOP

    structured = coord.get_structured_status()
    assert "okx_pmm_btc" in structured["controllers"]
