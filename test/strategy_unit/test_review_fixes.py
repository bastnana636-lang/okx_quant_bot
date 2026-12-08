"""Regression tests for OKX ctVal precision, TP2 partial-fill resync, and structured status."""

from __future__ import annotations

from decimal import Decimal
from typing import Dict, List, Optional

import pytest

from banot.execution.models import PositionSpec, TripleBarrierConfig
from banot.execution.position_manager import OKXPositionManager
from banot.okx.client import get_position_amount
from banot.strategy.coordinator import StrategyCoordinator
from banot.types import (
    CloseType,
    OrderState,
    OrderType,
    PositionAction,
    PositionStatus,
    PriceType,
    TrackedOrder,
    TradeFillEvent,
    TradeType,
    TradingRule,
)


def test_okx_position_amount_no_integer_rounding():
    # 60 contracts * 0.01 = 0.6 BTC (never truncated to integer)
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
async def test_position_manager_tp2_sync_on_partial_fill_change():
    """Verify TP2 limit order cancels and re-places cleanly when open/close quantities change."""

    class MiniOKX:
        name = "okx_perpetual"
        trading_rules = {
            "AVAX-USDT": TradingRule(
                trading_pair="AVAX-USDT",
                inst_id="AVAX-USDT-SWAP",
                contract_size=Decimal("0.1"),
                min_order_size=Decimal("0.1"),
                min_price_increment=Decimal("0.001"),
                min_base_amount_increment=Decimal("0.1"),
            )
        }
        account_positions: Dict = {}

        def __init__(self):
            self.placed: List[TrackedOrder] = []
            self.cancelled: List[str] = []
            self._seq = 0

        def get_trading_rule(self, pair: str):
            return self.trading_rules[pair]

        def get_position(self, pair: str):
            return None

        def quantize_order_price(self, pair: str, price: Decimal):
            return price.quantize(Decimal("0.001"))

        def quantize_order_amount(self, pair: str, amount: Decimal):
            q = (amount // Decimal("0.1")) * Decimal("0.1")
            return q if q >= Decimal("0.1") else Decimal("0")

        async def place_order(self, **kwargs):
            self._seq += 1
            o = TrackedOrder(
                client_order_id=f"TP-{self._seq}",
                trading_pair=kwargs["trading_pair"],
                trade_type=kwargs["side"],
                order_type=kwargs["order_type"],
                amount=self.quantize_order_amount(kwargs["trading_pair"], kwargs["amount"]),
                price=kwargs.get("price") or Decimal("0"),
                position_action=kwargs.get("position_action", PositionAction.CLOSE),
                state=OrderState.OPEN,
            )
            self.placed.append(o)
            return o

        async def cancel_order(self, pair: str, cid: str):
            self.cancelled.append(cid)
            for o in self.placed:
                if o.client_order_id == cid:
                    o.transition_state(OrderState.CANCELED)
            return True

    class MiniMD:
        def get_price_by_type(self, _c, _p, _t):
            return Decimal("6.6")

    okx = MiniOKX()
    pm = OKXPositionManager(okx, MiniMD())  # type: ignore[arg-type]
    spec = PositionSpec(
        controller_id="avax",
        trading_pair="AVAX-USDT",
        side=TradeType.SELL,
        amount=Decimal("2.9"),
        entry_price=Decimal("6.612"),
        leverage=10,
        exit_plan=TripleBarrierConfig(take_profit=Decimal("0.03"), take_profit_order_type=OrderType.LIMIT),
    )
    pos = await pm.open_position(spec)
    # 1. First partial fill (1.6) places TP2 for 1.6
    pos.open_order = None
    pos.status = PositionStatus.ACTIVE
    pos.cum_open_filled = Decimal("1.6")
    pos.cum_open_quote = Decimal("1.6") * Decimal("6.612")
    await pm._control_tp2(pos)
    assert pos.tp2_order is not None and pos.tp2_order.amount == Decimal("1.6")
    first_tp_id = pos.tp2_order.client_order_id

    # 2. Additional open fill brings position to 2.9 while 0.2 filled on TP-1 before cancel -> re-places TP-2 for 2.7
    pos.cum_open_filled = Decimal("2.9")
    pos.tp2_order.executed_amount_base = Decimal("0.2")
    pos.tp2_order.executed_amount_quote = Decimal("0.2") * Decimal("6.414")
    await pm._control_tp2(pos)
    assert first_tp_id in okx.cancelled
    assert pos.cum_close_filled == Decimal("0.2")
    assert pos.tp2_order is not None and pos.tp2_order.amount == Decimal("2.7")


def test_coordinator_exposes_structured_status():
    assert hasattr(StrategyCoordinator, "get_structured_status")
