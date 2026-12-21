import ast
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, Optional
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[2]


def _load_get_position_amount():
    tree = ast.parse((ROOT / "hummingbot/connector/derivative/okx_perpetual/okx_perpetual_derivative.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "get_position_amount":
            scope = {
                "Decimal": Decimal,
                "s_decimal_0": Decimal("0"),
                "Optional": Optional,
                "Dict": Dict,
                "Any": Any,
                "Union": __import__("typing").Union,
            }
            exec(compile(ast.Module(body=[node], type_ignores=[]), "okx_perpetual_derivative.py", "exec"), scope)
            return scope["get_position_amount"]
    raise RuntimeError("get_position_amount not found")


get_position_amount = _load_get_position_amount()


def test_okx_position_amount_no_integer_rounding():
    connector = MagicMock()
    connector._contract_sizes = {"BTC-USDT": Decimal("0.01")}
    connector.name = "okx_perpetual"

    # 60 contracts * 0.01 = 0.6 BTC
    msg = {
        "instId": "BTC-USDT-SWAP",
        "pos": "60",
        "ctVal": "0.01",
        "notionalUsd": "66000",
        "avgPx": "100000",
        "markPx": "110000",
    }
    amount = get_position_amount(connector, msg, "BTC-USDT")
    assert amount == Decimal("0.6")


def test_position_executor_close_order_price_methods():
    tree = ast.parse((ROOT / "hummingbot/strategy_v2/executors/position_executor/position_executor.py").read_text())
    executor_cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "PositionExecutor")
    methods = {n.name: n for n in executor_cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}

    close_order_src = ast.unparse(methods["control_close_order"])
    assert "or quote_target is not None" not in close_order_src
    assert "if self.close_type in (CloseType.TAKE_PROFIT, CloseType.EARLY_STOP) and self.open_filled_amount > 0:" in close_order_src

    canceled_src = ast.unparse(methods["process_order_canceled_event"])
    assert "self._cum_close_filled_amount += self._close_order.executed_amount_base" in canceled_src
    assert "self._cum_open_filled_amount +=" in canceled_src
    assert "self._cum_close_filled_amount += self._take_profit_limit_order.executed_amount_base" in canceled_src

    tp_src = ast.unparse(methods["control_take_profit"])
    assert "amount_mismatch" in tp_src
    assert "self.cancel_take_profit()" in tp_src


def test_position_executor_tp_sync_runtime_behavior():
    """Execute actual PositionExecutor TP/shutdown methods against partial-fill mismatch scenarios."""
    tree = ast.parse((ROOT / "hummingbot/strategy_v2/executors/position_executor/position_executor.py").read_text())
    executor_cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "PositionExecutor")
    wanted = {
        "_quantized_amount_to_close",
        "control_take_profit",
        "place_take_profit_limit_order",
        "cancel_take_profit",
        "open_and_close_volume_match",
        "control_close_order",
        "process_order_canceled_event",
    }
    fns = [
        n for n in executor_cls.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in wanted
    ]
    import asyncio
    from enum import Enum
    from types import SimpleNamespace
    from hummingbot.core.data_type.common import OrderType, PositionAction, TradeType

    exec_tree = ast.parse((ROOT / "hummingbot/strategy_v2/models/executors.py").read_text())
    exec_classes = [n for n in exec_tree.body if isinstance(n, ast.ClassDef)]
    exec_ns = {"Decimal": Decimal, "Enum": Enum, "Optional": Optional, "InFlightOrder": object}
    exec(compile(ast.Module(body=exec_classes, type_ignores=[]), "executors.py", "exec"), exec_ns)

    ns = {
        "Decimal": Decimal,
        "OrderType": OrderType,
        "PositionAction": PositionAction,
        "TradeType": TradeType,
        "CloseType": exec_ns["CloseType"],
        "TrackedOrder": exec_ns["TrackedOrder"],
        "ConnectorBase": object,
        "OrderCancelledEvent": object,
    }
    exec(compile(ast.Module(body=fns, type_ignores=[]), "position_executor.py", "exec"), ns)

    class StubExecutor:
        _quantized_amount_to_close = ns["_quantized_amount_to_close"]
        control_take_profit = ns["control_take_profit"]
        place_take_profit_limit_order = ns["place_take_profit_limit_order"]
        cancel_take_profit = ns["cancel_take_profit"]
        open_and_close_volume_match = ns["open_and_close_volume_match"]
        control_close_order = ns["control_close_order"]
        process_order_canceled_event = ns["process_order_canceled_event"]

        def __init__(self):
            self.config = SimpleNamespace(
                id="ex-1",
                connector_name="okx_perpetual",
                trading_pair="AVAX-USDT",
                side=TradeType.SELL,
                triple_barrier_config=SimpleNamespace(
                    take_profit=Decimal("0.03"),
                    take_profit_order_type=OrderType.LIMIT,
                ),
            )
            self.trading_rules = SimpleNamespace(min_order_size=Decimal("0.1"))
            self.connectors = {
                "okx_perpetual": SimpleNamespace(quantize_order_amount=lambda trading_pair, amount: amount)
            }
            self._strategy = MagicMock()
            self._open_order = None
            self._close_order = None
            self._take_profit_limit_order = None
            self._failed_orders = []
            self._cum_open_filled_amount = Decimal("0")
            self._cum_close_filled_amount = Decimal("0")
            self.open_filled_amount = Decimal("1.6")
            self.close_filled_amount = Decimal("0")
            self.take_profit_price = Decimal("6.414")
            self.close_order_side = TradeType.BUY
            self.close_position_action = PositionAction.OPEN
            self.placed = []
            self._seq = 0

        @property
        def amount_to_close(self):
            return self.open_filled_amount - self.close_filled_amount

        def _is_within_activation_bounds(self, *args):
            return True

        def place_order(self, **kwargs):
            self._seq += 1
            oid = f"TP-{self._seq}"
            self.placed.append((oid, kwargs["amount"]))
            return oid

        @staticmethod
        def logger():
            return MagicMock()

    ex = StubExecutor()
    # 1. First partial fill (1.6) places TP for 1.6
    ex.control_take_profit()
    assert ex.placed == [("TP-1", Decimal("1.6"))]

    tp1_inflight = SimpleNamespace(
        amount=Decimal("1.6"),
        executed_amount_base=Decimal("0"),
        is_open=True,
        is_filled=False,
        is_pending_cancel_confirmation=False,
    )
    ex._take_profit_limit_order.order = tp1_inflight

    # 2. Additional open fill brings position to 2.9 -> triggers cancel once
    ex.open_filled_amount = Decimal("2.9")
    ex.control_take_profit()
    ex._strategy.cancel.assert_called_once_with(
        connector_name="okx_perpetual", trading_pair="AVAX-USDT", order_id="TP-1"
    )

    # While pending cancel, do not spam cancel
    tp1_inflight.is_pending_cancel_confirmation = True
    ex.control_take_profit()
    ex._strategy.cancel.assert_called_once()

    # 3. Cancel confirmed (assume 0.2 had filled on TP1 before cancel) -> re-places TP for 2.7
    tp1_inflight.executed_amount_base = Decimal("0.2")
    ex.process_order_canceled_event(None, None, SimpleNamespace(order_id="TP-1"))
    assert ex._take_profit_limit_order is None
    assert ex._cum_close_filled_amount == Decimal("0.2")
    ex.close_filled_amount = ex._cum_close_filled_amount
    ex.control_take_profit()
    assert ex.placed[-1] == ("TP-2", Decimal("2.7"))

    # 4. If a 1.6 TP filled completely while open_filled_amount is 2.9, volume does NOT match
    tp_filled = SimpleNamespace(
        is_filled=True,
        executed_amount_base=Decimal("1.6"),
        is_open=False,
        is_done=True,
        cum_fees_quote=Decimal("0.002"),
    )
    tracked_filled = exec_ns["TrackedOrder"]("TP-1")
    tracked_filled.order = tp_filled
    ex._close_order = tracked_filled
    ex._take_profit_limit_order = tracked_filled
    ex.close_filled_amount = Decimal("1.6")
    assert ex.open_and_close_volume_match() is False

    # 5. control_close_order archives the 1.6 TP order so remaining 1.3 can be closed
    asyncio.run(ex.control_close_order())
    assert ex._close_order is None
    assert ex._take_profit_limit_order is None
    assert ex._cum_close_filled_amount == Decimal("1.8")
    assert tracked_filled in ex._failed_orders


def test_strategy_v2_base_has_get_structured_status():
    tree = ast.parse((ROOT / "hummingbot/strategy/strategy_v2_base.py").read_text())
    strat_cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "StrategyV2Base")
    methods = {n.name: n for n in strat_cls.body if isinstance(n, ast.FunctionDef)}
    assert "get_structured_status" in methods
    src = ast.unparse(methods["get_structured_status"])
    assert "performance" in src
    assert "positions_held" in src
    assert "signals" in src
    assert "executors" in src


def test_okx_fetch_all_swap_last_traded_prices_skips_empty_last():
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    tree = ast.parse((ROOT / "hummingbot/connector/derivative/okx_perpetual/okx_perpetual_derivative.py").read_text())
    fn_node = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.AsyncFunctionDef) and n.name == "_fetch_all_swap_last_traded_prices"
    )
    const_ns = SimpleNamespace(
        REST_LATEST_SYMBOL_INFORMATION={"endpoint": "/market/tickers"},
        ENDPOINT="endpoint",
    )
    scope = {"Dict": Dict, "CONSTANTS": const_ns}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "okx_perpetual_derivative.py", "exec"), scope)
    fetch_fn = scope["_fetch_all_swap_last_traded_prices"]

    connector = SimpleNamespace(
        _api_get=AsyncMock(return_value={
            "data": [
                {"instId": "BTC-USDT-SWAP", "last": "46500.5"},
                {"instId": "NEWCOIN-USDT-SWAP", "last": ""},
                {"instId": "NONECOIN-USDT-SWAP", "last": None},
                {"instId": "BADCOIN-USDT-SWAP", "last": "n/a"},
                {"instId": "ETH-USDT-SWAP", "last": "1540.25"},
            ]
        })
    )
    prices = asyncio.run(fetch_fn(connector))
    assert prices == {"BTC-USDT": 46500.5, "ETH-USDT": 1540.25}
