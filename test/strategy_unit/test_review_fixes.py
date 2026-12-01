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
