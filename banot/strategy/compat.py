"""Lightweight pure-Python compatibility shims for legacy controller classes & policy tests."""

from __future__ import annotations

import asyncio
import logging
from decimal import Decimal
from typing import Any, Dict, List, Literal, Optional, Set

from pydantic import BaseModel, ConfigDict, Field

from banot.execution.models import TrailingStop, TripleBarrierConfig
from banot.types import OrderType, PositionMode, TradeType, parse_enum


class MarketDict(dict):
    def add_or_update(self, connector_name: str, trading_pair: str) -> "MarketDict":
        pairs: Set[str] = self.setdefault(connector_name, set())
        pairs.add(trading_pair)
        return self


class ConnectorPair(BaseModel):
    connector_name: str
    trading_pair: str


class PositionExecutorConfig(BaseModel):
    id: str = ""
    type: Literal["position_executor"] = "position_executor"
    timestamp: float = 0.0
    trading_pair: str
    connector_name: str
    side: TradeType
    entry_price: Optional[Decimal] = None
    amount: Decimal
    triple_barrier_config: TripleBarrierConfig = Field(default_factory=TripleBarrierConfig)
    leverage: int = 1
    activation_bounds: Optional[List[Decimal]] = None
    level_id: Optional[str] = None
    model_config = ConfigDict(arbitrary_types_allowed=True)


class CreateExecutorAction(BaseModel):
    controller_id: str
    executor_config: PositionExecutorConfig
    model_config = ConfigDict(arbitrary_types_allowed=True)


class StopExecutorAction(BaseModel):
    controller_id: str
    executor_id: str
    keep_position: bool = False


class ControllerConfigBase(BaseModel):
    id: str = "controller"
    controller_name: str = "pmm_simple"
    controller_type: str = "market_making"
    manual_kill_switch: bool = False
    model_config = ConfigDict(arbitrary_types_allowed=True)


class ControllerBase:
    """Minimal pure-Python stand-in for Hummingbot's ControllerBase (used by pmm_simple)."""

    def __init__(
        self,
        config: ControllerConfigBase,
        market_data_provider: Any = None,
        actions_queue: Optional[asyncio.Queue] = None,
        update_interval: float = 1.0,
    ):
        self.config = config
        self.market_data_provider = market_data_provider
        self.actions_queue = actions_queue or asyncio.Queue()
        self.update_interval = update_interval
        self.executors_info: List[Any] = []
        self.positions_held: List[Any] = []
        self.processed_data: Dict[str, Any] = {}
        self.executors_update_event = asyncio.Event()
        self.executors_update_event.set()
        self._logger = logging.getLogger(self.__class__.__name__)

    def logger(self) -> logging.Logger:
        return self._logger

    async def send_actions(self, actions: List[Any]) -> None:
        if actions:
            await self.actions_queue.put(actions)


def parse_enum_value(enum_cls: type, value: Any, field_name: str) -> Any:
    return parse_enum(enum_cls, value, field_name)
