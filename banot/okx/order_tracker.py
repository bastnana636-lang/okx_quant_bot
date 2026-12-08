"""Monotonic in-flight order tracker with idempotent fill handling."""

from __future__ import annotations

import logging
import time
import uuid
from collections import deque
from typing import Callable, Dict, List, Optional

from banot.okx import constants as C
from banot.types import OrderState, TrackedOrder, TradeFillEvent

logger = logging.getLogger(__name__)


def make_client_order_id(prefix: str = C.CLIENT_ID_PREFIX) -> str:
    """Generate a clean OKX-compliant alphanumeric clOrdId (<= 32 chars)."""
    ts_part = hex(int(time.time() * 1000))[2:]
    rand_part = uuid.uuid4().hex[:10]
    raw = f"{prefix}{ts_part}{rand_part}"
    return raw[: C.MAX_ID_LEN]


class OrderTracker:
    """Tracks active and recently completed orders with strictly monotonic state transitions."""

    def __init__(
        self,
        *,
        on_order_update: Optional[Callable[[TrackedOrder], None]] = None,
        on_trade_fill: Optional[Callable[[TrackedOrder, TradeFillEvent], None]] = None,
        max_completed: int = 500,
    ):
        self._active: Dict[str, TrackedOrder] = {}
        self._completed: Dict[str, TrackedOrder] = {}
        self._completed_order: deque[str] = deque()
        self._max_completed = max_completed
        self._on_order_update = on_order_update
        self._on_trade_fill = on_trade_fill

    @property
    def active_orders(self) -> Dict[str, TrackedOrder]:
        return self._active

    @property
    def in_flight_orders(self) -> Dict[str, TrackedOrder]:
        """Alias matching legacy controller expectations."""
        return self._active

    def get(self, client_order_id: str) -> Optional[TrackedOrder]:
        return self._active.get(client_order_id) or self._completed.get(client_order_id)

    def start_tracking(self, order: TrackedOrder) -> None:
        self._active[order.client_order_id] = order
        if self._on_order_update:
            self._on_order_update(order)

    def update_state(
        self,
        client_order_id: str,
        new_state: OrderState,
        *,
        exchange_order_id: Optional[str] = None,
        timestamp: float = 0.0,
        error: Optional[str] = None,
    ) -> Optional[TrackedOrder]:
        order = self.get(client_order_id)
        if order is None:
            return None
        if exchange_order_id and not order.exchange_order_id:
            order.exchange_order_id = exchange_order_id
        if error:
            order.last_error = error
        changed = order.transition_state(new_state, timestamp or time.time())
        if order.is_done and client_order_id in self._active:
            self._archive(order)
        if changed and self._on_order_update:
            self._on_order_update(order)
        return order

    def apply_fill(self, fill: TradeFillEvent) -> Optional[TrackedOrder]:
        order = self.get(fill.client_order_id)
        if order is None:
            return None
        if fill.exchange_order_id and not order.exchange_order_id:
            order.exchange_order_id = fill.exchange_order_id
        applied = order.apply_fill(fill)
        if order.is_done and order.client_order_id in self._active:
            self._archive(order)
        if applied:
            if self._on_trade_fill:
                self._on_trade_fill(order, fill)
            if self._on_order_update:
                self._on_order_update(order)
        return order

    def orders_for_pair(self, trading_pair: str) -> List[TrackedOrder]:
        return [o for o in self._active.values() if o.trading_pair == trading_pair and not o.is_done]

    def _archive(self, order: TrackedOrder) -> None:
        cid = order.client_order_id
        self._active.pop(cid, None)
        self._completed[cid] = order
        self._completed_order.append(cid)
        while len(self._completed_order) > self._max_completed:
            evicted = self._completed_order.popleft()
            self._completed.pop(evicted, None)
