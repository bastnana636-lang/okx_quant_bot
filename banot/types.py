"""Core pure-Python domain types and enums for Banot."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from typing import Optional


class TradeType(Enum):
    BUY = 1
    SELL = 2


class OrderType(Enum):
    MARKET = 1
    LIMIT = 2
    LIMIT_MAKER = 3

    def is_limit_type(self) -> bool:
        return self in (OrderType.LIMIT, OrderType.LIMIT_MAKER)


class OrderState(Enum):
    PENDING_CREATE = 0
    OPEN = 1
    PENDING_CANCEL = 2
    CANCELED = 3
    PARTIALLY_FILLED = 4
    FILLED = 5
    FAILED = 6
    PENDING_APPROVAL = 7
    APPROVED = 8
    CREATED = 9
    COMPLETED = 10

    @property
    def is_done(self) -> bool:
        return self in (OrderState.FILLED, OrderState.CANCELED, OrderState.FAILED, OrderState.COMPLETED)


# Strictly monotonic state rank: terminal states (rank >= 100) can never revert to active states.
ORDER_STATE_RANK = {
    OrderState.PENDING_CREATE: 10,
    OrderState.CREATED: 20,
    OrderState.OPEN: 30,
    OrderState.PARTIALLY_FILLED: 40,
    OrderState.PENDING_CANCEL: 50,
    OrderState.CANCELED: 100,
    OrderState.FAILED: 100,
    OrderState.FILLED: 110,
    OrderState.COMPLETED: 110,
}


class PositionMode(Enum):
    ONEWAY = "ONEWAY"
    HEDGE = "HEDGE"


class PositionSide(Enum):
    LONG = "LONG"
    SHORT = "SHORT"
    BOTH = "BOTH"


class PositionAction(Enum):
    OPEN = "OPEN"
    CLOSE = "CLOSE"
    NIL = "NIL"


class PriceType(Enum):
    MidPrice = 1
    BestBid = 2
    BestAsk = 3
    LastTrade = 4
    MarkPrice = 5


class CloseType(Enum):
    TIME_LIMIT = 1
    STOP_LOSS = 2
    TAKE_PROFIT = 3
    EXPIRED = 4
    EARLY_STOP = 5
    TRAILING_STOP = 6
    INSUFFICIENT_BALANCE = 7
    FAILED = 8
    COMPLETED = 9
    POSITION_HOLD = 10


class PositionStatus(Enum):
    NOT_STARTED = "NOT_STARTED"
    OPENING = "OPENING"
    ACTIVE = "ACTIVE"
    CLOSING = "CLOSING"
    CLOSED = "CLOSED"


def parse_enum(enum_cls: type[Enum], value: object, field_name: str = "value") -> Enum:
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        token = value.strip()
        if "." in token:
            token = token.split(".")[-1]
        for member in enum_cls:
            if member.name.lower() == token.lower() or str(member.value).lower() == token.lower():
                return member
    if isinstance(value, int):
        for member in enum_cls:
            if member.value == value:
                return member
    raise ValueError(f"Invalid {field_name}: {value!r} for {enum_cls.__name__}")


@dataclass(frozen=True)
class TradingRule:
    trading_pair: str
    inst_id: str
    contract_size: Decimal  # OKX ctVal (base coin per 1 contract)
    min_order_size: Decimal  # in base coin (= minSz * ctVal)
    min_price_increment: Decimal  # OKX tickSz
    min_base_amount_increment: Decimal  # in base coin (= lotSz * ctVal)
    min_notional_size: Decimal = Decimal("0")
    min_order_value: Decimal = Decimal("0")
    max_order_size: Decimal = Decimal("1e12")


@dataclass(frozen=True)
class BookTicker:
    trading_pair: str
    best_bid: Decimal
    best_ask: Decimal
    best_bid_size: Decimal = Decimal("0")
    best_ask_size: Decimal = Decimal("0")
    mark_price: Optional[Decimal] = None
    last_price: Optional[Decimal] = None
    updated_at: float = 0.0

    @property
    def mid_price(self) -> Decimal:
        if self.best_bid > 0 and self.best_ask > 0:
            return (self.best_bid + self.best_ask) / Decimal("2")
        if self.mark_price is not None and self.mark_price > 0:
            return self.mark_price
        if self.last_price is not None and self.last_price > 0:
            return self.last_price
        return Decimal("0")


@dataclass(frozen=True)
class FundingInfo:
    trading_pair: str
    rate: Decimal
    next_funding_utc_timestamp: float = 0.0
    mark_price: Decimal = Decimal("0")
    index_price: Decimal = Decimal("0")
    updated_at: float = 0.0


@dataclass
class ExchangePosition:
    trading_pair: str
    position_side: PositionSide
    amount: Decimal  # signed: >0 LONG, <0 SHORT in base coin (exact pos * ctVal)
    entry_price: Decimal
    unrealized_pnl: Decimal = Decimal("0")
    leverage: Decimal = Decimal("1")
    mark_price: Decimal = Decimal("0")
    updated_at: float = 0.0


@dataclass
class TradeFillEvent:
    trade_id: str
    client_order_id: str
    exchange_order_id: str
    trading_pair: str
    trade_type: TradeType
    order_type: OrderType
    fill_price: Decimal
    fill_base_amount: Decimal
    fill_quote_amount: Decimal
    fee_quote: Decimal
    fee_asset: str
    timestamp: float
    position_action: PositionAction = PositionAction.NIL


@dataclass
class TrackedOrder:
    client_order_id: str
    trading_pair: str
    trade_type: TradeType
    order_type: OrderType
    amount: Decimal
    price: Decimal
    position_action: PositionAction = PositionAction.OPEN
    leverage: int = 1
    exchange_order_id: Optional[str] = None
    state: OrderState = OrderState.PENDING_CREATE
    executed_amount_base: Decimal = Decimal("0")
    executed_amount_quote: Decimal = Decimal("0")
    cumulative_fee_paid_quote: Decimal = Decimal("0")
    created_at: float = 0.0
    updated_at: float = 0.0
    last_error: Optional[str] = None
    processed_trade_ids: set[str] = field(default_factory=set)
    synthetic_filled_base: Decimal = Decimal("0")
    synthetic_filled_quote: Decimal = Decimal("0")
    synthetic_fee_quote: Decimal = Decimal("0")

    @property
    def is_open(self) -> bool:
        return self.state in (
            OrderState.PENDING_CREATE,
            OrderState.CREATED,
            OrderState.OPEN,
            OrderState.PARTIALLY_FILLED,
            OrderState.PENDING_CANCEL,
        )

    @property
    def is_done(self) -> bool:
        return self.state.is_done

    @property
    def is_filled(self) -> bool:
        return self.state in (OrderState.FILLED, OrderState.COMPLETED)

    @property
    def is_failure(self) -> bool:
        return self.state == OrderState.FAILED

    @property
    def is_cancelled(self) -> bool:
        return self.state == OrderState.CANCELED

    @property
    def average_executed_price(self) -> Optional[Decimal]:
        if self.executed_amount_base > Decimal("0") and self.executed_amount_quote > Decimal("0"):
            return self.executed_amount_quote / self.executed_amount_base
        return None

    def apply_fill(self, fill: TradeFillEvent) -> bool:
        """Apply a trade fill idempotently by trade_id. Returns True if newly applied.

        Reconciles ``rest_sync_*`` synthetic fills against subsequent real ``tradeId`` fills so
        cumulative executed base/quote/fee never double-count.
        """
        if fill.trade_id in self.processed_trade_ids:
            return False
        self.processed_trade_ids.add(fill.trade_id)
        is_synthetic = fill.trade_id.startswith("rest_sync_")
        if is_synthetic:
            self.synthetic_filled_base += fill.fill_base_amount
            self.synthetic_filled_quote += fill.fill_quote_amount
            self.synthetic_fee_quote += fill.fee_quote
            self.executed_amount_base += fill.fill_base_amount
            self.executed_amount_quote += fill.fill_quote_amount
            self.cumulative_fee_paid_quote += fill.fee_quote
        else:
            if self.synthetic_filled_base > Decimal("0"):
                offset_base = min(self.synthetic_filled_base, fill.fill_base_amount)
                if self.synthetic_filled_base > Decimal("0"):
                    frac = offset_base / self.synthetic_filled_base
                    offset_quote = self.synthetic_filled_quote * frac
                    offset_fee = self.synthetic_fee_quote * frac
                else:
                    offset_quote = Decimal("0")
                    offset_fee = Decimal("0")
                self.synthetic_filled_base -= offset_base
                self.synthetic_filled_quote -= offset_quote
                self.synthetic_fee_quote -= offset_fee
                self.executed_amount_base = max(Decimal("0"), self.executed_amount_base - offset_base)
                self.executed_amount_quote = max(Decimal("0"), self.executed_amount_quote - offset_quote)
                self.cumulative_fee_paid_quote = max(Decimal("0"), self.cumulative_fee_paid_quote - offset_fee)
            self.executed_amount_base += fill.fill_base_amount
            self.executed_amount_quote += fill.fill_quote_amount
            self.cumulative_fee_paid_quote += fill.fee_quote
        self.updated_at = max(self.updated_at, fill.timestamp)
        if self.executed_amount_base >= self.amount and self.amount > Decimal("0"):
            self.transition_state(OrderState.FILLED, fill.timestamp)
        elif self.executed_amount_base > Decimal("0") and not self.is_done:
            self.transition_state(OrderState.PARTIALLY_FILLED, fill.timestamp)
        return True

    def transition_state(self, new_state: OrderState, timestamp: float = 0.0) -> bool:
        """Monotonic state transition: never regress from a terminal state."""
        cur_rank = ORDER_STATE_RANK.get(self.state, 0)
        new_rank = ORDER_STATE_RANK.get(new_state, 0)
        if cur_rank >= 100 and new_rank < cur_rank:
            return False
        if new_rank < cur_rank and new_rank < 100:
            return False
        self.state = new_state
        if timestamp > 0:
            self.updated_at = max(self.updated_at, timestamp)
        return True


@dataclass(frozen=True)
class CandlesConfig:
    connector: str = "okx_perpetual"
    trading_pair: str = "BTC-USDT"
    interval: str = "5m"
    max_records: int = 310
