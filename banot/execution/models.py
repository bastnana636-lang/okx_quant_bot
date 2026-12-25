"""Execution barrier schemas and ManagedPosition state model."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from banot.types import CloseType, OrderType, PositionStatus, TrackedOrder, TradeType

s_decimal_0 = Decimal("0")


class TrailingStop(BaseModel):
    activation_price: Decimal
    trailing_delta: Decimal


class TripleBarrierConfig(BaseModel):
    """Exit barrier specification supporting full C7 SWING (3-stage TP), CORE_TREND, CHOP_MR, CHOP_B3, reversion, and momentum."""

    stop_loss: Optional[Decimal] = None
    take_profit: Optional[Decimal] = None
    take_profit_quote: Optional[Decimal] = Field(default=None, gt=0, allow_inf_nan=False)
    time_limit: Optional[int] = None
    trailing_stop: Optional[TrailingStop] = None
    open_order_type: OrderType = OrderType.LIMIT_MAKER
    take_profit_order_type: OrderType = OrderType.LIMIT
    stop_loss_order_type: OrderType = OrderType.MARKET
    time_limit_order_type: OrderType = OrderType.MARKET
    soft_be_trigger_pct: Optional[Decimal] = None
    soft_be_stop_loss_pct: Optional[Decimal] = None
    tp1_take_profit: Optional[Decimal] = None
    tp1_close_pct: Optional[Decimal] = None
    tp1_order_type: OrderType = OrderType.LIMIT
    tp1_be_stop_loss_pct: Optional[Decimal] = None
    tp2_take_profit: Optional[Decimal] = None
    tp2_close_pct: Optional[Decimal] = None
    tp2_order_type: OrderType = OrderType.LIMIT
    tp2_be_stop_loss_pct: Optional[Decimal] = None
    trailing_arm_on_tp1: bool = False
    trailing_floor_pct: Optional[Decimal] = None
    chandelier_atr1h_mult: Optional[Decimal] = None
    chandelier_atr4h_mult: Optional[Decimal] = None
    use_gross_pnl_triggers: bool = False
    non_emerg_maker_exit_timeout_s: int = 0
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def new_instance_with_adjusted_volatility(self, volatility_factor: float) -> "TripleBarrierConfig":
        vol = Decimal(str(volatility_factor))
        new_ts = (
            TrailingStop(
                activation_price=self.trailing_stop.activation_price * vol,
                trailing_delta=self.trailing_stop.trailing_delta * vol,
            )
            if self.trailing_stop is not None
            else None
        )
        return TripleBarrierConfig(
            stop_loss=self.stop_loss * vol if self.stop_loss is not None else None,
            take_profit=self.take_profit * vol if self.take_profit is not None else None,
            take_profit_quote=self.take_profit_quote,
            time_limit=self.time_limit,
            trailing_stop=new_ts,
            open_order_type=self.open_order_type,
            take_profit_order_type=self.take_profit_order_type,
            stop_loss_order_type=self.stop_loss_order_type,
            time_limit_order_type=self.time_limit_order_type,
            soft_be_trigger_pct=self.soft_be_trigger_pct * vol if self.soft_be_trigger_pct is not None else None,
            soft_be_stop_loss_pct=self.soft_be_stop_loss_pct * vol if self.soft_be_stop_loss_pct is not None else None,
            tp1_take_profit=self.tp1_take_profit * vol if self.tp1_take_profit is not None else None,
            tp1_close_pct=self.tp1_close_pct,
            tp1_order_type=self.tp1_order_type,
            tp1_be_stop_loss_pct=self.tp1_be_stop_loss_pct * vol if self.tp1_be_stop_loss_pct is not None else None,
            tp2_take_profit=self.tp2_take_profit * vol if self.tp2_take_profit is not None else None,
            tp2_close_pct=self.tp2_close_pct,
            tp2_order_type=self.tp2_order_type,
            tp2_be_stop_loss_pct=self.tp2_be_stop_loss_pct * vol if self.tp2_be_stop_loss_pct is not None else None,
            trailing_arm_on_tp1=self.trailing_arm_on_tp1,
            trailing_floor_pct=self.trailing_floor_pct * vol if self.trailing_floor_pct is not None else None,
            chandelier_atr1h_mult=self.chandelier_atr1h_mult,
            chandelier_atr4h_mult=self.chandelier_atr4h_mult,
            use_gross_pnl_triggers=self.use_gross_pnl_triggers,
            non_emerg_maker_exit_timeout_s=self.non_emerg_maker_exit_timeout_s,
        )


ExitPlan = TripleBarrierConfig


@dataclass
class PositionSpec:
    controller_id: str
    trading_pair: str
    side: TradeType
    amount: Decimal
    entry_price: Decimal
    leverage: int
    exit_plan: TripleBarrierConfig
    level_id: str = "buy_0"
    mode: str = "SWING"  # SWING / IDIO_SWING / CHOP_MR / CHOP_B3 / REVERSION / MOMENTUM
    refresh_time_s: int = 300
    created_at: float = field(default_factory=time.time)


@dataclass
class ManagedPosition:
    """Single-pair autonomous lifecycle state machine: OPENING -> ACTIVE -> CLOSING -> CLOSED."""

    spec: PositionSpec
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    status: PositionStatus = PositionStatus.OPENING
    close_type: Optional[CloseType] = None
    created_at: float = field(default_factory=time.time)
    opened_at: Optional[float] = None
    closed_at: Optional[float] = None

    # Active & archived orders
    open_order: Optional[TrackedOrder] = None
    tp1_order: Optional[TrackedOrder] = None
    tp1_orders: List[TrackedOrder] = field(default_factory=list)
    tp2_partial_order: Optional[TrackedOrder] = None
    tp2_partial_orders: List[TrackedOrder] = field(default_factory=list)
    tp2_order: Optional[TrackedOrder] = None
    close_order: Optional[TrackedOrder] = None
    failed_orders: List[TrackedOrder] = field(default_factory=list)

    # Cumulative accounting for archived/canceled/completed orders
    cum_open_filled: Decimal = s_decimal_0
    cum_open_quote: Decimal = s_decimal_0
    cum_close_filled: Decimal = s_decimal_0
    cum_close_quote: Decimal = s_decimal_0
    cum_fees_quote: Decimal = s_decimal_0

    # C6 / C7 exit progression state
    tp1_done: bool = False
    tp1_skipped_small: bool = False
    tp2_partial_done: bool = False
    tp2_partial_skipped_small: bool = False
    soft_be_triggered: bool = False
    peak_gross_pnl_pct: Optional[Decimal] = None
    trailing_stop_trigger_pct: Optional[Decimal] = None
    effective_sl_floor_pct: Optional[Decimal] = None
    b3_handed_off: bool = False
    close_retries: int = 0
    max_retries: int = 5
    closing_started_at: Optional[float] = None
    maker_close_attempted: bool = False
    recovered_entry_price: Optional[Decimal] = None
    recovered_open_amount: Decimal = s_decimal_0
    last_zero_exchange_pos_since: Optional[float] = None
    # Exchange-side disaster stop (OKX conditional algo order with closeFraction=1)
    disaster_stop_algo_id: Optional[str] = None
    disaster_stop_trigger_price: Optional[Decimal] = None
    disaster_stop_last_attempt: float = 0.0

    def __post_init__(self) -> None:
        if self.effective_sl_floor_pct is None and self.spec.exit_plan.stop_loss is not None:
            self.effective_sl_floor_pct = -self.spec.exit_plan.stop_loss

    @property
    def trading_pair(self) -> str:
        return self.spec.trading_pair

    @property
    def controller_id(self) -> str:
        return self.spec.controller_id

    @property
    def is_active(self) -> bool:
        return self.status in (PositionStatus.OPENING, PositionStatus.ACTIVE, PositionStatus.CLOSING)

    @property
    def is_done(self) -> bool:
        return self.status == PositionStatus.CLOSED

    @property
    def is_trading(self) -> bool:
        return self.open_filled_amount > s_decimal_0 and not self.is_done

    @property
    def open_filled_amount(self) -> Decimal:
        amt = self.cum_open_filled + self.recovered_open_amount
        if self.open_order is not None:
            amt += self.open_order.executed_amount_base
        return amt

    @property
    def close_filled_amount(self) -> Decimal:
        amt = self.cum_close_filled
        if self.close_order is not None:
            amt += self.close_order.executed_amount_base
        if self.tp1_order is not None and self.tp1_order is not self.close_order:
            amt += self.tp1_order.executed_amount_base
        if self.tp2_partial_order is not None and self.tp2_partial_order is not self.close_order:
            amt += self.tp2_partial_order.executed_amount_base
        if self.tp2_order is not None and self.tp2_order is not self.close_order:
            amt += self.tp2_order.executed_amount_base
        return amt

    @property
    def remaining_amount(self) -> Decimal:
        return max(s_decimal_0, self.open_filled_amount - self.close_filled_amount)

    @property
    def entry_price(self) -> Decimal:
        open_qty = self.cum_open_filled + (self.open_order.executed_amount_base if self.open_order else s_decimal_0)
        open_quote = self.cum_open_quote + (self.open_order.executed_amount_quote if self.open_order else s_decimal_0)
        if open_qty > s_decimal_0 and open_quote > s_decimal_0:
            return open_quote / open_qty
        if self.recovered_entry_price is not None and self.recovered_entry_price > s_decimal_0:
            return self.recovered_entry_price
        return self.spec.entry_price

    @property
    def total_fees_quote(self) -> Decimal:
        fees = self.cum_fees_quote
        for ord_ in (self.open_order, self.tp1_order, self.tp2_partial_order, self.tp2_order, self.close_order):
            if ord_ is not None:
                fees += ord_.cumulative_fee_paid_quote
        return fees

    def gross_pnl_pct(self, market_price: Decimal) -> Decimal:
        """Gross mark return relative to entry_price (unaffected by partial close or fees)."""
        ep = self.entry_price
        if self.open_filled_amount <= s_decimal_0 or ep <= s_decimal_0 or market_price <= s_decimal_0:
            return s_decimal_0
        if self.spec.side == TradeType.BUY:
            return (market_price - ep) / ep
        return (ep - market_price) / ep

    def unrealized_pnl_quote(self, market_price: Decimal) -> Decimal:
        rem = self.remaining_amount
        if rem <= s_decimal_0 or self.entry_price <= s_decimal_0 or market_price <= s_decimal_0:
            return s_decimal_0
        diff = (market_price - self.entry_price) if self.spec.side == TradeType.BUY else (self.entry_price - market_price)
        return rem * diff

    def realized_pnl_quote(self) -> Decimal:
        closed_qty = self.close_filled_amount
        if closed_qty <= s_decimal_0 or self.entry_price <= s_decimal_0:
            return s_decimal_0
        close_quote = self.cum_close_quote
        for ord_ in (self.tp1_order, self.tp2_partial_order, self.tp2_order, self.close_order):
            if ord_ is not None:
                close_quote += ord_.executed_amount_quote
        if close_quote <= s_decimal_0:
            return s_decimal_0
        avg_close = close_quote / closed_qty
        diff = (avg_close - self.entry_price) if self.spec.side == TradeType.BUY else (self.entry_price - avg_close)
        return closed_qty * diff

    def net_pnl_quote(self, market_price: Decimal) -> Decimal:
        return self.realized_pnl_quote() + self.unrealized_pnl_quote(market_price) - self.total_fees_quote

    def net_pnl_pct(self, market_price: Decimal) -> Decimal:
        notional = self.open_filled_amount * self.entry_price
        if notional <= s_decimal_0:
            return s_decimal_0
        return self.net_pnl_quote(market_price) / notional

    @property
    def is_tp1_protected(self) -> bool:
        """True when TP1 has moved SL floor into profit (> 0), freeing a C6 swing slot."""
        return (
            self.spec.mode in ("SWING", "IDIO_SWING")
            and self.tp1_done
            and self.effective_sl_floor_pct is not None
            and self.effective_sl_floor_pct > s_decimal_0
        )

    def to_recovery_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "controller_id": self.spec.controller_id,
            "trading_pair": self.spec.trading_pair,
            "side": self.spec.side.name,
            "amount": str(self.spec.amount),
            "entry_price": str(self.entry_price),
            "open_filled_amount": str(self.open_filled_amount),
            "close_filled_amount": str(self.close_filled_amount),
            "leverage": self.spec.leverage,
            "level_id": self.spec.level_id,
            "mode": self.spec.mode,
            "refresh_time_s": self.spec.refresh_time_s,
            "created_at": self.created_at,
            "opened_at": self.opened_at,
            "status": self.status.value,
            "tp1_done": self.tp1_done,
            "tp1_skipped_small": self.tp1_skipped_small,
            "tp2_partial_done": self.tp2_partial_done,
            "tp2_partial_skipped_small": self.tp2_partial_skipped_small,
            "soft_be_triggered": self.soft_be_triggered,
            "peak_gross_pnl_pct": str(self.peak_gross_pnl_pct) if self.peak_gross_pnl_pct is not None else None,
            "trailing_stop_trigger_pct": (
                str(self.trailing_stop_trigger_pct) if self.trailing_stop_trigger_pct is not None else None
            ),
            "effective_sl_floor_pct": (
                str(self.effective_sl_floor_pct) if self.effective_sl_floor_pct is not None else None
            ),
            "b3_handed_off": self.b3_handed_off,
            "disaster_stop_algo_id": self.disaster_stop_algo_id,
            "disaster_stop_trigger_price": (
                str(self.disaster_stop_trigger_price) if self.disaster_stop_trigger_price is not None else None
            ),
            "exit_plan": self.spec.exit_plan.model_dump(mode="json"),
        }

    @classmethod
    def from_recovery_dict(cls, data: Dict[str, Any], exchange_amount: Decimal, exchange_entry_px: Decimal) -> "ManagedPosition":
        raw_plan = dict(data.get("exit_plan") or {})
        for k in (
            "open_order_type",
            "take_profit_order_type",
            "stop_loss_order_type",
            "time_limit_order_type",
            "tp1_order_type",
            "tp2_order_type",
        ):
            if k in raw_plan and isinstance(raw_plan[k], int):
                raw_plan[k] = OrderType(raw_plan[k])
            elif k in raw_plan and isinstance(raw_plan[k], str):
                raw_plan[k] = OrderType[raw_plan[k]]
        plan = TripleBarrierConfig(**raw_plan)
        side = TradeType[data["side"]]
        entry_px = Decimal(str(data.get("entry_price") or exchange_entry_px))
        if entry_px <= s_decimal_0:
            entry_px = exchange_entry_px
        spec = PositionSpec(
            controller_id=str(data["controller_id"]),
            trading_pair=str(data["trading_pair"]),
            side=side,
            amount=abs(exchange_amount),
            entry_price=entry_px,
            leverage=int(data.get("leverage", 1)),
            exit_plan=plan,
            level_id=str(data.get("level_id", "recovered")),
            mode=str(data.get("mode", "SWING")),
            refresh_time_s=int(data.get("refresh_time_s", 300)),
            created_at=float(data.get("created_at", time.time())),
        )
        pos = cls(
            spec=spec,
            id=str(data.get("id") or uuid.uuid4().hex[:16]),
            status=PositionStatus.ACTIVE,
            created_at=float(data.get("created_at", time.time())),
            opened_at=float(data.get("opened_at") or data.get("created_at") or time.time()),
            tp1_done=bool(data.get("tp1_done", False)),
            tp1_skipped_small=bool(data.get("tp1_skipped_small", False)),
            tp2_partial_done=bool(data.get("tp2_partial_done", False)),
            tp2_partial_skipped_small=bool(data.get("tp2_partial_skipped_small", False)),
            soft_be_triggered=bool(data.get("soft_be_triggered", False)),
            peak_gross_pnl_pct=(
                Decimal(str(data["peak_gross_pnl_pct"])) if data.get("peak_gross_pnl_pct") is not None else None
            ),
            trailing_stop_trigger_pct=(
                Decimal(str(data["trailing_stop_trigger_pct"]))
                if data.get("trailing_stop_trigger_pct") is not None
                else None
            ),
            effective_sl_floor_pct=(
                Decimal(str(data["effective_sl_floor_pct"]))
                if data.get("effective_sl_floor_pct") is not None
                else (-plan.stop_loss if plan.stop_loss is not None else None)
            ),
            b3_handed_off=bool(data.get("b3_handed_off", False)),
            recovered_entry_price=entry_px,
            recovered_open_amount=abs(exchange_amount),
            disaster_stop_algo_id=data.get("disaster_stop_algo_id"),
            disaster_stop_trigger_price=(
                Decimal(str(data["disaster_stop_trigger_price"]))
                if data.get("disaster_stop_trigger_price") is not None
                else None
            ),
        )
        return pos
