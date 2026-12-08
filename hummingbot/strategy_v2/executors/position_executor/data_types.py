from __future__ import annotations

from decimal import Decimal
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from hummingbot.core.data_type.common import OrderType, TradeType
from hummingbot.strategy_v2.executors.data_types import ExecutorConfigBase


class TrailingStop(BaseModel):
    activation_price: Decimal
    trailing_delta: Decimal


class TripleBarrierConfig(BaseModel):
    stop_loss: Optional[Decimal] = None
    take_profit: Optional[Decimal] = None
    take_profit_quote: Optional[Decimal] = Field(default=None, gt=0, allow_inf_nan=False)
    time_limit: Optional[int] = None
    trailing_stop: Optional[TrailingStop] = None
    open_order_type: OrderType = OrderType.LIMIT
    take_profit_order_type: OrderType = OrderType.MARKET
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
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def new_instance_with_adjusted_volatility(self, volatility_factor: float) -> TripleBarrierConfig:
        new_trailing_stop = None
        if self.trailing_stop is not None:
            new_trailing_stop = TrailingStop(
                activation_price=self.trailing_stop.activation_price * Decimal(volatility_factor),
                trailing_delta=self.trailing_stop.trailing_delta * Decimal(volatility_factor)
            )
        vol = Decimal(volatility_factor)

        return TripleBarrierConfig(
            stop_loss=self.stop_loss * vol if self.stop_loss is not None else None,
            take_profit=self.take_profit * vol if self.take_profit is not None else None,
            take_profit_quote=self.take_profit_quote,
            time_limit=self.time_limit,
            trailing_stop=new_trailing_stop,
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
        )


class PositionExecutorConfig(ExecutorConfigBase):
    type: Literal["position_executor"] = "position_executor"
    trading_pair: str
    connector_name: str
    side: TradeType
    entry_price: Optional[Decimal] = None
    amount: Decimal
    triple_barrier_config: TripleBarrierConfig = TripleBarrierConfig()
    leverage: int = 1
    activation_bounds: Optional[List[Decimal]] = None
    level_id: Optional[str] = None
    model_config = ConfigDict(arbitrary_types_allowed=True)
