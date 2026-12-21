import asyncio
import logging
from decimal import Decimal
from typing import Dict, List, Optional, Tuple, Union

from hummingbot.connector.connector_base import ConnectorBase
from hummingbot.core.data_type.common import OrderType, PositionAction, PositionMode, PriceType, TradeType
from hummingbot.core.data_type.order_candidate import OrderCandidate, PerpetualOrderCandidate
from hummingbot.core.event.events import (
    BuyOrderCompletedEvent,
    BuyOrderCreatedEvent,
    MarketOrderFailureEvent,
    OrderCancelledEvent,
    OrderFilledEvent,
    SellOrderCompletedEvent,
    SellOrderCreatedEvent,
)
from hummingbot.logger import HummingbotLogger
from hummingbot.strategy.strategy_v2_base import StrategyV2Base
from hummingbot.strategy_v2.executors.executor_base import ExecutorBase
from hummingbot.strategy_v2.executors.position_executor.data_types import PositionExecutorConfig, TrailingStop
from hummingbot.strategy_v2.models.base import RunnableStatus
from hummingbot.strategy_v2.models.executors import CloseType, TrackedOrder


class PositionExecutor(ExecutorBase):
    _logger = None

    @classmethod
    def logger(cls) -> HummingbotLogger:
        if cls._logger is None:
            cls._logger = logging.getLogger(__name__)
        return cls._logger

    def __init__(self, strategy: StrategyV2Base, config: PositionExecutorConfig,
                 update_interval: float = 1.0, max_retries: int = 10):
        """
        Initialize the PositionExecutor instance.

        :param strategy: The strategy to be used by the PositionExecutor.
        :param config: The configuration for the PositionExecutor, subclass of PositionExecutoConfig.
        :param update_interval: The interval at which the PositionExecutor should be updated, defaults to 1.0.
        :param max_retries: The maximum number of retries for the PositionExecutor, defaults to 5.
        """
        if config.triple_barrier_config.time_limit_order_type != OrderType.MARKET or \
                config.triple_barrier_config.stop_loss_order_type != OrderType.MARKET:
            error = "Only market orders are supported for time_limit and stop_loss"
            self.logger().error(error)
            raise ValueError(error)
        super().__init__(strategy=strategy, config=config, connectors=[config.connector_name],
                         update_interval=update_interval, max_retries=max_retries)
        if not config.entry_price:
            open_order_price_type = PriceType.BestBid if config.side == TradeType.BUY else PriceType.BestAsk
            config.entry_price = self.get_price(config.connector_name, config.trading_pair,
                                                price_type=open_order_price_type)
        self.config: PositionExecutorConfig = config
        self.trading_rules = self.get_trading_rules(self.config.connector_name, self.config.trading_pair)

        # Order tracking
        self._open_order: Optional[TrackedOrder] = None
        self._close_order: Optional[TrackedOrder] = None
        self._take_profit_limit_order: Optional[TrackedOrder] = None
        self._tp1_limit_order: Optional[TrackedOrder] = None
        self._tp1_orders: List[TrackedOrder] = []
        self._tp2_limit_order: Optional[TrackedOrder] = None
        self._tp2_orders: List[TrackedOrder] = []
        self._failed_orders: List[TrackedOrder] = []
        self._trailing_stop_trigger_pct: Optional[Decimal] = None
        self._tp1_done: bool = False
        self._tp1_skipped_small: bool = False
        self._tp2_done: bool = False
        self._tp2_skipped_small: bool = False
        self._soft_be_triggered: bool = False
        self._b3_handed_off: bool = False
        self._peak_gross_pnl_pct: Optional[Decimal] = None
        sl_cfg = config.triple_barrier_config.stop_loss
        self._effective_sl_floor_pct: Optional[Decimal] = (-sl_cfg if sl_cfg is not None else None)

        self._cum_open_filled_amount: Decimal = Decimal("0")
        self._cum_close_filled_amount: Decimal = Decimal("0")
        self._total_executed_amount_backup: Decimal = Decimal("0")

    @property
    def is_perpetual(self) -> bool:
        """
        Check if the exchange connector is perpetual.

        :return: True if the exchange connector is perpetual, False otherwise.
        """
        return self.is_perpetual_connector(self.config.connector_name)

    @property
    def is_trading(self):
        """
        Check if the position is trading.

        :return: True if the position is trading, False otherwise.
        """
        return self.status == RunnableStatus.RUNNING and self.open_filled_amount > Decimal("0")

    @property
    def open_filled_amount(self) -> Decimal:
        """
        Get the filled amount of the open order.

        :return: The filled amount of the open order if it exists, otherwise 0.
        """
        amount = getattr(self, "_cum_open_filled_amount", Decimal("0"))
        if self._open_order:
            if self._open_order.fee_asset == self.config.trading_pair.split("-")[0]:
                open_filled_amount = self._open_order.executed_amount_base - self._open_order.cum_fees_base
            else:
                open_filled_amount = self._open_order.executed_amount_base
            amount += open_filled_amount
        if amount <= Decimal("0"):
            return Decimal("0")
        return self.connectors[self.config.connector_name].quantize_order_amount(
            trading_pair=self.config.trading_pair,
            amount=amount)

    @property
    def amount_to_close(self) -> Decimal:
        """
        Get the amount to close the position.

        :return: The amount to close the position.
        """
        return self.open_filled_amount - self.close_filled_amount

    @property
    def open_filled_amount_quote(self) -> Decimal:
        """
        Get the filled amount of the open order in quote currency.

        :return: The filled amount of the open order in quote currency.
        """
        return self.open_filled_amount * self.entry_price

    @property
    def close_filled_amount(self) -> Decimal:
        """
        Get the filled amount of the close order.

        :return: The filled amount of the close order if it exists, otherwise 0.
        """
        amount = getattr(self, "_cum_close_filled_amount", Decimal("0"))
        if self._close_order:
            amount += self._close_order.executed_amount_base
        tp1_order = getattr(self, "_tp1_limit_order", None)
        if tp1_order and tp1_order != self._close_order:
            amount += tp1_order.executed_amount_base
        tp2_order = getattr(self, "_tp2_limit_order", None)
        if tp2_order and tp2_order != self._close_order:
            amount += tp2_order.executed_amount_base
        return amount

    @property
    def close_filled_amount_quote(self) -> Decimal:
        """
        Get the filled amount of the close order in quote currency.

        :return: The filled amount of the close order in quote currency.
        """
        return self.close_filled_amount * self.close_price

    @property
    def filled_amount(self) -> Decimal:
        """
        Get the filled amount of the position.
        """
        return self.open_filled_amount + self.close_filled_amount

    @property
    def filled_amount_quote(self) -> Decimal:
        """
        Get the filled amount of the position in quote currency.
        """
        return self.open_filled_amount_quote + self.close_filled_amount_quote if self.close_type != CloseType.POSITION_HOLD else Decimal("0")

    @property
    def is_expired(self) -> bool:
        """
        Check if the position is expired.

        :return: True if the position is expired, False otherwise.
        """
        return self.end_time and self.end_time <= self._strategy.current_timestamp

    @property
    def current_market_price(self) -> Decimal:
        """
        This method is responsible for getting the current market price to be used as a reference for control barriers.

        :return: The current market price.
        """
        price_type = PriceType.BestBid if self.config.side == TradeType.BUY else PriceType.BestAsk
        return self.get_price(self.config.connector_name, self.config.trading_pair, price_type=price_type)

    @property
    def entry_price(self) -> Decimal:
        """
        This method is responsible for getting the entry price. If the open order is done, it returns the average executed price.
        If the entry price is set in the configuration, it returns the entry price from the configuration.
        Otherwise, it returns the best ask price for buy orders and the best bid price for sell orders.

        :return: The entry price.
        """
        if self._open_order and self._open_order.is_done:
            return self._open_order.average_executed_price
        elif self.config.triple_barrier_config.open_order_type == OrderType.LIMIT_MAKER:
            if self.config.side == TradeType.BUY:
                best_bid = self.get_price(self.config.connector_name, self.config.trading_pair, PriceType.BestBid)
                return min(self.config.entry_price, best_bid)
            else:
                best_ask = self.get_price(self.config.connector_name, self.config.trading_pair, PriceType.BestAsk)
                return max(self.config.entry_price, best_ask)
        else:
            return self.config.entry_price

    @property
    def close_price(self) -> Decimal:
        """
        This method is responsible for getting the close price. If the close order is done, it returns the average executed price.
        Otherwise, it returns the current market price.

        :return: The close price.
        """
        if self._close_order and self._close_order.is_done:
            return self._close_order.average_executed_price
        else:
            return self.current_market_price

    @property
    def close_order_side(self):
        return TradeType.BUY if self.config.side == TradeType.SELL else TradeType.SELL

    @property
    def close_position_action(self) -> PositionAction:
        """
        Position action used for the close orders (take profit / stop loss / time limit).

        In ONEWAY position mode the account holds a single netted position, so tagging the close as
        ``PositionAction.CLOSE`` — which Binance and Hyperliquid translate into a reduce-only order — is both
        unnecessary and harmful: opposite-side level executors net against the shared position and their
        genuine reducing / round-trip orders get rejected ("reduce-only would increase position" / "ReduceOnly
        Order is rejected.", issues #8269 and #8283). OKX and Gate.io already treat ONEWAY as a plain netting
        account; we mirror that here by sending the close as a normal order (``PositionAction.OPEN`` carries no
        reduce-only flag) so buys and sells net freely. HEDGE mode keeps ``PositionAction.CLOSE`` because long
        and short positions are tracked separately and the close must target the right side.
        """
        if self.is_perpetual:
            connector = self.connectors[self.config.connector_name]
            if connector.position_mode == PositionMode.ONEWAY:
                return PositionAction.OPEN
        return PositionAction.CLOSE

    @property
    def trade_pnl_pct(self) -> Decimal:
        """
        Calculate the trade pnl (Pure pnl without fees)

        :return: The trade pnl percentage.
        """
        if self.open_filled_amount != Decimal("0") and self.close_type not in [CloseType.FAILED, CloseType.POSITION_HOLD]:
            if self.config.side == TradeType.BUY:
                return (self.close_price - self.entry_price) / self.entry_price
            else:
                return (self.entry_price - self.close_price) / self.entry_price
        else:
            return Decimal("0")

    @property
    def current_gross_pnl_pct(self) -> Decimal:
        """Gross mark return relative to entry_price (unaffected by partial close or fees)."""
        if self.open_filled_amount == Decimal("0") or self.entry_price <= Decimal("0"):
            return Decimal("0")
        mkt = self.current_market_price
        if self.config.side == TradeType.BUY:
            return (mkt - self.entry_price) / self.entry_price
        return (self.entry_price - mkt) / self.entry_price

    @property
    def trade_pnl_quote(self) -> Decimal:
        """
        Calculate the trade pnl in quote asset

        :return: The trade pnl in quote asset.
        """
        partial_orders = []
        seen_partial_ids = set()
        for order in [
            *(getattr(self, "_tp1_orders", None) or []),
            *([getattr(self, "_tp1_limit_order", None)] if getattr(self, "_tp1_limit_order", None) is not None else []),
            *(getattr(self, "_tp2_orders", None) or []),
            *([getattr(self, "_tp2_limit_order", None)] if getattr(self, "_tp2_limit_order", None) is not None else []),
        ]:
            oid = getattr(order, "order_id", None)
            if oid is not None:
                if oid in seen_partial_ids:
                    continue
                seen_partial_ids.add(oid)
            partial_orders.append(order)
        if not partial_orders:
            return self.trade_pnl_pct * self.open_filled_amount * self.entry_price
        partial_closed_qty = Decimal("0")
        partial_realized_quote = Decimal("0")
        for order in partial_orders:
            q = getattr(order, "executed_amount_base", Decimal("0")) or Decimal("0")
            px = getattr(order, "average_executed_price", None)
            if q > Decimal("0") and px is not None and px > Decimal("0"):
                partial_closed_qty += q
                diff = (px - self.entry_price) if self.config.side == TradeType.BUY else (self.entry_price - px)
                partial_realized_quote += q * diff
        rem_qty = max(Decimal("0"), self.open_filled_amount - partial_closed_qty)
        return partial_realized_quote + self.trade_pnl_pct * rem_qty * self.entry_price

    def get_net_pnl_quote(self) -> Decimal:
        """
        Calculate the net pnl in quote asset

        :return: The net pnl in quote asset.
        """
        return self.trade_pnl_quote - self.cum_fees_quote

    def get_cum_fees_quote(self) -> Decimal:
        """
        Calculate the cumulative fees in quote asset

        :return: The cumulative fees in quote asset.
        """
        orders = [self._open_order, self._close_order]
        if self._take_profit_limit_order and self._take_profit_limit_order != self._close_order:
            orders.append(self._take_profit_limit_order)
        if getattr(self, "_tp1_limit_order", None) and self._tp1_limit_order != self._close_order:
            orders.append(self._tp1_limit_order)
        if getattr(self, "_tp1_orders", None):
            orders.extend(self._tp1_orders)
        if getattr(self, "_tp2_limit_order", None) and self._tp2_limit_order != self._close_order:
            orders.append(self._tp2_limit_order)
        if getattr(self, "_tp2_orders", None):
            orders.extend(self._tp2_orders)
        if hasattr(self, "_failed_orders") and self._failed_orders:
            orders.extend(self._failed_orders)
        seen_order_ids = set()
        total_fees = Decimal("0")
        for order in orders:
            if order and order.order_id not in seen_order_ids:
                seen_order_ids.add(order.order_id)
                total_fees += order.cum_fees_quote
        return total_fees

    def get_net_pnl_pct(self) -> Decimal:
        """
        Calculate the net pnl percentage

        :return: The net pnl percentage.
        """
        return self.net_pnl_quote / self.open_filled_amount_quote if self.open_filled_amount_quote != Decimal("0") else Decimal("0")

    @property
    def end_time(self) -> Optional[float]:
        """
        Calculate the end time of the position based on the time limit

        :return: The end time of the position.
        """
        if not self.config.triple_barrier_config.time_limit:
            return None
        return self.config.timestamp + self.config.triple_barrier_config.time_limit

    @property
    def take_profit_price(self):
        """
        This method is responsible for calculating the take profit price to place the take profit limit order.

        :return: The take profit price.
        """
        quote_target = self.config.triple_barrier_config.take_profit_quote
        quote_tp_price = None
        if quote_target is not None and self.open_filled_amount > 0:
            if self.config.side == TradeType.BUY:
                quote_tp_price = self.entry_price + (quote_target / self.open_filled_amount)
            else:
                quote_tp_price = self.entry_price - (quote_target / self.open_filled_amount)

        mean_tp_price = None
        if self.config.triple_barrier_config.take_profit:
            if self.config.side == TradeType.BUY:
                mean_tp_price = self.entry_price * (1 + self.config.triple_barrier_config.take_profit)
                if self.config.triple_barrier_config.take_profit_order_type == OrderType.LIMIT_MAKER:
                    mean_tp_price = max(mean_tp_price,
                                        self.get_price(self.config.connector_name, self.config.trading_pair,
                                                       PriceType.BestAsk))
            else:
                mean_tp_price = self.entry_price * (1 - self.config.triple_barrier_config.take_profit)
                if self.config.triple_barrier_config.take_profit_order_type == OrderType.LIMIT_MAKER:
                    mean_tp_price = min(mean_tp_price,
                                        self.get_price(self.config.connector_name, self.config.trading_pair,
                                                       PriceType.BestBid))

        if quote_tp_price is not None and mean_tp_price is not None:
            if self.config.side == TradeType.BUY:
                return min(quote_tp_price, mean_tp_price)
            else:
                return max(quote_tp_price, mean_tp_price)
        elif quote_tp_price is not None:
            return quote_tp_price
        elif mean_tp_price is not None:
            return mean_tp_price
        return self.entry_price

    def _partial_tp_price(self, tp_pct: Optional[Decimal]) -> Optional[Decimal]:
        """Compute quantized partial TP limit price for a target gross return fraction."""
        if tp_pct is None or self.entry_price <= Decimal("0"):
            return None
        if self.config.side == TradeType.BUY:
            raw_px = self.entry_price * (Decimal("1") + tp_pct)
        else:
            raw_px = self.entry_price * (Decimal("1") - tp_pct)
        try:
            connector = self.connectors[self.config.connector_name]
            q_px = connector.quantize_order_price(self.config.trading_pair, raw_px)
            return q_px if isinstance(q_px, Decimal) and q_px > Decimal("0") else raw_px
        except Exception:
            return raw_px

    @property
    def tp1_price(self) -> Optional[Decimal]:
        """Compute quantized partial TP1 limit price when configured."""
        return self._partial_tp_price(self.config.triple_barrier_config.tp1_take_profit)

    @property
    def tp2_price(self) -> Optional[Decimal]:
        """Compute quantized partial TP2 limit price when configured."""
        return self._partial_tp_price(getattr(self.config.triple_barrier_config, "tp2_take_profit", None))

    async def control_task(self):
        """
        This method is responsible for controlling the task based on the status of the executor.

        :return: None
        """
        if self.status == RunnableStatus.RUNNING:
            self.control_open_order()
            self.control_barriers()
        elif self.status == RunnableStatus.SHUTTING_DOWN:
            await self.control_shutdown_process()

    def all_orders_completed(self):
        """
        This method is responsible for checking if the open orders are completed.

        :return: True if the open orders are completed, False otherwise.
        """
        open_order_condition = not self._open_order or self._open_order.is_done
        take_profit_condition = not self._take_profit_limit_order or self._take_profit_limit_order.is_done
        tp1_order = getattr(self, "_tp1_limit_order", None)
        tp1_condition = not tp1_order or tp1_order.is_done
        tp2_order = getattr(self, "_tp2_limit_order", None)
        tp2_condition = not tp2_order or tp2_order.is_done
        close_order_condition = not self._close_order or self._close_order.is_done
        return open_order_condition and take_profit_condition and tp1_condition and tp2_condition and close_order_condition

    async def control_shutdown_process(self):
        """
        This method is responsible for controlling the shutdown process of the executor.

        :return: None
        """
        self.close_timestamp = self._strategy.current_timestamp
        if self.all_orders_completed():
            if self.close_type == CloseType.POSITION_HOLD:
                if self._open_order and self._open_order.is_filled:
                    self._held_position_orders.append(self._open_order.order.to_json())
                if self._close_order and self._close_order.is_filled:
                    self._held_position_orders.append(self._close_order.order.to_json())
                if len(self._held_position_orders) == 0:
                    self.close_type = CloseType.EARLY_STOP
                self.stop()
            elif self.open_and_close_volume_match():
                self.stop()
            else:
                await self.control_close_order()
                self._current_retries += 1
        else:
            self.cancel_open_orders()
        await self._sleep(5.0)

    def open_and_close_volume_match(self):
        if self.open_filled_amount == Decimal("0"):
            return True
        if not (self._close_order and self._close_order.is_filled):
            return False
        # Guard against a partial-size TP order filling after additional open fills arrived.
        min_size = getattr(getattr(self, "trading_rules", None), "min_order_size", Decimal("0"))
        min_close = min_size if isinstance(min_size, Decimal) else Decimal("0")
        if self.close_filled_amount > Decimal("0") and self.amount_to_close >= min_close and self.amount_to_close > Decimal("0"):
            return False
        return True

    async def control_close_order(self):
        """
        This method is responsible for controlling the close order. If the close order is filled and the open orders are
        completed, it stops the executor. If the close order is not placed, it places the close order. If the close order
        is not filled, it waits for the close order to be filled and requests the order information to the connector.
        """
        if self._close_order:
            min_size = getattr(getattr(self, "trading_rules", None), "min_order_size", Decimal("0"))
            min_close = min_size if isinstance(min_size, Decimal) else Decimal("0")
            if (self._close_order.is_filled and self.close_filled_amount > Decimal("0")
                    and self.amount_to_close >= min_close and self.amount_to_close > Decimal("0")):
                self._cum_close_filled_amount += self._close_order.executed_amount_base
                self._failed_orders.append(self._close_order)
                if self._take_profit_limit_order and self._take_profit_limit_order.order_id == self._close_order.order_id:
                    self._take_profit_limit_order = None
                self._close_order = None
                return
            in_flight_order = self.get_in_flight_order(self.config.connector_name,
                                                       self._close_order.order_id) if not self._close_order.order else self._close_order.order
            if in_flight_order:
                self._close_order.order = in_flight_order
                connector = self.connectors[self.config.connector_name]
                await connector._update_orders_with_error_handler(
                    orders=[in_flight_order],
                    error_handler=connector._handle_update_error_for_lost_order)
                self.logger().info("Waiting for close order to be filled")
            else:
                self._failed_orders.append(self._close_order)
                self._close_order = None
        else:
            price = Decimal("NaN")
            quote_target = self.config.triple_barrier_config.take_profit_quote
            if self.close_type == CloseType.TAKE_PROFIT and self.open_filled_amount > 0:
                target = quote_target
                if target is None and self.config.triple_barrier_config.take_profit:
                    target = self.config.triple_barrier_config.take_profit * self.open_filled_amount_quote
                if target is not None and target > 0:
                    if self.config.side == TradeType.BUY:
                        raw_price = self.entry_price + (target / self.open_filled_amount)
                    else:
                        raw_price = self.entry_price - (target / self.open_filled_amount)
                    try:
                        price = self.connectors[self.config.connector_name].quantize_order_price(
                            self.config.trading_pair, raw_price)
                    except Exception:
                        price = raw_price
            self.place_close_order_and_cancel_open_orders(close_type=self.close_type, price=price)

    async def on_start(self):
        """
        This method is responsible for starting the executor and validating if the position is expired. The base method
        validates if there is enough balance to place the open order.

        :return: None
        """
        await super().on_start()
        if self.is_expired:
            self.close_type = CloseType.EXPIRED
            self.stop()

    def control_open_order(self):
        """
        This method is responsible for controlling the open order. It checks if the open order is not placed and if the
        close price is within the activation bounds to place the open order.

        :return: None
        """
        if not self._open_order:
            if self._is_within_activation_bounds(self.config.entry_price, self.config.side,
                                                 self.config.triple_barrier_config.open_order_type):
                self.place_open_order()
        else:
            if self._open_order.order and not self._open_order.is_filled and \
                    not self._is_within_activation_bounds(self.config.entry_price, self.config.side,
                                                          self.config.triple_barrier_config.open_order_type):
                self.cancel_open_order()

    def _is_within_activation_bounds(self, order_price: Decimal, side: TradeType, order_type: OrderType) -> bool:
        """
        This method is responsible for checking if the close price is within the activation bounds to place the open
        order. If the activation bounds are not set, it returns True. This makes the executor more capital efficient.

        :param close_price: The close price to be checked.
        :return: True if the close price is within the activation bounds, False otherwise.
        """
        activation_bounds = self.config.activation_bounds
        mid_price = self.get_price(self.config.connector_name, self.config.trading_pair, PriceType.MidPrice)
        if activation_bounds:
            if order_type.is_limit_type():
                if side == TradeType.BUY:
                    return order_price >= mid_price * (1 - activation_bounds[0])
                else:
                    return order_price <= mid_price * (1 + activation_bounds[0])
            else:
                if side == TradeType.BUY:
                    min_price_to_buy = order_price * (1 - activation_bounds[0])
                    max_price_to_buy = order_price * (1 + activation_bounds[1])
                    return min_price_to_buy <= mid_price <= max_price_to_buy
                else:
                    min_price_to_sell = order_price * (1 - activation_bounds[1])
                    max_price_to_sell = order_price * (1 + activation_bounds[0])
                    return min_price_to_sell <= mid_price <= max_price_to_sell
        else:
            return True

    def place_open_order(self):
        """
        This method is responsible for placing the open order.

        :return: None
        """
        order_id = self.place_order(
            connector_name=self.config.connector_name,
            trading_pair=self.config.trading_pair,
            order_type=self.config.triple_barrier_config.open_order_type,
            amount=self.config.amount,
            price=self.entry_price,
            side=self.config.side,
            position_action=PositionAction.OPEN,
        )
        self._open_order = TrackedOrder(order_id=order_id)
        self.logger().debug(f"Executor ID: {self.config.id} - Placing open order {order_id}")

    def control_barriers(self):
        """
        This method is responsible for controlling the barriers. It controls the stop loss, take profit, time limit and
        trailing stop.

        :return: None
        """
        # Close on gross price PnL, including partial fills. Fees are not part of the trigger.
        # After the close fills, realized PnL stays net_pnl_quote = trade_pnl_quote - cum_fees_quote.
        quote_target = self.config.triple_barrier_config.take_profit_quote
        if (quote_target is not None and self.open_filled_amount > 0
                and self.trade_pnl_quote >= quote_target):
            if self.config.side == TradeType.BUY:
                raw_price = self.entry_price + (quote_target / self.open_filled_amount)
            else:
                raw_price = self.entry_price - (quote_target / self.open_filled_amount)
            try:
                target_price = self.connectors[self.config.connector_name].quantize_order_price(
                    self.config.trading_pair, raw_price)
            except Exception:
                target_price = raw_price
            self.place_close_order_and_cancel_open_orders(close_type=CloseType.TAKE_PROFIT, price=target_price)
            return
        has_min_size = True
        trading_rules = getattr(self, "trading_rules", None)
        if trading_rules:
            min_size = getattr(trading_rules, "min_order_size", Decimal("0"))
            min_notional = getattr(trading_rules, "min_notional_size", Decimal("0"))
            if isinstance(min_size, Decimal) and self.open_filled_amount < min_size:
                has_min_size = False
            if isinstance(min_notional, Decimal) and self.open_filled_amount_quote < min_notional:
                has_min_size = False

        if has_min_size and self.open_filled_amount > Decimal("0"):
            tb = self.config.triple_barrier_config
            self.control_stop_loss()
            if getattr(self, "status", None) in (RunnableStatus.SHUTTING_DOWN, RunnableStatus.TERMINATED):
                return
            if getattr(tb, "tp1_take_profit", None) is not None and getattr(tb, "tp1_close_pct", None) is not None:
                self.control_tp1()
                if getattr(self, "status", None) in (RunnableStatus.SHUTTING_DOWN, RunnableStatus.TERMINATED):
                    return
            if getattr(tb, "tp2_take_profit", None) is not None and getattr(tb, "tp2_close_pct", None) is not None:
                self.control_tp2()
                if getattr(self, "status", None) in (RunnableStatus.SHUTTING_DOWN, RunnableStatus.TERMINATED):
                    return
            if getattr(tb, "soft_be_trigger_pct", None) is not None and getattr(tb, "soft_be_stop_loss_pct", None) is not None:
                self.control_soft_be()
                if getattr(self, "status", None) in (RunnableStatus.SHUTTING_DOWN, RunnableStatus.TERMINATED):
                    return
            self.control_trailing_stop()
            if getattr(self, "status", None) in (RunnableStatus.SHUTTING_DOWN, RunnableStatus.TERMINATED):
                return
            self.control_take_profit()
            if getattr(self, "status", None) in (RunnableStatus.SHUTTING_DOWN, RunnableStatus.TERMINATED):
                return
        self.control_time_limit()

    def place_close_order_and_cancel_open_orders(self, close_type: CloseType, price: Decimal = Decimal("NaN")):
        """
        This method is responsible for placing the close order and canceling the open orders. If the difference between
        the open filled amount and the close filled amount is greater than the minimum order size, it places the close
        order. It also cancels the open orders.

        :param close_type: The type of the close order.
        :param price: The price to be used in the close order.
        :return: None
        """
        self.cancel_open_orders()
        if self.amount_to_close >= self.trading_rules.min_order_size and close_type != CloseType.POSITION_HOLD:
            order_type = OrderType.LIMIT if (price is not None and price.is_finite() and price > 0) else OrderType.MARKET
            order_id = self.place_order(
                connector_name=self.config.connector_name,
                trading_pair=self.config.trading_pair,
                order_type=order_type,
                amount=self.amount_to_close,
                price=price,
                side=self.close_order_side,
                position_action=self.close_position_action,
            )
            self._close_order = TrackedOrder(order_id=order_id)
            self.logger().debug(f"Executor ID: {self.config.id} - Placing close order {order_id} --> Filled amount: {self.open_filled_amount}")
        self.close_type = close_type
        self.close_timestamp = self._strategy.current_timestamp
        self._status = RunnableStatus.SHUTTING_DOWN

    def cancel_open_orders(self):
        """
        This method is responsible for canceling the open orders.

        :return: None
        """
        if self._open_order and self._open_order.order and self._open_order.order.is_open:
            self.cancel_open_order()
        if self._take_profit_limit_order and self._take_profit_limit_order.order and self._take_profit_limit_order.order.is_open:
            self.cancel_take_profit()
        tp1_order = getattr(self, "_tp1_limit_order", None)
        if tp1_order and tp1_order.order and tp1_order.order.is_open:
            self.cancel_tp1()
        tp2_order = getattr(self, "_tp2_limit_order", None)
        if tp2_order and tp2_order.order and tp2_order.order.is_open:
            self.cancel_tp2()

    def _apply_sl_floor_lock(self, lock: Optional[Decimal]):
        """Raise the effective stop-loss floor when a higher lock level is reached."""
        if lock is None:
            return
        if self._effective_sl_floor_pct is None or lock > self._effective_sl_floor_pct:
            self._effective_sl_floor_pct = lock

    def _apply_tp1_be_lock(self):
        """Raise the effective stop-loss floor once partial TP1 completes."""
        self._apply_sl_floor_lock(self.config.triple_barrier_config.tp1_be_stop_loss_pct)

    def _apply_tp2_be_lock(self):
        """Raise the effective stop-loss floor once partial TP2 completes."""
        self._apply_sl_floor_lock(getattr(self.config.triple_barrier_config, "tp2_be_stop_loss_pct", None))

    def _quantized_tp1_amounts(self, target_frac: Decimal) -> Tuple[Decimal, Decimal]:
        """Return quantized (tp1_qty, remaining_qty) for partial TP1 splitting."""
        total = self.amount_to_close
        raw_tp1 = total * target_frac
        try:
            q_tp1 = self.connectors[self.config.connector_name].quantize_order_amount(
                trading_pair=self.config.trading_pair,
                amount=raw_tp1,
            )
            tp1_qty = q_tp1 if isinstance(q_tp1, Decimal) else raw_tp1
        except Exception:
            tp1_qty = raw_tp1
        rem_raw = total - tp1_qty
        try:
            q_rem = self.connectors[self.config.connector_name].quantize_order_amount(
                trading_pair=self.config.trading_pair,
                amount=rem_raw,
            )
            rem_qty = q_rem if isinstance(q_rem, Decimal) else rem_raw
        except Exception:
            rem_qty = rem_raw
        return tp1_qty, rem_qty

    def control_tp1(self):
        """Manage resting partial TP1 limit order and promote BE stop/trailing after fill."""
        tb = self.config.triple_barrier_config
        if tb.tp1_take_profit is None or tb.tp1_close_pct is None or self._tp1_done:
            return
        if self._tp1_limit_order is not None:
            if self._tp1_limit_order.is_filled and self._tp1_limit_order.is_done:
                self._cum_close_filled_amount += self._tp1_limit_order.executed_amount_base
                self._tp1_orders.append(self._tp1_limit_order)
                self._tp1_limit_order = None
                self._tp1_done = True
                self._apply_tp1_be_lock()
                self.control_stop_loss()
            return
        if self._tp1_skipped_small:
            if self.current_gross_pnl_pct >= tb.tp1_take_profit:
                self._tp1_done = True
                self._apply_tp1_be_lock()
                self.control_stop_loss()
            return
        # Wait until open order settles (or finishes) so lot split matches final entry size cleanly.
        if self._open_order and self._open_order.order and not self._open_order.is_done:
            return
        tp1_px = self.tp1_price
        if tp1_px is None or tp1_px <= Decimal("0"):
            return
        tp1_qty, rem_qty = self._quantized_tp1_amounts(tb.tp1_close_pct)
        min_size = getattr(getattr(self, "trading_rules", None), "min_order_size", Decimal("0"))
        min_notional = getattr(getattr(self, "trading_rules", None), "min_notional_size", Decimal("0"))
        min_size_d = min_size if isinstance(min_size, Decimal) else Decimal("0")
        min_notional_d = min_notional if isinstance(min_notional, Decimal) else Decimal("0")
        valid_split = (
            tp1_qty > Decimal("0")
            and rem_qty > Decimal("0")
            and tp1_qty >= min_size_d
            and rem_qty >= min_size_d
            and tp1_qty * tp1_px >= min_notional_d
            and rem_qty * tp1_px >= min_notional_d
        )
        if not valid_split:
            self._tp1_skipped_small = True
            if self.current_gross_pnl_pct >= tb.tp1_take_profit:
                self._tp1_done = True
                self._apply_tp1_be_lock()
            return
        order_id = self.place_order(
            connector_name=self.config.connector_name,
            trading_pair=self.config.trading_pair,
            amount=tp1_qty,
            price=tp1_px,
            order_type=tb.tp1_order_type,
            position_action=self.close_position_action,
            side=self.close_order_side,
        )
        self._tp1_limit_order = TrackedOrder(order_id=order_id)
        self.logger().info(
            f"Executor ID: {self.config.id} - Placing partial TP1 ({tb.tp1_close_pct*100:.0f}%) "
            f"order {order_id} qty={tp1_qty} px={tp1_px}"
        )

    def control_tp2(self):
        """Manage resting C7 intermediate partial TP2 limit order and raise SL lock after fill."""
        tb = self.config.triple_barrier_config
        tp2_tp = getattr(tb, "tp2_take_profit", None)
        tp2_close = getattr(tb, "tp2_close_pct", None)
        if tp2_tp is None or tp2_close is None or self._tp2_done:
            return
        if self._tp2_limit_order is not None:
            if self._tp2_limit_order.is_filled and self._tp2_limit_order.is_done:
                self._cum_close_filled_amount += self._tp2_limit_order.executed_amount_base
                self._tp2_orders.append(self._tp2_limit_order)
                self._tp2_limit_order = None
                self._tp2_done = True
                self._apply_tp2_be_lock()
                self.control_stop_loss()
            return
        if self._tp2_skipped_small:
            if self.current_gross_pnl_pct >= tp2_tp:
                self._tp2_done = True
                self._apply_tp2_be_lock()
                self.control_stop_loss()
            return
        if self._open_order and self._open_order.order and not self._open_order.is_done:
            return
        tp2_px = self.tp2_price
        if tp2_px is None or tp2_px <= Decimal("0"):
            return
        tp1_reserved = Decimal("0")
        tp1_ord = getattr(self, "_tp1_limit_order", None)
        if tp1_ord is not None and not tp1_ord.is_done:
            tp1_inflight = getattr(tp1_ord, "order", None)
            tp1_total = getattr(tp1_inflight, "amount", None) if tp1_inflight is not None else getattr(tp1_ord, "amount", None)
            if tp1_total is None and getattr(tb, "tp1_close_pct", None) is not None:
                tp1_total, _ = self._quantized_tp1_amounts(tb.tp1_close_pct)
            if tp1_total is not None:
                tp1_reserved = max(Decimal("0"), Decimal(str(tp1_total)) - tp1_ord.executed_amount_base)
        avail_rem = max(Decimal("0"), self.amount_to_close - tp1_reserved)
        base_qty = self.open_filled_amount if self.open_filled_amount > Decimal("0") else self.amount_to_close
        raw_tp2 = min(avail_rem, base_qty * tp2_close)
        try:
            q_tp2 = self.connectors[self.config.connector_name].quantize_order_amount(
                trading_pair=self.config.trading_pair,
                amount=raw_tp2,
            )
            tp2_qty = q_tp2 if isinstance(q_tp2, Decimal) else raw_tp2
        except Exception:
            tp2_qty = raw_tp2
        rem_raw = avail_rem - tp2_qty
        try:
            q_rem = self.connectors[self.config.connector_name].quantize_order_amount(
                trading_pair=self.config.trading_pair,
                amount=rem_raw,
            )
            tail_rem = q_rem if isinstance(q_rem, Decimal) else rem_raw
        except Exception:
            tail_rem = rem_raw
        min_size = getattr(getattr(self, "trading_rules", None), "min_order_size", Decimal("0"))
        min_notional = getattr(getattr(self, "trading_rules", None), "min_notional_size", Decimal("0"))
        min_size_d = min_size if isinstance(min_size, Decimal) else Decimal("0")
        min_notional_d = min_notional if isinstance(min_notional, Decimal) else Decimal("0")
        valid_split = (
            tp2_qty > Decimal("0")
            and tail_rem > Decimal("0")
            and tp2_qty >= min_size_d
            and tail_rem >= min_size_d
            and tp2_qty * tp2_px >= min_notional_d
            and tail_rem * tp2_px >= min_notional_d
        )
        if not valid_split:
            self._tp2_skipped_small = True
            if self.current_gross_pnl_pct >= tp2_tp:
                self._tp2_done = True
                self._apply_tp2_be_lock()
            return
        order_id = self.place_order(
            connector_name=self.config.connector_name,
            trading_pair=self.config.trading_pair,
            amount=tp2_qty,
            price=tp2_px,
            order_type=getattr(tb, "tp2_order_type", OrderType.LIMIT),
            position_action=self.close_position_action,
            side=self.close_order_side,
        )
        self._tp2_limit_order = TrackedOrder(order_id=order_id)
        self.logger().info(
            f"Executor ID: {self.config.id} - Placing partial TP2 ({tp2_close*100:.0f}%) "
            f"order {order_id} qty={tp2_qty} px={tp2_px}"
        )

    def control_soft_be(self):
        """Raise initial stop-loss to volatility-scaled SoftBE once MFE trigger is reached."""
        tb = self.config.triple_barrier_config
        if tb.soft_be_trigger_pct is None or tb.soft_be_stop_loss_pct is None or self._soft_be_triggered:
            return
        if self.current_gross_pnl_pct >= tb.soft_be_trigger_pct:
            self._soft_be_triggered = True
            if self._effective_sl_floor_pct is None or tb.soft_be_stop_loss_pct > self._effective_sl_floor_pct:
                self._effective_sl_floor_pct = tb.soft_be_stop_loss_pct
            self.logger().info(
                f"Executor ID: {self.config.id} ({self.config.trading_pair}) SoftBE armed: "
                f"SL floor raised to {self._effective_sl_floor_pct * 100:.2f}%"
            )
            self.control_stop_loss()

    def control_stop_loss(self):
        """
        This method is responsible for controlling the stop loss. If the pnl percentage breaches the active stop loss
        floor, it places the close order and cancels the open orders.

        :return: None
        """
        tb = self.config.triple_barrier_config
        if (
            getattr(tb, "use_gross_pnl_triggers", False)
            or getattr(tb, "soft_be_trigger_pct", None) is not None
            or getattr(tb, "tp1_take_profit", None) is not None
            or getattr(tb, "tp2_take_profit", None) is not None
            or getattr(tb, "chandelier_atr4h_mult", None) is not None
        ):
            if self._effective_sl_floor_pct is None and getattr(tb, "stop_loss", None) is not None:
                self._effective_sl_floor_pct = -tb.stop_loss
            if self._effective_sl_floor_pct is not None and self.current_gross_pnl_pct <= self._effective_sl_floor_pct:
                ct = (
                    CloseType.TRAILING_STOP
                    if (self._effective_sl_floor_pct > Decimal("0") or self._tp1_done or getattr(self, "_tp2_done", False))
                    else CloseType.STOP_LOSS
                )
                self.place_close_order_and_cancel_open_orders(close_type=ct)
            return
        if getattr(tb, "stop_loss", None):
            if self.net_pnl_pct <= -tb.stop_loss:
                self.place_close_order_and_cancel_open_orders(close_type=CloseType.STOP_LOSS)

    def _quantized_amount_to_close(self) -> Decimal:
        """Return remaining close amount quantized to exchange lot rules."""
        amount = self.amount_to_close
        if amount <= Decimal("0") or self.close_filled_amount == Decimal("0"):
            return amount
        quantized = self.connectors[self.config.connector_name].quantize_order_amount(
            trading_pair=self.config.trading_pair,
            amount=amount,
        )
        return quantized if isinstance(quantized, Decimal) else amount

    def control_take_profit(self):
        """
        This method is responsible for controlling the take profit. If the net pnl percentage is greater than the take
        profit percentage, it places the close order and cancels the open orders. If the take profit order type is limit,
        it places the take profit limit order. If the amount of the take profit order is different than the total amount
        executed in the open order, it cancels the stale take profit order so it can be replaced once cancelled.

        :return: None
        """
        if self.config.triple_barrier_config.take_profit:
            tb = self.config.triple_barrier_config
            # Wait for resting TP1 and partial TP2 limit orders before posting final TP so reduce orders never double-count.
            waiting_tp1 = (
                getattr(tb, "tp1_take_profit", None) is not None
                and getattr(tb, "tp1_close_pct", None) is not None
                and not getattr(self, "_tp1_done", False)
                and not getattr(self, "_tp1_skipped_small", False)
            )
            waiting_tp2 = (
                getattr(tb, "tp2_take_profit", None) is not None
                and getattr(tb, "tp2_close_pct", None) is not None
                and not getattr(self, "_tp2_done", False)
                and not getattr(self, "_tp2_skipped_small", False)
            )
            if waiting_tp1 or waiting_tp2:
                if getattr(tb, "use_gross_pnl_triggers", False) and self.current_gross_pnl_pct >= tb.take_profit:
                    self.place_close_order_and_cancel_open_orders(close_type=CloseType.TAKE_PROFIT)
                return
            if self.config.triple_barrier_config.take_profit_order_type.is_limit_type():
                is_within_activation_bounds = self._is_within_activation_bounds(
                    self.take_profit_price, self.close_order_side,
                    self.config.triple_barrier_config.take_profit_order_type)
                target_amount = self._quantized_amount_to_close()
                min_size = getattr(getattr(self, "trading_rules", None), "min_order_size", Decimal("0"))
                has_valid_close_amount = not isinstance(min_size, Decimal) or target_amount >= min_size
                if not self._take_profit_limit_order:
                    if is_within_activation_bounds and has_valid_close_amount:
                        self.place_take_profit_limit_order()
                elif self._take_profit_limit_order.is_open and not self._take_profit_limit_order.is_filled:
                    tp_order = self._take_profit_limit_order.order
                    amount_mismatch = (
                        has_valid_close_amount
                        and tp_order is not None
                        and getattr(tp_order, "amount", None) != target_amount
                    )
                    # Identity check (`is True`) avoids MagicMock truthiness in mocked unit tests.
                    pending_cancel = getattr(tp_order, "is_pending_cancel_confirmation", False) is True
                    if (not is_within_activation_bounds or amount_mismatch) and not pending_cancel:
                        self.cancel_take_profit()
            elif self.net_pnl_pct >= self.config.triple_barrier_config.take_profit:
                self.place_close_order_and_cancel_open_orders(close_type=CloseType.TAKE_PROFIT)

    def control_time_limit(self):
        """
        This method is responsible for controlling the time limit. If the position is expired, it places the close order
        and cancels the open orders.

        :return: None
        """
        if self.is_expired:
            self.place_close_order_and_cancel_open_orders(close_type=CloseType.TIME_LIMIT)

    def place_take_profit_limit_order(self):
        """
        This method is responsible for placing the take profit limit order.

        :return: None
        """
        order_id = self.place_order(
            connector_name=self.config.connector_name,
            trading_pair=self.config.trading_pair,
            amount=self._quantized_amount_to_close(),
            price=self.take_profit_price,
            order_type=self.config.triple_barrier_config.take_profit_order_type,
            position_action=self.close_position_action,
            side=self.close_order_side,
        )
        self._take_profit_limit_order = TrackedOrder(order_id=order_id)
        self.logger().debug(f"Executor ID: {self.config.id} - Placing take profit order {order_id}")

    def renew_take_profit_order(self):
        """
        This method is responsible for renewing the take profit order.

        :return: None
        """
        self.cancel_take_profit()
        self.place_take_profit_limit_order()
        self.logger().debug("Renewing take profit order")

    def cancel_take_profit(self):
        """
        This method is responsible for canceling the take profit order.

        :return: None
        """
        self._strategy.cancel(
            connector_name=self.config.connector_name,
            trading_pair=self.config.trading_pair,
            order_id=self._take_profit_limit_order.order_id
        )
        self.logger().debug("Removing take profit")

    def cancel_tp1(self):
        """Cancel resting partial TP1 limit order."""
        tp1_order = getattr(self, "_tp1_limit_order", None)
        if tp1_order is None:
            return
        self._strategy.cancel(
            connector_name=self.config.connector_name,
            trading_pair=self.config.trading_pair,
            order_id=tp1_order.order_id,
        )
        self.logger().debug("Removing partial TP1 limit order")

    def cancel_tp2(self):
        """Cancel resting partial TP2 limit order."""
        tp2_order = getattr(self, "_tp2_limit_order", None)
        if tp2_order is None:
            return
        self._strategy.cancel(
            connector_name=self.config.connector_name,
            trading_pair=self.config.trading_pair,
            order_id=tp2_order.order_id,
        )
        self.logger().debug("Removing partial TP2 limit order")

    def cancel_open_order(self):
        """
        This method is responsible for canceling the open order.

        :return: None
        """
        self._strategy.cancel(
            connector_name=self.config.connector_name,
            trading_pair=self.config.trading_pair,
            order_id=self._open_order.order_id
        )
        self.logger().debug("Removing open order")

    def early_stop(self, keep_position: bool = False):
        """
        This method allows strategy to stop the executor early.

        :return: None
        """
        self.close_type = CloseType.POSITION_HOLD if keep_position else CloseType.EARLY_STOP
        self._status = RunnableStatus.SHUTTING_DOWN

    def update_barriers(
        self,
        take_profit: Optional[Decimal] = None,
        time_limit: Optional[int] = None,
        trailing_stop: Optional[TrailingStop] = None,
        use_gross_pnl_triggers: Optional[bool] = None,
    ) -> None:
        """Dynamically update triple-barrier limits on an active executor (e.g., B3 regime handoff)."""
        tb = self.config.triple_barrier_config
        if take_profit is not None and tb.take_profit != take_profit:
            tb.take_profit = take_profit
            if (
                self._take_profit_limit_order is not None
                and self._take_profit_limit_order.is_open
                and not self._take_profit_limit_order.is_filled
                and not getattr(self._take_profit_limit_order.order, "is_pending_cancel_confirmation", False)
            ):
                self.cancel_take_profit()
        if time_limit is not None:
            tb.time_limit = max(int(tb.time_limit or 0), int(time_limit))
        if trailing_stop is not None and tb.trailing_stop is None:
            tb.trailing_stop = trailing_stop
        if use_gross_pnl_triggers is not None:
            tb.use_gross_pnl_triggers = bool(use_gross_pnl_triggers)
        self._b3_handed_off = True

    def _collect_held_position_orders(self) -> List[Dict]:
        """Snapshot residual exposure for a forced stop at the shutdown deadline.

        Same fills the POSITION_HOLD branch of control_shutdown_process would retain:
        the entry and any close-side fills, deduped by client order id.
        """
        held = list(self._held_position_orders)
        seen = {order.get("client_order_id") for order in held}
        for tracked in (
            self._open_order,
            self._close_order,
            self._take_profit_limit_order,
            getattr(self, "_tp1_limit_order", None),
            *(getattr(self, "_tp1_orders", None) or []),
            getattr(self, "_tp2_limit_order", None),
            *(getattr(self, "_tp2_orders", None) or []),
        ):
            if tracked and tracked.is_filled and tracked.order and tracked.order.client_order_id not in seen:
                seen.add(tracked.order.client_order_id)
                held.append(tracked.order.to_json())
        return held

    def update_tracked_orders_with_order_id(self, order_id: str):
        """
        This method is responsible for updating the tracked orders with the information from the InFlightOrder, using
        the order_id as a reference.

        :param order_id: The order_id to be used as a reference.
        :return: None
        """
        in_flight_order = self.get_in_flight_order(self.config.connector_name, order_id)
        if self._open_order and self._open_order.order_id == order_id:
            self._open_order.order = in_flight_order
        elif self._close_order and self._close_order.order_id == order_id:
            self._close_order.order = in_flight_order
        elif self._take_profit_limit_order and self._take_profit_limit_order.order_id == order_id:
            self._take_profit_limit_order.order = in_flight_order
        elif getattr(self, "_tp1_limit_order", None) and self._tp1_limit_order.order_id == order_id:
            self._tp1_limit_order.order = in_flight_order
        elif getattr(self, "_tp2_limit_order", None) and self._tp2_limit_order.order_id == order_id:
            self._tp2_limit_order.order = in_flight_order

    def process_order_created_event(self, _, market, event: Union[BuyOrderCreatedEvent, SellOrderCreatedEvent]):
        """
        This method is responsible for processing the order created event. Here we will update the TrackedOrder with the
        order_id.
        """
        self.update_tracked_orders_with_order_id(event.order_id)

    def process_order_filled_event(self, _, market, event: OrderFilledEvent):
        """
        This method is responsible for processing the order filled event. Here we will update the value of
        _total_executed_amount_backup, that can be used if the InFlightOrder
        is not available.
        """
        self.update_tracked_orders_with_order_id(event.order_id)

    def process_order_completed_event(self, _, market, event: Union[BuyOrderCompletedEvent, SellOrderCompletedEvent]):
        """
        This method is responsible for processing the order completed event. Here we will check if the id is one of the
        tracked orders and update the state
        """
        self._total_executed_amount_backup += event.base_asset_amount
        self.update_tracked_orders_with_order_id(event.order_id)

        if getattr(self, "_tp1_limit_order", None) and self._tp1_limit_order.order_id == event.order_id:
            self._cum_close_filled_amount += self._tp1_limit_order.executed_amount_base
            self._tp1_orders.append(self._tp1_limit_order)
            self._tp1_limit_order = None
            self._tp1_done = True
            self._apply_tp1_be_lock()
            self.logger().info(
                f"Executor ID: {self.config.id} ({self.config.trading_pair}) TP1 completed; "
                f"SL floor={self._effective_sl_floor_pct}, trailing armed={self.config.triple_barrier_config.trailing_arm_on_tp1}"
            )
            return

        if getattr(self, "_tp2_limit_order", None) and self._tp2_limit_order.order_id == event.order_id:
            self._cum_close_filled_amount += self._tp2_limit_order.executed_amount_base
            self._tp2_orders.append(self._tp2_limit_order)
            self._tp2_limit_order = None
            self._tp2_done = True
            self._apply_tp2_be_lock()
            self.logger().info(
                f"Executor ID: {self.config.id} ({self.config.trading_pair}) TP2 partial completed; "
                f"SL floor={self._effective_sl_floor_pct}"
            )
            return

        if self._take_profit_limit_order and self._take_profit_limit_order.order_id == event.order_id:
            self.close_type = CloseType.TAKE_PROFIT
            self._close_order = self._take_profit_limit_order
            self._status = RunnableStatus.SHUTTING_DOWN

    def process_order_canceled_event(self, _, market: ConnectorBase, event: OrderCancelledEvent):
        """
        This method is responsible for processing the order canceled event
        """
        if self._close_order and event.order_id == self._close_order.order_id:
            self._cum_close_filled_amount += self._close_order.executed_amount_base
            self._failed_orders.append(self._close_order)
            self._close_order = None
        if self._open_order and event.order_id == self._open_order.order_id:
            if self._open_order.fee_asset == self.config.trading_pair.split("-")[0]:
                open_filled = self._open_order.executed_amount_base - self._open_order.cum_fees_base
            else:
                open_filled = self._open_order.executed_amount_base
            self._cum_open_filled_amount += open_filled
            self._failed_orders.append(self._open_order)
            self._open_order = None
        if self._take_profit_limit_order and event.order_id == self._take_profit_limit_order.order_id:
            self._cum_close_filled_amount += self._take_profit_limit_order.executed_amount_base
            self._failed_orders.append(self._take_profit_limit_order)
            self._take_profit_limit_order = None
        if getattr(self, "_tp1_limit_order", None) and event.order_id == self._tp1_limit_order.order_id:
            if self._tp1_limit_order.executed_amount_base > Decimal("0"):
                self._cum_close_filled_amount += self._tp1_limit_order.executed_amount_base
                self._tp1_orders.append(self._tp1_limit_order)
            else:
                self._failed_orders.append(self._tp1_limit_order)
            self._tp1_limit_order = None
        if getattr(self, "_tp2_limit_order", None) and event.order_id == self._tp2_limit_order.order_id:
            if self._tp2_limit_order.executed_amount_base > Decimal("0"):
                self._cum_close_filled_amount += self._tp2_limit_order.executed_amount_base
                self._tp2_orders.append(self._tp2_limit_order)
            else:
                self._failed_orders.append(self._tp2_limit_order)
            self._tp2_limit_order = None

    def process_order_failed_event(self, _, market, event: MarketOrderFailureEvent):
        """
        This method is responsible for processing the order failed event. Here we will add the InFlightOrder to the
        failed orders list.
        """
        if self._open_order and event.order_id == self._open_order.order_id:
            if self._open_order.fee_asset == self.config.trading_pair.split("-")[0]:
                open_filled = self._open_order.executed_amount_base - self._open_order.cum_fees_base
            else:
                open_filled = self._open_order.executed_amount_base
            self._cum_open_filled_amount += open_filled
            self._failed_orders.append(self._open_order)
            self._open_order = None
            self.logger().error(f"Open order failed {event.order_id}. Retrying {self._current_retries}/{self._max_retries}")
            self._current_retries += 1
        elif self._close_order and event.order_id == self._close_order.order_id:
            self._cum_close_filled_amount += self._close_order.executed_amount_base
            self._failed_orders.append(self._close_order)
            self._close_order = None
            self.logger().error(f"Close order failed {event.order_id}. Retrying {self._current_retries}/{self._max_retries}")
            self._current_retries += 1
        elif self._take_profit_limit_order and event.order_id == self._take_profit_limit_order.order_id:
            self._cum_close_filled_amount += self._take_profit_limit_order.executed_amount_base
            self._failed_orders.append(self._take_profit_limit_order)
            self._take_profit_limit_order = None
            self.logger().error(f"Take profit order failed {event.order_id}. Retrying {self._current_retries}/{self._max_retries}")
        elif getattr(self, "_tp1_limit_order", None) and event.order_id == self._tp1_limit_order.order_id:
            if self._tp1_limit_order.executed_amount_base > Decimal("0"):
                self._cum_close_filled_amount += self._tp1_limit_order.executed_amount_base
                self._tp1_orders.append(self._tp1_limit_order)
            else:
                self._failed_orders.append(self._tp1_limit_order)
            self._tp1_limit_order = None
            self.logger().error(f"TP1 limit order failed {event.order_id}. Retrying {self._current_retries}/{self._max_retries}")
            self._current_retries += 1
        elif getattr(self, "_tp2_limit_order", None) and event.order_id == self._tp2_limit_order.order_id:
            if self._tp2_limit_order.executed_amount_base > Decimal("0"):
                self._cum_close_filled_amount += self._tp2_limit_order.executed_amount_base
                self._tp2_orders.append(self._tp2_limit_order)
            else:
                self._failed_orders.append(self._tp2_limit_order)
            self._tp2_limit_order = None
            self.logger().error(f"TP2 limit order failed {event.order_id}. Retrying {self._current_retries}/{self._max_retries}")
            self._current_retries += 1

    def get_custom_info(self) -> Dict:
        orders = [
            self._open_order,
            self._close_order,
            self._take_profit_limit_order,
            getattr(self, "_tp1_limit_order", None),
            *(getattr(self, "_tp1_orders", None) or []),
            getattr(self, "_tp2_limit_order", None),
            *(getattr(self, "_tp2_orders", None) or []),
        ]
        return {
            "level_id": self.config.level_id,
            "current_position_average_price": self.entry_price,
            "side": self.config.side,
            "current_retries": self._current_retries,
            "max_retries": self._max_retries,
            "close_price": self.close_price,
            "open_order_last_update": self._open_order.last_update_timestamp if self._open_order else None,
            "order_ids": [order.order_id for order in orders if order],
            "held_position_orders": self._held_position_orders,
            "tp1_done": getattr(self, "_tp1_done", False),
            "tp2_done": getattr(self, "_tp2_done", False),
            "soft_be_triggered": getattr(self, "_soft_be_triggered", False),
            "b3_handed_off": getattr(self, "_b3_handed_off", False),
            "effective_sl_floor_pct": self._effective_sl_floor_pct,
        }

    def to_format_status(self, scale=1.0):
        lines = []
        current_price = self.get_price(self.config.connector_name, self.config.trading_pair)
        amount_in_quote = self.entry_price * (self.open_filled_amount if self.open_filled_amount > Decimal("0") else self.config.amount)
        quote_asset = self.config.trading_pair.split("-")[1]
        if self.is_closed:
            lines.extend([f"""
| Trading Pair: {self.config.trading_pair} | Exchange: {self.config.connector_name} | Side: {self.config.side}
| Entry price: {self.entry_price:.6f} | Close price: {self.close_price:.6f} | Amount: {amount_in_quote:.4f} {quote_asset}
| Realized PNL: {self.trade_pnl_quote:.6f} {quote_asset} | Total Fee: {self.cum_fees_quote:.6f} {quote_asset}
| PNL (%): {self.net_pnl_pct * 100:.2f}% | PNL (abs): {self.net_pnl_quote:.6f} {quote_asset} | Close Type: {self.close_type}
"""])
        else:
            lines.extend([f"""
| Trading Pair: {self.config.trading_pair} | Exchange: {self.config.connector_name} | Side: {self.config.side} |
| Entry price: {self.entry_price:.6f} | Close price: {self.close_price:.6f} | Amount: {amount_in_quote:.4f} {quote_asset}
| Unrealized PNL: {self.trade_pnl_quote:.6f} {quote_asset} | Total Fee: {self.cum_fees_quote:.6f} {quote_asset}
| PNL (%): {self.net_pnl_pct * 100:.2f}% | PNL (abs): {self.net_pnl_quote:.6f} {quote_asset} | Close Type: {self.close_type}
        """])

        if self.is_trading:
            progress = 0
            if self.config.triple_barrier_config.time_limit:
                time_scale = int(scale * 60)
                seconds_remaining = (self.end_time - self._strategy.current_timestamp)
                time_progress = (self.config.triple_barrier_config.time_limit - seconds_remaining) / self.config.triple_barrier_config.time_limit
                time_bar = "".join(['*' if i < time_scale * time_progress else '-' for i in range(time_scale)])
                lines.extend([f"Time limit: {time_bar}"])

            if self.config.triple_barrier_config.take_profit and self.config.triple_barrier_config.stop_loss:
                price_scale = int(scale * 60)
                stop_loss_price = self.entry_price * (1 - self.config.triple_barrier_config.stop_loss) if self.config.side == TradeType.BUY \
                    else self.entry_price * (1 + self.config.triple_barrier_config.stop_loss)
                take_profit_price = self.entry_price * (1 + self.config.triple_barrier_config.take_profit) if self.config.side == TradeType.BUY \
                    else self.entry_price * (1 - self.config.triple_barrier_config.take_profit)
                if self.config.side == TradeType.BUY:
                    price_range = take_profit_price - stop_loss_price
                    progress = (current_price - stop_loss_price) / price_range
                elif self.config.side == TradeType.SELL:
                    price_range = stop_loss_price - take_profit_price
                    progress = (stop_loss_price - current_price) / price_range
                price_bar = [f'--{current_price:.5f}--' if i == int(price_scale * progress) else '-' for i in range(price_scale)]
                price_bar.insert(0, f"SL:{stop_loss_price:.5f}")
                price_bar.append(f"TP:{take_profit_price:.5f}")
                lines.extend(["".join(price_bar)])
            if self.config.triple_barrier_config.trailing_stop:
                lines.extend([f"Trailing stop pnl trigger: {self._trailing_stop_trigger_pct:.5f}"])
            lines.extend(["-----------------------------------------------------------------------------------------------------------"])
        return lines

    def _get_live_atr(self, attr_name: str) -> Optional[Decimal]:
        strategy = getattr(self, "_strategy", None)
        mdp = getattr(strategy, "market_data_provider", None) if strategy is not None else None
        atr_map = getattr(mdp, attr_name, None) if mdp is not None else None
        if isinstance(atr_map, dict):
            val = atr_map.get(self.config.trading_pair)
            if isinstance(val, (int, float, Decimal)) and not isinstance(val, bool):
                dec = Decimal(str(val))
                if dec > Decimal("0"):
                    return dec
        return None

    def _get_live_atr1h(self) -> Optional[Decimal]:
        return self._get_live_atr("_human_swing_atr1h")

    def _get_live_atr4h(self) -> Optional[Decimal]:
        return self._get_live_atr("_human_swing_atr4h")

    def control_trailing_stop(self):
        tb = self.config.triple_barrier_config
        if tb.trailing_stop:
            arm_on_tp1 = bool(getattr(tb, "trailing_arm_on_tp1", False))
            if arm_on_tp1 and not getattr(self, "_tp1_done", False):
                return
            use_gross = bool(getattr(tb, "use_gross_pnl_triggers", False))
            pnl = self.current_gross_pnl_pct if use_gross else self.get_net_pnl_pct()
            if getattr(self, "_peak_gross_pnl_pct", None) is None or pnl > self._peak_gross_pnl_pct:
                self._peak_gross_pnl_pct = pnl
            delta = tb.trailing_stop.trailing_delta
            chand4_mult = getattr(tb, "chandelier_atr4h_mult", None)
            chand_mult = getattr(tb, "chandelier_atr1h_mult", None)
            if chand4_mult is not None and self.entry_price > Decimal("0"):
                live_atr4 = self._get_live_atr4h()
                if live_atr4 is not None:
                    delta = (chand4_mult * live_atr4) / self.entry_price
            elif chand_mult is not None and self.entry_price > Decimal("0"):
                live_atr1h = self._get_live_atr1h()
                if live_atr1h is not None:
                    delta = (chand_mult * live_atr1h) / self.entry_price
            peak_ref = self._peak_gross_pnl_pct if use_gross else pnl
            candidate = peak_ref - delta
            trail_floor = getattr(tb, "trailing_floor_pct", None)
            if trail_floor is not None:
                candidate = max(candidate, trail_floor)
            sl_floor = getattr(self, "_effective_sl_floor_pct", None)
            if chand4_mult is not None and sl_floor is not None:
                candidate = max(candidate, sl_floor)
            elif sl_floor is not None and sl_floor > Decimal("0"):
                candidate = max(candidate, sl_floor)
            if self._trailing_stop_trigger_pct is None:
                if (
                    chand4_mult is not None
                    or pnl > tb.trailing_stop.activation_price
                    or (arm_on_tp1 and getattr(self, "_tp1_done", False))
                ):
                    self._trailing_stop_trigger_pct = candidate
            else:
                if pnl < self._trailing_stop_trigger_pct:
                    self.place_close_order_and_cancel_open_orders(close_type=CloseType.TRAILING_STOP)
                    return
                if candidate > self._trailing_stop_trigger_pct:
                    self._trailing_stop_trigger_pct = candidate

    async def validate_sufficient_balance(self):
        if self.is_perpetual:
            order_candidate = PerpetualOrderCandidate(
                trading_pair=self.config.trading_pair,
                is_maker=self.config.triple_barrier_config.open_order_type.is_limit_type(),
                order_type=self.config.triple_barrier_config.open_order_type,
                order_side=self.config.side,
                amount=self.config.amount,
                price=self.entry_price,
                leverage=Decimal(self.config.leverage),
            )
        else:
            order_candidate = OrderCandidate(
                trading_pair=self.config.trading_pair,
                is_maker=self.config.triple_barrier_config.open_order_type.is_limit_type(),
                order_type=self.config.triple_barrier_config.open_order_type,
                order_side=self.config.side,
                amount=self.config.amount,
                price=self.entry_price,
            )
        adjusted_order_candidates = self.adjust_order_candidates(self.config.connector_name, [order_candidate])
        if adjusted_order_candidates[0].amount == Decimal("0"):
            self.close_type = CloseType.INSUFFICIENT_BALANCE
            self.logger().error("Not enough budget to open position.")
            self.stop()

    async def _sleep(self, delay: float):
        """
        This method is responsible for sleeping the executor for a specific time.

        :param delay: The time to sleep.
        :return: None
        """
        await asyncio.sleep(delay)
