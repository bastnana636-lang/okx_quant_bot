"""Strategy-native OKXPositionManager replacing Hummingbot's ExecutorOrchestrator + PositionExecutor.

Implements the exact live execution lifecycle directly in clean, readable Python:
  - LIMIT_MAKER (post_only) entry with refresh timeout & partial-fill accounting
  - SWING C6 exits: optional SoftBE -> TP1 50% limit + +0.5% BE lock -> 1h Chandelier live ATR
    trailing stop -> TP2 8% limit (auto-synced to remaining qty) -> ATR SL & 72h time limit
  - CHOP_MR / CHOP_B3 fixed TP / ATR SL / time limit / regime-recovery early stop
  - Reversion / Momentum exit modes
  - SQLite active-position state persistence for crash/restart recovery
"""

from __future__ import annotations

import logging
import time
from collections import deque
from decimal import Decimal
from typing import Callable, Dict, List, Optional, Tuple

from nabot.execution.models import ManagedPosition, PositionSpec, TrailingStop, s_decimal_0
from nabot.market.store import MarketDataStore
from nabot.okx.client import OKXPerpClient
from nabot.storage.db import LedgerDB
from nabot.types import (
    CloseType,
    OrderState,
    OrderType,
    PositionAction,
    PositionSide,
    PositionStatus,
    PriceType,
    TrackedOrder,
    TradeType,
)

logger = logging.getLogger(__name__)


class OKXPositionManager:
    """Manages active & historical ManagedPositions across all OKX perpetual pairs."""

    def __init__(
        self,
        okx_client: OKXPerpClient,
        market_data: MarketDataStore,
        *,
        ledger: Optional[LedgerDB] = None,
        on_position_closed: Optional[Callable[[ManagedPosition], None]] = None,
        max_history_per_pair: int = 50,
        disaster_stop_multiplier: Decimal = Decimal("1.5"),
        disaster_stop_fallback_pct: Decimal = Decimal("0.15"),
    ):
        self.okx = okx_client
        self.market_data = market_data
        self.ledger = ledger
        self._on_position_closed = on_position_closed
        self.active_positions: Dict[str, ManagedPosition] = {}
        self.closed_history: Dict[str, deque[ManagedPosition]] = {}
        self._max_history = max_history_per_pair
        self.disaster_stop_multiplier = Decimal(str(disaster_stop_multiplier))
        self.disaster_stop_fallback_pct = Decimal(str(disaster_stop_fallback_pct))
        self.disaster_stop_retry_cooldown_s: float = 30.0
        # Live 1h and 4h ATR updated by the strategy coordinator for Chandelier trailing
        self.live_atr1h: Dict[str, Decimal] = {}
        self.live_atr4h: Dict[str, Decimal] = {}

    def get_active(self, trading_pair: str) -> Optional[ManagedPosition]:
        return self.active_positions.get(trading_pair)

    def get_all_active(self) -> List[ManagedPosition]:
        return list(self.active_positions.values())

    def get_closed_for_pair(self, trading_pair: str) -> List[ManagedPosition]:
        return list(self.closed_history.get(trading_pair, ()))

    def _close_side(self, pos: ManagedPosition) -> TradeType:
        return TradeType.SELL if pos.spec.side == TradeType.BUY else TradeType.BUY

    def _market_price(self, trading_pair: str, side: Optional[TradeType] = None) -> Decimal:
        """Match PositionExecutor.current_market_price (BestBid for LONG, BestAsk for SHORT), falling back to MidPrice."""
        if side == TradeType.BUY:
            px = self.market_data.get_price_by_type(self.okx.name, trading_pair, PriceType.BestBid)
            if px.is_finite() and px > s_decimal_0:
                return px
        elif side == TradeType.SELL:
            px = self.market_data.get_price_by_type(self.okx.name, trading_pair, PriceType.BestAsk)
            if px.is_finite() and px > s_decimal_0:
                return px
        px = self.market_data.get_price_by_type(self.okx.name, trading_pair, PriceType.MidPrice)
        if px.is_finite() and px > s_decimal_0:
            return px
        return s_decimal_0

    def _persist(self, pos: ManagedPosition) -> None:
        if self.ledger is None:
            return
        try:
            if pos.is_done:
                self.ledger.delete_active_position(pos.trading_pair)
            else:
                self.ledger.save_active_position(pos.trading_pair, pos.id, pos.to_recovery_dict())
        except Exception:
            logger.exception("Failed to persist active position %s", pos.trading_pair)

    def _archive_order(self, pos: ManagedPosition, order: TrackedOrder, *, is_open: bool) -> None:
        """Roll an archived/canceled/completed order's executed fill into cumulative totals."""
        if is_open:
            pos.cum_open_filled += order.executed_amount_base
            pos.cum_open_quote += order.executed_amount_quote
        else:
            pos.cum_close_filled += order.executed_amount_base
            pos.cum_close_quote += order.executed_amount_quote
        pos.cum_fees_quote += order.cumulative_fee_paid_quote

    def _quantized_amount(self, trading_pair: str, amount: Decimal) -> Decimal:
        if amount <= s_decimal_0:
            return s_decimal_0
        return self.okx.quantize_order_amount(trading_pair, amount)

    def _min_size_and_notional(self, trading_pair: str) -> Tuple[Decimal, Decimal]:
        try:
            rule = self.okx.get_trading_rule(trading_pair)
            return rule.min_order_size, max(rule.min_notional_size, rule.min_order_value)
        except KeyError:
            return s_decimal_0, s_decimal_0

    def _target_tp1_price(self, pos: ManagedPosition) -> Optional[Decimal]:
        tb = pos.spec.exit_plan
        if tb.tp1_take_profit is None or pos.entry_price <= s_decimal_0:
            return None
        if pos.spec.side == TradeType.BUY:
            raw = pos.entry_price * (Decimal("1") + tb.tp1_take_profit)
        else:
            raw = pos.entry_price * (Decimal("1") - tb.tp1_take_profit)
        q = self.okx.quantize_order_price(pos.trading_pair, raw)
        return q if q > s_decimal_0 else raw

    def _target_tp2_partial_price(self, pos: ManagedPosition) -> Optional[Decimal]:
        tb = pos.spec.exit_plan
        if tb.tp2_take_profit is None or pos.entry_price <= s_decimal_0:
            return None
        if pos.spec.side == TradeType.BUY:
            raw = pos.entry_price * (Decimal("1") + tb.tp2_take_profit)
        else:
            raw = pos.entry_price * (Decimal("1") - tb.tp2_take_profit)
        q = self.okx.quantize_order_price(pos.trading_pair, raw)
        return q if q > s_decimal_0 else raw

    def _target_tp2_price(self, pos: ManagedPosition) -> Optional[Decimal]:
        tb = pos.spec.exit_plan
        ep = pos.entry_price
        if ep <= s_decimal_0:
            return None
        if tb.take_profit is not None:
            if pos.spec.side == TradeType.BUY:
                raw = ep * (Decimal("1") + tb.take_profit)
            else:
                raw = ep * (Decimal("1") - tb.take_profit)
            q = self.okx.quantize_order_price(pos.trading_pair, raw)
            return q if q > s_decimal_0 else raw
        if tb.take_profit_quote is not None and pos.open_filled_amount > s_decimal_0:
            delta = tb.take_profit_quote / pos.open_filled_amount
            raw = (ep + delta) if pos.spec.side == TradeType.BUY else (ep - delta)
            q = self.okx.quantize_order_price(pos.trading_pair, raw)
            return q if q > s_decimal_0 else raw
        return None

    # --- Public Commands ---

    async def open_position(self, spec: PositionSpec) -> ManagedPosition:
        if spec.trading_pair in self.active_positions:
            raise RuntimeError(f"Active position already exists for {spec.trading_pair}")

        pos = ManagedPosition(spec=spec, created_at=spec.created_at or time.time())
        try:
            order = await self.okx.place_order(
                trading_pair=spec.trading_pair,
                side=spec.side,
                order_type=spec.exit_plan.open_order_type,
                amount=spec.amount,
                price=spec.entry_price if spec.exit_plan.open_order_type.is_limit_type() else None,
                position_action=PositionAction.OPEN,
                leverage=spec.leverage,
            )
            pos.open_order = order
            self.active_positions[spec.trading_pair] = pos
            self._persist(pos)
            logger.info(
                "[%s] Opened %s %s entry=%s qty=%s mode=%s order=%s",
                spec.trading_pair,
                spec.side.name,
                spec.exit_plan.open_order_type.name,
                spec.entry_price,
                order.amount,
                spec.mode,
                order.client_order_id,
            )
            return pos
        except Exception as exc:
            pos.status = PositionStatus.CLOSED
            pos.close_type = CloseType.FAILED
            pos.closed_at = time.time()
            logger.warning("[%s] Entry order submission failed: %s", spec.trading_pair, exc)
            self._finish_position(pos, CloseType.FAILED)
            return pos

    async def stop_position(
        self,
        trading_pair: str,
        *,
        close_type: CloseType = CloseType.EARLY_STOP,
        keep_position: bool = False,
    ) -> None:
        pos = self.active_positions.get(trading_pair)
        if pos is None or pos.is_done:
            return
        if keep_position:
            await self._cancel_resting_orders(pos, include_open=True)
            self._finish_position(pos, CloseType.POSITION_HOLD)
            return
        await self._initiate_close(pos, close_type)

    async def update_barriers(
        self,
        trading_pair: str,
        *,
        take_profit: Optional[Decimal] = None,
        time_limit: Optional[int] = None,
        trailing_stop: Optional[TrailingStop] = None,
        use_gross_pnl_triggers: Optional[bool] = None,
    ) -> bool:
        """Dynamically update triple-barrier parameters on an active position (e.g., B3 regime handoff)."""
        pos = self.active_positions.get(trading_pair)
        if pos is None or pos.is_done:
            return False
        tb = pos.spec.exit_plan
        if take_profit is not None and tb.take_profit != take_profit:
            tb.take_profit = take_profit
            if pos.tp2_order is not None and not pos.tp2_order.is_done:
                try:
                    await self.okx.cancel_order(pos.trading_pair, pos.tp2_order.client_order_id)
                    self._settle_finished_orders(pos)
                except Exception as exc:
                    logger.warning("[%s] Failed to cancel TP2 order during barrier upgrade: %s", pos.trading_pair, exc)
        if time_limit is not None:
            tb.time_limit = max(int(tb.time_limit or 0), int(time_limit))
        if trailing_stop is not None and tb.trailing_stop is None:
            tb.trailing_stop = trailing_stop
        if use_gross_pnl_triggers is not None:
            tb.use_gross_pnl_triggers = bool(use_gross_pnl_triggers)
        pos.b3_handed_off = True
        self._persist(pos)
        return True

    async def cancel_all_unfilled_entries(self) -> int:
        """Used on graceful shutdown: cancel unfilled entry orders without dumping active swings."""
        count = 0
        for pos in list(self.active_positions.values()):
            if pos.open_order is not None and not pos.open_order.is_done:
                try:
                    await self.okx.cancel_order(pos.trading_pair, pos.open_order.client_order_id)
                    count += 1
                except Exception as exc:
                    logger.warning("[%s] Failed to cancel entry on shutdown: %s", pos.trading_pair, exc)
        return count

    def recover_from_db(self) -> int:
        """Restore persisted ActivePositions that still have a live exchange position on OKX."""
        if self.ledger is None:
            return 0
        saved = self.ledger.load_active_positions()
        recovered = 0
        for pair, payload in saved.items():
            if pair in self.active_positions:
                continue
            ex_pos = self.okx.get_position(pair)
            if ex_pos is None or ex_pos.amount == s_decimal_0:
                self.ledger.delete_active_position(pair)
                continue
            try:
                pos = ManagedPosition.from_recovery_dict(payload, ex_pos.amount, ex_pos.entry_price)
                expected_side = PositionSide.LONG if pos.spec.side == TradeType.BUY else PositionSide.SHORT
                if ex_pos.position_side != expected_side:
                    logger.error(
                        "[%s] Persisted side %s conflicts with exchange position side %s; skipping auto-recovery for manual review",
                        pair,
                        expected_side.name,
                        ex_pos.position_side.name,
                    )
                    continue
                self.active_positions[pair] = pos
                recovered += 1
                logger.info(
                    "[%s] Recovered active %s position (qty=%s entry=%s tp1_done=%s sl_floor=%s)",
                    pair,
                    pos.spec.mode,
                    pos.remaining_amount,
                    pos.entry_price,
                    pos.tp1_done,
                    pos.effective_sl_floor_pct,
                )
            except Exception:
                logger.exception("[%s] Failed to recover persisted position; clearing stale row", pair)
                self.ledger.delete_active_position(pair)
        return recovered

    def _disaster_stop_price(self, pos: ManagedPosition) -> Optional[Decimal]:
        """Compute exchange-side disaster stop price (strictly wider than strategy SL)."""
        if self.disaster_stop_multiplier <= s_decimal_0 or pos.entry_price <= s_decimal_0:
            return None
        base_sl = pos.spec.exit_plan.stop_loss
        if base_sl is not None and base_sl > s_decimal_0:
            dist = base_sl * self.disaster_stop_multiplier
        else:
            dist = self.disaster_stop_fallback_pct
        dist = min(dist, Decimal("0.75"))
        if pos.spec.leverage > 1:
            max_safe = max(
                Decimal("0.01"),
                Decimal("0.80") * (Decimal("1") / Decimal(pos.spec.leverage) - Decimal("0.005")),
            )
            dist = min(dist, max_safe)
        if pos.spec.side == TradeType.BUY:
            raw = pos.entry_price * (Decimal("1") - dist)
        else:
            raw = pos.entry_price * (Decimal("1") + dist)
        if raw <= s_decimal_0:
            return None
        q = self.okx.quantize_order_price(pos.trading_pair, raw)
        return q if q > s_decimal_0 else raw

    async def _ensure_disaster_stop(self, pos: ManagedPosition, now: float) -> None:
        if self.disaster_stop_multiplier <= s_decimal_0:
            return
        if pos.disaster_stop_algo_id is not None:
            return
        if not hasattr(self.okx, "place_disaster_stop"):
            return
        if now - pos.disaster_stop_last_attempt < self.disaster_stop_retry_cooldown_s:
            return
        trig_px = self._disaster_stop_price(pos)
        if trig_px is None:
            return
        pos.disaster_stop_last_attempt = now
        try:
            algo_id = await self.okx.place_disaster_stop(
                trading_pair=pos.trading_pair,
                position_side=pos.spec.side,
                trigger_price=trig_px,
            )
            pos.disaster_stop_algo_id = algo_id
            pos.disaster_stop_trigger_price = trig_px
            self._persist(pos)
            logger.info(
                "[%s] Placed exchange-side disaster stop algo=%s trigger=%s (entry=%s)",
                pos.trading_pair,
                algo_id,
                trig_px,
                pos.entry_price,
            )
        except Exception as exc:
            logger.warning("[%s] Failed to place exchange-side disaster stop: %s", pos.trading_pair, exc)

    async def _cancel_disaster_stop(self, pos: ManagedPosition) -> None:
        algo_id = pos.disaster_stop_algo_id
        if not algo_id:
            return
        pos.disaster_stop_algo_id = None
        pos.disaster_stop_trigger_price = None
        if not hasattr(self.okx, "cancel_algo_orders"):
            return
        try:
            await self.okx.cancel_algo_orders([(pos.trading_pair, algo_id)])
            logger.info("[%s] Cancelled exchange-side disaster stop algo=%s", pos.trading_pair, algo_id)
        except Exception as exc:
            logger.warning("[%s] Failed to cancel disaster stop algo=%s: %s", pos.trading_pair, algo_id, exc)

    async def sync_disaster_stops(self) -> int:
        """Reconcile pending exchange-side disaster stops on startup: adopt active ones, cancel orphans."""
        if not hasattr(self.okx, "fetch_pending_disaster_stops"):
            return 0
        try:
            pending = await self.okx.fetch_pending_disaster_stops()
        except Exception as exc:
            logger.warning("Failed to fetch pending disaster stops: %s", exc)
            return 0
        orphans: List[Tuple[str, str]] = []
        adopted = 0
        for item in pending:
            pair = item["trading_pair"]
            algo_id = item["algo_id"]
            pos = self.active_positions.get(pair)
            if pos is not None and not pos.is_done:
                if pos.disaster_stop_algo_id is None:
                    pos.disaster_stop_algo_id = algo_id
                    pos.disaster_stop_trigger_price = item["trigger_price"]
                    self._persist(pos)
                    adopted += 1
                elif pos.disaster_stop_algo_id != algo_id:
                    orphans.append((pair, algo_id))
            else:
                ex_pos = self.okx.get_position(pair)
                if ex_pos is None or ex_pos.amount == s_decimal_0:
                    orphans.append((pair, algo_id))
        if orphans and hasattr(self.okx, "cancel_algo_orders"):
            try:
                await self.okx.cancel_algo_orders(orphans)
                logger.info("Cancelled %d orphan disaster stop(s) on startup", len(orphans))
            except Exception as exc:
                logger.warning("Failed to cancel orphan disaster stops: %s", exc)
        return adopted

    async def reconcile_startup_orders(self) -> int:
        """Cancel any pre-crash orphan Nabot (`bnt*`) open orders on OKX without touching manual user orders."""
        if not hasattr(self.okx, "fetch_open_orders"):
            return 0
        try:
            pending = await self.okx.fetch_open_orders(nabot_only=True)
        except Exception as exc:
            logger.warning("Failed to fetch pending Nabot orders on startup: %s", exc)
            return 0
        cancelled = 0
        for row in pending:
            inst_id = str(row.get("instId") or "")
            cid = str(row.get("clOrdId") or "")
            if not inst_id or not cid:
                continue
            pair = inst_id.removesuffix("-SWAP")
            try:
                await self.okx.cancel_order(pair, cid)
                cancelled += 1
            except Exception as exc:
                logger.warning("[%s] Failed to cancel orphan Nabot order %s on startup: %s", pair, cid, exc)
        return cancelled

    # --- Main 1s Tick Driver ---

    async def on_tick(self, now: Optional[float] = None) -> None:
        ts = now if now is not None else time.time()
        for pair in list(self.active_positions.keys()):
            pos = self.active_positions.get(pair)
            if pos is None or pos.is_done:
                continue
            try:
                await self._step_position(pos, ts)
            except Exception:
                logger.exception("[%s] Error stepping ManagedPosition %s", pair, pos.id)

    async def _step_position(self, pos: ManagedPosition, now: float) -> None:
        self._settle_finished_orders(pos)

        if pos.status == PositionStatus.OPENING:
            await self._step_opening(pos, now)
        elif pos.status == PositionStatus.ACTIVE:
            await self._step_active(pos, now)
        elif pos.status == PositionStatus.CLOSING:
            await self._step_closing(pos, now)

    def _settle_finished_orders(self, pos: ManagedPosition) -> None:
        """Archive any terminal orders into cumulative totals so remaining_amount is always exact."""
        if pos.open_order is not None and pos.open_order.is_done:
            ord_ = pos.open_order
            self._archive_order(pos, ord_, is_open=True)
            if ord_.is_failure:
                pos.failed_orders.append(ord_)
            pos.open_order = None

        if pos.tp1_order is not None and pos.tp1_order.is_done:
            ord_ = pos.tp1_order
            self._archive_order(pos, ord_, is_open=False)
            if ord_.executed_amount_base > s_decimal_0:
                pos.tp1_orders.append(ord_)
            if ord_.is_filled:
                pos.tp1_done = True
                self._apply_tp1_be_lock(pos)
                logger.info(
                    "[%s] TP1 filled (qty=%s avg=%s); raised SL floor to %s",
                    pos.trading_pair,
                    ord_.executed_amount_base,
                    ord_.average_executed_price,
                    pos.effective_sl_floor_pct,
                )
            elif ord_.is_failure:
                pos.failed_orders.append(ord_)
            pos.tp1_order = None
            self._persist(pos)

        if pos.tp2_partial_order is not None and pos.tp2_partial_order.is_done:
            ord_ = pos.tp2_partial_order
            self._archive_order(pos, ord_, is_open=False)
            if ord_.executed_amount_base > s_decimal_0:
                pos.tp2_partial_orders.append(ord_)
            if ord_.is_filled:
                pos.tp2_partial_done = True
                self._apply_tp2_be_lock(pos)
                logger.info(
                    "[%s] TP2 partial filled (qty=%s avg=%s); raised SL floor to %s",
                    pos.trading_pair,
                    ord_.executed_amount_base,
                    ord_.average_executed_price,
                    pos.effective_sl_floor_pct,
                )
            elif ord_.is_failure:
                pos.failed_orders.append(ord_)
            pos.tp2_partial_order = None
            self._persist(pos)

        if pos.tp2_order is not None and pos.tp2_order.is_done:
            ord_ = pos.tp2_order
            self._archive_order(pos, ord_, is_open=False)
            if ord_.is_failure:
                pos.failed_orders.append(ord_)
            pos.tp2_order = None

        if pos.close_order is not None and pos.close_order.is_done:
            ord_ = pos.close_order
            self._archive_order(pos, ord_, is_open=False)
            if ord_.is_failure:
                pos.failed_orders.append(ord_)
                pos.close_retries += 1
            pos.close_order = None

    async def _step_opening(self, pos: ManagedPosition, now: float) -> None:
        # Transition to ACTIVE as soon as any fill occurs AND open order is settled,
        # or if open order filled completely.
        if pos.open_order is None:
            if pos.open_filled_amount > s_decimal_0:
                pos.status = PositionStatus.ACTIVE
                pos.opened_at = now
                self._persist(pos)
                await self._step_active(pos, now)
            else:
                reason = CloseType.FAILED if pos.failed_orders else CloseType.EXPIRED
                self._finish_position(pos, reason)
            return

        # Still open: check entry refresh timeout
        age = now - pos.created_at
        if age >= pos.spec.refresh_time_s:
            logger.info("[%s] Cancelling stale unfilled entry order %s (age=%.1fs)", pos.trading_pair, pos.open_order.client_order_id, age)
            try:
                await self.okx.cancel_order(pos.trading_pair, pos.open_order.client_order_id)
            except Exception as exc:
                logger.warning("[%s] Failed to cancel stale entry %s: %s", pos.trading_pair, pos.open_order.client_order_id, exc)
            self._settle_finished_orders(pos)
            if pos.open_order is None:
                if pos.open_filled_amount > s_decimal_0:
                    pos.status = PositionStatus.ACTIVE
                    pos.opened_at = now
                    self._persist(pos)
                else:
                    self._finish_position(pos, CloseType.EXPIRED)
            return

        # If partially filled while still open, run risk checks on filled portion immediately
        if pos.open_filled_amount > s_decimal_0:
            await self._check_risk_barriers(pos, now)

    async def _step_active(self, pos: ManagedPosition, now: float) -> None:
        min_sz, _ = self._min_size_and_notional(pos.trading_pair)
        rem = pos.remaining_amount
        if rem <= s_decimal_0 or (min_sz > s_decimal_0 and self._quantized_amount(pos.trading_pair, rem) < min_sz):
            await self._cancel_resting_orders(pos, include_open=True)
            await self._cancel_disaster_stop(pos)
            self._finish_position(pos, pos.close_type or CloseType.TAKE_PROFIT)
            return

        # Detect external exchange liquidation / manual close after a 5s grace window
        ex_pos = self.okx.get_position(pos.trading_pair)
        if ex_pos is None or ex_pos.amount == s_decimal_0:
            if pos.last_zero_exchange_pos_since is None:
                pos.last_zero_exchange_pos_since = now
            elif now - pos.last_zero_exchange_pos_since >= 15.0 and (pos.opened_at is None or now - pos.opened_at >= 15.0):
                logger.warning("[%s] Exchange position is flat for >15s; closing ManagedPosition as COMPLETED", pos.trading_pair)
                await self._cancel_resting_orders(pos, include_open=True)
                await self._cancel_disaster_stop(pos)
                self._finish_position(pos, CloseType.COMPLETED)
                return
        else:
            pos.last_zero_exchange_pos_since = None

        # 0. Ensure an exchange-side disaster stop protects this position even if the bot crashes
        await self._ensure_disaster_stop(pos, now)

        # 1. Time limit, Stop Loss, SoftBE, TP1, Trailing/Chandelier, TP2
        if await self._check_risk_barriers(pos, now):
            return

        # 2. Manage resting TP1 limit order (if configured and not yet done)
        await self._control_tp1(pos)
        if pos.status != PositionStatus.ACTIVE:
            return

        # 2b. Manage resting C7 intermediate TP2 partial limit order (if configured)
        await self._control_tp2_partial(pos)
        if pos.status != PositionStatus.ACTIVE:
            return

        # 3. Manage resting final TP / take-profit order (keeps quantity synced to remaining - resting TP1/TP2)
        await self._control_tp2(pos)

    async def _check_risk_barriers(self, pos: ManagedPosition, now: float) -> bool:
        """Evaluate time limit, stop loss, SoftBE, TP1-small-skip, and trailing/Chandelier. Returns True if closing."""
        tb = pos.spec.exit_plan

        # Time limit
        if tb.time_limit is not None and (now - pos.created_at) >= tb.time_limit:
            logger.info("[%s] Time limit reached (%ds); closing position", pos.trading_pair, tb.time_limit)
            await self._initiate_close(pos, CloseType.TIME_LIMIT)
            return True

        mkt_px = self._market_price(pos.trading_pair, pos.spec.side)
        if mkt_px <= s_decimal_0:
            return False

        gross_pnl = pos.gross_pnl_pct(mkt_px)
        pnl_for_triggers = gross_pnl if tb.use_gross_pnl_triggers else pos.net_pnl_pct(mkt_px)
        if pos.peak_gross_pnl_pct is None or gross_pnl > pos.peak_gross_pnl_pct:
            pos.peak_gross_pnl_pct = gross_pnl

        # Stop loss (against dynamic effective_sl_floor_pct which rises on SoftBE / TP1 / TP2)
        if pos.effective_sl_floor_pct is not None and pnl_for_triggers <= pos.effective_sl_floor_pct:
            close_type = (
                CloseType.TRAILING_STOP
                if (pos.effective_sl_floor_pct > s_decimal_0 or pos.tp1_done or pos.tp2_partial_done)
                else CloseType.STOP_LOSS
            )
            logger.info(
                "[%s] %s triggered (pnl=%.4f <= floor=%.4f)",
                pos.trading_pair,
                close_type.name,
                pnl_for_triggers,
                pos.effective_sl_floor_pct,
            )
            await self._initiate_close(pos, close_type)
            return True

        # TP1 small-lot skip promotion: promote BE lock & arm trailing when price reaches tp1_take_profit
        if pos.tp1_skipped_small and not pos.tp1_done and tb.tp1_take_profit is not None:
            if gross_pnl >= tb.tp1_take_profit:
                pos.tp1_done = True
                self._apply_tp1_be_lock(pos)
                self._persist(pos)
                if pos.effective_sl_floor_pct is not None and pnl_for_triggers <= pos.effective_sl_floor_pct:
                    ct = (
                        CloseType.TRAILING_STOP
                        if (pos.effective_sl_floor_pct > s_decimal_0 or pos.tp1_done or pos.tp2_partial_done)
                        else CloseType.STOP_LOSS
                    )
                    await self._initiate_close(pos, ct)
                    return True

        # TP2 partial small-lot skip promotion: raise SL floor lock when price reaches tp2_take_profit
        if pos.tp2_partial_skipped_small and not pos.tp2_partial_done and tb.tp2_take_profit is not None:
            if gross_pnl >= tb.tp2_take_profit:
                pos.tp2_partial_done = True
                self._apply_tp2_be_lock(pos)
                self._persist(pos)
                if pos.effective_sl_floor_pct is not None and pnl_for_triggers <= pos.effective_sl_floor_pct:
                    ct = (
                        CloseType.TRAILING_STOP
                        if (pos.effective_sl_floor_pct > s_decimal_0 or pos.tp1_done or pos.tp2_partial_done)
                        else CloseType.STOP_LOSS
                    )
                    await self._initiate_close(pos, ct)
                    return True

        # Optional SoftBE
        if (
            not pos.soft_be_triggered
            and tb.soft_be_trigger_pct is not None
            and tb.soft_be_stop_loss_pct is not None
            and gross_pnl >= tb.soft_be_trigger_pct
        ):
            pos.soft_be_triggered = True
            if pos.effective_sl_floor_pct is None or tb.soft_be_stop_loss_pct > pos.effective_sl_floor_pct:
                pos.effective_sl_floor_pct = tb.soft_be_stop_loss_pct
            self._persist(pos)
            logger.info("[%s] SoftBE triggered; SL floor -> %s", pos.trading_pair, pos.effective_sl_floor_pct)

        # Trailing Stop / 1h Chandelier / 4h Chandelier (CORE_TREND)
        if tb.trailing_stop is not None:
            if not (tb.trailing_arm_on_tp1 and not pos.tp1_done):
                delta = tb.trailing_stop.trailing_delta
                if tb.chandelier_atr4h_mult is not None and pos.entry_price > s_decimal_0:
                    live_atr4 = self.live_atr4h.get(pos.trading_pair)
                    if live_atr4 is not None and live_atr4 > s_decimal_0:
                        delta = (tb.chandelier_atr4h_mult * live_atr4) / pos.entry_price
                elif tb.chandelier_atr1h_mult is not None and pos.entry_price > s_decimal_0:
                    live_atr = self.live_atr1h.get(pos.trading_pair)
                    if live_atr is not None and live_atr > s_decimal_0:
                        delta = (tb.chandelier_atr1h_mult * live_atr) / pos.entry_price
                peak_ref = pos.peak_gross_pnl_pct if tb.use_gross_pnl_triggers else pnl_for_triggers
                candidate = peak_ref - delta
                if tb.trailing_floor_pct is not None:
                    candidate = max(candidate, tb.trailing_floor_pct)
                if tb.chandelier_atr4h_mult is not None and pos.effective_sl_floor_pct is not None:
                    candidate = max(candidate, pos.effective_sl_floor_pct)
                elif pos.effective_sl_floor_pct is not None and pos.effective_sl_floor_pct > s_decimal_0:
                    candidate = max(candidate, pos.effective_sl_floor_pct)

                if pos.trailing_stop_trigger_pct is None:
                    if (
                        tb.chandelier_atr4h_mult is not None
                        or pnl_for_triggers > tb.trailing_stop.activation_price
                        or (tb.trailing_arm_on_tp1 and pos.tp1_done)
                    ):
                        pos.trailing_stop_trigger_pct = candidate
                        self._persist(pos)
                else:
                    if pnl_for_triggers < pos.trailing_stop_trigger_pct:
                        logger.info(
                            "[%s] Trailing/Chandelier stop triggered (pnl=%.4f < trig=%.4f)",
                            pos.trading_pair,
                            pnl_for_triggers,
                            pos.trailing_stop_trigger_pct,
                        )
                        await self._initiate_close(pos, CloseType.TRAILING_STOP)
                        return True
                    if candidate > pos.trailing_stop_trigger_pct:
                        pos.trailing_stop_trigger_pct = candidate
                        self._persist(pos)

        # Cash take-profit target (reversion mode)
        if tb.take_profit_quote is not None and tb.take_profit_order_type == OrderType.MARKET:
            if pos.net_pnl_quote(mkt_px) >= tb.take_profit_quote:
                await self._initiate_close(pos, CloseType.TAKE_PROFIT)
                return True

        # Percentage market take-profit (when take_profit_order_type == MARKET)
        if tb.take_profit is not None and tb.take_profit_order_type == OrderType.MARKET:
            if pnl_for_triggers >= tb.take_profit:
                await self._initiate_close(pos, CloseType.TAKE_PROFIT)
                return True

        return False

    def _apply_tp1_be_lock(self, pos: ManagedPosition) -> None:
        lock = pos.spec.exit_plan.tp1_be_stop_loss_pct
        if lock is None:
            return
        if pos.effective_sl_floor_pct is None or lock > pos.effective_sl_floor_pct:
            pos.effective_sl_floor_pct = lock

    def _apply_tp2_be_lock(self, pos: ManagedPosition) -> None:
        lock = pos.spec.exit_plan.tp2_be_stop_loss_pct
        if lock is None:
            return
        if pos.effective_sl_floor_pct is None or lock > pos.effective_sl_floor_pct:
            pos.effective_sl_floor_pct = lock

    async def _control_tp1(self, pos: ManagedPosition) -> None:
        tb = pos.spec.exit_plan
        if tb.tp1_take_profit is None or tb.tp1_close_pct is None or pos.tp1_done or pos.tp1_skipped_small:
            return
        if pos.tp1_order is not None:
            return
        if pos.open_order is not None and not pos.open_order.is_done:
            return

        tp1_px = self._target_tp1_price(pos)
        if tp1_px is None or tp1_px <= s_decimal_0:
            return

        total_rem = pos.remaining_amount
        tp1_qty = self._quantized_amount(pos.trading_pair, total_rem * tb.tp1_close_pct)
        rem_qty = self._quantized_amount(pos.trading_pair, total_rem - tp1_qty)
        min_sz, min_notional = self._min_size_and_notional(pos.trading_pair)
        too_small = (
            tp1_qty <= s_decimal_0
            or rem_qty <= s_decimal_0
            or tp1_qty < min_sz
            or rem_qty < min_sz
            or (min_notional > s_decimal_0 and (tp1_qty * tp1_px < min_notional or rem_qty * tp1_px < min_notional))
        )
        if too_small:
            pos.tp1_skipped_small = True
            self._persist(pos)
            logger.info("[%s] TP1 skipped (lot too small to split: total=%s tp1=%s rem=%s)", pos.trading_pair, total_rem, tp1_qty, rem_qty)
            return

        try:
            pos.tp1_order = await self.okx.place_order(
                trading_pair=pos.trading_pair,
                side=self._close_side(pos),
                order_type=tb.tp1_order_type,
                amount=tp1_qty,
                price=tp1_px,
                position_action=PositionAction.CLOSE,
                leverage=pos.spec.leverage,
                reduce_only=True,
            )
            logger.info("[%s] Placed TP1 %s order qty=%s px=%s", pos.trading_pair, tb.tp1_order_type.name, tp1_qty, tp1_px)
        except Exception as exc:
            logger.warning("[%s] Failed to place TP1 order: %s", pos.trading_pair, exc)

    async def _control_tp2_partial(self, pos: ManagedPosition) -> None:
        tb = pos.spec.exit_plan
        if tb.tp2_take_profit is None or tb.tp2_close_pct is None or pos.tp2_partial_done or pos.tp2_partial_skipped_small:
            return
        if pos.tp2_partial_order is not None:
            return
        if pos.open_order is not None and not pos.open_order.is_done:
            return

        tp2_px = self._target_tp2_partial_price(pos)
        if tp2_px is None or tp2_px <= s_decimal_0:
            return

        tp1_reserved = s_decimal_0
        if pos.tp1_order is not None and not pos.tp1_order.is_done:
            tp1_reserved = max(s_decimal_0, pos.tp1_order.amount - pos.tp1_order.executed_amount_base)
        avail_rem = max(s_decimal_0, pos.remaining_amount - tp1_reserved)
        base_qty = pos.open_filled_amount if pos.open_filled_amount > s_decimal_0 else pos.remaining_amount
        raw_tp2_qty = min(avail_rem, base_qty * tb.tp2_close_pct)
        tp2_qty = self._quantized_amount(pos.trading_pair, raw_tp2_qty)
        tail_rem = self._quantized_amount(pos.trading_pair, avail_rem - tp2_qty)
        min_sz, min_notional = self._min_size_and_notional(pos.trading_pair)
        too_small = (
            tp2_qty <= s_decimal_0
            or tail_rem <= s_decimal_0
            or tp2_qty < min_sz
            or tail_rem < min_sz
            or (min_notional > s_decimal_0 and (tp2_qty * tp2_px < min_notional or tail_rem * tp2_px < min_notional))
        )
        if too_small:
            pos.tp2_partial_skipped_small = True
            self._persist(pos)
            logger.info(
                "[%s] TP2 partial skipped (lot too small to split: avail=%s tp2=%s tail=%s)",
                pos.trading_pair,
                avail_rem,
                tp2_qty,
                tail_rem,
            )
            return

        try:
            pos.tp2_partial_order = await self.okx.place_order(
                trading_pair=pos.trading_pair,
                side=self._close_side(pos),
                order_type=tb.tp2_order_type,
                amount=tp2_qty,
                price=tp2_px,
                position_action=PositionAction.CLOSE,
                leverage=pos.spec.leverage,
                reduce_only=True,
            )
            logger.info(
                "[%s] Placed TP2 partial %s order qty=%s px=%s",
                pos.trading_pair,
                tb.tp2_order_type.name,
                tp2_qty,
                tp2_px,
            )
        except Exception as exc:
            logger.warning("[%s] Failed to place TP2 partial order: %s", pos.trading_pair, exc)

    async def _control_tp2(self, pos: ManagedPosition) -> None:
        tb = pos.spec.exit_plan
        if tb.take_profit_order_type != OrderType.LIMIT:
            return
        tp2_px = self._target_tp2_price(pos)
        if tp2_px is None or tp2_px <= s_decimal_0:
            return

        tp1_reserved = s_decimal_0
        if pos.tp1_order is not None and not pos.tp1_order.is_done:
            tp1_reserved = max(s_decimal_0, pos.tp1_order.amount - pos.tp1_order.executed_amount_base)
        tp2_partial_reserved = s_decimal_0
        if pos.tp2_partial_order is not None and not pos.tp2_partial_order.is_done:
            tp2_partial_reserved = max(
                s_decimal_0, pos.tp2_partial_order.amount - pos.tp2_partial_order.executed_amount_base
            )
        target_qty = self._quantized_amount(pos.trading_pair, pos.remaining_amount - tp1_reserved - tp2_partial_reserved)
        min_sz, min_notional = self._min_size_and_notional(pos.trading_pair)
        if target_qty <= s_decimal_0 or target_qty < min_sz or (min_notional > s_decimal_0 and target_qty * tp2_px < min_notional):
            return

        # If a TP2 limit order is already resting, verify its remaining size and price match target
        if pos.tp2_order is not None and not pos.tp2_order.is_done:
            resting_rem = max(s_decimal_0, pos.tp2_order.amount - pos.tp2_order.executed_amount_base)
            step = self.okx.trading_rules[pos.trading_pair].min_base_amount_increment if pos.trading_pair in self.okx.trading_rules else Decimal("1e-8")
            px_step = self.okx.trading_rules[pos.trading_pair].min_price_increment if pos.trading_pair in self.okx.trading_rules else Decimal("1e-8")
            px_mismatch = pos.tp2_order.price is not None and abs(pos.tp2_order.price - tp2_px) >= px_step
            if abs(resting_rem - target_qty) < step and not px_mismatch:
                return
            # Quantity or price mismatch (e.g. after TP1 filled or B3 barrier upgrade): cancel & re-place
            try:
                await self.okx.cancel_order(pos.trading_pair, pos.tp2_order.client_order_id)
                self._settle_finished_orders(pos)
            except Exception as exc:
                logger.warning("[%s] Failed to cancel mismatched TP2 order: %s", pos.trading_pair, exc)
                return

        if pos.tp2_order is None:
            try:
                pos.tp2_order = await self.okx.place_order(
                    trading_pair=pos.trading_pair,
                    side=self._close_side(pos),
                    order_type=OrderType.LIMIT,
                    amount=target_qty,
                    price=tp2_px,
                    position_action=PositionAction.CLOSE,
                    leverage=pos.spec.leverage,
                    reduce_only=True,
                )
                logger.info("[%s] Placed TP2 LIMIT order qty=%s px=%s", pos.trading_pair, target_qty, tp2_px)
            except Exception as exc:
                logger.warning("[%s] Failed to place TP2 order: %s", pos.trading_pair, exc)

    async def _cancel_resting_orders(self, pos: ManagedPosition, *, include_open: bool = True) -> None:
        orders: List[TrackedOrder] = []
        if include_open and pos.open_order is not None and not pos.open_order.is_done:
            orders.append(pos.open_order)
        if pos.tp1_order is not None and not pos.tp1_order.is_done:
            orders.append(pos.tp1_order)
        if pos.tp2_partial_order is not None and not pos.tp2_partial_order.is_done:
            orders.append(pos.tp2_partial_order)
        if pos.tp2_order is not None and not pos.tp2_order.is_done:
            orders.append(pos.tp2_order)
        for ord_ in orders:
            try:
                await self.okx.cancel_order(pos.trading_pair, ord_.client_order_id)
            except Exception as exc:
                logger.warning("[%s] Cancel resting order %s failed: %s", pos.trading_pair, ord_.client_order_id, exc)
        self._settle_finished_orders(pos)

    async def _initiate_close(self, pos: ManagedPosition, close_type: CloseType) -> None:
        pos.status = PositionStatus.CLOSING
        pos.close_type = close_type
        pos.closing_started_at = time.time()
        pos.maker_close_attempted = False
        await self._cancel_resting_orders(pos, include_open=True)
        await self._step_closing(pos, time.time())

    async def _step_closing(self, pos: ManagedPosition, now: float) -> None:
        self._settle_finished_orders(pos)

        # Wait until any resting entry/TP orders reach terminal state before submitting a reduceOnly MARKET close.
        pending_resting = [
            ord_
            for ord_ in (pos.open_order, pos.tp1_order, pos.tp2_partial_order, pos.tp2_order)
            if ord_ is not None and not ord_.is_done
        ]
        if pending_resting:
            for ord_ in pending_resting:
                if ord_.state == OrderState.PENDING_CANCEL:
                    try:
                        await self.okx.refresh_order_status(ord_)
                    except Exception as exc:
                        logger.debug("[%s] Waiting for PENDING_CANCEL order %s to settle: %s", pos.trading_pair, ord_.client_order_id, exc)
                    continue
                try:
                    await self.okx.cancel_order(pos.trading_pair, ord_.client_order_id)
                except Exception:
                    try:
                        await self.okx.refresh_order_status(ord_)
                    except Exception as exc:
                        logger.debug("[%s] Waiting for resting order %s to settle: %s", pos.trading_pair, ord_.client_order_id, exc)
            self._settle_finished_orders(pos)
            still_pending = any(
                ord_ is not None and not ord_.is_done
                for ord_ in (pos.open_order, pos.tp1_order, pos.tp2_partial_order, pos.tp2_order)
            )
            if still_pending:
                return

        min_sz, _ = self._min_size_and_notional(pos.trading_pair)
        rem_q = self._quantized_amount(pos.trading_pair, pos.remaining_amount)
        if rem_q <= s_decimal_0 or rem_q < min_sz:
            await self._cancel_disaster_stop(pos)
            self._finish_position(pos, pos.close_type or CloseType.COMPLETED)
            return

        if pos.close_order is not None and not pos.close_order.is_done:
            if pos.closing_started_at is None:
                pos.closing_started_at = now
            if pos.close_order.state == OrderState.PENDING_CANCEL:
                if (now - (pos.close_order.updated_at or now)) >= 1.5:
                    try:
                        await self.okx.refresh_order_status(pos.close_order)
                    except Exception as exc:
                        logger.debug("[%s] Refresh PENDING_CANCEL close order failed: %s", pos.trading_pair, exc)
                self._settle_finished_orders(pos)
                if pos.close_order is not None and not pos.close_order.is_done:
                    return
            else:
                maker_timeout = int(pos.spec.exit_plan.non_emerg_maker_exit_timeout_s or 0)
                if (
                    pos.close_order.order_type == OrderType.LIMIT_MAKER
                    and maker_timeout > 0
                    and (now - pos.closing_started_at) >= maker_timeout
                ):
                    logger.info(
                        "[%s] Maker-first close timed out (%.1fs >= %ds); cancelling to fall back to MARKET",
                        pos.trading_pair,
                        now - pos.closing_started_at,
                        maker_timeout,
                    )
                    try:
                        await self.okx.cancel_order(pos.trading_pair, pos.close_order.client_order_id)
                    except Exception as exc:
                        logger.warning("[%s] Failed to cancel timed-out Maker close: %s", pos.trading_pair, exc)
                    self._settle_finished_orders(pos)
                    if pos.close_order is not None and not pos.close_order.is_done:
                        return
                else:
                    return

        # Reconcile against live exchange position before retrying/submitting MARKET close.
        ex_pos = self.okx.get_position(pos.trading_pair)
        if ex_pos is None or ex_pos.amount == s_decimal_0:
            if pos.last_zero_exchange_pos_since is None:
                pos.last_zero_exchange_pos_since = now
            if hasattr(self.okx, "fetch_positions") and pos.close_retries > 0:
                try:
                    await self.okx.fetch_positions()
                    ex_pos = self.okx.get_position(pos.trading_pair)
                except Exception:
                    pass
            if ex_pos is None or ex_pos.amount == s_decimal_0:
                if pos.close_retries > 0 or (now - pos.last_zero_exchange_pos_since >= 5.0):
                    await self._cancel_disaster_stop(pos)
                    self._finish_position(pos, pos.close_type or CloseType.COMPLETED)
                    return
                return
        else:
            pos.last_zero_exchange_pos_since = None
            ex_q = self._quantized_amount(pos.trading_pair, abs(ex_pos.amount))
            if ex_q <= s_decimal_0 or ex_q < min_sz:
                await self._cancel_disaster_stop(pos)
                self._finish_position(pos, pos.close_type or CloseType.COMPLETED)
                return
            rem_q = min(rem_q, ex_q)

        if pos.close_retries >= pos.max_retries:
            logger.error("[%s] Exhausted %d close retries; terminating ManagedPosition", pos.trading_pair, pos.max_retries)
            self._finish_position(pos, CloseType.FAILED)
            return

        # C12-F2 (E1): Non-emergency Maker-first exit (hard STOP_LOSS ALWAYS uses immediate MARKET)
        is_non_emerg = pos.close_type in (CloseType.TRAILING_STOP, CloseType.TIME_LIMIT, CloseType.EARLY_STOP)
        maker_timeout = int(pos.spec.exit_plan.non_emerg_maker_exit_timeout_s or 0)
        if is_non_emerg and maker_timeout > 0 and not pos.maker_close_attempted:
            pos.maker_close_attempted = True
            close_side = self._close_side(pos)
            bid = self.market_data.get_price_by_type(self.okx.name, pos.trading_pair, PriceType.BestBid)
            ask = self.market_data.get_price_by_type(self.okx.name, pos.trading_pair, PriceType.BestAsk)
            if bid.is_finite() and ask.is_finite() and s_decimal_0 < bid < ask:
                raw_px = ask if close_side == TradeType.SELL else bid
                close_px = self.okx.quantize_order_price(pos.trading_pair, raw_px)
                valid_passive = (close_px > bid) if close_side == TradeType.SELL else (close_px < ask)
                if close_px > s_decimal_0 and valid_passive:
                    try:
                        pos.close_order = await self.okx.place_order(
                            trading_pair=pos.trading_pair,
                            side=close_side,
                            order_type=OrderType.LIMIT_MAKER,
                            amount=rem_q,
                            price=close_px,
                            position_action=PositionAction.CLOSE,
                            leverage=pos.spec.leverage,
                            reduce_only=True,
                        )
                        logger.info(
                            "[%s] Placed Maker-first close order (%s) qty=%s px=%s timeout=%ds order=%s",
                            pos.trading_pair,
                            pos.close_type.name if pos.close_type else "CLOSE",
                            rem_q,
                            close_px,
                            maker_timeout,
                            pos.close_order.client_order_id,
                        )
                        return
                    except Exception as exc:
                        logger.warning("[%s] Maker-first close failed, falling back to MARKET: %s", pos.trading_pair, exc)

        try:
            pos.close_order = await self.okx.place_order(
                trading_pair=pos.trading_pair,
                side=self._close_side(pos),
                order_type=OrderType.MARKET,
                amount=rem_q,
                position_action=PositionAction.CLOSE,
                leverage=pos.spec.leverage,
                reduce_only=True,
            )
            logger.info(
                "[%s] Placed MARKET close order (%s) qty=%s order=%s",
                pos.trading_pair,
                pos.close_type.name if pos.close_type else "CLOSE",
                rem_q,
                pos.close_order.client_order_id,
            )
        except Exception as exc:
            pos.close_retries += 1
            logger.warning("[%s] Close order failed (%d/%d): %s", pos.trading_pair, pos.close_retries, pos.max_retries, exc)

    def _finish_position(self, pos: ManagedPosition, close_type: CloseType) -> None:
        pos.status = PositionStatus.CLOSED
        pos.close_type = close_type
        pos.closed_at = time.time()
        self.active_positions.pop(pos.trading_pair, None)
        hist = self.closed_history.setdefault(pos.trading_pair, deque(maxlen=self._max_history))
        hist.append(pos)
        self._persist(pos)
        if self._on_position_closed is not None:
            try:
                self._on_position_closed(pos)
            except Exception:
                logger.exception("on_position_closed callback failed for %s", pos.trading_pair)
