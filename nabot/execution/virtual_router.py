"""V3.1_VT35_Fixed Virtual Sub-Books & Unified Net Position Execution Router.

Allows Core 5m engines (SWING/IDIO_SWING, CORE_TREND, CHOP_MR, CHOP_B3) to coexist
independently on the same pair via virtual sub-books, aggregates their signed targets with
1H orthogonal overlays (``xsec_4tr``, ``tsmom_lo``, and Spot+Perp ``carry``), applies
causal 20d EWMA Vol-Targeting (``target_vol=0.35``, hard ``max_gross_lev=3.0x``), and
routes only the NET delta to OKX (Maker-first 12s -> Market fallback; immediate Market
on hard STOP_LOSS).
"""

from __future__ import annotations

import logging
import time
import uuid

import pandas as pd
from collections import deque
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Set, Tuple

from nabot.config.settings import PortfolioV31Config
from nabot.execution.models import ManagedPosition, PositionSpec, TrailingStop, TripleBarrierConfig, s_decimal_0
from nabot.market.store import MarketDataStore
from nabot.market.wide_feed import Wide1HDataFeed
from nabot.okx import constants as C
from nabot.okx.client import OKXPerpClient
from nabot.runtime.alerts import AlertDispatcher
from nabot.storage.db import LedgerDB
from nabot.strategy.v31_overlays import (
    CORE_11_PAIRS,
    V10_CROWD_CONTRA_FACTORS,
    V10_PERP_CARRY_FACTORS,
    V10_STRUCT_SLOW_FACTORS,
    ContinuousXsecEngine,
    DeltaNeutralCarryEngine,
    EwmaVolTargetController,
    TsmomLongOnlyEngine,
    Xsec4TrancheEngine,
)
from nabot.types import (
    BookTicker,
    CloseType,
    OrderType,
    PositionAction,
    PositionStatus,
    PriceType,
    TrackedOrder,
    TradeType,
)

logger = logging.getLogger(__name__)

V31_STATE_KEY_BOOKS = "v31_virtual_books"
V31_STATE_KEY_OVERLAYS = "v31_overlays_state"
V31_STATE_KEY_SPOT_LEDGER = "v31_carry_spot_ledger"
V31_STATE_KEY_VOL_TARGET = "v31_vol_target_state"
V31_STATE_KEY_PREMIUMS = "v31_premium_cache"

BOOK_KEYS = ("SWING", "CHOP_MR", "CHOP_B3", "CORE_TREND")


def book_key_for_mode(mode: str) -> str:
    if mode in ("SWING", "IDIO_SWING"):
        return "SWING"
    if mode == "CORE_TREND":
        return "CORE_TREND"
    if mode == "CHOP_MR":
        return "CHOP_MR"
    if mode == "CHOP_B3":
        return "CHOP_B3"
    return "SWING"


@dataclass
class VirtualPosition:
    """Autonomous virtual sub-book position (no exchange orders directly placed)."""

    spec: PositionSpec
    book_key: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    status: PositionStatus = PositionStatus.OPENING
    close_type: Optional[CloseType] = None
    created_at: float = field(default_factory=time.time)
    opened_at: Optional[float] = None
    closed_at: Optional[float] = None
    filled_amount: Decimal = s_decimal_0
    entry_price_actual: Decimal = s_decimal_0
    remaining_amount: Decimal = s_decimal_0
    realized_quote: Decimal = s_decimal_0
    tp1_done: bool = False
    tp2_partial_done: bool = False
    soft_be_triggered: bool = False
    peak_gross_pnl_pct: Optional[Decimal] = None
    effective_sl_floor_pct: Optional[Decimal] = None
    b3_handed_off: bool = False

    def __post_init__(self) -> None:
        if self.entry_price_actual <= s_decimal_0:
            self.entry_price_actual = self.spec.entry_price
        if self.effective_sl_floor_pct is None and self.spec.exit_plan.stop_loss is not None:
            self.effective_sl_floor_pct = -self.spec.exit_plan.stop_loss

    @property
    def trading_pair(self) -> str:
        return self.spec.trading_pair

    @property
    def entry_price(self) -> Decimal:
        return self.entry_price_actual if self.entry_price_actual > s_decimal_0 else self.spec.entry_price

    @property
    def open_filled_amount(self) -> Decimal:
        return self.filled_amount

    @property
    def is_active(self) -> bool:
        return self.status in (PositionStatus.OPENING, PositionStatus.ACTIVE)

    @property
    def is_done(self) -> bool:
        return self.status == PositionStatus.CLOSED

    @property
    def is_trading(self) -> bool:
        return self.filled_amount > s_decimal_0 and not self.is_done

    @property
    def is_tp1_protected(self) -> bool:
        return (
            self.spec.mode in ("SWING", "IDIO_SWING")
            and self.tp1_done
            and self.effective_sl_floor_pct is not None
            and self.effective_sl_floor_pct > s_decimal_0
        )

    @property
    def signed_amount(self) -> Decimal:
        if not self.is_trading or self.remaining_amount <= s_decimal_0:
            return s_decimal_0
        return self.remaining_amount if self.spec.side == TradeType.BUY else -self.remaining_amount

    def gross_pnl_pct(self, market_price: Decimal) -> Decimal:
        ep = self.entry_price
        if ep <= s_decimal_0 or market_price <= s_decimal_0:
            return s_decimal_0
        if self.spec.side == TradeType.BUY:
            return (market_price - ep) / ep
        return (ep - market_price) / ep

    def realized_pnl_quote(self) -> Decimal:
        return self.realized_quote

    @property
    def total_fees_quote(self) -> Decimal:
        return s_decimal_0

    def unrealized_pnl_quote(self, market_price: Decimal) -> Decimal:
        if self.remaining_amount <= s_decimal_0 or self.entry_price <= s_decimal_0 or market_price <= s_decimal_0:
            return s_decimal_0
        diff = (market_price - self.entry_price) if self.spec.side == TradeType.BUY else (self.entry_price - market_price)
        return self.remaining_amount * diff

    def to_recovery_dict(self) -> Dict[str, Any]:
        tb = self.spec.exit_plan
        return {
            "id": self.id,
            "book_key": self.book_key,
            "controller_id": self.spec.controller_id,
            "trading_pair": self.spec.trading_pair,
            "side": self.spec.side.name,
            "amount": str(self.spec.amount),
            "entry_price": str(self.entry_price),
            "open_filled_amount": str(self.filled_amount),
            "remaining_amount": str(self.remaining_amount),
            "realized_quote": str(self.realized_quote),
            "leverage": self.spec.leverage,
            "level_id": self.spec.level_id,
            "mode": self.spec.mode,
            "refresh_time_s": self.spec.refresh_time_s,
            "created_at": self.created_at,
            "opened_at": self.opened_at,
            "status": self.status.value,
            "tp1_done": self.tp1_done,
            "tp2_partial_done": self.tp2_partial_done,
            "soft_be_triggered": self.soft_be_triggered,
            "peak_gross_pnl_pct": str(self.peak_gross_pnl_pct) if self.peak_gross_pnl_pct is not None else None,
            "effective_sl_floor_pct": str(self.effective_sl_floor_pct) if self.effective_sl_floor_pct is not None else None,
            "b3_handed_off": self.b3_handed_off,
            "exit_plan": {
                "stop_loss": str(tb.stop_loss) if tb.stop_loss is not None else None,
                "take_profit": str(tb.take_profit) if tb.take_profit is not None else None,
                "time_limit": tb.time_limit,
                "soft_be_trigger_pct": str(tb.soft_be_trigger_pct) if tb.soft_be_trigger_pct is not None else None,
                "soft_be_stop_loss_pct": str(tb.soft_be_stop_loss_pct) if tb.soft_be_stop_loss_pct is not None else None,
                "tp1_take_profit": str(tb.tp1_take_profit) if tb.tp1_take_profit is not None else None,
                "tp1_close_pct": str(tb.tp1_close_pct) if tb.tp1_close_pct is not None else None,
                "tp1_be_stop_loss_pct": str(tb.tp1_be_stop_loss_pct) if tb.tp1_be_stop_loss_pct is not None else None,
                "tp2_take_profit": str(tb.tp2_take_profit) if tb.tp2_take_profit is not None else None,
                "tp2_close_pct": str(tb.tp2_close_pct) if tb.tp2_close_pct is not None else None,
                "tp2_be_stop_loss_pct": str(tb.tp2_be_stop_loss_pct) if tb.tp2_be_stop_loss_pct is not None else None,
                "trailing_arm_on_tp1": tb.trailing_arm_on_tp1,
                "trailing_floor_pct": str(tb.trailing_floor_pct) if tb.trailing_floor_pct is not None else None,
                "chandelier_atr1h_mult": str(tb.chandelier_atr1h_mult) if tb.chandelier_atr1h_mult is not None else None,
                "chandelier_atr4h_mult": str(tb.chandelier_atr4h_mult) if tb.chandelier_atr4h_mult is not None else None,
                "use_gross_pnl_triggers": tb.use_gross_pnl_triggers,
                "trailing_stop": (
                    {
                        "activation_price": str(tb.trailing_stop.activation_price),
                        "trailing_delta": str(tb.trailing_stop.trailing_delta),
                    }
                    if tb.trailing_stop is not None
                    else None
                ),
            },
        }

    @classmethod
    def from_recovery_dict(cls, raw: Dict[str, Any]) -> "VirtualPosition":
        ep_raw = raw.get("exit_plan") or {}
        ts_raw = ep_raw.get("trailing_stop")
        trailing = (
            TrailingStop(
                activation_price=Decimal(str(ts_raw["activation_price"])),
                trailing_delta=Decimal(str(ts_raw["trailing_delta"])),
            )
            if isinstance(ts_raw, dict)
            else None
        )

        def _dec(v: Any) -> Optional[Decimal]:
            return Decimal(str(v)) if v is not None else None

        tb = TripleBarrierConfig(
            stop_loss=_dec(ep_raw.get("stop_loss")),
            take_profit=_dec(ep_raw.get("take_profit")),
            time_limit=int(ep_raw["time_limit"]) if ep_raw.get("time_limit") is not None else None,
            trailing_stop=trailing,
            soft_be_trigger_pct=_dec(ep_raw.get("soft_be_trigger_pct")),
            soft_be_stop_loss_pct=_dec(ep_raw.get("soft_be_stop_loss_pct")),
            tp1_take_profit=_dec(ep_raw.get("tp1_take_profit")),
            tp1_close_pct=_dec(ep_raw.get("tp1_close_pct")),
            tp1_be_stop_loss_pct=_dec(ep_raw.get("tp1_be_stop_loss_pct")),
            tp2_take_profit=_dec(ep_raw.get("tp2_take_profit")),
            tp2_close_pct=_dec(ep_raw.get("tp2_close_pct")),
            tp2_be_stop_loss_pct=_dec(ep_raw.get("tp2_be_stop_loss_pct")),
            trailing_arm_on_tp1=bool(ep_raw.get("trailing_arm_on_tp1", False)),
            trailing_floor_pct=_dec(ep_raw.get("trailing_floor_pct")),
            chandelier_atr1h_mult=_dec(ep_raw.get("chandelier_atr1h_mult")),
            chandelier_atr4h_mult=_dec(ep_raw.get("chandelier_atr4h_mult")),
            use_gross_pnl_triggers=bool(ep_raw.get("use_gross_pnl_triggers", False)),
        )
        side = TradeType.BUY if raw.get("side") == "BUY" else TradeType.SELL
        spec = PositionSpec(
            controller_id=str(raw["controller_id"]),
            trading_pair=str(raw["trading_pair"]),
            side=side,
            amount=Decimal(str(raw["amount"])),
            entry_price=Decimal(str(raw["entry_price"])),
            leverage=int(raw.get("leverage", 5)),
            exit_plan=tb,
            level_id=str(raw.get("level_id", "buy_0")),
            mode=str(raw.get("mode", "SWING")),
            refresh_time_s=int(raw.get("refresh_time_s", 300)),
            created_at=float(raw.get("created_at", time.time())),
        )
        vp = cls(
            spec=spec,
            book_key=str(raw.get("book_key") or book_key_for_mode(spec.mode)),
            id=str(raw.get("id") or uuid.uuid4().hex[:16]),
            status=PositionStatus(raw.get("status", "ACTIVE")),
            created_at=float(raw.get("created_at", time.time())),
            opened_at=float(raw["opened_at"]) if raw.get("opened_at") is not None else None,
            filled_amount=Decimal(str(raw.get("open_filled_amount", "0"))),
            entry_price_actual=Decimal(str(raw["entry_price"])),
            remaining_amount=Decimal(str(raw.get("remaining_amount", "0"))),
            realized_quote=Decimal(str(raw.get("realized_quote", "0"))),
            tp1_done=bool(raw.get("tp1_done", False)),
            tp2_partial_done=bool(raw.get("tp2_partial_done", False)),
            soft_be_triggered=bool(raw.get("soft_be_triggered", False)),
            peak_gross_pnl_pct=_dec(raw.get("peak_gross_pnl_pct")),
            effective_sl_floor_pct=_dec(raw.get("effective_sl_floor_pct")),
            b3_handed_off=bool(raw.get("b3_handed_off", False)),
        )
        return vp


class VirtualPositionManager:
    """Manages multiple coexisting virtual sub-books per trading pair."""

    def __init__(
        self,
        market_data: MarketDataStore,
        *,
        on_position_closed: Optional[Callable[[VirtualPosition], None]] = None,
        max_history_per_pair: int = 50,
    ) -> None:
        self.market_data = market_data
        self._on_position_closed = on_position_closed
        self._max_history = max_history_per_pair
        # (trading_pair, book_key) -> VirtualPosition
        self.books: Dict[Tuple[str, str], VirtualPosition] = {}
        self.closed_history: Dict[Tuple[str, str], Deque[VirtualPosition]] = {}
        self.live_atr1h: Dict[str, Decimal] = {}
        self.live_atr4h: Dict[str, Decimal] = {}
        # Pairs that just experienced a hard STOP_LOSS -> route net delta with immediate MARKET
        self.urgent_pairs: Set[str] = set()
        self._dirty: bool = False

    @property
    def active_positions(self) -> List[VirtualPosition]:
        return list(self.books.values())

    def get_active(self, trading_pair: str, book_key: str) -> Optional[VirtualPosition]:
        return self.books.get((trading_pair, book_key))

    def get_active_for_pair(self, trading_pair: str) -> List[VirtualPosition]:
        return [vp for (p, _), vp in self.books.items() if p == trading_pair and vp.is_active]

    def get_closed_for_book(self, trading_pair: str, book_key: str) -> List[VirtualPosition]:
        return list(self.closed_history.get((trading_pair, book_key), ()))

    def get_closed_for_pair(self, trading_pair: str) -> List[VirtualPosition]:
        out: List[VirtualPosition] = []
        for (p, _), dq in self.closed_history.items():
            if p == trading_pair:
                out.extend(dq)
        out.sort(key=lambda x: x.closed_at or 0.0)
        return out

    def net_target_quantities(self) -> Dict[str, Decimal]:
        """Sum signed base-asset quantities across all filled virtual sub-books."""
        out: Dict[str, Decimal] = {}
        for (pair, _), vp in self.books.items():
            q = vp.signed_amount
            if q != s_decimal_0:
                out[pair] = out.get(pair, s_decimal_0) + q
        return {p: q for p, q in out.items() if q != s_decimal_0}

    def consume_dirty(self) -> bool:
        was = self._dirty
        self._dirty = False
        return was

    def open_position(self, spec: PositionSpec) -> VirtualPosition:
        bk = book_key_for_mode(spec.mode)
        key = (spec.trading_pair, bk)
        if key in self.books:
            raise RuntimeError(f"Active virtual position already exists for {spec.trading_pair} [{bk}]")
        vp = VirtualPosition(spec=spec, book_key=bk, created_at=spec.created_at or time.time())
        self.books[key] = vp
        self._dirty = True
        logger.info(
            "[VBOOK %s:%s] Opened %s entry=%s qty=%s mode=%s",
            spec.trading_pair, bk, spec.side.name, spec.entry_price, spec.amount, spec.mode,
        )
        return vp

    def stop_position(
        self,
        trading_pair: str,
        book_key: str,
        *,
        close_type: CloseType = CloseType.EARLY_STOP,
        now: Optional[float] = None,
    ) -> Optional[VirtualPosition]:
        key = (trading_pair, book_key)
        vp = self.books.pop(key, None)
        if vp is None:
            return None
        ts = time.time() if now is None else now
        if vp.is_trading and vp.remaining_amount > s_decimal_0:
            exit_px = self._mark_price(trading_pair)
            if exit_px > s_decimal_0:
                diff = (exit_px - vp.entry_price) if vp.spec.side == TradeType.BUY else (vp.entry_price - exit_px)
                vp.realized_quote += vp.remaining_amount * diff
            vp.remaining_amount = s_decimal_0
        if close_type == CloseType.STOP_LOSS:
            self.urgent_pairs.add(trading_pair)
        vp.status = PositionStatus.CLOSED
        vp.close_type = close_type
        vp.closed_at = ts
        hist = self.closed_history.setdefault(key, deque(maxlen=self._max_history))
        hist.append(vp)
        self._dirty = True
        logger.info(
            "[VBOOK %s:%s] Closed (%s) realized=%.2f",
            trading_pair, book_key, close_type.name, float(vp.realized_quote),
        )
        if self._on_position_closed is not None:
            self._on_position_closed(vp)
        return vp

    def update_barriers(
        self,
        trading_pair: str,
        book_key: str,
        *,
        take_profit: Optional[Decimal] = None,
        time_limit: Optional[int] = None,
        trailing_stop: Optional[TrailingStop] = None,
        use_gross_pnl_triggers: Optional[bool] = None,
    ) -> bool:
        vp = self.books.get((trading_pair, book_key))
        if vp is None or vp.is_done:
            return False
        tb = vp.spec.exit_plan
        if take_profit is not None:
            tb.take_profit = take_profit
        if time_limit is not None:
            tb.time_limit = max(int(tb.time_limit or 0), int(time_limit))
        if trailing_stop is not None and tb.trailing_stop is None:
            tb.trailing_stop = trailing_stop
        if use_gross_pnl_triggers is not None:
            tb.use_gross_pnl_triggers = bool(use_gross_pnl_triggers)
        vp.b3_handed_off = True
        self._dirty = True
        return True

    def _mark_price(self, pair: str) -> Decimal:
        px = self.market_data.get_price_by_type(C.EXCHANGE_NAME, pair, PriceType.MidPrice)
        if px.is_finite() and px > s_decimal_0:
            return px
        return s_decimal_0

    def on_tick(self, now: float) -> None:
        for (pair, bk), vp in list(self.books.items()):
            bid = self.market_data.get_price_by_type(C.EXCHANGE_NAME, pair, PriceType.BestBid)
            ask = self.market_data.get_price_by_type(C.EXCHANGE_NAME, pair, PriceType.BestAsk)
            mid = self._mark_price(pair)
            if mid <= s_decimal_0:
                continue

            if vp.status == PositionStatus.OPENING:
                # Passive Maker fill condition: market reaches or crosses entry limit price
                hit = (
                    (vp.spec.side == TradeType.BUY and ((ask.is_finite() and s_decimal_0 < ask <= vp.spec.entry_price) or mid <= vp.spec.entry_price))
                    or (vp.spec.side == TradeType.SELL and ((bid.is_finite() and bid >= vp.spec.entry_price) or mid >= vp.spec.entry_price))
                )
                if hit:
                    vp.status = PositionStatus.ACTIVE
                    vp.opened_at = now
                    vp.filled_amount = vp.spec.amount
                    vp.remaining_amount = vp.spec.amount
                    vp.entry_price_actual = vp.spec.entry_price
                    self._dirty = True
                elif (now - vp.created_at) >= max(1, vp.spec.refresh_time_s):
                    self.stop_position(pair, bk, close_type=CloseType.EXPIRED, now=now)
                continue

            if vp.status != PositionStatus.ACTIVE:
                continue

            # Update peak gross PnL
            g_pct = vp.gross_pnl_pct(mid)
            if vp.peak_gross_pnl_pct is None or g_pct > vp.peak_gross_pnl_pct:
                vp.peak_gross_pnl_pct = g_pct

            tb = vp.spec.exit_plan
            ep = vp.entry_price

            # 1. Soft BE lock
            if (
                not vp.soft_be_triggered
                and tb.soft_be_trigger_pct is not None
                and tb.soft_be_stop_loss_pct is not None
                and g_pct >= tb.soft_be_trigger_pct
            ):
                vp.soft_be_triggered = True
                if vp.effective_sl_floor_pct is None or tb.soft_be_stop_loss_pct > vp.effective_sl_floor_pct:
                    vp.effective_sl_floor_pct = tb.soft_be_stop_loss_pct
                self._dirty = True

            # 2. TP1 partial exit + BE lock
            if (
                not vp.tp1_done
                and tb.tp1_take_profit is not None
                and tb.tp1_close_pct is not None
                and g_pct >= tb.tp1_take_profit
            ):
                close_q = vp.filled_amount * tb.tp1_close_pct
                close_q = min(close_q, vp.remaining_amount)
                if close_q > s_decimal_0:
                    vp.remaining_amount -= close_q
                    vp.realized_quote += close_q * (ep * tb.tp1_take_profit)
                vp.tp1_done = True
                if tb.tp1_be_stop_loss_pct is not None:
                    if vp.effective_sl_floor_pct is None or tb.tp1_be_stop_loss_pct > vp.effective_sl_floor_pct:
                        vp.effective_sl_floor_pct = tb.tp1_be_stop_loss_pct
                self._dirty = True
                if vp.remaining_amount <= s_decimal_0:
                    self.stop_position(pair, bk, close_type=CloseType.TAKE_PROFIT, now=now)
                    continue

            # 3. TP2 partial exit + lock
            if (
                vp.tp1_done
                and not vp.tp2_partial_done
                and tb.tp2_take_profit is not None
                and tb.tp2_close_pct is not None
                and g_pct >= tb.tp2_take_profit
            ):
                close_q = vp.filled_amount * tb.tp2_close_pct
                close_q = min(close_q, vp.remaining_amount)
                if close_q > s_decimal_0:
                    vp.remaining_amount -= close_q
                    vp.realized_quote += close_q * (ep * tb.tp2_take_profit)
                vp.tp2_partial_done = True
                if tb.tp2_be_stop_loss_pct is not None:
                    if vp.effective_sl_floor_pct is None or tb.tp2_be_stop_loss_pct > vp.effective_sl_floor_pct:
                        vp.effective_sl_floor_pct = tb.tp2_be_stop_loss_pct
                self._dirty = True
                if vp.remaining_amount <= s_decimal_0:
                    self.stop_position(pair, bk, close_type=CloseType.TAKE_PROFIT, now=now)
                    continue

            # 4. Full take profit
            if tb.take_profit is not None and g_pct >= tb.take_profit:
                self.stop_position(pair, bk, close_type=CloseType.TAKE_PROFIT, now=now)
                continue

            # 5. Hard / raised SL floor
            if vp.effective_sl_floor_pct is not None and g_pct <= vp.effective_sl_floor_pct:
                ctype = CloseType.TRAILING_STOP if vp.effective_sl_floor_pct >= s_decimal_0 else CloseType.STOP_LOSS
                self.stop_position(pair, bk, close_type=ctype, now=now)
                continue

            # 6. Chandelier / trailing stop
            if tb.trailing_stop is not None and ep > s_decimal_0:
                armed = (
                    vp.tp1_done
                    if tb.trailing_arm_on_tp1
                    else (tb.trailing_stop.activation_price < s_decimal_0 or (vp.peak_gross_pnl_pct or s_decimal_0) >= tb.trailing_stop.activation_price)
                )
                if armed:
                    delta = tb.trailing_stop.trailing_delta
                    if tb.chandelier_atr4h_mult is not None and pair in self.live_atr4h and self.live_atr4h[pair] > s_decimal_0:
                        delta = (tb.chandelier_atr4h_mult * self.live_atr4h[pair]) / ep
                    elif tb.chandelier_atr1h_mult is not None and pair in self.live_atr1h and self.live_atr1h[pair] > s_decimal_0:
                        delta = (tb.chandelier_atr1h_mult * self.live_atr1h[pair]) / ep
                    trail_stop_pct = (vp.peak_gross_pnl_pct or s_decimal_0) - delta
                    if tb.trailing_floor_pct is not None and vp.tp1_done:
                        trail_stop_pct = max(trail_stop_pct, tb.trailing_floor_pct)
                    if g_pct <= trail_stop_pct:
                        self.stop_position(pair, bk, close_type=CloseType.TRAILING_STOP, now=now)
                        continue

            # 7. Time limit
            if tb.time_limit is not None and vp.opened_at is not None and (now - vp.opened_at) >= tb.time_limit:
                self.stop_position(pair, bk, close_type=CloseType.TIME_LIMIT, now=now)
                continue

    def export_state(self) -> Dict[str, Any]:
        return {
            "books": {f"{p}|{bk}": vp.to_recovery_dict() for (p, bk), vp in self.books.items()},
        }

    def import_state(self, state: Dict[str, Any]) -> int:
        if not state:
            return 0
        raw_books = state.get("books") or {}
        loaded = 0
        for _, raw_vp in raw_books.items():
            try:
                vp = VirtualPosition.from_recovery_dict(raw_vp)
                self.books[(vp.trading_pair, vp.book_key)] = vp
                loaded += 1
            except Exception:
                logger.exception("Failed to restore virtual sub-book position: %s", raw_vp)
        return loaded


@dataclass
class PendingNetOrder:
    order: TrackedOrder
    placed_at: float
    is_spot: bool
    trading_pair: str
    target_qty_signed: Decimal
    timeout_s: int


class V31PortfolioRouter:
    """Unified V3.1_VT35_Fixed execution router reconciling virtual books + 1H overlays to OKX."""

    def __init__(
        self,
        cfg: PortfolioV31Config,
        okx_client: OKXPerpClient,
        market_data: MarketDataStore,
        wide_feed: Wide1HDataFeed,
        *,
        ledger: Optional[LedgerDB] = None,
        alerts: Optional[AlertDispatcher] = None,
        on_virtual_closed: Optional[Callable[[VirtualPosition], None]] = None,
        onchain_feed: Optional[Any] = None,
        crowd_feed: Optional[Any] = None,
    ) -> None:
        self.cfg = cfg
        self.okx = okx_client
        self.market_data = market_data
        self.wide_feed = wide_feed
        self.ledger = ledger
        self.alerts = alerts
        self.onchain_feed = onchain_feed
        self.crowd_feed = crowd_feed

        self.virtual_pm = VirtualPositionManager(market_data, on_position_closed=on_virtual_closed)
        self.xsec_engine = Xsec4TrancheEngine(
            max_univ=cfg.xsec_max_univ,
            top_k=cfg.xsec_top_k,
            buffer_mult=cfg.xsec_buffer_mult,
            rebal_hours=cfg.xsec_rebal_hours,
            phases=cfg.xsec_tranche_phases,
            factor_weights=cfg.xsec_factor_weights,
            blend_mode=cfg.xsec_blend_mode,
        )
        self.xsec_struct_engine = ContinuousXsecEngine(
            factor_weights=dict(V10_STRUCT_SLOW_FACTORS),
            max_univ=cfg.xsec_max_univ,
            top_n=8,
            deadband=0.20,
            rebal_hours=48,
            phases=(0, 12, 24, 36),
        )
        self.xsec_perp_carry_engine = ContinuousXsecEngine(
            factor_weights=dict(V10_PERP_CARRY_FACTORS),
            max_univ=cfg.xsec_max_univ,
            top_n=8,
            deadband=0.25,
            rebal_hours=24,
            phases=(0, 6, 12, 18),
        )
        self.xsec_crowd_engine = ContinuousXsecEngine(
            factor_weights=dict(V10_CROWD_CONTRA_FACTORS),
            max_univ=cfg.xsec_max_univ,
            top_n=8,
            deadband=0.25,
            rebal_hours=48,
            phases=(0, 12, 24, 36),
        )
        self.tsmom_engine = TsmomLongOnlyEngine(
            allowed_pairs=CORE_11_PAIRS,
            target_vol=cfg.tsmom_target_vol,
            max_gross_lev=cfg.tsmom_max_gross_lev,
            rebal_hours=cfg.tsmom_rebal_hours,
            deadband=cfg.tsmom_deadband,
        )
        self.carry_engine = DeltaNeutralCarryEngine(
            max_univ=cfg.carry_max_univ,
            max_pairs=cfg.carry_max_pairs,
            enter_fr=cfg.carry_enter_fr,
            exit_fr=cfg.carry_exit_fr,
            min_prem=cfg.carry_min_prem,
        )
        self.vol_target = EwmaVolTargetController(
            mode=cfg.vol_target_mode,
            target_vol=cfg.target_vol,
            halflife_days=cfg.vol_halflife_days,
            min_scale=cfg.min_vol_scale,
            max_scale=cfg.max_vol_scale,
            max_gross_lev=cfg.max_gross_lev,
            rebal_hours=cfg.vol_rebal_hours,
        )

        self.carry_active: bool = False
        self.account_level: Optional[int] = None
        # Exact SPOT holdings opened by Nabot's Carry sleeve (NEVER sell pre-existing user balances!)
        self.managed_spot_qty: Dict[str, Decimal] = {}
        self.pending_swap_orders: Dict[str, PendingNetOrder] = {}
        self.pending_spot_orders: Dict[str, PendingNetOrder] = {}
        self.disaster_algos: Dict[str, Tuple[str, Decimal]] = {}  # pair -> (algo_id, trigger_px)
        self._disaster_synced: bool = False
        self._leverage_ready: Set[str] = set()
        self._last_overlay_hour: Optional[int] = None
        self._crowd_overlay_hour: Optional[int] = None
        self._overlay_debounce_logged: bool = False
        self._last_reconcile_ts: float = 0.0
        self._last_targets_swap: Dict[str, float] = {}
        self._last_targets_spot: Dict[str, float] = {}
        self._last_sleeve_swap_usd: Dict[str, Dict[str, float]] = {}
        self._last_equity_usd: float = 0.0
        self._last_raw_gross_lev: float = 0.0
        self._last_eff_gross_lev: float = 0.0

    def is_managed_pair(self, trading_pair: str) -> bool:
        return (
            trading_pair in self.wide_feed.active_pairs
            or trading_pair in self.cfg.wide_universe
            or bool(self.virtual_pm.get_active_for_pair(trading_pair))
        )

    async def initialize_account_mode(self) -> bool:
        """Detect OKX ``acctLv``; enable Spot+Perp Carry ONLY for Multi-Ccy (3) or Portfolio (4)."""
        try:
            lv = await self.okx.get_account_level()
        except Exception as exc:
            logger.warning("Failed to query OKX acctLv: %s; auto-disabling Carry", exc)
            lv = None
        self.account_level = lv
        if self.cfg.carry_enabled and lv is not None and lv >= C.ACCT_LV_MULTI_CCY:
            await self.okx.load_spot_trading_rules()
            self.carry_active = bool(self.okx.spot_trading_rules)
            logger.info(
                "V3.1 Carry ENABLED (OKX acctLv=%d, %d live USDT SPOT pairs)",
                lv, len(self.okx.spot_trading_rules),
            )
            return True

        self.carry_active = False
        reason = (
            "carry_enabled=false"
            if not self.cfg.carry_enabled
            else f"OKX acctLv={lv} (< {C.ACCT_LV_MULTI_CCY}, requires Multi-Currency/Portfolio Margin)"
        )
        logger.warning("V3.1 Spot+Perp Carry AUTO-DISABLED: %s", reason)
        if self.cfg.carry_enabled and self.alerts is not None:
            self.alerts.notify(
                "WARNING",
                "V3.1 Carry auto-disabled (acctLv < 3)",
                f"Detected OKX acctLv={lv}. Upgrade to Multi-Currency (3) or Portfolio Margin (4) to activate Carry.",
                dedup_key="v31_carry_acct_lv",
                cooldown_s=3600.0,
            )
        return False

    def load_state(self) -> None:
        if self.ledger is None:
            return
        try:
            loaded = self.virtual_pm.import_state(self.ledger.get_runtime_state(V31_STATE_KEY_BOOKS) or {})
            if loaded:
                logger.info("Restored %d V3.1 virtual sub-book position(s) from SQLite", loaded)
            ov = self.ledger.get_runtime_state(V31_STATE_KEY_OVERLAYS) or {}
            if isinstance(ov, dict):
                self.xsec_engine.import_state(ov.get("xsec") or {})
                self.xsec_struct_engine.import_state(ov.get("xsec_struct") or {})
                self.xsec_perp_carry_engine.import_state(ov.get("xsec_pcarry") or {})
                self.xsec_crowd_engine.import_state(ov.get("xsec_crowd") or {})
                self.tsmom_engine.import_state(ov.get("tsmom") or {})
                self.carry_engine.import_state(ov.get("carry") or {})
            vt = self.ledger.get_runtime_state(V31_STATE_KEY_VOL_TARGET) or {}
            self.vol_target.import_state(vt)
            spot = self.ledger.get_runtime_state(V31_STATE_KEY_SPOT_LEDGER) or {}
            if isinstance(spot, dict):
                self.managed_spot_qty = {str(k): Decimal(str(v)) for k, v in spot.items() if Decimal(str(v)) > s_decimal_0}
            prems = self.ledger.get_runtime_state(V31_STATE_KEY_PREMIUMS) or {}
            self.wide_feed.import_premium_cache(prems)
        except Exception:
            logger.exception("Failed to restore V3.1 portfolio state from SQLite")

    def save_state(self) -> None:
        if self.ledger is None:
            return
        try:
            self.ledger.set_runtime_state(V31_STATE_KEY_BOOKS, self.virtual_pm.export_state())
            self.ledger.set_runtime_state(
                V31_STATE_KEY_OVERLAYS,
                {
                    "xsec": self.xsec_engine.export_state(),
                    "xsec_struct": self.xsec_struct_engine.export_state(),
                    "xsec_pcarry": self.xsec_perp_carry_engine.export_state(),
                    "xsec_crowd": self.xsec_crowd_engine.export_state(),
                    "tsmom": self.tsmom_engine.export_state(),
                    "carry": self.carry_engine.export_state(),
                },
            )
            self.ledger.set_runtime_state(V31_STATE_KEY_VOL_TARGET, self.vol_target.export_state())
            self.ledger.set_runtime_state(
                V31_STATE_KEY_SPOT_LEDGER,
                {p: str(q) for p, q in self.managed_spot_qty.items() if q > s_decimal_0},
            )
            self.ledger.set_runtime_state(V31_STATE_KEY_PREMIUMS, self.wide_feed.export_premium_cache())
        except Exception:
            logger.exception("Failed to persist V3.1 portfolio state to SQLite")

    def _ref_swap_price(self, pair: str) -> Optional[Decimal]:
        mid = self.market_data.get_price_by_type(C.EXCHANGE_NAME, pair, PriceType.MidPrice)
        if mid.is_finite() and mid > s_decimal_0:
            return mid
        tk = self.wide_feed.swap_tickers.get(pair)
        if tk is not None and tk.mid_price > s_decimal_0:
            return tk.mid_price
        return None

    def _ref_spot_price(self, pair: str) -> Optional[Decimal]:
        tk = self.wide_feed.spot_tickers.get(pair)
        if tk is not None and tk.mid_price > s_decimal_0:
            return tk.mid_price
        return self._ref_swap_price(pair)

    def _eligible_carry_pairs(self) -> List[str]:
        if not self.carry_active:
            return []
        return [
            p for p in self.wide_feed.active_pairs
            if p in self.okx.spot_trading_rules and p in self.okx.trading_rules
        ]

    def update_overlays(self, now_s: float) -> bool:
        """Recompute 1H overlay engine target weights from completed 1H bars."""
        if not self.wide_feed.ready:
            return False
        panel = self.wide_feed.build_panel(now_s)
        idx = panel["index"]
        if len(idx) < 721:
            return False
        latest_h = int((idx[-1] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(hours=1))
        if self._last_overlay_hour == latest_h:
            if (
                self.cfg.xsec_crowd_weight > 0.0
                and self.crowd_feed is not None
                and self.crowd_feed.ready
                and self._crowd_overlay_hour != latest_h
            ):
                cols_list = list(panel["ret"].columns)
                panel["crowd_glob_ls"] = self.crowd_feed.glob_ls_matrix(idx, cols_list, now_s=now_s)
                panel["crowd_top_acc_ls"] = self.crowd_feed.top_acc_ls_matrix(idx, cols_list, now_s=now_s)
                self.xsec_crowd_engine.update(panel)
                self._crowd_overlay_hour = latest_h
                logger.info("V10 crowd_feed caught up within UTC hour %d (%d legs)", latest_h, len(self.xsec_crowd_engine.current_weights))
                return True
            return False
        if self.onchain_feed is not None and (
            ("adr_act" in self.xsec_engine.factor_weights)
            or (self.cfg.xsec_struct_weight > 0.0 and "adr_act" in self.xsec_struct_engine.factor_weights)
        ):
            panel["adr_act_14d"] = self.onchain_feed.adr_act_14d_matrix(idx, list(panel["ret"].columns))
        if self.cfg.xsec_4tr_weight > 0.0:
            self.xsec_engine.update(panel)
        if self.cfg.xsec_struct_weight > 0.0:
            self.xsec_struct_engine.update(panel)
        else:
            self.xsec_struct_engine.clear_weights()
        if self.cfg.xsec_perp_carry_weight > 0.0:
            self.xsec_perp_carry_engine.update(panel)
        else:
            self.xsec_perp_carry_engine.clear_weights()
        if self.cfg.xsec_crowd_weight > 0.0 and self.crowd_feed is not None:
            if self.crowd_feed.ready:
                cols_list = list(panel["ret"].columns)
                panel["crowd_glob_ls"] = self.crowd_feed.glob_ls_matrix(idx, cols_list, now_s=now_s)
                panel["crowd_top_acc_ls"] = self.crowd_feed.top_acc_ls_matrix(idx, cols_list, now_s=now_s)
                self.xsec_crowd_engine.update(panel)
                self._crowd_overlay_hour = latest_h
        else:
            self.xsec_crowd_engine.clear_weights()
            self._crowd_overlay_hour = latest_h
        if self.cfg.tsmom_lo_weight > 0.0:
            self.tsmom_engine.update(panel)
        else:
            self.tsmom_engine._cur_w.clear()
        if self.carry_active:
            elig = self._eligible_carry_pairs()
            if elig:
                self.carry_engine.update(panel, eligible_pairs=elig)
        self._last_overlay_hour = latest_h
        return True

    def compute_scaled_targets(self, now_s: float, equity_usd: Decimal) -> Tuple[Dict[str, Decimal], Dict[str, Decimal]]:
        """Aggregate Core + 1H overlays, apply EWMA VolTarget=0.35 and hard max_gross_lev=3.0x."""
        eq_f = float(equity_usd)
        if eq_f <= 0.0:
            return {}, {}

        swap_notional: Dict[str, float] = {}
        spot_notional: Dict[str, float] = {}
        core_raw: Dict[str, float] = {}
        xsec_raw: Dict[str, float] = {}
        tsmom_raw: Dict[str, float] = {}
        carry_raw: Dict[str, float] = {}

        # 1. Core 5m virtual sub-books (converted to signed USD notional using ref price)
        core_w = float(self.cfg.core_weight)
        if core_w > 0.0:
            for pair, qty in self.virtual_pm.net_target_quantities().items():
                px = self._ref_swap_price(pair)
                if px is not None and px > s_decimal_0:
                    val = float(qty * px) * core_w
                    core_raw[pair] = core_raw.get(pair, 0.0) + val
                    swap_notional[pair] = swap_notional.get(pair, 0.0) + val

        # 2. Combined XSEC Market-Neutral Sleeves (V10_Mix35x_Clean total = 1.30x)
        xsec_adr_raw: Dict[str, float] = {}
        xsec_struct_raw: Dict[str, float] = {}
        xsec_pcarry_raw: Dict[str, float] = {}
        xsec_crowd_raw: Dict[str, float] = {}
        for eng, w_cfg, bucket in (
            (self.xsec_engine, float(self.cfg.xsec_4tr_weight), xsec_adr_raw),
            (self.xsec_struct_engine, float(self.cfg.xsec_struct_weight), xsec_struct_raw),
            (self.xsec_perp_carry_engine, float(self.cfg.xsec_perp_carry_weight), xsec_pcarry_raw),
            (self.xsec_crowd_engine, float(self.cfg.xsec_crowd_weight), xsec_crowd_raw),
        ):
            if w_cfg > 0.0:
                for pair, wt in eng.current_weights.items():
                    val = wt * w_cfg * eq_f
                    bucket[pair] = bucket.get(pair, 0.0) + val
                    xsec_raw[pair] = xsec_raw.get(pair, 0.0) + val
                    swap_notional[pair] = swap_notional.get(pair, 0.0) + val

        # 3. TSMOM long-only (weight 0.20)
        tsm_w = float(self.cfg.tsmom_lo_weight)
        if tsm_w > 0.0:
            for pair, wt in self.tsmom_engine.current_weights.items():
                val = wt * tsm_w * eq_f
                tsmom_raw[pair] = tsmom_raw.get(pair, 0.0) + val
                swap_notional[pair] = swap_notional.get(pair, 0.0) + val

        # 4. Delta-Neutral Carry (weight 0.30; Spot Long + Perp Short ONLY when carry_active)
        car_w = float(self.cfg.carry_weight) if self.carry_active else 0.0
        if car_w > 0.0:
            spot_wt_map, perp_wt_map = self.carry_engine.current_weights()
            for pair, wt in spot_wt_map.items():
                spot_notional[pair] = spot_notional.get(pair, 0.0) + wt * car_w * eq_f
            for pair, wt in perp_wt_map.items():
                val = wt * car_w * eq_f
                carry_raw[pair] = carry_raw.get(pair, 0.0) + val
                swap_notional[pair] = swap_notional.get(pair, 0.0) + val

        # Compute raw gross leverage across SWAP + SPOT
        raw_gross_usd = sum(abs(v) for v in swap_notional.values()) + sum(abs(v) for v in spot_notional.values())
        raw_gross_lev = raw_gross_usd / eq_f
        scale = self.vol_target.compute_scale(raw_gross_lev, now_s=now_s)
        self._last_equity_usd = eq_f
        self._last_raw_gross_lev = raw_gross_lev
        self._last_eff_gross_lev = raw_gross_lev * scale

        target_swap_qty: Dict[str, Decimal] = {}
        for pair, nom in swap_notional.items():
            px = self._ref_swap_price(pair)
            if px is None or px <= s_decimal_0:
                continue
            target_swap_qty[pair] = Decimal(str((nom * scale) / float(px)))

        target_spot_qty: Dict[str, Decimal] = {}
        for pair, nom in spot_notional.items():
            px = self._ref_spot_price(pair)
            if px is None or px <= s_decimal_0 or nom <= 0.0:
                continue
            target_spot_qty[pair] = Decimal(str((nom * scale) / float(px)))

        self._last_targets_swap = {p: round(float(v * scale), 2) for p, v in swap_notional.items() if abs(v * scale) >= 1.0}
        self._last_targets_spot = {p: round(float(v * scale), 2) for p, v in spot_notional.items() if abs(v * scale) >= 1.0}
        self._last_sleeve_swap_usd = {
            "core": {p: round(float(v * scale), 2) for p, v in core_raw.items() if abs(v * scale) >= 1.0},
            "xsec": {p: round(float(v * scale), 2) for p, v in xsec_raw.items() if abs(v * scale) >= 1.0},
            "xsec_adr": {p: round(float(v * scale), 2) for p, v in xsec_adr_raw.items() if abs(v * scale) >= 1.0},
            "xsec_struct": {p: round(float(v * scale), 2) for p, v in xsec_struct_raw.items() if abs(v * scale) >= 1.0},
            "xsec_pcarry": {p: round(float(v * scale), 2) for p, v in xsec_pcarry_raw.items() if abs(v * scale) >= 1.0},
            "xsec_crowd": {p: round(float(v * scale), 2) for p, v in xsec_crowd_raw.items() if abs(v * scale) >= 1.0},
            "tsmom": {p: round(float(v * scale), 2) for p, v in tsmom_raw.items() if abs(v * scale) >= 1.0},
            "carry": {p: round(float(v * scale), 2) for p, v in carry_raw.items() if abs(v * scale) >= 1.0},
        }
        return target_swap_qty, target_spot_qty

    async def on_tick(self, now: float) -> None:
        self.virtual_pm.on_tick(now)
        dirty = self.virtual_pm.consume_dirty()

        if self.update_overlays(now):
            dirty = True

        equity = self.okx.get_total_equity_usd()
        if equity > s_decimal_0 and self.vol_target.record_hourly_equity(now, float(equity)):
            dirty = True

        await self._step_pending_orders(now)

        # Reconcile deltas immediately on virtual book change, else every 5s
        if dirty or (now - self._last_reconcile_ts) >= 5.0:
            self._last_reconcile_ts = now
            overlays_configured = (
                self.cfg.total_xsec_weight > 0.0
                or self.cfg.tsmom_lo_weight > 0.0
                or self.carry_active
            )
            awaiting_wide_ready = overlays_configured and not self.wide_feed.ready
            if awaiting_wide_ready and not self.virtual_pm.urgent_pairs:
                if not self._overlay_debounce_logged:
                    logger.info("V3.1 deferring portfolio rebalance until wide_feed is ready (preventing startup churn)")
                    self._overlay_debounce_logged = True
                await self._sync_catastrophe_stops()
                return
            self._overlay_debounce_logged = False
            target_swap, target_spot = self.compute_scaled_targets(now, equity)
            await self._reconcile_swap_deltas(now, target_swap)
            if self.carry_active or self.managed_spot_qty:
                await self._reconcile_spot_deltas(now, target_spot)
            await self._sync_catastrophe_stops()
            if dirty:
                self.save_state()

    async def cancel_all_pending_orders(self) -> int:
        """Cancel all in-flight router SWAP and SPOT pending orders on shutdown."""
        cancelled = 0
        for is_spot, book in ((False, self.pending_swap_orders), (True, self.pending_spot_orders)):
            for pair, pno in list(book.items()):
                ord_ = pno.order
                if ord_.is_done:
                    continue
                try:
                    if is_spot:
                        await self.okx.cancel_spot_order(pair, ord_.client_order_id)
                    else:
                        await self.okx.cancel_order(pair, ord_.client_order_id)
                    cancelled += 1
                except Exception as exc:
                    logger.warning("V3.1 shutdown cancel %s %s failed: %s", pair, ord_.client_order_id, exc)
            book.clear()
        return cancelled

    async def _ensure_pair_leverage(self, pair: str) -> bool:
        if pair in self._leverage_ready:
            return True
        if self.okx.get_leverage(pair) >= 1 and pair in self.okx._leverage_by_pair:
            self._leverage_ready.add(pair)
            return True
        ok, msg = await self.okx.set_leverage(pair, self.cfg.overlay_leverage)
        if ok:
            self._leverage_ready.add(pair)
            return True
        logger.warning("V3.1 set_leverage(%s, %dx) failed: %s", pair, self.cfg.overlay_leverage, msg)
        return False

    async def _step_pending_orders(self, now: float) -> None:
        for is_spot, book in ((False, self.pending_swap_orders), (True, self.pending_spot_orders)):
            for pair, pno in list(book.items()):
                ord_ = pno.order
                if ord_.is_done:
                    if is_spot and ord_.executed_amount_base > s_decimal_0:
                        cur_m = self.managed_spot_qty.get(pair, s_decimal_0)
                        delta_b = ord_.executed_amount_base if ord_.trade_type == TradeType.BUY else -ord_.executed_amount_base
                        new_m = max(s_decimal_0, cur_m + delta_b)
                        if new_m > s_decimal_0:
                            self.managed_spot_qty[pair] = new_m
                        else:
                            self.managed_spot_qty.pop(pair, None)
                    book.pop(pair, None)
                    continue
                if (
                    ord_.order_type == OrderType.LIMIT_MAKER
                    and pno.timeout_s > 0
                    and (now - pno.placed_at) >= pno.timeout_s
                ):
                    try:
                        if is_spot:
                            await self.okx.cancel_spot_order(pair, ord_.client_order_id)
                        else:
                            await self.okx.cancel_order(pair, ord_.client_order_id)
                    except Exception as exc:
                        logger.warning("V3.1 cancel timed-out Maker %s failed: %s", pair, exc)

    def _current_net_swap_qty(self, pair: str) -> Decimal:
        total = s_decimal_0
        for ex_pos in self.okx.account_positions.values():
            if ex_pos.trading_pair == pair:
                total += ex_pos.amount
        return total

    async def _reconcile_swap_deltas(self, now: float, targets: Dict[str, Decimal]) -> None:
        all_pairs = set(targets.keys()) | {
            p.trading_pair for p in self.okx.account_positions.values()
            if p.amount != s_decimal_0 and self.is_managed_pair(p.trading_pair)
        }
        min_notional = Decimal(str(self.cfg.min_rebal_notional_usd))
        placed_summary: List[str] = []
        for pair in sorted(all_pairs):
            if pair in self.pending_swap_orders:
                continue
            cur_qty = self._current_net_swap_qty(pair)
            tgt_qty = targets.get(pair, s_decimal_0)
            delta = tgt_qty - cur_qty
            if delta == s_decimal_0:
                continue
            px = self._ref_swap_price(pair)
            if px is None or px <= s_decimal_0:
                continue
            abs_notional = abs(delta) * px
            closing_flat = tgt_qty == s_decimal_0 and cur_qty != s_decimal_0
            if not closing_flat and abs_notional < min_notional:
                continue
            q_amt = self.okx.quantize_order_amount(pair, abs(delta))
            if q_amt <= s_decimal_0:
                continue
            if not await self._ensure_pair_leverage(pair):
                continue

            side = TradeType.BUY if delta > s_decimal_0 else TradeType.SELL
            reduce_only = (cur_qty > s_decimal_0 and side == TradeType.SELL and q_amt <= abs(cur_qty)) or (
                cur_qty < s_decimal_0 and side == TradeType.BUY and q_amt <= abs(cur_qty)
            )
            is_urgent = pair in self.virtual_pm.urgent_pairs
            use_maker = (not is_urgent) and (self.cfg.maker_timeout_s > 0)
            order_type = OrderType.MARKET
            order_px: Optional[Decimal] = None

            if use_maker:
                tk = self.wide_feed.swap_tickers.get(pair)
                bid = self.market_data.get_price_by_type(C.EXCHANGE_NAME, pair, PriceType.BestBid)
                ask = self.market_data.get_price_by_type(C.EXCHANGE_NAME, pair, PriceType.BestAsk)
                if (not bid.is_finite() or bid <= s_decimal_0) and tk is not None:
                    bid = tk.best_bid
                if (not ask.is_finite() or ask <= s_decimal_0) and tk is not None:
                    ask = tk.best_ask
                if bid.is_finite() and ask.is_finite() and s_decimal_0 < bid < ask:
                    raw_px = bid if side == TradeType.BUY else ask
                    q_px = self.okx.quantize_order_price(pair, raw_px)
                    valid_passive = (q_px < ask) if side == TradeType.BUY else (q_px > bid)
                    if q_px > s_decimal_0 and valid_passive:
                        order_type = OrderType.LIMIT_MAKER
                        order_px = q_px

            try:
                ord_ = await self.okx.place_order(
                    trading_pair=pair,
                    side=side,
                    order_type=order_type,
                    amount=q_amt,
                    price=order_px,
                    position_action=PositionAction.CLOSE if reduce_only else PositionAction.OPEN,
                    leverage=self.okx.get_leverage(pair) or self.cfg.overlay_leverage,
                    reduce_only=reduce_only,
                )
                if is_urgent:
                    self.virtual_pm.urgent_pairs.discard(pair)
                self.pending_swap_orders[pair] = PendingNetOrder(
                    order=ord_,
                    placed_at=now,
                    is_spot=False,
                    trading_pair=pair,
                    target_qty_signed=tgt_qty,
                    timeout_s=self.cfg.maker_timeout_s if order_type == OrderType.LIMIT_MAKER else 0,
                )
                signed_usd = float(q_amt * px) * (1.0 if side == TradeType.BUY else -1.0)
                mode_ch = "M" if order_type == OrderType.LIMIT_MAKER else "T"
                short_p = pair.replace("-USDT", "") if pair.endswith("-USDT") else pair
                placed_summary.append(f"{short_p} {signed_usd:+.0f}$({mode_ch})")
            except Exception as exc:
                logger.warning("V3.1 SWAP order %s %s qty=%s failed: %s", pair, side.name, q_amt, exc)
        if placed_summary and self.alerts is not None and getattr(self.alerts, "rebal_events_enabled", False):
            shown = ", ".join(placed_summary[:8])
            extra = f" +{len(placed_summary) - 8} more" if len(placed_summary) > 8 else ""
            self.alerts.notify(
                "INFO",
                f"Portfolio rebalance ({len(placed_summary)} order(s))",
                f"{shown}{extra}\neq={self._last_equity_usd:.2f} USDT | gross={self._last_eff_gross_lev:.2f}x",
                dedup_key="v31_rebal_summary",
                cooldown_s=60.0,
            )

    async def _reconcile_spot_deltas(self, now: float, targets: Dict[str, Decimal]) -> None:
        """Reconcile Carry SPOT leg; sells strictly capped at ``min(managed_spot_qty, avail_bal)``."""
        all_pairs = set(targets.keys()) | set(self.managed_spot_qty.keys())
        min_notional = Decimal(str(self.cfg.min_rebal_notional_usd))
        placed_summary: List[str] = []
        for pair in sorted(all_pairs):
            if pair in self.pending_spot_orders:
                continue
            cur_managed = self.managed_spot_qty.get(pair, s_decimal_0)
            tgt_qty = targets.get(pair, s_decimal_0) if self.carry_active else s_decimal_0
            delta = tgt_qty - cur_managed
            if delta == s_decimal_0:
                continue
            px = self._ref_spot_price(pair)
            if px is None or px <= s_decimal_0:
                continue
            closing_flat = tgt_qty == s_decimal_0 and cur_managed > s_decimal_0
            if not closing_flat and abs(delta) * px < min_notional:
                continue

            if delta < s_decimal_0:
                # CRITICAL SAFETY GUARD: never touch user's pre-existing spot coins!
                base_ccy = pair.split("-", 1)[0]
                avail_bal = self.okx.get_available_balance(base_ccy)
                sell_cap = min(cur_managed, avail_bal)
                qty_raw = min(abs(delta), sell_cap)
                side = TradeType.SELL
            else:
                if not self.carry_active:
                    continue
                qty_raw = delta
                side = TradeType.BUY

            q_amt = self.okx.quantize_spot_amount(pair, qty_raw)
            if q_amt <= s_decimal_0:
                continue

            try:
                ord_ = await self.okx.place_spot_order(
                    trading_pair=pair,
                    side=side,
                    order_type=OrderType.MARKET,
                    amount=q_amt,
                    td_mode="cash",
                )
                self.pending_spot_orders[pair] = PendingNetOrder(
                    order=ord_,
                    placed_at=now,
                    is_spot=True,
                    trading_pair=pair,
                    target_qty_signed=tgt_qty,
                    timeout_s=0,
                )
            except Exception as exc:
                logger.warning("V3.1 SPOT order %s %s qty=%s failed: %s", pair, side.name, q_amt, exc)

    async def _adopt_existing_disaster_stops(self, open_map: Dict[str, Any]) -> None:
        """Adopt live full-position TP/SL stops on OKX after restart and prune stale nabot-owned stops."""
        try:
            pending = await self.okx.fetch_pending_disaster_stops(include_all_close_fraction=True)
        except Exception as exc:
            logger.debug("V3.1 fetch pending disaster stops failed: %s", exc)
            return

        stale_nabot: List[Tuple[str, str]] = []
        adopted = 0
        for row in pending:
            pair = str(row.get("trading_pair") or "")
            aid = str(row.get("algo_id") or "")
            trig = Decimal(str(row.get("trigger_price") or "0"))
            is_nabot = bool(row.get("is_nabot", True))
            if not pair or not aid:
                continue
            if pair in open_map:
                if pair not in self.disaster_algos:
                    stored_id = aid if is_nabot else f"external:{aid}"
                    self.disaster_algos[pair] = (stored_id, trig)
                    adopted += 1
            elif is_nabot:
                stale_nabot.append((pair, aid))

        if stale_nabot:
            try:
                await self.okx.cancel_algo_orders(stale_nabot)
            except Exception as exc:
                logger.debug("V3.1 cancel orphaned nabot disaster stops failed: %s", exc)
        if adopted or stale_nabot:
            logger.info(
                "V3.1 disaster stops synced: adopted=%d pruned_orphans=%d",
                adopted, len(stale_nabot),
            )
        self._disaster_synced = True

    async def _sync_catastrophe_stops(self) -> None:
        """Maintain exchange-side ``closeFraction=1`` catastrophe stops on open net SWAP positions."""
        open_map = {
            p.trading_pair: p for p in self.okx.account_positions.values()
            if p.amount != s_decimal_0 and self.is_managed_pair(p.trading_pair)
        }
        if not self._disaster_synced:
            await self._adopt_existing_disaster_stops(open_map)

        # Clean closed pairs (never cancel user's external stops)
        to_cancel: List[Tuple[str, str]] = []
        closed_pairs: List[str] = []
        for pair, (aid, _) in list(self.disaster_algos.items()):
            if pair not in open_map:
                closed_pairs.append(pair)
                if not aid.startswith("external:"):
                    to_cancel.append((pair, aid))
        if to_cancel:
            try:
                await self.okx.cancel_algo_orders(to_cancel)
            except Exception as exc:
                logger.debug("V3.1 cancel stale catastrophe stops failed: %s", exc)
        for pair in closed_pairs:
            self.disaster_algos.pop(pair, None)

        # Ensure every open pair has a bounded catastrophe stop
        for pair, ex_pos in open_map.items():
            if pair in self.disaster_algos or ex_pos.entry_price <= s_decimal_0:
                continue
            lev = max(1, int(ex_pos.leverage) if ex_pos.leverage >= 1 else self.cfg.overlay_leverage)
            dist = Decimal(str(self.cfg.catastrophe_stop_pct))
            if lev > 1:
                max_safe = max(Decimal("0.01"), Decimal("0.80") * (Decimal("1") / Decimal(lev) - Decimal("0.005")))
                dist = min(dist, max_safe)
            is_long = ex_pos.amount > s_decimal_0
            raw_px = ex_pos.entry_price * (Decimal("1") - dist) if is_long else ex_pos.entry_price * (Decimal("1") + dist)
            trig_px = self.okx.quantize_order_price(pair, raw_px)
            if trig_px <= s_decimal_0:
                continue
            try:
                aid = await self.okx.place_disaster_stop(
                    trading_pair=pair,
                    position_side=TradeType.BUY if is_long else TradeType.SELL,
                    trigger_price=trig_px,
                )
                self.disaster_algos[pair] = (aid, trig_px)
            except Exception as exc:
                err_txt = str(exc)
                if "only place 1 TP/SL" in err_txt:
                    await self._adopt_existing_disaster_stops(open_map)
                    if pair not in self.disaster_algos:
                        self.disaster_algos[pair] = (f"external:unknown:{pair}", trig_px)
                    logger.info("V3.1 adopted existing full-position TP/SL guard for %s", pair)
                else:
                    logger.warning("V3.1 catastrophe stop failed for %s: %s", pair, exc)

    def get_status_summary(self) -> Dict[str, Any]:
        now_s = time.time()
        spot_w, _ = self.carry_engine.current_weights()
        vbooks_detail: List[Dict[str, Any]] = []
        for vp in self.virtual_pm.books.values():
            mark_px = self._ref_swap_price(vp.trading_pair)
            upnl_val = float(vp.unrealized_pnl_quote(mark_px)) if (mark_px is not None and mark_px > s_decimal_0) else 0.0
            orig_q = vp.filled_amount if vp.filled_amount > s_decimal_0 else vp.spec.amount
            vbooks_detail.append(
                {
                    "pair": vp.trading_pair,
                    "book": vp.book_key,
                    "mode": vp.spec.mode,
                    "side": vp.spec.side.name,
                    "status": vp.status.value,
                    "qty": float(vp.remaining_amount),
                    "orig_qty": float(orig_q),
                    "entry": float(vp.entry_price),
                    "mark": float(mark_px) if mark_px is not None else None,
                    "upnl": round(upnl_val, 4),
                    "realized": round(float(vp.realized_quote), 4),
                    "peak_pct": float(vp.peak_gross_pnl_pct) if vp.peak_gross_pnl_pct is not None else None,
                    "sl_floor_pct": float(vp.effective_sl_floor_pct) if vp.effective_sl_floor_pct is not None else None,
                    "tp1": vp.tp1_done,
                    "tp2": vp.tp2_partial_done,
                    "soft_be": vp.soft_be_triggered,
                    "b3_handoff": vp.b3_handed_off,
                    "opened_at": vp.opened_at or vp.created_at,
                }
            )
        xsec_weights = self.xsec_engine.current_weights
        xsec_tranche_counts = {
            p: sum(1 for ph_w in self.xsec_engine._last_w.values() if p in ph_w)
            for p in xsec_weights
        }
        managed_spot_usd: Dict[str, float] = {}
        for p, q in self.managed_spot_qty.items():
            px = self._ref_spot_price(p)
            if px is not None and px > s_decimal_0:
                managed_spot_usd[p] = round(float(q * px), 2)
        pending_swap = {
            p: {
                "side": pno.order.trade_type.name,
                "order_type": pno.order.order_type.name,
                "age_s": round(max(0.0, now_s - pno.placed_at), 1),
            }
            for p, pno in self.pending_swap_orders.items()
        }
        pending_spot = {
            p: {
                "side": pno.order.trade_type.name,
                "order_type": pno.order.order_type.name,
                "age_s": round(max(0.0, now_s - pno.placed_at), 1),
            }
            for p, pno in self.pending_spot_orders.items()
        }
        return {
            "version": self.cfg.version,
            "virtual_books": self.cfg.virtual_books,
            "account_level": self.account_level,
            "carry_active": self.carry_active,
            "wide_active_pairs": len(self.wide_feed.active_pairs),
            "wide_ready": self.wide_feed.ready,
            "equity_usd": round(self._last_equity_usd, 2) if self._last_equity_usd > 0 else None,
            "weights": {
                "core": self.cfg.core_weight,
                "xsec": self.cfg.total_xsec_weight,
                "xsec_adr": self.cfg.xsec_4tr_weight,
                "xsec_struct": self.cfg.xsec_struct_weight,
                "xsec_pcarry": self.cfg.xsec_perp_carry_weight,
                "xsec_crowd": self.cfg.xsec_crowd_weight,
                "tsmom": self.cfg.tsmom_lo_weight,
                "carry": self.cfg.carry_weight,
            },
            "virtual_open_count": len(self.virtual_pm.books),
            "virtual_books_detail": vbooks_detail,
            "xsec_legs": len(xsec_weights),
            "xsec_struct_legs": len(self.xsec_struct_engine.current_weights),
            "xsec_pcarry_legs": len(self.xsec_perp_carry_engine.current_weights),
            "xsec_crowd_legs": len(self.xsec_crowd_engine.current_weights),
            "xsec_long_count": sum(1 for w in xsec_weights.values() if w > 0),
            "xsec_short_count": sum(1 for w in xsec_weights.values() if w < 0),
            "xsec_tranche_counts": xsec_tranche_counts,
            "xsec_tranche_phases": list(self.cfg.xsec_tranche_phases),
            "xsec_blend_mode": self.cfg.xsec_blend_mode,
            "onchain": self.onchain_feed.get_status(now_s) if self.onchain_feed is not None else None,
            "crowd": self.crowd_feed.get_status(now_s) if self.crowd_feed is not None else None,
            "tsmom_legs": len(self.tsmom_engine.current_weights),
            "carry_pairs": sorted(spot_w.keys()) if self.carry_active else [],
            "managed_spot_pairs": {p: float(q) for p, q in self.managed_spot_qty.items()},
            "managed_spot_usd": managed_spot_usd,
            "pending_orders": {"swap": pending_swap, "spot": pending_spot},
            "disaster_stops": sorted(self.disaster_algos.keys()),
            "vol_target": {
                "mode": self.cfg.vol_target_mode,
                "target_vol": self.cfg.target_vol,
                "rebal_hours": self.cfg.vol_rebal_hours,
                "min_scale": self.cfg.min_vol_scale,
                "max_scale": self.cfg.max_vol_scale,
                "est_ann_vol": self.vol_target.last_est_ann_vol,
                "scale": round(self.vol_target.last_scale, 3),
                "max_gross_lev": self.cfg.max_gross_lev,
                "raw_gross_lev": round(self._last_raw_gross_lev, 3),
                "eff_gross_lev": round(self._last_eff_gross_lev, 3),
            },
            "sleeve_swap_usd": {k: dict(v) for k, v in self._last_sleeve_swap_usd.items()},
            "targets_swap_usd": dict(self._last_targets_swap),
            "targets_spot_usd": dict(self._last_targets_spot),
        }

    def format_status_lines(self) -> List[str]:
        s = self.get_status_summary()
        vt = s["vol_target"]
        return [
            f"Portfolio {s['version']} | acctLv={s['account_level']} carry={'ON' if s['carry_active'] else 'OFF'} | wide={s['wide_active_pairs']} ready={s['wide_ready']}",
            f"  VirtualBooks={s['virtual_open_count']} | XSEC={s['weights']['xsec']:.2f}x (adr={s['xsec_legs']} struct={s['xsec_struct_legs']} pc={s['xsec_pcarry_legs']} crowd={s['xsec_crowd_legs']}) | TSMOM={s['tsmom_legs']} legs | Carry={len(s['carry_pairs'])} pairs",
            f"  VolTarget={vt['target_vol']:.2f} est={vt['est_ann_vol'] if vt['est_ann_vol'] is not None else 'warmup'} scale={vt['scale']:.3f} gross={vt['eff_gross_lev']:.2f}x (cap {vt['max_gross_lev']:.1f}x)",
        ]
