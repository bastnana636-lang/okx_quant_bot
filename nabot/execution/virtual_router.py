"""V3.1_VT35_Fixed Virtual Sub-Books & Unified Net Position Execution Router.

Allows Core 5m engines (SWING/IDIO_SWING, CORE_TREND, CHOP_MR, CHOP_B3) to coexist
independently on the same pair via virtual sub-books, aggregates their signed targets with
1H orthogonal overlays (``xsec_4tr``, ``tsmom_lo``, and Spot+Perp ``carry``), applies
causal 20d EWMA Vol-Targeting (``target_vol=0.35``, hard ``max_gross_lev=3.0x``), and
routes only the NET delta to OKX (Maker-first 12s -> Market fallback; immediate Market
on hard STOP_LOSS).
"""

from __future__ import annotations

import asyncio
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
from nabot.risk.event_guard import EventRiskGuard
from nabot.runtime.alerts import AlertDispatcher
from nabot.storage.db import LedgerDB
from nabot.strategy.v31_overlays import (
    CORE_11_PAIRS,
    V10_CROWD_CONTRA_FACTORS,
    V10_PERP_CARRY_FACTORS,
    V10_STRUCT_SLOW_FACTORS,
    ContinuousXsecEngine,
    DeltaNeutralCarryEngine,
    ErcRiskParityController,
    EwmaVolTargetController,
    TsmomLongOnlyEngine,
    Xsec4TrancheEngine,
)
from nabot.types import (
    BookTicker,
    CloseType,
    OrderState,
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
V31_STATE_KEY_ATTRIBUTION = "v31_attribution_state"
V31_STATE_KEY_ERC = "v31_erc_state"
V31_STATE_KEY_CATASTROPHE = "v31_catastrophe_cooldowns"

BOOK_KEYS = ("SWING", "CHOP_MR", "CHOP_B3", "CORE_TREND")
ERC_SLEEVES = ("core", "xsec_adr", "xsec_struct", "xsec_pcarry", "xsec_crowd", "carry")
ATTR_SLEEVES = ("core", "xsec_adr", "xsec_struct", "xsec_pcarry", "xsec_crowd", "tsmom", "carry")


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
    signal_mid_price: Optional[Decimal] = None
    intended_order_type: Optional[OrderType] = None
    maker_timed_out: bool = False
    repriced: bool = False
    cancelled_for_reprice: bool = False


class V31PortfolioRouter:
    """Unified V3.1_VT35_Fixed execution router reconciling virtual books + 1H overlays to OKX."""

    DISASTER_AUDIT_INTERVAL_S: float = 300.0
    CATASTROPHE_COOLDOWN_S: float = 3600.0
    POST_FILL_SYNC_HOLD_S: float = 2.0
    DISASTER_REANCHOR_DRIFT_PCT: Decimal = Decimal("0.03")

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
        self.event_guard = EventRiskGuard()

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
        # Concentrate ContinuousXsecEngine sleeves under small-cap mode so all 4 XSEC
        # sleeves respect the 110U top-K / 2-tranche concentration instead of hardcoding 8 legs x 4 tranches.
        cont_top_n = max(3, int(cfg.xsec_top_k)) if cfg.small_cap_allocator_enabled else 8
        cont_phases_48 = (0, 24) if (cfg.small_cap_allocator_enabled and len(cfg.xsec_tranche_phases) <= 2) else (0, 12, 24, 36)
        cont_phases_24 = tuple(cfg.xsec_tranche_phases) if cfg.small_cap_allocator_enabled else (0, 6, 12, 18)

        self.xsec_struct_engine = ContinuousXsecEngine(
            factor_weights=dict(V10_STRUCT_SLOW_FACTORS),
            max_univ=cfg.xsec_max_univ,
            top_n=cont_top_n,
            deadband=0.20,
            rebal_hours=48,
            phases=cont_phases_48,
        )
        self.xsec_perp_carry_engine = ContinuousXsecEngine(
            factor_weights=dict(V10_PERP_CARRY_FACTORS),
            max_univ=cfg.xsec_max_univ,
            top_n=cont_top_n,
            deadband=0.25,
            rebal_hours=24,
            phases=cont_phases_24,
        )
        self.xsec_crowd_engine = ContinuousXsecEngine(
            factor_weights=dict(V10_CROWD_CONTRA_FACTORS),
            max_univ=cfg.xsec_max_univ,
            top_n=cont_top_n,
            deadband=0.25,
            rebal_hours=48,
            phases=cont_phases_48,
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
        self.erc_controller = ErcRiskParityController(
            sleeves=ERC_SLEEVES,
            halflife_days=cfg.erc_halflife_days,
            rebal_hours=cfg.erc_rebal_hours,
            min_mult=cfg.erc_min_mult,
            max_mult=cfg.erc_max_mult,
        )

        self.paused: bool = False
        self.carry_active: bool = False
        self.account_level: Optional[int] = None
        # Exact SPOT holdings opened by Nabot's Carry sleeve (NEVER sell pre-existing user balances!)
        self.managed_spot_qty: Dict[str, Decimal] = {}
        self.pending_swap_orders: Dict[str, PendingNetOrder] = {}
        self.pending_spot_orders: Dict[str, PendingNetOrder] = {}
        self._maker_fail_streak: Dict[str, int] = {}
        self.disaster_algos: Dict[str, Tuple[str, Decimal]] = {}  # pair -> (algo_id, trigger_px)
        self._disaster_sides: Dict[str, int] = {}  # pair -> +1 (LONG) or -1 (SHORT)
        self._last_disaster_audit_ts: float = 0.0
        self._disaster_synced: bool = False
        self._disaster_retry_after: Dict[str, float] = {}
        self._catastrophe_cooldown_until: Dict[str, float] = {}
        self._prev_open_swap_pairs: Set[str] = set()
        self._intentional_flat_pairs: Dict[str, float] = {}
        self._post_fill_hold_until: Dict[str, Tuple[float, float]] = {}  # pair -> (hold_until, fill_ts)
        self._pair_btc_beta: Dict[str, float] = {}
        self._last_allocated_swap_qty: Dict[str, Decimal] = {}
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
        # Hourly attribution state (persisted to SQLite)
        self._attr_last_hour: Optional[int] = None
        self._attr_prev_swap_usd: Dict[str, Dict[str, float]] = {}
        self._attr_prev_spot_usd: Dict[str, float] = {}
        self._attr_prev_prices: Dict[str, float] = {}
        self._attr_prev_spot_prices: Dict[str, float] = {}
        self._attr_prev_equity: float = 0.0
        self._attr_cum_pnl: Dict[str, float] = {}
        self._attr_prev_erc_mults: Dict[str, float] = {s: 1.0 for s in ERC_SLEEVES}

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
            erc_st = self.ledger.get_runtime_state(V31_STATE_KEY_ERC) or {}
            if isinstance(erc_st, dict):
                self.erc_controller.import_state(erc_st)
            attr_st = self.ledger.get_runtime_state(V31_STATE_KEY_ATTRIBUTION) or {}
            if isinstance(attr_st, dict):
                lh = attr_st.get("last_hour")
                self._attr_last_hour = int(lh) if lh is not None else None
                self._attr_prev_swap_usd = {
                    str(k): {str(pk): float(pv) for pk, pv in (v or {}).items()}
                    for k, v in (attr_st.get("prev_swap_usd") or {}).items()
                }
                self._attr_prev_spot_usd = {str(k): float(v) for k, v in (attr_st.get("prev_spot_usd") or {}).items()}
                self._attr_prev_prices = {str(k): float(v) for k, v in (attr_st.get("prev_prices") or {}).items()}
                self._attr_prev_spot_prices = {str(k): float(v) for k, v in (attr_st.get("prev_spot_prices") or {}).items()}
                self._attr_prev_equity = float(attr_st.get("prev_equity") or 0.0)
                self._attr_cum_pnl = {str(k): float(v) for k, v in (attr_st.get("cum_pnl") or {}).items()}
                if isinstance(attr_st.get("prev_erc_mults"), dict):
                    self._attr_prev_erc_mults = {str(k): float(v) for k, v in attr_st["prev_erc_mults"].items()}
            cat_st = self.ledger.get_runtime_state(V31_STATE_KEY_CATASTROPHE) or {}
            if isinstance(cat_st, dict):
                now_s = time.time()
                self._catastrophe_cooldown_until = {
                    str(k): float(v) for k, v in cat_st.items() if float(v) > now_s
                }
        except Exception:
            logger.exception("Failed to restore V3.1 portfolio state from SQLite")

    def save_state(self) -> None:
        if self.ledger is None:
            return
        try:
            now_s = time.time()
            active_cat = {p: ts for p, ts in self._catastrophe_cooldown_until.items() if ts > now_s}
            self._catastrophe_cooldown_until = active_cat
            payloads = {
                V31_STATE_KEY_BOOKS: self.virtual_pm.export_state(),
                V31_STATE_KEY_OVERLAYS: {
                    "xsec": self.xsec_engine.export_state(),
                    "xsec_struct": self.xsec_struct_engine.export_state(),
                    "xsec_pcarry": self.xsec_perp_carry_engine.export_state(),
                    "xsec_crowd": self.xsec_crowd_engine.export_state(),
                    "tsmom": self.tsmom_engine.export_state(),
                    "carry": self.carry_engine.export_state(),
                },
                V31_STATE_KEY_VOL_TARGET: self.vol_target.export_state(),
                V31_STATE_KEY_SPOT_LEDGER: {p: str(q) for p, q in self.managed_spot_qty.items() if q > s_decimal_0},
                V31_STATE_KEY_PREMIUMS: self.wide_feed.export_premium_cache(),
                V31_STATE_KEY_ERC: self.erc_controller.export_state(),
                V31_STATE_KEY_ATTRIBUTION: {
                    "last_hour": self._attr_last_hour,
                    "prev_swap_usd": self._attr_prev_swap_usd,
                    "prev_spot_usd": self._attr_prev_spot_usd,
                    "prev_prices": self._attr_prev_prices,
                    "prev_spot_prices": self._attr_prev_spot_prices,
                    "prev_equity": self._attr_prev_equity,
                    "cum_pnl": self._attr_cum_pnl,
                    "prev_erc_mults": self._attr_prev_erc_mults,
                },
                V31_STATE_KEY_CATASTROPHE: active_cat,
            }
            if hasattr(self.ledger, "set_runtime_states_batch"):
                self.ledger.set_runtime_states_batch(payloads)
            else:
                for k, v in payloads.items():
                    self.ledger.set_runtime_state(k, v)
        except Exception:
            logger.exception("Failed to persist V3.1 portfolio state to SQLite")

    def _ref_swap_price(self, pair: str) -> Optional[Decimal]:
        mid = self.market_data.get_price_by_type(C.EXCHANGE_NAME, pair, PriceType.MidPrice)
        if mid is not None and mid.is_finite() and mid > s_decimal_0:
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
            elif self.xsec_crowd_engine.current_weights:
                logger.warning("V10 crowd_feed is stale/unready; clearing xsec_crowd_engine weights to 0")
                self.xsec_crowd_engine.clear_weights()
        else:
            self.xsec_crowd_engine.clear_weights()
            self._crowd_overlay_hour = latest_h
        # Cache trailing 168h BTC betas for small-cap allocator dual-neutrality calibration
        try:
            ret_df = panel.get("ret")
            if isinstance(ret_df, pd.DataFrame) and "BTC-USDT" in ret_df.columns and len(ret_df) >= 48:
                tail_ret = ret_df.iloc[-168:]
                btc_r = tail_ret["BTC-USDT"]
                btc_var = float(btc_r.var())
                if btc_var > 1e-12:
                    betas: Dict[str, float] = {}
                    for col in tail_ret.columns:
                        if col == "BTC-USDT":
                            betas[col] = 1.0
                        else:
                            cov = float(tail_ret[col].cov(btc_r))
                            if pd.notna(cov):
                                betas[col] = max(0.0, min(2.5, cov / btc_var))
                    self._pair_btc_beta = betas
        except Exception:
            logger.debug("Failed to refresh BTC betas", exc_info=True)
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

        # Apply ERC 45d downside risk parity multipliers ONLY when erc_enabled is True
        erc_mults = self.erc_controller.multipliers if self.cfg.erc_enabled else {}
        def _em(sleeve: str) -> float:
            return float(erc_mults.get(sleeve, 1.0)) if self.cfg.erc_enabled else 1.0

        # 1. Core 5m virtual sub-books (converted to signed USD notional using ref price)
        core_w = float(self.cfg.core_weight) * _em("core")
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
            (self.xsec_engine, float(self.cfg.xsec_4tr_weight) * _em("xsec_adr"), xsec_adr_raw),
            (self.xsec_struct_engine, float(self.cfg.xsec_struct_weight) * _em("xsec_struct"), xsec_struct_raw),
            (self.xsec_perp_carry_engine, float(self.cfg.xsec_perp_carry_weight) * _em("xsec_pcarry"), xsec_pcarry_raw),
            (self.xsec_crowd_engine, float(self.cfg.xsec_crowd_weight) * _em("xsec_crowd"), xsec_crowd_raw),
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
        car_w = float(self.cfg.carry_weight) * _em("carry") if self.carry_active else 0.0
        if car_w > 0.0:
            spot_wt_map, perp_wt_map = self.carry_engine.current_weights()
            for pair, wt in spot_wt_map.items():
                spot_notional[pair] = spot_notional.get(pair, 0.0) + wt * car_w * eq_f
            for pair, wt in perp_wt_map.items():
                val = wt * car_w * eq_f
                carry_raw[pair] = carry_raw.get(pair, 0.0) + val
                swap_notional[pair] = swap_notional.get(pair, 0.0) + val

        # Block any pair in active catastrophe-stop cooldown so we never re-open into a crash
        for pair in list(swap_notional.keys()):
            if now_s < self._catastrophe_cooldown_until.get(pair, 0.0):
                swap_notional.pop(pair, None)

        # Compute raw gross leverage across SWAP + SPOT
        raw_gross_usd = sum(abs(v) for v in swap_notional.values()) + sum(abs(v) for v in spot_notional.values())
        raw_gross_lev = raw_gross_usd / eq_f
        scale = self.vol_target.compute_scale(raw_gross_lev, now_s=now_s)
        self._last_equity_usd = eq_f
        self._last_raw_gross_lev = raw_gross_lev

        scaled_swap_usd: Dict[str, float] = {p: v * scale for p, v in swap_notional.items()}

        # Apply strictly reduce-only EventRiskGuard anomaly filter (spread / basis blowout / manual events)
        if self.event_guard is not None and scaled_swap_usd:
            cur_usd_map: Dict[str, float] = {}
            for pair in list(scaled_swap_usd.keys()):
                px = self._ref_swap_price(pair)
                if px is None or px <= s_decimal_0:
                    continue
                px_f = float(px)
                cur_usd_map[pair] = float(self._current_net_swap_qty(pair)) * px_f
                bid = self.market_data.get_price_by_type(C.EXCHANGE_NAME, pair, PriceType.BestBid)
                ask = self.market_data.get_price_by_type(C.EXCHANGE_NAME, pair, PriceType.BestAsk)
                if (not bid.is_finite() or bid <= s_decimal_0) or (not ask.is_finite() or ask <= s_decimal_0):
                    tk = self.wide_feed.swap_tickers.get(pair)
                    if tk is not None:
                        bid, ask = tk.best_bid, tk.best_ask
                spread_bps: Optional[float] = None
                if bid.is_finite() and ask.is_finite() and s_decimal_0 < bid < ask:
                    mid_f = float((bid + ask) / Decimal("2"))
                    if mid_f > 0.0:
                        spread_bps = (float(ask - bid) / mid_f) * 10000.0
                if spread_bps is not None and spread_bps >= self.event_guard.spread_blowout_bps:
                    if not self.event_guard.active_events(pair, now=now_s):
                        self.event_guard.check_market_anomalies(symbol=pair, spread_bps=spread_bps, now=now_s)
            if self.event_guard.active_events(now=now_s):
                scaled_swap_usd = self.event_guard.filter_targets(scaled_swap_usd, current_usd=cur_usd_map, now=now_s)

        self._last_allocated_swap_qty = {}
        if self.cfg.small_cap_allocator_enabled and getattr(self.okx, "trading_rules", None):
            scaled_swap_usd = self._allocate_executable_swap_targets(scaled_swap_usd, eq_f)

        eff_gross_usd = sum(abs(v) for v in scaled_swap_usd.values()) + sum(abs(v * scale) for v in spot_notional.values())
        self._last_eff_gross_lev = eff_gross_usd / eq_f

        target_swap_qty: Dict[str, Decimal] = {}
        for pair, nom in scaled_swap_usd.items():
            if pair in self._last_allocated_swap_qty:
                # Use exact quantized Decimal lot quantity to avoid IEEE-754 float round-trip truncation.
                target_swap_qty[pair] = self._last_allocated_swap_qty[pair]
                continue
            px = self._ref_swap_price(pair)
            if px is None or px <= s_decimal_0:
                continue
            target_swap_qty[pair] = Decimal(str(nom / float(px)))

        target_spot_qty: Dict[str, Decimal] = {}
        for pair, nom in spot_notional.items():
            px = self._ref_spot_price(pair)
            if px is None or px <= s_decimal_0 or nom <= 0.0:
                continue
            target_spot_qty[pair] = Decimal(str((nom * scale) / float(px)))

        self._last_targets_swap = {p: round(float(v), 2) for p, v in scaled_swap_usd.items() if abs(v) >= 1.0}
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

    def _pair_min_and_step_notional(self, pair: str, px: float) -> Tuple[float, float]:
        """Return (min_order_notional_usd, step_notional_usd) from OKX trading_rules."""
        if px <= 0.0:
            return 0.0, 0.0
        rules = getattr(self.okx, "trading_rules", None)
        rule = rules.get(pair) if isinstance(rules, dict) else None
        if rule is None:
            return 0.0, 0.0
        try:
            min_sz = float(getattr(rule, "min_order_size", 0) or 0)
            step_sz = float(getattr(rule, "min_base_amount_increment", 0) or 0)
        except (TypeError, ValueError):
            return 0.0, 0.0
        min_usd = (min_sz * px) if min_sz > 0.0 else 0.0
        step_usd = (step_sz * px) if step_sz > 0.0 else 0.0
        return min_usd, step_usd

    def _allocate_executable_swap_targets(
        self,
        scaled_swap_usd: Dict[str, float],
        equity_usd: float,
    ) -> Dict[str, float]:
        """Discretize swap targets to OKX lot rules, redistribute unexecutable legs, and restore dollar+beta neutrality."""
        self._last_allocated_swap_qty = {}
        if not scaled_swap_usd or equity_usd <= 0.0:
            return {}
        min_rebal = float(self.cfg.min_rebal_notional_usd)
        keep_rebal = min_rebal * 0.65  # Hysteresis band for already-open positions to stop 2U threshold chattering
        max_gross_usd = float(self.cfg.max_gross_lev) * equity_usd

        longs: Dict[str, float] = {p: float(v) for p, v in scaled_swap_usd.items() if v > 0.0}
        shorts: Dict[str, float] = {p: abs(float(v)) for p, v in scaled_swap_usd.items() if v < 0.0}
        orig_long = sum(longs.values())
        orig_short = sum(shorts.values())
        orig_net = orig_long - orig_short
        betas = self._pair_btc_beta
        orig_beta_net = sum(float(v) * betas.get(p, 1.0) for p, v in scaled_swap_usd.items())

        prices: Dict[str, float] = {}
        min_usd_map: Dict[str, float] = {}
        step_usd_map: Dict[str, float] = {}
        step_qty_map: Dict[str, Decimal] = {}
        rules = getattr(self.okx, "trading_rules", {}) or {}
        for pair in set(longs) | set(shorts):
            px_dec = self._ref_swap_price(pair)
            if px_dec is None or px_dec <= s_decimal_0:
                continue
            px = float(px_dec)
            prices[pair] = px
            mu, su = self._pair_min_and_step_notional(pair, px)
            min_usd_map[pair] = mu
            step_usd_map[pair] = su
            rule = rules.get(pair)
            step_qty_map[pair] = (
                getattr(rule, "min_base_amount_increment", s_decimal_0)
                if rule is not None
                else s_decimal_0
            )

        def _floor_for(pair: str, sign_int: int) -> float:
            cur_qty = self._current_net_swap_qty(pair)
            already_open_same_side = (cur_qty > s_decimal_0 and sign_int > 0) or (cur_qty < s_decimal_0 and sign_int < 0)
            req = keep_rebal if already_open_same_side else min_rebal
            return max(min_usd_map.get(pair, 0.0), req)

        def _prune_and_redistribute(side_map: Dict[str, float], budget: float, sign_int: int) -> Dict[str, float]:
            cur = dict(side_map)
            if not cur or budget <= 0.0:
                return {}
            for _ in range(4):
                kept: Dict[str, float] = {}
                dropped = False
                for pair, usd in cur.items():
                    px = prices.get(pair)
                    if px is None or px <= 0.0:
                        dropped = True
                        continue
                    floor_usd = _floor_for(pair, sign_int)
                    if usd < floor_usd:
                        dropped = True
                        continue
                    kept[pair] = usd
                if not kept:
                    return {}
                if not dropped:
                    return kept
                # Proportionally scale survivors back to original side budget with single-leg cap
                cap = budget * 0.45 if len(kept) >= 3 else budget
                floors = {p: _floor_for(p, sign_int) for p in kept}
                eff_caps = {p: max(floors[p], cap) for p in kept}
                total_kept = sum(kept.values())
                if total_kept <= 0.0:
                    return {}
                scaled = {p: v * (budget / total_kept) for p, v in kept.items()}
                # Enforce caps iteratively, distributing excess to uncapped legs
                for _c in range(len(scaled)):
                    excess = 0.0
                    uncapped: List[str] = []
                    for p, v in scaled.items():
                        if v > eff_caps[p] + 1e-9:
                            excess += v - eff_caps[p]
                            scaled[p] = eff_caps[p]
                        else:
                            uncapped.append(p)
                    if excess <= 1e-9 or not uncapped:
                        break
                    uncap_sum = sum(scaled[p] for p in uncapped)
                    if uncap_sum <= 1e-9:
                        break
                    for p in uncapped:
                        scaled[p] += excess * (scaled[p] / uncap_sum)
                cur = scaled
            return cur

        alloc_longs = _prune_and_redistribute(longs, orig_long, 1)
        alloc_shorts = _prune_and_redistribute(shorts, orig_short, -1)

        q_usd: Dict[str, float] = {}
        q_qty_signed: Dict[str, Decimal] = {}
        for sign, side_map in ((1, alloc_longs), (-1, alloc_shorts)):
            for pair, usd in side_map.items():
                px = prices.get(pair)
                if px is None or px <= 0.0:
                    continue
                q_qty = self.okx.quantize_order_amount(pair, Decimal(str(usd / px)))
                if q_qty <= s_decimal_0:
                    continue
                signed_qty = q_qty if sign > 0 else -q_qty
                q_qty_signed[pair] = signed_qty
                q_usd[pair] = float(signed_qty) * px

        # Post-quantization greedy dollar + BTC-beta neutrality correction (up to 8 ±1-step moves in exact Decimal lots)
        use_beta = bool(betas)
        for _ in range(8):
            cur_net = sum(q_usd.values())
            err = cur_net - orig_net
            cur_beta_net = sum(v * betas.get(p, 1.0) for p, v in q_usd.items()) if use_beta else cur_net
            beta_err = cur_beta_net - orig_beta_net if use_beta else 0.0
            cur_obj = abs(err) + (0.5 * abs(beta_err) if use_beta else 0.0)
            if abs(err) <= 0.5 and (not use_beta or abs(beta_err) <= 1.0):
                break
            cur_gross = sum(abs(v) for v in q_usd.values())
            best_pair: Optional[str] = None
            best_new_val: float = 0.0
            best_new_qty: Decimal = s_decimal_0
            best_obj = cur_obj
            for pair, val in q_usd.items():
                step = step_usd_map.get(pair, 0.0)
                step_q = step_qty_map.get(pair, s_decimal_0)
                px = prices.get(pair, 0.0)
                if step <= 0.0 or step_q <= s_decimal_0 or px <= 0.0:
                    continue
                sign_int = 1 if val > 0.0 else -1
                floor_usd = _floor_for(pair, sign_int)
                cur_q = q_qty_signed[pair]
                b = betas.get(pair, 1.0) if use_beta else 1.0
                for direction in (-1, 1):
                    cand_qty = cur_q + (step_q * Decimal(direction))
                    cand_val = float(cand_qty) * px
                    # Do not flip sign or drop below floor
                    if (val > 0.0 and cand_val < floor_usd) or (val < 0.0 and cand_val > -floor_usd):
                        continue
                    new_gross = cur_gross - abs(val) + abs(cand_val)
                    if max_gross_usd > 0.0 and new_gross > max_gross_usd + 1e-6:
                        continue
                    new_err = (cur_net - val + cand_val) - orig_net
                    new_beta_err = (cur_beta_net - val * b + cand_val * b) - orig_beta_net if use_beta else 0.0
                    new_obj = abs(new_err) + (0.5 * abs(new_beta_err) if use_beta else 0.0)
                    if new_obj < best_obj - 1e-6:
                        best_obj = new_obj
                        best_pair = pair
                        best_new_val = cand_val
                        best_new_qty = cand_qty
            if best_pair is None:
                break
            q_usd[best_pair] = best_new_val
            q_qty_signed[best_pair] = best_new_qty

        self._last_allocated_swap_qty = q_qty_signed
        return q_usd

    def _compute_actual_gross_lev(self) -> float:
        """Compute actual exchange gross notional / equity for managed positions."""
        eq = self._last_equity_usd
        if eq <= 0.0:
            return 0.0
        gross_usd = 0.0
        for ex_pos in getattr(self.okx, "account_positions", {}).values():
            if ex_pos.amount == s_decimal_0 or not self.is_managed_pair(ex_pos.trading_pair):
                continue
            px = ex_pos.mark_price if getattr(ex_pos, "mark_price", s_decimal_0) > s_decimal_0 else self._ref_swap_price(ex_pos.trading_pair)
            if px is None or px <= s_decimal_0:
                continue
            gross_usd += abs(float(ex_pos.amount)) * float(px)
        for pair, qty in self.managed_spot_qty.items():
            if qty <= s_decimal_0:
                continue
            px = self._ref_spot_price(pair)
            if px is not None and px > s_decimal_0:
                gross_usd += float(qty) * float(px)
        return gross_usd / eq

    def _clamp_target_reduce_only(self, pair: str, tgt_qty: Decimal, cur_qty: Decimal) -> Decimal:
        """In pause mode, prevent target from increasing abs(pos) or flipping sign."""
        if cur_qty == s_decimal_0:
            return s_decimal_0
        if cur_qty > s_decimal_0:
            if tgt_qty <= s_decimal_0:
                return s_decimal_0
            return min(tgt_qty, cur_qty)
        # cur_qty < 0
        if tgt_qty >= s_decimal_0:
            return s_decimal_0
        return max(tgt_qty, cur_qty)

    def _record_hourly_attribution_and_equity(self, now_s: float, equity_usd: float) -> bool:
        """Persist hourly EquitySnapshot, SleeveAttribution, and update causal ERC state."""
        if equity_usd <= 0.0:
            return False
        utc_hour = int(now_s // 3600.0)
        if self._attr_last_hour is not None and utc_hour <= self._attr_last_hour:
            return False

        # Current mark prices for all pairs in previous or current books
        pairs_needed = set(self._attr_prev_prices.keys()) | set(self._last_targets_swap.keys())
        for mp in self._last_sleeve_swap_usd.values():
            pairs_needed.update(mp.keys())
        cur_prices: Dict[str, float] = {}
        for pair in pairs_needed:
            px = self._ref_swap_price(pair)
            if px is not None and px > s_decimal_0:
                cur_prices[pair] = float(px)

        spot_pairs_needed = set(self._attr_prev_spot_prices.keys()) | set(self._last_targets_spot.keys())
        cur_spot_prices: Dict[str, float] = {}
        for pair in spot_pairs_needed:
            px = self._ref_spot_price(pair)
            if px is not None and px > s_decimal_0:
                cur_spot_prices[pair] = float(px)

        prev_eq = self._attr_prev_equity if self._attr_prev_equity > 0.0 else equity_usd
        sleeve_exposures: Dict[str, Dict[str, float]] = {}
        sleeve_returns_for_erc: Dict[str, float] = {}

        if self._attr_last_hour is not None:
            erc_shadow_pnl = 0.0
            erc_shadow_gross = 0.0
            erc_shadow_net = 0.0
            for sleeve in ATTR_SLEEVES:
                prev_book = self._attr_prev_swap_usd.get(sleeve) or {}
                pnl_usd = 0.0
                for pair, notional in prev_book.items():
                    p0 = self._attr_prev_prices.get(pair)
                    p1 = cur_prices.get(pair)
                    if p0 and p1 and p0 > 0.0:
                        pnl_usd += notional * ((p1 / p0) - 1.0)
                if sleeve == "carry":
                    for pair, spot_notional in self._attr_prev_spot_usd.items():
                        s0 = self._attr_prev_spot_prices.get(pair)
                        s1 = cur_spot_prices.get(pair)
                        if s0 and s1 and s0 > 0.0:
                            pnl_usd += spot_notional * ((s1 / s0) - 1.0)

                cur_book = self._last_sleeve_swap_usd.get(sleeve) or {}
                gross_u = sum(abs(v) for v in cur_book.values())
                net_u = sum(cur_book.values())
                if sleeve == "carry":
                    gross_u += sum(abs(v) for v in self._last_targets_spot.values())
                    net_u += sum(self._last_targets_spot.values())

                h_ret = pnl_usd / prev_eq if prev_eq > 0.0 else 0.0
                cum = self._attr_cum_pnl.get(sleeve, 0.0) + pnl_usd
                self._attr_cum_pnl[sleeve] = cum
                sleeve_exposures[sleeve] = {"gross_usd": round(gross_u, 2), "net_usd": round(net_u, 2)}
                if sleeve in ERC_SLEEVES:
                    sleeve_returns_for_erc[sleeve] = h_ret
                    mult = float(self._attr_prev_erc_mults.get(sleeve, 1.0))
                    erc_shadow_pnl += pnl_usd * mult
                    erc_shadow_gross += gross_u * mult
                    erc_shadow_net += net_u * mult

                if self.ledger is not None and hasattr(self.ledger, "record_sleeve_attribution"):
                    try:
                        self.ledger.record_sleeve_attribution(
                            hour_ts_s=utc_hour * 3600,
                            sleeve=sleeve,
                            gross_usd=gross_u,
                            net_usd=net_u,
                            hourly_pnl_usd=pnl_usd,
                            hourly_ret=h_ret,
                            cum_pnl_usd=cum,
                        )
                    except Exception:
                        logger.debug("Failed to record sleeve attribution for %s", sleeve, exc_info=True)

            if self.cfg.erc_shadow_enabled or self.cfg.erc_enabled:
                new_mults = self.erc_controller.record_hourly_returns(utc_hour, sleeve_returns_for_erc)
                self._attr_prev_erc_mults = dict(new_mults)
                sh_cum = self._attr_cum_pnl.get("erc_shadow", 0.0) + erc_shadow_pnl
                self._attr_cum_pnl["erc_shadow"] = sh_cum
                sh_ret = erc_shadow_pnl / prev_eq if prev_eq > 0.0 else 0.0
                if self.ledger is not None and hasattr(self.ledger, "record_sleeve_attribution"):
                    try:
                        self.ledger.record_sleeve_attribution(
                            hour_ts_s=utc_hour * 3600,
                            sleeve="erc_shadow",
                            gross_usd=erc_shadow_gross,
                            net_usd=erc_shadow_net,
                            hourly_pnl_usd=erc_shadow_pnl,
                            hourly_ret=sh_ret,
                            cum_pnl_usd=sh_cum,
                        )
                    except Exception:
                        logger.debug("Failed to record erc_shadow attribution", exc_info=True)
        else:
            for sleeve in ATTR_SLEEVES:
                cur_book = self._last_sleeve_swap_usd.get(sleeve) or {}
                gross_u = sum(abs(v) for v in cur_book.values())
                net_u = sum(cur_book.values())
                if sleeve == "carry":
                    gross_u += sum(abs(v) for v in self._last_targets_spot.values())
                    net_u += sum(self._last_targets_spot.values())
                sleeve_exposures[sleeve] = {"gross_usd": round(gross_u, 2), "net_usd": round(net_u, 2)}

        if self.ledger is not None and hasattr(self.ledger, "record_equity_snapshot"):
            avail = float(self.okx.get_available_balance("USDT")) if hasattr(self.okx, "get_available_balance") else 0.0
            upnl = sum(float(p.unrealized_pnl) for p in self.okx.account_positions.values() if p.amount != s_decimal_0)
            try:
                self.ledger.record_equity_snapshot(
                    hour_ts_s=utc_hour * 3600,
                    equity_usd=equity_usd,
                    available_usdt=avail,
                    gross_lev=self._last_eff_gross_lev,
                    raw_gross_lev=self._last_raw_gross_lev,
                    vol_scale=self.vol_target.last_scale,
                    unrealized_pnl_usd=upnl,
                    sleeve_exposures=sleeve_exposures,
                    erc_multipliers=self.erc_controller.multipliers,
                    timestamp_s=now_s,
                )
            except Exception:
                logger.debug("Failed to record equity snapshot", exc_info=True)

        # Roll baseline forward for next hour
        self._attr_last_hour = utc_hour
        self._attr_prev_swap_usd = {k: dict(v) for k, v in self._last_sleeve_swap_usd.items()}
        self._attr_prev_spot_usd = dict(self._last_targets_spot)
        self._attr_prev_prices = cur_prices
        self._attr_prev_spot_prices = cur_spot_prices
        self._attr_prev_equity = equity_usd
        return True

    async def on_tick(self, now: float) -> None:
        self.virtual_pm.on_tick(now)
        dirty = self.virtual_pm.consume_dirty()

        if not self.paused and await asyncio.to_thread(self.update_overlays, now):
            dirty = True

        equity = self.okx.get_total_equity_usd()
        if equity > s_decimal_0 and self.vol_target.record_hourly_equity(now, float(equity)):
            dirty = True

        await self._step_pending_orders(now)

        # Reconcile deltas immediately on virtual book change, else every 5s
        if dirty or (now - self._last_reconcile_ts) >= 5.0:
            self._last_reconcile_ts = now
            # Detect catastrophe stop triggers / unexpected exchange liquidations BEFORE reconciling deltas
            if await self._detect_catastrophe_triggers(now):
                dirty = True
            overlays_configured = (
                self.cfg.total_xsec_weight > 0.0
                or self.cfg.tsmom_lo_weight > 0.0
                or self.carry_active
            )
            awaiting_wide_ready = (not self.paused) and overlays_configured and not self.wide_feed.ready
            if awaiting_wide_ready and not self.virtual_pm.urgent_pairs:
                if not self._overlay_debounce_logged:
                    logger.info("V3.1 deferring portfolio rebalance until wide_feed is ready (preventing startup churn)")
                    self._overlay_debounce_logged = True
                await self._sync_catastrophe_stops()
                if dirty:
                    await asyncio.to_thread(self.save_state)
                return
            self._overlay_debounce_logged = False
            target_swap, target_spot = self.compute_scaled_targets(now, equity)
            if self.paused:
                target_swap = {
                    p: self._clamp_target_reduce_only(p, target_swap.get(p, s_decimal_0), self._current_net_swap_qty(p))
                    for p in (set(target_swap.keys()) | {
                        pos.trading_pair for pos in self.okx.account_positions.values()
                        if pos.amount != s_decimal_0 and self.is_managed_pair(pos.trading_pair)
                    })
                }
                target_spot = {
                    p: min(target_spot.get(p, s_decimal_0), self.managed_spot_qty.get(p, s_decimal_0))
                    for p in self.managed_spot_qty.keys()
                }
            await self._reconcile_swap_deltas(now, target_swap)
            if self.carry_active or self.managed_spot_qty:
                await self._reconcile_spot_deltas(now, target_spot)
            await self._sync_catastrophe_stops()
            if equity > s_decimal_0 and self._record_hourly_attribution_and_equity(now, float(equity)):
                dirty = True
            if dirty:
                await asyncio.to_thread(self.save_state)

    def _handle_catastrophe_stop_triggered(self, pair: str, now_s: float, reason: str) -> None:
        """Clear virtual books for a catastrophe-stopped pair and put it in cooldown to prevent immediate re-entry."""
        for (_, bk), vp in list(self.virtual_pm.books.items()):
            if vp.trading_pair == pair:
                self.virtual_pm.stop_position(pair, bk, close_type=CloseType.STOP_LOSS, now=now_s)
        self.virtual_pm.urgent_pairs.discard(pair)
        self._catastrophe_cooldown_until[pair] = now_s + self.CATASTROPHE_COOLDOWN_S
        self.disaster_algos.pop(pair, None)
        self._disaster_sides.pop(pair, None)
        self._prev_open_swap_pairs.discard(pair)
        logger.critical(
            "V3.1 catastrophe stop / unexpected liquidation detected for %s (%s); "
            "cleared virtual books and blocking re-entry for %.0fs",
            pair,
            reason,
            self.CATASTROPHE_COOLDOWN_S,
        )
        if self.alerts is not None:
            self.alerts.notify(
                "CRITICAL",
                f"Catastrophe stop triggered: {pair}",
                f"Reason: {reason}\nVirtual books cleared; re-entry blocked for {int(self.CATASTROPHE_COOLDOWN_S // 60)}m.",
                dedup_key=f"v31_catastrophe_{pair}",
                cooldown_s=300.0,
            )

    async def _detect_catastrophe_triggers(self, now_s: float) -> bool:
        """Detect managed positions that vanished to 0 without an intentional router flat-close."""
        # Prune expired intentional-close markers
        self._intentional_flat_pairs = {p: exp for p, exp in self._intentional_flat_pairs.items() if exp > now_s}
        open_pairs = {
            p.trading_pair for p in self.okx.account_positions.values()
            if p.amount != s_decimal_0 and self.is_managed_pair(p.trading_pair)
        }
        triggered_any = False
        vanished = [
            p for p in list(self._prev_open_swap_pairs)
            if p not in open_pairs
            and p in self.disaster_algos
            and p not in self._intentional_flat_pairs
            and p not in self.pending_swap_orders
        ]
        for pair in vanished:
            aid, trig_px = self.disaster_algos[pair]
            reason = f"position vanished while guarded by disaster stop {aid} (trig={trig_px})"
            if hasattr(self.okx, "fetch_algo_history"):
                try:
                    hist = await self.okx.fetch_algo_history(pair, state="effective", limit=5)
                    for row in hist:
                        if row.get("algo_id") == aid or (aid.startswith("external:") and row.get("algo_id") == aid.split(":", 1)[1]):
                            reason = f"exchange disaster algo {aid} triggered effective at {row.get('actual_px') or trig_px}"
                            break
                except Exception:
                    pass
            self._handle_catastrophe_stop_triggered(pair, now_s, reason)
            triggered_any = True
        self._prev_open_swap_pairs = open_pairs
        return triggered_any

    async def emergency_flatten(self, reason: str = "") -> Dict[str, Any]:
        """Cancel all pending orders, market-close all managed SWAPs and managed Carry SPOT legs."""
        self.paused = True
        now_s = time.time()
        errors: List[str] = []
        cancelled = await self.cancel_all_pending_orders()
        closed_swaps: List[str] = []
        closed_spots: List[str] = []
        failed_swap_pairs: Set[str] = set()

        for ex_pos in list(self.okx.account_positions.values()):
            pair = ex_pos.trading_pair
            if ex_pos.amount == s_decimal_0 or not self.is_managed_pair(pair):
                continue
            q_amt = self.okx.quantize_order_amount(pair, abs(ex_pos.amount))
            if q_amt <= s_decimal_0:
                continue
            side = TradeType.SELL if ex_pos.amount > s_decimal_0 else TradeType.BUY
            try:
                await self.okx.place_order(
                    trading_pair=pair,
                    side=side,
                    order_type=OrderType.MARKET,
                    amount=q_amt,
                    position_action=PositionAction.CLOSE,
                    leverage=max(1, int(ex_pos.leverage or self.cfg.overlay_leverage)),
                    reduce_only=True,
                )
                self._intentional_flat_pairs[pair] = now_s + 120.0
                closed_swaps.append(f"{pair}:{side.name}:{q_amt}")
            except Exception as exc:
                failed_swap_pairs.add(pair)
                msg = f"swap {pair}: {exc}"
                errors.append(msg)
                logger.error("Emergency flatten failed for %s (keeping catastrophe stop intact)", msg)

        for pair, cur_managed in list(self.managed_spot_qty.items()):
            if cur_managed <= s_decimal_0:
                continue
            base_ccy = pair.split("-", 1)[0]
            avail_bal = self.okx.get_available_balance(base_ccy)
            sell_cap = min(cur_managed, avail_bal)
            q_amt = self.okx.quantize_spot_amount(pair, sell_cap)
            if q_amt <= s_decimal_0:
                continue
            try:
                await self.okx.place_spot_order(
                    trading_pair=pair,
                    side=TradeType.SELL,
                    order_type=OrderType.MARKET,
                    amount=q_amt,
                    td_mode="cash",
                )
                closed_spots.append(f"{pair}:SELL:{q_amt}")
                self.managed_spot_qty.pop(pair, None)
            except Exception as exc:
                msg = f"spot {pair}: {exc}"
                errors.append(msg)
                logger.error("Emergency flatten spot failed for %s", msg)

        # Preserve virtual books & catastrophe stops for any pair whose market close failed!
        for key in list(self.virtual_pm.books.keys()):
            if key[0] not in failed_swap_pairs:
                self.virtual_pm.books.pop(key, None)
        self.xsec_engine._avg_weights.clear()
        self.xsec_struct_engine.clear_weights()
        self.xsec_perp_carry_engine.clear_weights()
        self.xsec_crowd_engine.clear_weights()
        self.tsmom_engine._cur_w.clear()

        to_cancel = [
            (p, aid)
            for p, (aid, _) in self.disaster_algos.items()
            if not aid.startswith("external:") and p not in failed_swap_pairs
        ]
        cancelled_aids: Optional[set[str]] = None
        if to_cancel:
            try:
                res = await self.okx.cancel_algo_orders(to_cancel)
                if isinstance(res, set):
                    cancelled_aids = res
            except Exception as exc:
                errors.append(f"algos: {exc}")
                cancelled_aids = set()
        for p, (aid, _) in list(self.disaster_algos.items()):
            if p in failed_swap_pairs:
                continue
            if not aid.startswith("external:") and cancelled_aids is not None and aid not in cancelled_aids:
                continue
            self.disaster_algos.pop(p, None)
            self._disaster_sides.pop(p, None)
        self._last_targets_swap.clear()
        self._last_targets_spot.clear()
        self._last_sleeve_swap_usd.clear()
        self.save_state()
        logger.warning(
            "Emergency flatten executed (reason=%r): cancelled=%d swaps=%d spots=%d failed_swaps=%d errors=%d",
            reason, cancelled, len(closed_swaps), len(closed_spots), len(failed_swap_pairs), len(errors),
        )
        return {
            "cancelled_orders": cancelled,
            "closed_swaps": closed_swaps,
            "closed_spots": closed_spots,
            "failed_swaps": sorted(failed_swap_pairs),
            "errors": errors,
        }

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
        try:
            ok, msg = await self.okx.set_leverage(pair, self.cfg.overlay_leverage)
        except Exception as exc:
            logger.warning("V3.1 set_leverage(%s, %dx) raised: %s", pair, self.cfg.overlay_leverage, exc)
            return False
        if ok:
            self._leverage_ready.add(pair)
            return True
        logger.warning("V3.1 set_leverage(%s, %dx) failed: %s", pair, self.cfg.overlay_leverage, msg)
        return False

    def _record_order_tca(self, pno: PendingNetOrder, now: float) -> None:
        if self.ledger is None or not hasattr(self.ledger, "record_execution_tca"):
            return
        ord_ = pno.order
        sig_mid = float(pno.signal_mid_price) if (pno.signal_mid_price is not None and pno.signal_mid_price > s_decimal_0) else 0.0
        filled_qty = float(ord_.executed_amount_base or s_decimal_0)
        req_qty = float(ord_.amount or s_decimal_0)
        avg_fill: Optional[float] = None
        if filled_qty > 0.0:
            ex_q = float(ord_.executed_amount_quote or s_decimal_0)
            if ex_q > 0.0:
                avg_fill = ex_q / filled_qty
            elif ord_.price is not None and ord_.price > s_decimal_0:
                avg_fill = float(ord_.price)
        slip_bps: Optional[float] = None
        if avg_fill is not None and sig_mid > 0.0:
            if ord_.trade_type == TradeType.BUY:
                slip_bps = (avg_fill - sig_mid) / sig_mid * 10000.0
            else:
                slip_bps = (sig_mid - avg_fill) / sig_mid * 10000.0
        notional_usd = (filled_qty * avg_fill) if (filled_qty > 0.0 and avg_fill is not None) else 0.0
        intended = (pno.intended_order_type or ord_.order_type).name
        maker_filled = 1 if (ord_.order_type == OrderType.LIMIT_MAKER and filled_qty > 0.0) else 0
        latency_ms = max(0.0, (now - pno.placed_at) * 1000.0)
        try:
            self.ledger.record_execution_tca(
                client_order_id=ord_.client_order_id,
                trading_pair=pno.trading_pair,
                is_spot=1 if pno.is_spot else 0,
                side=ord_.trade_type.name,
                intended_order_type=intended,
                final_order_type=ord_.order_type.name,
                signal_mid_price=sig_mid,
                order_price=float(ord_.price) if (ord_.price is not None and ord_.price > s_decimal_0) else None,
                avg_fill_price=avg_fill,
                requested_qty=req_qty,
                filled_qty=filled_qty,
                notional_usd=notional_usd,
                fee_usd=float(
                    (
                        getattr(ord_, "cumulative_fee_paid_quote", None)
                        if getattr(ord_, "cumulative_fee_paid_quote", None) not in (None, 0, Decimal("0"))
                        else getattr(ord_, "total_fees_quote", 0.0)
                    )
                    or 0.0
                ),
                slippage_bps=slip_bps,
                maker_filled=maker_filled,
                maker_timed_out=1 if pno.maker_timed_out else 0,
                latency_ms=latency_ms,
                timestamp_s=now,
            )
        except Exception:
            logger.debug("Failed to record execution TCA for %s", ord_.client_order_id, exc_info=True)

    async def _step_pending_orders(self, now: float) -> None:
        reprice_s = int(getattr(self.cfg, "maker_reprice_s", 0) or 0)
        for is_spot, book in ((False, self.pending_swap_orders), (True, self.pending_spot_orders)):
            for pair, pno in list(book.items()):
                ord_ = pno.order
                if ord_.is_done:
                    self._record_order_tca(pno, now)
                    if not is_spot:
                        if ord_.executed_amount_base > s_decimal_0:
                            self._maker_fail_streak.pop(pair, None)
                            # Brief hold so OKX positions WS catches up to orders WS before next reconcile.
                            self._post_fill_hold_until[pair] = (
                                now + self.POST_FILL_SYNC_HOLD_S,
                                ord_.updated_at or now,
                            )
                        elif ord_.order_type == OrderType.LIMIT_MAKER and not pno.cancelled_for_reprice:
                            self._maker_fail_streak[pair] = self._maker_fail_streak.get(pair, 0) + 1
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
                # Resolve async cancel acceptance via REST fallback if WS hasn't pushed final state yet.
                if ord_.state == OrderState.PENDING_CANCEL:
                    if (now - (ord_.updated_at or pno.placed_at)) >= 1.5 and hasattr(self.okx, "refresh_order_status"):
                        try:
                            await self.okx.refresh_order_status(ord_)
                        except Exception as exc:
                            logger.debug("V3.1 refresh PENDING_CANCEL %s failed: %s", pair, exc)
                    continue
                # Hard STOP_LOSS (urgent_pairs) must immediately cancel any resting non-MARKET order!
                if not is_spot and pair in self.virtual_pm.urgent_pairs and ord_.order_type != OrderType.MARKET:
                    try:
                        await self.okx.cancel_order(pair, ord_.client_order_id)
                    except Exception as exc:
                        logger.warning("V3.1 urgent cancel Maker %s failed: %s", pair, exc)
                    continue
                if ord_.order_type != OrderType.LIMIT_MAKER:
                    continue
                age_s = now - pno.placed_at
                # Single passive reprice when BBO has moved away before hard timeout (Core 11 + Wide 23)
                if (
                    not is_spot
                    and reprice_s > 0
                    and (pno.timeout_s == 0 or reprice_s < pno.timeout_s)
                    and not pno.repriced
                    and age_s >= reprice_s
                    and age_s < (pno.timeout_s or 999999)
                ):
                    bid = self.market_data.get_price_by_type(C.EXCHANGE_NAME, pair, PriceType.BestBid)
                    ask = self.market_data.get_price_by_type(C.EXCHANGE_NAME, pair, PriceType.BestAsk)
                    if (not bid.is_finite() or bid <= s_decimal_0 or not ask.is_finite() or ask <= s_decimal_0):
                        tk = self.wide_feed.swap_tickers.get(pair)
                        if tk is not None:
                            bid = tk.best_bid
                            ask = tk.best_ask
                    moved_away = False
                    if ord_.price is not None and bid.is_finite() and ask.is_finite() and s_decimal_0 < bid < ask:
                        moved_away = (bid > ord_.price) if ord_.trade_type == TradeType.BUY else (ask < ord_.price)
                    if moved_away:
                        pno.repriced = True
                        pno.cancelled_for_reprice = True
                        try:
                            await self.okx.cancel_order(pair, ord_.client_order_id)
                        except Exception as exc:
                            pno.cancelled_for_reprice = False
                            logger.warning("V3.1 reprice-cancel Maker %s failed: %s", pair, exc)
                        continue
                if pno.timeout_s > 0 and age_s >= pno.timeout_s:
                    pno.maker_timed_out = True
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
        refreshed_wide_tickers = False
        for pair in sorted(all_pairs):
            if pair in self.pending_swap_orders:
                continue
            is_urgent = pair in self.virtual_pm.urgent_pairs
            # Prevent same-tick duplicate orders when orders WS arrives before positions WS
            hold = self._post_fill_hold_until.get(pair)
            if hold is not None:
                hold_until, fill_ts = hold
                ws_pos_ts = getattr(self.okx, "_ws_pos_update_ts", {}).get(pair, 0.0)
                if ws_pos_ts >= fill_ts or now >= hold_until:
                    self._post_fill_hold_until.pop(pair, None)
                elif not is_urgent:
                    continue
            cur_qty = self._current_net_swap_qty(pair)
            tgt_qty = targets.get(pair, s_decimal_0)
            if tgt_qty != s_decimal_0 and self.okx.quantize_order_amount(pair, abs(tgt_qty)) <= s_decimal_0:
                tgt_qty = s_decimal_0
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

            side = TradeType.BUY if delta > s_decimal_0 else TradeType.SELL
            reduce_only = (cur_qty > s_decimal_0 and side == TradeType.SELL and q_amt <= abs(cur_qty)) or (
                cur_qty < s_decimal_0 and side == TradeType.BUY and q_amt <= abs(cur_qty)
            )
            # Never block closing, reducing, or urgent STOP_LOSS orders on set_leverage
            if not (closing_flat or reduce_only or is_urgent):
                if not await self._ensure_pair_leverage(pair):
                    continue
            maker_streak = self._maker_fail_streak.get(pair, 0)
            use_maker = (not is_urgent) and (self.cfg.maker_timeout_s > 0) and (maker_streak < 2)
            order_type = OrderType.MARKET
            order_px: Optional[Decimal] = None

            if use_maker:
                bid = self.market_data.get_price_by_type(C.EXCHANGE_NAME, pair, PriceType.BestBid)
                ask = self.market_data.get_price_by_type(C.EXCHANGE_NAME, pair, PriceType.BestAsk)
                if (not bid.is_finite() or bid <= s_decimal_0) or (not ask.is_finite() or ask <= s_decimal_0):
                    last_tk_ts = float(getattr(self.wide_feed, "last_refresh_ts", 0.0) or 0.0)
                    if (
                        not refreshed_wide_tickers
                        and (maker_streak >= 1 or (now - last_tk_ts) > 15.0)
                        and hasattr(self.okx, "fetch_swap_tickers_all")
                    ):
                        try:
                            fresh = await self.okx.fetch_swap_tickers_all()
                            if isinstance(fresh, dict) and fresh:
                                self.wide_feed.swap_tickers = fresh
                                self.wide_feed.last_refresh_ts = now
                        except Exception as exc:
                            logger.debug("V3.1 fresh ticker lookup before Maker %s failed: %s", pair, exc)
                        refreshed_wide_tickers = True
                tk = self.wide_feed.swap_tickers.get(pair)
                if (not bid.is_finite() or bid <= s_decimal_0) and tk is not None:
                    bid = tk.best_bid
                if (not ask.is_finite() or ask <= s_decimal_0) and tk is not None:
                    ask = tk.best_ask
                if bid.is_finite() and ask.is_finite() and s_decimal_0 < bid < ask:
                    raw_px = bid if side == TradeType.BUY else ask
                    # Passive 1-tick BBO improvement when spread is wide enough (>= maker_improve_spread_bps)
                    improve_bps = float(getattr(self.cfg, "maker_improve_spread_bps", 0.0) or 0.0)
                    mid_px = (bid + ask) / Decimal("2")
                    spread_bps = float((ask - bid) / mid_px * Decimal("10000")) if mid_px > s_decimal_0 else 0.0
                    if improve_bps > 0.0 and spread_bps >= improve_bps:
                        rule = getattr(self.okx, "trading_rules", {}).get(pair)
                        tick = getattr(rule, "min_price_increment", s_decimal_0) if rule is not None else s_decimal_0
                        if tick > s_decimal_0 and (ask - bid) >= (tick * Decimal("2")):
                            raw_px = (bid + tick) if side == TradeType.BUY else (ask - tick)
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
                if closing_flat:
                    self._intentional_flat_pairs[pair] = now + 120.0
                if order_type == OrderType.MARKET:
                    self._maker_fail_streak.pop(pair, None)
                self.pending_swap_orders[pair] = PendingNetOrder(
                    order=ord_,
                    placed_at=now,
                    is_spot=False,
                    trading_pair=pair,
                    target_qty_signed=tgt_qty,
                    timeout_s=self.cfg.maker_timeout_s if order_type == OrderType.LIMIT_MAKER else 0,
                    signal_mid_price=px,
                    intended_order_type=order_type,
                )
                signed_usd = float(q_amt * px) * (1.0 if side == TradeType.BUY else -1.0)
                mode_ch = "M" if order_type == OrderType.LIMIT_MAKER else "T"
                short_p = pair.replace("-USDT", "") if pair.endswith("-USDT") else pair
                placed_summary.append(f"{short_p} {signed_usd:+.0f}$({mode_ch})")
            except Exception as exc:
                if order_type == OrderType.LIMIT_MAKER:
                    self._maker_fail_streak[pair] = self._maker_fail_streak.get(pair, 0) + 1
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
        refreshed_wide_tickers = False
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
                    signal_mid_price=px,
                    intended_order_type=OrderType.MARKET,
                )
            except Exception as exc:
                logger.warning("V3.1 SPOT order %s %s qty=%s failed: %s", pair, side.name, q_amt, exc)

    async def _adopt_existing_disaster_stops(
        self,
        open_map: Dict[str, Any],
        *,
        force_reconcile: bool = False,
    ) -> None:
        """Adopt live full-position TP/SL stops on OKX and prune stale/wrong-side nabot-owned stops."""
        try:
            pending = await self.okx.fetch_pending_disaster_stops(include_all_close_fraction=True)
        except Exception as exc:
            logger.debug("V3.1 fetch pending disaster stops failed: %s", exc)
            return

        stale_nabot: List[Tuple[str, str]] = []
        live_valid_pairs: Set[str] = set()
        adopted = 0
        for row in pending:
            pair = str(row.get("trading_pair") or "")
            aid = str(row.get("algo_id") or "")
            trig = Decimal(str(row.get("trigger_price") or "0"))
            is_nabot = bool(row.get("is_nabot", True))
            row_side = str(row.get("side") or "").lower()
            if not pair or not aid:
                continue
            if pair in open_map:
                ex_pos = open_map[pair]
                cur_sign = 1 if ex_pos.amount > s_decimal_0 else -1
                expected_close_side = "sell" if cur_sign > 0 else "buy"
                side_matches = (not row_side) or (row_side == expected_close_side)
                if side_matches:
                    live_valid_pairs.add(pair)
                    if pair not in self.disaster_algos:
                        stored_id = aid if is_nabot else f"external:{aid}"
                        self.disaster_algos[pair] = (stored_id, trig)
                        self._disaster_sides[pair] = cur_sign
                        adopted += 1
                elif is_nabot:
                    stale_nabot.append((pair, aid))
            elif is_nabot:
                stale_nabot.append((pair, aid))

        if force_reconcile:
            for pair, (aid, _) in list(self.disaster_algos.items()):
                if pair in open_map and pair not in live_valid_pairs:
                    logger.warning(
                        "V3.1 disaster stop missing on OKX for %s (stale algo_id=%s); scheduling re-placement",
                        pair, aid,
                    )
                    self.disaster_algos.pop(pair, None)
                    self._disaster_sides.pop(pair, None)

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
        self._last_disaster_audit_ts = time.time()

    async def _sync_catastrophe_stops(self) -> None:
        """Maintain exchange-side ``closeFraction=1`` catastrophe stops on open net SWAP positions."""
        open_map = {
            p.trading_pair: p for p in self.okx.account_positions.values()
            if p.amount != s_decimal_0 and self.is_managed_pair(p.trading_pair)
        }
        now_s = time.time()
        if not self._disaster_synced:
            await self._adopt_existing_disaster_stops(open_map)
        elif (now_s - self._last_disaster_audit_ts) >= self.DISASTER_AUDIT_INTERVAL_S:
            await self._adopt_existing_disaster_stops(open_map, force_reconcile=True)

        def _desired_stop_px(pair_: str, ex_pos_: Any) -> Decimal:
            lev_ = max(1, int(ex_pos_.leverage) if ex_pos_.leverage >= 1 else self.cfg.overlay_leverage)
            dist_ = Decimal(str(self.cfg.catastrophe_stop_pct))
            if lev_ > 1:
                max_safe_ = max(Decimal("0.01"), Decimal("0.80") * (Decimal("1") / Decimal(lev_) - Decimal("0.005")))
                dist_ = min(dist_, max_safe_)
            is_long_ = ex_pos_.amount > s_decimal_0
            raw_px_ = ex_pos_.entry_price * (Decimal("1") - dist_) if is_long_ else ex_pos_.entry_price * (Decimal("1") + dist_)
            return self.okx.quantize_order_price(pair_, raw_px_)

        # Clean closed pairs, side-flipped pairs, and stale-anchor (>3% entry drift) nabot stops
        to_cancel: List[Tuple[str, str]] = []
        removed_pairs: List[Tuple[str, str]] = []
        for pair, (aid, old_trig) in list(self.disaster_algos.items()):
            if pair not in open_map:
                removed_pairs.append((pair, aid))
                if not aid.startswith("external:"):
                    to_cancel.append((pair, aid))
            else:
                ex_pos = open_map[pair]
                cur_sign = 1 if ex_pos.amount > s_decimal_0 else -1
                prev_sign = self._disaster_sides.get(pair)
                if prev_sign is not None and prev_sign != cur_sign:
                    logger.info(
                        "V3.1 position side flipped for %s (%s -> %s); replacing catastrophe stop",
                        pair,
                        "LONG" if prev_sign > 0 else "SHORT",
                        "LONG" if cur_sign > 0 else "SHORT",
                    )
                    removed_pairs.append((pair, aid))
                    if not aid.startswith("external:"):
                        to_cancel.append((pair, aid))
                elif not aid.startswith("external:") and ex_pos.entry_price > s_decimal_0 and old_trig > s_decimal_0:
                    want_trig = _desired_stop_px(pair, ex_pos)
                    if want_trig > s_decimal_0 and abs(want_trig - old_trig) / old_trig > self.DISASTER_REANCHOR_DRIFT_PCT:
                        logger.info(
                            "V3.1 re-anchoring catastrophe stop for %s (%s -> %s after entry_price shift to %s)",
                            pair, old_trig, want_trig, ex_pos.entry_price,
                        )
                        removed_pairs.append((pair, aid))
                        to_cancel.append((pair, aid))
        confirmed_cancelled: Optional[set[str]] = None
        if to_cancel:
            try:
                res = await self.okx.cancel_algo_orders(to_cancel)
                if isinstance(res, set):
                    confirmed_cancelled = res
            except Exception as exc:
                logger.warning("V3.1 cancel stale catastrophe stops failed (keeping local tracking): %s", exc)
                confirmed_cancelled = set()
        for pair, aid in removed_pairs:
            if not aid.startswith("external:") and confirmed_cancelled is not None and aid not in confirmed_cancelled:
                # Only pop if exchange position is already flat; otherwise keep tracking so next tick retries cancel.
                if pair in open_map:
                    continue
            self.disaster_algos.pop(pair, None)
            self._disaster_sides.pop(pair, None)

        # Ensure every open pair has a bounded catastrophe stop
        for pair, ex_pos in open_map.items():
            if pair in self.disaster_algos or ex_pos.entry_price <= s_decimal_0:
                continue
            if now_s < self._disaster_retry_after.get(pair, 0.0):
                continue
            is_long = ex_pos.amount > s_decimal_0
            trig_px = _desired_stop_px(pair, ex_pos)
            if trig_px <= s_decimal_0:
                continue
            # Validate mark/ref price hasn't already breached the catastrophe threshold (avoid infinite OKX rejection loop)
            mark_px = ex_pos.mark_price if getattr(ex_pos, "mark_price", s_decimal_0) > s_decimal_0 else self._ref_swap_price(pair)
            if mark_px is not None and mark_px > s_decimal_0:
                breached = (is_long and mark_px <= trig_px) or ((not is_long) and mark_px >= trig_px)
                if breached:
                    logger.critical(
                        "V3.1 mark price %s already breached catastrophe stop %s for %s; triggering urgent market close",
                        mark_px, trig_px, pair,
                    )
                    self._handle_catastrophe_stop_triggered(
                        pair, now_s, f"mark_price {mark_px} breached catastrophe trigger {trig_px}"
                    )
                    self.virtual_pm.urgent_pairs.add(pair)
                    self._disaster_retry_after[pair] = now_s + 30.0
                    continue
            try:
                aid = await self.okx.place_disaster_stop(
                    trading_pair=pair,
                    position_side=TradeType.BUY if is_long else TradeType.SELL,
                    trigger_price=trig_px,
                )
                self.disaster_algos[pair] = (aid, trig_px)
                self._disaster_sides[pair] = 1 if is_long else -1
                self._disaster_retry_after.pop(pair, None)
                logger.info(
                    "V3.1 placed catastrophe stop for %s side=%s trigger=%s algo_id=%s",
                    pair, "LONG" if is_long else "SHORT", trig_px, aid,
                )
            except Exception as exc:
                err_txt = str(exc)
                if "only place 1 TP/SL" in err_txt:
                    await self._adopt_existing_disaster_stops(open_map, force_reconcile=True)
                    if pair not in self.disaster_algos:
                        # Do NOT mask permanently with a fake sentinel; retry adoption/placement after 60s and alert.
                        self._disaster_retry_after[pair] = now_s + 60.0
                        logger.warning(
                            "V3.1 OKX reported existing TP/SL for %s but adoption found none; will retry in 60s",
                            pair,
                        )
                    else:
                        logger.info("V3.1 adopted existing full-position TP/SL guard for %s", pair)
                else:
                    self._disaster_retry_after[pair] = now_s + 30.0
                    logger.warning("V3.1 catastrophe stop failed for %s (retry in 30s): %s", pair, exc)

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
            "paused": self.paused,
            "erc": {
                "enabled": self.cfg.erc_enabled,
                "shadow_enabled": self.cfg.erc_shadow_enabled,
                "multipliers": {k: round(v, 3) for k, v in self.erc_controller.multipliers.items()},
                "downside_vols": {
                    k: (round(v, 4) if v is not None else None)
                    for k, v in self.erc_controller.downside_vols.items()
                },
            },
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
                "actual_gross_lev": round(self._compute_actual_gross_lev(), 3),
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
            f"  VolTarget={vt['target_vol']:.2f} est={vt['est_ann_vol'] if vt['est_ann_vol'] is not None else 'warmup'} scale={vt['scale']:.3f} tgt={vt['eff_gross_lev']:.2f}x act={vt.get('actual_gross_lev', 0.0):.2f}x (cap {vt['max_gross_lev']:.1f}x)",
        ]
