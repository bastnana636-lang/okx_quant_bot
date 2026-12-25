"""Phase 3 unit tests: OKXPositionManager C6 exit lifecycle, partial fills, and restart recovery."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Optional

import pytest

from nabot.execution.models import PositionSpec, TrailingStop, TripleBarrierConfig
from nabot.execution.position_manager import OKXPositionManager
from nabot.storage.db import LedgerDB
from nabot.types import (
    BookTicker,
    CloseType,
    ExchangePosition,
    OrderState,
    OrderType,
    PositionAction,
    PositionSide,
    PositionStatus,
    PriceType,
    TrackedOrder,
    TradeFillEvent,
    TradeType,
    TradingRule,
)


class FakeOKXClient:
    def __init__(self):
        self.name = "okx_perpetual"
        self.trading_pairs = ["BTC-USDT"]
        self.trading_rules = {
            "BTC-USDT": TradingRule(
                trading_pair="BTC-USDT",
                inst_id="BTC-USDT-SWAP",
                contract_size=Decimal("0.01"),
                min_order_size=Decimal("0.01"),
                min_price_increment=Decimal("0.1"),
                min_base_amount_increment=Decimal("0.01"),
                min_notional_size=Decimal("5"),
            )
        }
        self.account_positions: Dict[str, ExchangePosition] = {}
        self.orders: Dict[str, TrackedOrder] = {}
        self.placed: List[TrackedOrder] = []
        self.cancelled: List[str] = []
        self._seq = 0

    def get_trading_rule(self, pair: str) -> TradingRule:
        return self.trading_rules[pair]

    def get_position(self, pair: str) -> Optional[ExchangePosition]:
        return self.account_positions.get(pair)

    def quantize_order_price(self, pair: str, price: Decimal) -> Decimal:
        step = self.trading_rules[pair].min_price_increment
        return (price / step).to_integral_value() * step

    def quantize_order_amount(self, pair: str, amount: Decimal) -> Decimal:
        rule = self.trading_rules[pair]
        q = (amount // rule.min_base_amount_increment) * rule.min_base_amount_increment
        return q if q >= rule.min_order_size else Decimal("0")

    async def place_order(
        self,
        *,
        trading_pair: str,
        side: TradeType,
        order_type: OrderType,
        amount: Decimal,
        price: Optional[Decimal] = None,
        position_action: PositionAction = PositionAction.OPEN,
        leverage: Optional[int] = None,
        reduce_only: bool = False,
        client_order_id: Optional[str] = None,
    ) -> TrackedOrder:
        self._seq += 1
        cid = client_order_id or f"bnt_test_{self._seq}"
        ord_ = TrackedOrder(
            client_order_id=cid,
            trading_pair=trading_pair,
            trade_type=side,
            order_type=order_type,
            amount=self.quantize_order_amount(trading_pair, amount),
            price=price or Decimal("0"),
            position_action=position_action,
            leverage=leverage or 1,
            exchange_order_id=f"ex_{self._seq}",
            state=OrderState.OPEN,
        )
        self.orders[cid] = ord_
        self.placed.append(ord_)
        return ord_

    async def cancel_order(self, trading_pair: str, client_order_id: str) -> bool:
        self.cancelled.append(client_order_id)
        ord_ = self.orders[client_order_id]
        ord_.transition_state(OrderState.CANCELED)
        return True

    def fill_order(self, order: TrackedOrder, qty: Decimal, px: Decimal, fee: Decimal = Decimal("0")) -> None:
        self._seq += 1
        fill = TradeFillEvent(
            trade_id=f"t_{self._seq}",
            client_order_id=order.client_order_id,
            exchange_order_id=order.exchange_order_id or "",
            trading_pair=order.trading_pair,
            trade_type=order.trade_type,
            order_type=order.order_type,
            fill_price=px,
            fill_base_amount=qty,
            fill_quote_amount=qty * px,
            fee_quote=fee,
            fee_asset="USDT",
            timestamp=1000.0 + self._seq,
            position_action=order.position_action,
        )
        order.apply_fill(fill)
        # Update simulated exchange net position
        signed = qty if order.trade_type == TradeType.BUY else -qty
        prev = self.account_positions.get(order.trading_pair)
        new_amt = (prev.amount if prev else Decimal("0")) + signed
        if new_amt == 0:
            self.account_positions.pop(order.trading_pair, None)
        else:
            self.account_positions[order.trading_pair] = ExchangePosition(
                trading_pair=order.trading_pair,
                position_side=PositionSide.LONG if new_amt > 0 else PositionSide.SHORT,
                amount=new_amt,
                entry_price=px,
            )


class FakeMarketData:
    def __init__(self, mid: Decimal):
        self.mid = mid

    def get_price_by_type(self, _conn: str, _pair: str, _ptype: PriceType) -> Decimal:
        return self.mid


def _c6_swing_spec(amount: Decimal = Decimal("1.0"), entry_px: Decimal = Decimal("100000")) -> PositionSpec:
    return PositionSpec(
        controller_id="okx_pmm_btc",
        trading_pair="BTC-USDT",
        side=TradeType.BUY,
        amount=amount,
        entry_price=entry_px,
        leverage=15,
        mode="SWING",
        refresh_time_s=300,
        created_at=1000.0,
        exit_plan=TripleBarrierConfig(
            stop_loss=Decimal("0.02"),
            take_profit=Decimal("0.08"),
            time_limit=259200,
            trailing_stop=TrailingStop(activation_price=Decimal("0.02"), trailing_delta=Decimal("0.015")),
            open_order_type=OrderType.LIMIT_MAKER,
            take_profit_order_type=OrderType.LIMIT,
            stop_loss_order_type=OrderType.MARKET,
            time_limit_order_type=OrderType.MARKET,
            tp1_take_profit=Decimal("0.02"),
            tp1_close_pct=Decimal("0.50"),
            tp1_order_type=OrderType.LIMIT,
            tp1_be_stop_loss_pct=Decimal("0.005"),
            trailing_arm_on_tp1=True,
            trailing_floor_pct=Decimal("0.005"),
            chandelier_atr1h_mult=Decimal("1.5"),
            use_gross_pnl_triggers=True,
        ),
    )


@pytest.mark.asyncio
async def test_c6_full_swing_tp1_be_lock_chandelier_exit(tmp_path: Path):
    okx = FakeOKXClient()
    md = FakeMarketData(Decimal("100000"))
    db = LedgerDB(db_path=tmp_path / "test.sqlite")
    closed: list = []
    pm = OKXPositionManager(okx, md, ledger=db, on_position_closed=closed.append)
    pm.live_atr1h["BTC-USDT"] = Decimal("1000")  # 1.5 * 1000 / 100000 = 1.5% pullback

    try:
        pos = await pm.open_position(_c6_swing_spec())
        assert pos.status == PositionStatus.OPENING
        assert pos.open_order is not None

        # Entry fills completely
        okx.fill_order(pos.open_order, Decimal("1.0"), Decimal("100000"))
        await pm.on_tick(now=1010.0)

        assert pos.status == PositionStatus.ACTIVE
        assert pos.tp1_order is not None and pos.tp1_order.amount == Decimal("0.50")
        assert pos.tp1_order.price == Decimal("102000.0")
        assert pos.tp2_order is not None and pos.tp2_order.amount == Decimal("0.50")
        assert pos.tp2_order.price == Decimal("108000.0")
        assert pos.is_tp1_protected is False

        # TP1 fills at +2%
        md.mid = Decimal("102100")
        okx.fill_order(pos.tp1_order, Decimal("0.50"), Decimal("102000.0"))
        await pm.on_tick(now=1020.0)

        assert pos.tp1_done is True
        assert pos.is_tp1_protected is True
        assert pos.effective_sl_floor_pct == Decimal("0.005")
        assert pos.remaining_amount == Decimal("0.50")
        # Chandelier armed: peak=0.021, delta=0.015 -> candidate=0.006 (> floor 0.005)
        assert pos.trailing_stop_trigger_pct == Decimal("0.006")

        # Surge to +5% -> Chandelier ratchets to 0.05 - 0.015 = 0.035
        md.mid = Decimal("105000")
        await pm.on_tick(now=1030.0)
        assert pos.trailing_stop_trigger_pct == Decimal("0.035")

        # Pull back to +3.4% (< 0.035) -> triggers TRAILING_STOP market close for remaining 0.50
        md.mid = Decimal("103400")
        await pm.on_tick(now=1040.0)
        assert pos.status == PositionStatus.CLOSING
        assert pos.close_type == CloseType.TRAILING_STOP
        assert pos.tp2_order is None  # resting TP2 was cancelled
        assert pos.close_order is not None
        assert pos.close_order.order_type == OrderType.MARKET
        assert pos.close_order.amount == Decimal("0.50")

        # Close order fills -> CLOSED
        okx.fill_order(pos.close_order, Decimal("0.50"), Decimal("103400"))
        await pm.on_tick(now=1041.0)
        assert pos.status == PositionStatus.CLOSED
        assert len(closed) == 1
        assert pm.get_active("BTC-USDT") is None
        assert db.load_active_positions() == {}
    finally:
        db.close()


@pytest.mark.asyncio
async def test_tp1_small_lot_skip_and_restart_recovery(tmp_path: Path):
    okx = FakeOKXClient()
    md = FakeMarketData(Decimal("100000"))
    db = LedgerDB(db_path=tmp_path / "recover.sqlite")
    pm = OKXPositionManager(okx, md, ledger=db)
    try:
        # 0.01 BTC cannot be split into two >= 0.01 legs
        pos = await pm.open_position(_c6_swing_spec(amount=Decimal("0.01")))
        okx.fill_order(pos.open_order, Decimal("0.01"), Decimal("100000"))
        await pm.on_tick(now=1010.0)
        assert pos.tp1_skipped_small is True
        assert pos.tp1_order is None

        # Price reaches +2.1% -> promotes tp1_done & BE lock +0.5%
        md.mid = Decimal("102100")
        await pm.on_tick(now=1020.0)
        assert pos.tp1_done is True
        assert pos.effective_sl_floor_pct == Decimal("0.005")

        # Simulate process restart with a brand new OKXPositionManager reading SQLite
        pm2 = OKXPositionManager(okx, md, ledger=db)
        assert pm2.recover_from_db() == 1
        rec = pm2.get_active("BTC-USDT")
        assert rec is not None
        assert rec.tp1_done is True
        assert rec.effective_sl_floor_pct == Decimal("0.005")
        assert rec.remaining_amount == Decimal("0.01")
    finally:
        db.close()


@pytest.mark.asyncio
async def test_entry_refresh_timeout_and_partial_fill_handling():
    okx = FakeOKXClient()
    md = FakeMarketData(Decimal("100000"))
    pm = OKXPositionManager(okx, md)

    # Case 1: completely unfilled entry expires at 300s
    pos = await pm.open_position(_c6_swing_spec())
    await pm.on_tick(now=1301.0)
    assert pos.status == PositionStatus.CLOSED
    assert pos.close_type == CloseType.EXPIRED

    # Case 2: partially filled entry at timeout transitions to ACTIVE with exact filled qty
    pos2 = await pm.open_position(_c6_swing_spec(amount=Decimal("1.0")))
    okx.fill_order(pos2.open_order, Decimal("0.40"), Decimal("100000"))
    await pm.on_tick(now=1301.0)
    assert pos2.status == PositionStatus.ACTIVE
    assert pos2.open_filled_amount == Decimal("0.40")
    assert pos2.remaining_amount == Decimal("0.40")


@pytest.mark.asyncio
async def test_c7_three_stage_tp1_tp2_partial_and_recovery(tmp_path: Path):
    """Verify C7 Pillar 3: 40% TP1 @ +2% (+0.5% BE), 30% TP2 @ +4.5% (+1.5% lock), 30% tail @ +15%, + DB recovery."""
    okx = FakeOKXClient()
    md = FakeMarketData(Decimal("100000"))
    db = LedgerDB(db_path=tmp_path / "c7_tp2.sqlite")
    pm = OKXPositionManager(okx, md, ledger=db)
    pm.live_atr1h["BTC-USDT"] = Decimal("1000")  # 1.5 * 1000 / 100000 = 1.5%
    try:
        spec = PositionSpec(
            controller_id="okx_pmm_btc",
            trading_pair="BTC-USDT",
            side=TradeType.BUY,
            amount=Decimal("1.0"),
            entry_price=Decimal("100000"),
            leverage=15,
            mode="SWING",
            level_id="buy_0",
            refresh_time_s=300,
            created_at=1000.0,
            exit_plan=TripleBarrierConfig(
                stop_loss=Decimal("0.015"),
                take_profit=Decimal("0.15"),
                time_limit=259200,
                trailing_stop=TrailingStop(activation_price=Decimal("0.020"), trailing_delta=Decimal("0.015")),
                tp1_take_profit=Decimal("0.020"),
                tp1_close_pct=Decimal("0.40"),
                tp1_order_type=OrderType.LIMIT,
                tp1_be_stop_loss_pct=Decimal("0.005"),
                tp2_take_profit=Decimal("0.045"),
                tp2_close_pct=Decimal("0.30"),
                tp2_order_type=OrderType.LIMIT,
                tp2_be_stop_loss_pct=Decimal("0.015"),
                trailing_arm_on_tp1=True,
                trailing_floor_pct=Decimal("0.005"),
                chandelier_atr1h_mult=Decimal("1.5"),
                use_gross_pnl_triggers=True,
            ),
        )
        pos = await pm.open_position(spec)
        okx.fill_order(pos.open_order, Decimal("1.0"), Decimal("100000"))
        await pm.on_tick(now=1010.0)

        # All 3 reduce-only resting orders sum to exact 1.00 (40% + 30% + 30%)
        assert pos.tp1_order is not None and pos.tp1_order.amount == Decimal("0.40")
        assert pos.tp1_order.price == Decimal("102000.0")
        assert pos.tp2_partial_order is not None and pos.tp2_partial_order.amount == Decimal("0.30")
        assert pos.tp2_partial_order.price == Decimal("104500.0")
        assert pos.tp2_order is not None and pos.tp2_order.amount == Decimal("0.30")
        assert pos.tp2_order.price == Decimal("115000.0")

        # TP1 fills -> +0.5% BE lock, remaining 0.60, TP2 partial + tail stay untouched
        md.mid = Decimal("102100")
        okx.fill_order(pos.tp1_order, Decimal("0.40"), Decimal("102000.0"))
        await pm.on_tick(now=1020.0)
        assert pos.tp1_done is True
        assert pos.tp2_partial_done is False
        assert pos.effective_sl_floor_pct == Decimal("0.005")
        assert pos.remaining_amount == Decimal("0.60")
        assert pos.tp2_partial_order is not None and pos.tp2_partial_order.amount == Decimal("0.30")
        assert pos.tp2_order is not None and pos.tp2_order.amount == Decimal("0.30")

        # TP2 partial fills at +4.5% -> SL floor ratchets to +1.5%, remaining 0.30 tail
        md.mid = Decimal("104600")
        okx.fill_order(pos.tp2_partial_order, Decimal("0.30"), Decimal("104500.0"))
        await pm.on_tick(now=1030.0)
        assert pos.tp2_partial_done is True
        assert pos.effective_sl_floor_pct == Decimal("0.015")
        assert pos.remaining_amount == Decimal("0.30")
        assert pos.tp2_order is not None and pos.tp2_order.amount == Decimal("0.30")

        # Crash/restart recovery preserves tp2_partial_done & +1.5% SL floor
        pm2 = OKXPositionManager(okx, md, ledger=db)
        assert pm2.recover_from_db() == 1
        rec = pm2.get_active("BTC-USDT")
        assert rec is not None
        assert rec.tp1_done is True
        assert rec.tp2_partial_done is True
        assert rec.effective_sl_floor_pct == Decimal("0.015")
        assert rec.remaining_amount == Decimal("0.30")
    finally:
        db.close()


@pytest.mark.asyncio
async def test_c7_core_trend_4h_chandelier_trailing():
    """Verify C7 Pillar 5: CORE_TREND immediate 4H Chandelier trailing stop ratchets and closes."""
    okx = FakeOKXClient()
    md = FakeMarketData(Decimal("100000"))
    pm = OKXPositionManager(okx, md)
    pm.live_atr4h["BTC-USDT"] = Decimal("2000")  # 3.0 * 2000 / 100000 = 6.0%

    spec = PositionSpec(
        controller_id="okx_pmm_btc",
        trading_pair="BTC-USDT",
        side=TradeType.BUY,
        amount=Decimal("0.20"),
        entry_price=Decimal("100000"),
        leverage=15,
        mode="CORE_TREND",
        level_id="core_trend_buy",
        refresh_time_s=300,
        created_at=1000.0,
        exit_plan=TripleBarrierConfig(
            stop_loss=Decimal("0.06"),
            take_profit=Decimal("0.50"),
            time_limit=1209600,
            trailing_stop=TrailingStop(activation_price=Decimal("-1"), trailing_delta=Decimal("0.06")),
            chandelier_atr4h_mult=Decimal("3.0"),
            use_gross_pnl_triggers=True,
        ),
    )
    pos = await pm.open_position(spec)
    okx.fill_order(pos.open_order, Decimal("0.20"), Decimal("100000"))
    await pm.on_tick(now=1010.0)
    assert pos.status == PositionStatus.ACTIVE
    # Immediately armed at -6% (floor = -stop_loss)
    assert pos.trailing_stop_trigger_pct == Decimal("-0.06")

    # Rally to +12% -> 4H Chandelier ratchets to +12% - 6% = +6%
    md.mid = Decimal("112000")
    await pm.on_tick(now=1020.0)
    assert pos.trailing_stop_trigger_pct == Decimal("0.06")

    # Pull back to +5.8% (< +6%) -> closes via TRAILING_STOP
    md.mid = Decimal("105800")
    await pm.on_tick(now=1030.0)
    assert pos.status == PositionStatus.CLOSING
    assert pos.close_type == CloseType.TRAILING_STOP
    assert pos.close_order is not None and pos.close_order.amount == Decimal("0.20")


@pytest.mark.asyncio
async def test_c9_update_barriers_cancels_tp2_and_persists_handoff(tmp_path):
    """Verify OKXPositionManager.update_barriers promotes CHOP_B3 3%/24h -> 8%/48h+trailing and persists across restart."""
    from nabot.storage.db import LedgerDB

    okx = FakeOKXClient()
    md = FakeMarketData(Decimal("100"))
    db = LedgerDB(tmp_path / "b3_handoff.db")
    try:
        pm = OKXPositionManager(okx, md, ledger=db)
        spec = PositionSpec(
            controller_id="okx_pmm_btc",
            trading_pair="BTC-USDT",
            side=TradeType.SELL,
            amount=Decimal("2.0"),
            entry_price=Decimal("100"),
            leverage=10,
            mode="CHOP_B3",
            level_id="chop_b3_sell",
            refresh_time_s=300,
            created_at=1000.0,
            exit_plan=TripleBarrierConfig(
                stop_loss=Decimal("0.03"),
                take_profit=Decimal("0.03"),
                time_limit=86400,
                trailing_stop=None,
                take_profit_order_type=OrderType.LIMIT,
            ),
        )
        pos = await pm.open_position(spec)
        okx.fill_order(pos.open_order, Decimal("2.0"), Decimal("100"))
        await pm.on_tick(now=1010.0)
        assert pos.status == PositionStatus.ACTIVE
        assert pos.tp2_order is not None
        old_tp2_id = pos.tp2_order.client_order_id
        assert pos.tp2_order.price == Decimal("97.0")  # short 3% TP

        changed = await pm.update_barriers(
            "BTC-USDT",
            take_profit=Decimal("0.08"),
            time_limit=172800,
            trailing_stop=TrailingStop(activation_price=Decimal("0.015"), trailing_delta=Decimal("0.012")),
            use_gross_pnl_triggers=True,
        )
        assert changed is True
        assert pos.b3_handed_off is True
        assert old_tp2_id in okx.cancelled
        assert pos.spec.exit_plan.take_profit == Decimal("0.08")
        assert pos.spec.exit_plan.time_limit == 172800
        assert pos.spec.exit_plan.use_gross_pnl_triggers is True

        # Next tick places new 8% TP limit order (100 * (1 - 0.08) = 92.0)
        await pm.on_tick(now=1020.0)
        assert pos.tp2_order is not None and pos.tp2_order.client_order_id != old_tp2_id
        assert pos.tp2_order.price == Decimal("92.0")

        # SQLite recovery preserves b3_handed_off & promoted exit_plan
        pm2 = OKXPositionManager(okx, md, ledger=db)
        assert pm2.recover_from_db() == 1
        rec = pm2.get_active("BTC-USDT")
        assert rec is not None and rec.b3_handed_off is True
        assert rec.spec.exit_plan.take_profit == Decimal("0.08")
        assert rec.spec.exit_plan.time_limit == 172800
    finally:
        db.close()
