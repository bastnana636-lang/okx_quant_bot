"""Minimal SQLAlchemy SQLite ledger compatible with existing Hummingbot trade DBs.

Preserves exact table/column schemas for ``Order``, ``TradeFill``, and ``FundingPayment``
so existing ``data/conf_okx_multi.sqlite`` databases remain readable without migration,
and adds ``ActivePosition`` for crash/restart state recovery.
"""

from __future__ import annotations

import json
import time
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy import JSON, BigInteger, Column, Float, ForeignKey, Index, Integer, Text, TypeDecorator, create_engine, event, text
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker

from nabot import data_path
from nabot.types import PositionAction, TrackedOrder, TradeFillEvent


class Base(DeclarativeBase):
    pass


class SqliteDecimal(TypeDecorator):
    """Stores Decimal as scaled BigInteger in SQLite (exact compatibility with existing DB)."""

    impl = BigInteger
    cache_ok = True

    def __init__(self, scale: int = 6):
        super().__init__()
        self.scale = scale
        self.multiplier_int = 10 ** self.scale

    @property
    def python_type(self):
        return Decimal

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        return int(Decimal(str(value)) * self.multiplier_int)

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        return Decimal(value) / self.multiplier_int


class OrderRow(Base):
    __tablename__ = "Order"
    __table_args__ = (
        Index("o_config_timestamp_index", "config_file_path", "creation_timestamp"),
        Index("o_market_trading_pair_timestamp_index", "market", "symbol", "creation_timestamp"),
        Index("o_market_base_asset_timestamp_index", "market", "base_asset", "creation_timestamp"),
        Index("o_market_quote_asset_timestamp_index", "market", "quote_asset", "creation_timestamp"),
    )

    id = Column(Text, primary_key=True, nullable=False)
    config_file_path = Column(Text, nullable=False)
    strategy = Column(Text, nullable=False)
    market = Column(Text, nullable=False)
    symbol = Column(Text, nullable=False)
    base_asset = Column(Text, nullable=False)
    quote_asset = Column(Text, nullable=False)
    creation_timestamp = Column(BigInteger, nullable=False)
    order_type = Column(Text, nullable=False)
    amount = Column(SqliteDecimal(6), nullable=False)
    leverage = Column(Integer, nullable=False, default=1)
    price = Column(SqliteDecimal(6), nullable=False)
    last_status = Column(Text, nullable=False)
    last_update_timestamp = Column(BigInteger, nullable=False)
    exchange_order_id = Column(Text, nullable=True)
    position = Column(Text, nullable=True)

    trade_fills = relationship("TradeFillRow", back_populates="order")


class TradeFillRow(Base):
    __tablename__ = "TradeFill"
    __table_args__ = (
        Index("tf_config_timestamp_index", "config_file_path", "timestamp"),
        Index("tf_market_trading_pair_timestamp_index", "market", "symbol", "timestamp"),
        Index("tf_market_base_asset_timestamp_index", "market", "base_asset", "timestamp"),
        Index("tf_market_quote_asset_timestamp_index", "market", "quote_asset", "timestamp"),
    )

    config_file_path = Column(Text, nullable=False)
    strategy = Column(Text, nullable=False)
    market = Column(Text, primary_key=True, nullable=False)
    symbol = Column(Text, nullable=False)
    base_asset = Column(Text, nullable=False)
    quote_asset = Column(Text, nullable=False)
    timestamp = Column(BigInteger, nullable=False)
    order_id = Column(Text, ForeignKey("Order.id"), primary_key=True, nullable=False)
    trade_type = Column(Text, nullable=False)
    order_type = Column(Text, nullable=False)
    price = Column(SqliteDecimal(6), nullable=False)
    amount = Column(SqliteDecimal(6), nullable=False)
    leverage = Column(Integer, nullable=False, default=1)
    trade_fee = Column(JSON, nullable=False)
    trade_fee_in_quote = Column(SqliteDecimal(6))
    exchange_trade_id = Column(Text, primary_key=True, nullable=False)
    position = Column(Text, nullable=True, default=PositionAction.NIL.value)

    order = relationship("OrderRow", back_populates="trade_fills")


class FundingPaymentRow(Base):
    __tablename__ = "FundingPayment"
    __table_args__ = (
        Index("fp_config_timestamp_index", "config_file_path", "timestamp"),
        Index("fp_market_trading_pair_timestamp_index", "market", "symbol", "timestamp"),
    )

    timestamp = Column(BigInteger, primary_key=True, nullable=False)
    config_file_path = Column(Text, nullable=False)
    market = Column(Text, primary_key=True, nullable=False)
    rate = Column(Float, nullable=False)
    symbol = Column(Text, primary_key=True, nullable=False)
    amount = Column(Float, nullable=False)


class ActivePositionRow(Base):
    """Persists active ManagedPosition state across bot restarts."""

    __tablename__ = "ActivePosition"

    trading_pair = Column(Text, primary_key=True, nullable=False)
    position_id = Column(Text, nullable=False)
    updated_at = Column(BigInteger, nullable=False)
    state_json = Column(Text, nullable=False)


class RuntimeStateRow(Base):
    """Key-value JSON store for persistent runtime state (drawdown high-water marks, halt flags, etc.)."""

    __tablename__ = "RuntimeState"

    key = Column(Text, primary_key=True, nullable=False)
    updated_at = Column(BigInteger, nullable=False)
    value_json = Column(Text, nullable=False)


def _split_pair(pair: str) -> tuple[str, str]:
    parts = pair.split("-", 1)
    return (parts[0], parts[1]) if len(parts) == 2 else (pair, "USDT")


class LedgerDB:
    """Thin SQLAlchemy facade for orders, fills, funding payments, and active position recovery."""

    def __init__(self, db_path: Optional[str | Path] = None, db_name: str = "conf_okx_multi"):
        if db_path is not None:
            resolved = Path(db_path)
        else:
            resolved = data_path() / f"{db_name}.sqlite"
        resolved.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = str(resolved)
        self.engine = create_engine(
            f"sqlite:///{self.db_path}",
            future=True,
            connect_args={"timeout": 15.0},
        )

        @event.listens_for(self.engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA synchronous=NORMAL")
                cursor.execute("PRAGMA busy_timeout=15000")
                cursor.execute("PRAGMA foreign_keys=OFF")
            finally:
                cursor.close()

        Base.metadata.create_all(self.engine)
        self._migrate_funding_payment_pk()
        self._session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)

    def _migrate_funding_payment_pk(self) -> None:
        """Upgrade legacy single-column FundingPayment PK (timestamp) to (timestamp, market, symbol)."""
        with self.engine.begin() as conn:
            cols = conn.execute(text('PRAGMA table_info("FundingPayment")')).fetchall()
            pk_cols = [row[1] for row in cols if row[5] > 0]
            if pk_cols != ["timestamp"]:
                return
            conn.execute(
                text(
                    'CREATE TABLE "FundingPayment_new" ('
                    "timestamp BIGINT NOT NULL, "
                    "config_file_path TEXT NOT NULL, "
                    "market TEXT NOT NULL, "
                    "rate FLOAT NOT NULL, "
                    "symbol TEXT NOT NULL, "
                    "amount FLOAT NOT NULL, "
                    "PRIMARY KEY (timestamp, market, symbol))"
                )
            )
            conn.execute(
                text(
                    'INSERT OR IGNORE INTO "FundingPayment_new" '
                    "(timestamp, config_file_path, market, rate, symbol, amount) "
                    'SELECT timestamp, config_file_path, market, rate, symbol, amount FROM "FundingPayment"'
                )
            )
            conn.execute(text('DROP TABLE "FundingPayment"'))
            conn.execute(text('ALTER TABLE "FundingPayment_new" RENAME TO "FundingPayment"'))
            conn.execute(
                text(
                    'CREATE INDEX IF NOT EXISTS fp_config_timestamp_index '
                    'ON "FundingPayment" (config_file_path, timestamp)'
                )
            )
            conn.execute(
                text(
                    'CREATE INDEX IF NOT EXISTS fp_market_trading_pair_timestamp_index '
                    'ON "FundingPayment" (market, symbol, timestamp)'
                )
            )

    def session(self) -> Session:
        return self._session_factory()

    def close(self) -> None:
        self.engine.dispose()

    def record_order(
        self,
        order: TrackedOrder,
        *,
        config_file_path: str = "conf_okx_multi.yml",
        strategy: str = "nabot",
        market: str = "okx_perpetual",
    ) -> None:
        base, quote = _split_pair(order.trading_pair)
        now_ms = int((order.updated_at or time.time()) * 1000)
        created_ms = int((order.created_at or time.time()) * 1000)
        with self.session() as sess:
            row = sess.get(OrderRow, order.client_order_id)
            if row is None:
                row = OrderRow(
                    id=order.client_order_id,
                    config_file_path=config_file_path,
                    strategy=strategy,
                    market=market,
                    symbol=order.trading_pair,
                    base_asset=base,
                    quote_asset=quote,
                    creation_timestamp=created_ms,
                    order_type=order.order_type.name,
                    amount=order.amount,
                    leverage=order.leverage,
                    price=order.price,
                    last_status=order.state.name,
                    last_update_timestamp=now_ms,
                    exchange_order_id=order.exchange_order_id,
                    position=order.position_action.value,
                )
                sess.add(row)
            else:
                row.last_status = order.state.name
                row.last_update_timestamp = now_ms
                if order.exchange_order_id:
                    row.exchange_order_id = order.exchange_order_id
            sess.commit()

    def record_fill(
        self,
        fill: TradeFillEvent,
        *,
        config_file_path: str = "conf_okx_multi.yml",
        strategy: str = "nabot",
        market: str = "okx_perpetual",
        leverage: int = 1,
    ) -> None:
        base, quote = _split_pair(fill.trading_pair)
        ts_ms = int(fill.timestamp * 1000)
        pk = (market, fill.client_order_id, fill.trade_id)
        with self.session() as sess:
            existing = sess.get(TradeFillRow, pk)
            if existing is not None:
                return
            row = TradeFillRow(
                config_file_path=config_file_path,
                strategy=strategy,
                market=market,
                symbol=fill.trading_pair,
                base_asset=base,
                quote_asset=quote,
                timestamp=ts_ms,
                order_id=fill.client_order_id,
                trade_type=fill.trade_type.name,
                order_type=fill.order_type.name,
                price=fill.fill_price,
                amount=fill.fill_base_amount,
                leverage=leverage,
                trade_fee={"percent": "0", "flat_fees": [{"token": fill.fee_asset, "amount": str(fill.fee_quote)}]},
                trade_fee_in_quote=fill.fee_quote,
                exchange_trade_id=fill.trade_id,
                position=fill.position_action.value,
            )
            sess.add(row)
            sess.commit()

    def record_funding_payment(
        self,
        *,
        trading_pair: str,
        rate: float,
        amount: float,
        timestamp_s: float,
        config_file_path: str = "conf_okx_multi.yml",
        market: str = "okx_perpetual",
    ) -> None:
        ts_ms = int(timestamp_s * 1000)
        with self.session() as sess:
            if sess.get(FundingPaymentRow, (ts_ms, market, trading_pair)) is not None:
                return
            sess.add(
                FundingPaymentRow(
                    timestamp=ts_ms,
                    config_file_path=config_file_path,
                    market=market,
                    rate=float(rate),
                    symbol=trading_pair,
                    amount=float(amount),
                )
            )
            sess.commit()

    def get_trades(
        self,
        *,
        config_file_path: Optional[str] = None,
        trading_pair: Optional[str] = None,
        days: Optional[float] = None,
    ) -> List[TradeFillRow]:
        with self.session() as sess:
            q = sess.query(TradeFillRow)
            if config_file_path:
                q = q.filter(TradeFillRow.config_file_path == config_file_path)
            if trading_pair:
                q = q.filter(TradeFillRow.symbol == trading_pair)
            if days is not None and days > 0:
                cutoff_ms = int((time.time() - days * 86400.0) * 1000)
                q = q.filter(TradeFillRow.timestamp >= cutoff_ms)
            return list(q.order_by(TradeFillRow.timestamp.asc()).all())

    def get_funding_payments(
        self,
        *,
        config_file_path: Optional[str] = None,
        trading_pair: Optional[str] = None,
        days: Optional[float] = None,
    ) -> List[FundingPaymentRow]:
        with self.session() as sess:
            q = sess.query(FundingPaymentRow)
            if config_file_path:
                q = q.filter(FundingPaymentRow.config_file_path == config_file_path)
            if trading_pair:
                q = q.filter(FundingPaymentRow.symbol == trading_pair)
            if days is not None and days > 0:
                cutoff_ms = int((time.time() - days * 86400.0) * 1000)
                q = q.filter(FundingPaymentRow.timestamp >= cutoff_ms)
            return list(q.order_by(FundingPaymentRow.timestamp.asc()).all())

    def save_active_position(self, trading_pair: str, position_id: str, state: Dict[str, Any]) -> None:
        now_ms = int(time.time() * 1000)
        payload = json.dumps(state, default=str)
        with self.session() as sess:
            row = sess.get(ActivePositionRow, trading_pair)
            if row is None:
                sess.add(
                    ActivePositionRow(
                        trading_pair=trading_pair,
                        position_id=position_id,
                        updated_at=now_ms,
                        state_json=payload,
                    )
                )
            else:
                row.position_id = position_id
                row.updated_at = now_ms
                row.state_json = payload
            sess.commit()

    def load_active_positions(self) -> Dict[str, Dict[str, Any]]:
        result: Dict[str, Dict[str, Any]] = {}
        with self.session() as sess:
            for row in sess.query(ActivePositionRow).all():
                try:
                    result[row.trading_pair] = json.loads(row.state_json)
                except json.JSONDecodeError:
                    continue
        return result

    def delete_active_position(self, trading_pair: str) -> None:
        with self.session() as sess:
            row = sess.get(ActivePositionRow, trading_pair)
            if row is not None:
                sess.delete(row)
                sess.commit()

    def set_runtime_state(self, key: str, value: Dict[str, Any]) -> None:
        now_ms = int(time.time() * 1000)
        payload = json.dumps(value, default=str)
        with self.session() as sess:
            row = sess.get(RuntimeStateRow, key)
            if row is None:
                sess.add(RuntimeStateRow(key=key, updated_at=now_ms, value_json=payload))
            else:
                row.updated_at = now_ms
                row.value_json = payload
            sess.commit()

    def get_runtime_state(self, key: str) -> Optional[Dict[str, Any]]:
        with self.session() as sess:
            row = sess.get(RuntimeStateRow, key)
            if row is None:
                return None
            try:
                return json.loads(row.value_json)
            except json.JSONDecodeError:
                return None

    def delete_runtime_state(self, key: str) -> None:
        with self.session() as sess:
            row = sess.get(RuntimeStateRow, key)
            if row is not None:
                sess.delete(row)
                sess.commit()
