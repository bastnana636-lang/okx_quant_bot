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


class EquitySnapshotRow(Base):
    """Hourly portfolio equity, leverage, vol-target, and sleeve exposure snapshot."""

    __tablename__ = "EquitySnapshot"
    __table_args__ = (
        Index("es_config_hour_index", "config_file_path", "hour_ts"),
    )

    hour_ts = Column(BigInteger, primary_key=True, nullable=False)
    timestamp = Column(BigInteger, nullable=False)
    config_file_path = Column(Text, nullable=False)
    equity_usd = Column(Float, nullable=False)
    available_usdt = Column(Float, nullable=False)
    gross_lev = Column(Float, nullable=False, default=0.0)
    raw_gross_lev = Column(Float, nullable=False, default=0.0)
    vol_scale = Column(Float, nullable=False, default=1.0)
    unrealized_pnl_usd = Column(Float, nullable=True)
    sleeve_exposures_json = Column(Text, nullable=True)
    erc_multipliers_json = Column(Text, nullable=True)


class SleeveAttributionRow(Base):
    """Hourly mark-to-market attribution per virtual sleeve (plus optional erc_shadow)."""

    __tablename__ = "SleeveAttribution"
    __table_args__ = (
        Index("sa_config_hour_index", "config_file_path", "hour_ts"),
        Index("sa_sleeve_hour_index", "sleeve", "hour_ts"),
    )

    hour_ts = Column(BigInteger, primary_key=True, nullable=False)
    sleeve = Column(Text, primary_key=True, nullable=False)
    config_file_path = Column(Text, nullable=False)
    gross_usd = Column(Float, nullable=False)
    net_usd = Column(Float, nullable=False)
    hourly_pnl_usd = Column(Float, nullable=False)
    hourly_ret = Column(Float, nullable=False)
    cum_pnl_usd = Column(Float, nullable=False)


class ExecutionTcaRow(Base):
    """Per-order execution Transaction Cost Analysis (slippage bps, Maker fill rate, latency)."""

    __tablename__ = "ExecutionTca"
    __table_args__ = (
        Index("tca_config_ts_index", "config_file_path", "timestamp"),
        Index("tca_pair_ts_index", "trading_pair", "timestamp"),
    )

    client_order_id = Column(Text, primary_key=True, nullable=False)
    timestamp = Column(BigInteger, nullable=False)
    config_file_path = Column(Text, nullable=False)
    trading_pair = Column(Text, nullable=False)
    is_spot = Column(Integer, nullable=False, default=0)
    side = Column(Text, nullable=False)
    intended_order_type = Column(Text, nullable=False)
    final_order_type = Column(Text, nullable=False)
    signal_mid_price = Column(Float, nullable=False)
    order_price = Column(Float, nullable=True)
    avg_fill_price = Column(Float, nullable=True)
    requested_qty = Column(Float, nullable=False)
    filled_qty = Column(Float, nullable=False)
    notional_usd = Column(Float, nullable=False)
    fee_usd = Column(Float, nullable=False, default=0.0)
    slippage_bps = Column(Float, nullable=True)
    maker_filled = Column(Integer, nullable=False, default=0)
    maker_timed_out = Column(Integer, nullable=False, default=0)
    latency_ms = Column(Float, nullable=True)


def _split_pair(pair: str) -> tuple[str, str]:
    parts = pair.split("-", 1)
    return (parts[0], parts[1]) if len(parts) == 2 else (pair, "USDT")


class LedgerDB:
    """Thin SQLAlchemy facade for orders, fills, funding payments, and active position recovery."""

    def __init__(
        self,
        db_path: Optional[str | Path] = None,
        db_name: str = "conf_okx_multi",
        *,
        readonly: bool = False,
    ):
        if db_path is not None:
            resolved = Path(db_path)
        else:
            resolved = data_path() / f"{db_name}.sqlite"
        if not readonly:
            resolved.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = str(resolved)
        self.readonly = bool(readonly)
        if self.readonly and resolved.is_file():
            self.engine = create_engine(
                f"sqlite:///file:{self.db_path}?mode=ro&uri=true",
                future=True,
                connect_args={"timeout": 5.0, "uri": True},
            )

            @event.listens_for(self.engine, "connect")
            def _set_ro_pragmas(dbapi_connection, _connection_record):
                cursor = dbapi_connection.cursor()
                try:
                    cursor.execute("PRAGMA query_only=ON")
                    cursor.execute("PRAGMA busy_timeout=5000")
                finally:
                    cursor.close()
        else:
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

    def set_runtime_states_batch(self, items: Dict[str, Dict[str, Any]]) -> None:
        """Persist multiple runtime_state keys atomically in a single SQLite transaction."""
        if not items:
            return
        now_ms = int(time.time() * 1000)
        with self.session() as sess:
            for key, value in items.items():
                payload = json.dumps(value, default=str)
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

    def record_equity_snapshot(
        self,
        *,
        hour_ts_s: int,
        equity_usd: float,
        available_usdt: float,
        gross_lev: float = 0.0,
        raw_gross_lev: float = 0.0,
        vol_scale: float = 1.0,
        unrealized_pnl_usd: Optional[float] = None,
        sleeve_exposures: Optional[Dict[str, Dict[str, float]]] = None,
        erc_multipliers: Optional[Dict[str, float]] = None,
        timestamp_s: Optional[float] = None,
        config_file_path: str = "conf_okx_multi.yml",
    ) -> None:
        hour_ms = int(hour_ts_s) * 1000
        ts_ms = int((timestamp_s if timestamp_s is not None else time.time()) * 1000)
        exp_json = json.dumps(sleeve_exposures, default=str) if sleeve_exposures is not None else None
        erc_json = json.dumps(erc_multipliers, default=str) if erc_multipliers is not None else None
        with self.session() as sess:
            row = sess.get(EquitySnapshotRow, hour_ms)
            if row is None:
                sess.add(
                    EquitySnapshotRow(
                        hour_ts=hour_ms,
                        timestamp=ts_ms,
                        config_file_path=config_file_path,
                        equity_usd=float(equity_usd),
                        available_usdt=float(available_usdt),
                        gross_lev=float(gross_lev),
                        raw_gross_lev=float(raw_gross_lev),
                        vol_scale=float(vol_scale),
                        unrealized_pnl_usd=float(unrealized_pnl_usd) if unrealized_pnl_usd is not None else None,
                        sleeve_exposures_json=exp_json,
                        erc_multipliers_json=erc_json,
                    )
                )
            else:
                row.timestamp = ts_ms
                row.config_file_path = config_file_path
                row.equity_usd = float(equity_usd)
                row.available_usdt = float(available_usdt)
                row.gross_lev = float(gross_lev)
                row.raw_gross_lev = float(raw_gross_lev)
                row.vol_scale = float(vol_scale)
                row.unrealized_pnl_usd = float(unrealized_pnl_usd) if unrealized_pnl_usd is not None else None
                row.sleeve_exposures_json = exp_json
                row.erc_multipliers_json = erc_json
            sess.commit()

    def get_equity_snapshots(
        self,
        *,
        days: Optional[float] = None,
        config_file_path: Optional[str] = None,
    ) -> List[EquitySnapshotRow]:
        with self.session() as sess:
            q = sess.query(EquitySnapshotRow)
            if config_file_path:
                q = q.filter(EquitySnapshotRow.config_file_path == config_file_path)
            if days is not None and days > 0:
                cutoff_ms = int((time.time() - days * 86400.0) * 1000)
                q = q.filter(EquitySnapshotRow.hour_ts >= cutoff_ms)
            return list(q.order_by(EquitySnapshotRow.hour_ts.asc()).all())

    def record_sleeve_attribution(
        self,
        *,
        hour_ts_s: int,
        sleeve: str,
        gross_usd: float,
        net_usd: float,
        hourly_pnl_usd: float,
        hourly_ret: float,
        cum_pnl_usd: float,
        config_file_path: str = "conf_okx_multi.yml",
    ) -> None:
        hour_ms = int(hour_ts_s) * 1000
        with self.session() as sess:
            row = sess.get(SleeveAttributionRow, (hour_ms, sleeve))
            if row is None:
                sess.add(
                    SleeveAttributionRow(
                        hour_ts=hour_ms,
                        sleeve=sleeve,
                        config_file_path=config_file_path,
                        gross_usd=float(gross_usd),
                        net_usd=float(net_usd),
                        hourly_pnl_usd=float(hourly_pnl_usd),
                        hourly_ret=float(hourly_ret),
                        cum_pnl_usd=float(cum_pnl_usd),
                    )
                )
            else:
                row.config_file_path = config_file_path
                row.gross_usd = float(gross_usd)
                row.net_usd = float(net_usd)
                row.hourly_pnl_usd = float(hourly_pnl_usd)
                row.hourly_ret = float(hourly_ret)
                row.cum_pnl_usd = float(cum_pnl_usd)
            sess.commit()

    def get_sleeve_attribution(
        self,
        *,
        days: Optional[float] = None,
        config_file_path: Optional[str] = None,
    ) -> Dict[str, Dict[str, float]]:
        with self.session() as sess:
            q = sess.query(SleeveAttributionRow)
            if config_file_path:
                q = q.filter(SleeveAttributionRow.config_file_path == config_file_path)
            if days is not None and days > 0:
                cutoff_ms = int((time.time() - days * 86400.0) * 1000)
                q = q.filter(SleeveAttributionRow.hour_ts >= cutoff_ms)
            rows = list(q.order_by(SleeveAttributionRow.hour_ts.asc()).all())
        agg: Dict[str, Dict[str, float]] = {}
        for r in rows:
            entry = agg.get(r.sleeve)
            if entry is None:
                entry = {
                    "pnl_usd": 0.0,
                    "gross_sum": 0.0,
                    "hours": 0.0,
                    "cum_pnl_usd": 0.0,
                }
                agg[r.sleeve] = entry
            entry["pnl_usd"] += float(r.hourly_pnl_usd)
            entry["gross_sum"] += float(r.gross_usd)
            entry["hours"] += 1.0
            entry["cum_pnl_usd"] = float(r.cum_pnl_usd)
        out: Dict[str, Dict[str, float]] = {}
        for sleeve, e in agg.items():
            hrs = max(1.0, e["hours"])
            out[sleeve] = {
                "pnl_usd": round(e["pnl_usd"], 4),
                "avg_gross_usd": round(e["gross_sum"] / hrs, 2),
                "hours": int(e["hours"]),
                "cum_pnl_usd": round(e["cum_pnl_usd"], 4),
            }
        return out

    def record_execution_tca(
        self,
        *,
        client_order_id: str,
        trading_pair: str,
        side: str,
        intended_order_type: str,
        final_order_type: str,
        signal_mid_price: float,
        requested_qty: float,
        filled_qty: float,
        notional_usd: float,
        order_price: Optional[float] = None,
        avg_fill_price: Optional[float] = None,
        fee_usd: float = 0.0,
        slippage_bps: Optional[float] = None,
        maker_filled: int = 0,
        maker_timed_out: int = 0,
        latency_ms: Optional[float] = None,
        is_spot: int = 0,
        timestamp_s: Optional[float] = None,
        config_file_path: str = "conf_okx_multi.yml",
    ) -> None:
        ts_ms = int((timestamp_s if timestamp_s is not None else time.time()) * 1000)
        with self.session() as sess:
            row = sess.get(ExecutionTcaRow, client_order_id)
            if row is None:
                sess.add(
                    ExecutionTcaRow(
                        client_order_id=client_order_id,
                        timestamp=ts_ms,
                        config_file_path=config_file_path,
                        trading_pair=trading_pair,
                        is_spot=int(is_spot),
                        side=side,
                        intended_order_type=intended_order_type,
                        final_order_type=final_order_type,
                        signal_mid_price=float(signal_mid_price),
                        order_price=float(order_price) if order_price is not None else None,
                        avg_fill_price=float(avg_fill_price) if avg_fill_price is not None else None,
                        requested_qty=float(requested_qty),
                        filled_qty=float(filled_qty),
                        notional_usd=float(notional_usd),
                        fee_usd=float(fee_usd),
                        slippage_bps=float(slippage_bps) if slippage_bps is not None else None,
                        maker_filled=int(maker_filled),
                        maker_timed_out=int(maker_timed_out),
                        latency_ms=float(latency_ms) if latency_ms is not None else None,
                    )
                )
            else:
                row.timestamp = ts_ms
                row.final_order_type = final_order_type
                row.avg_fill_price = float(avg_fill_price) if avg_fill_price is not None else None
                row.filled_qty = float(filled_qty)
                row.notional_usd = float(notional_usd)
                row.fee_usd = float(fee_usd)
                row.slippage_bps = float(slippage_bps) if slippage_bps is not None else None
                row.maker_filled = int(maker_filled)
                row.maker_timed_out = int(maker_timed_out)
                row.latency_ms = float(latency_ms) if latency_ms is not None else None
            sess.commit()

    def get_execution_tca_summary(
        self,
        *,
        days: Optional[float] = None,
        config_file_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self.session() as sess:
            q = sess.query(ExecutionTcaRow)
            if config_file_path:
                q = q.filter(ExecutionTcaRow.config_file_path == config_file_path)
            if days is not None and days > 0:
                cutoff_ms = int((time.time() - days * 86400.0) * 1000)
                q = q.filter(ExecutionTcaRow.timestamp >= cutoff_ms)
            rows = list(q.order_by(ExecutionTcaRow.timestamp.asc()).all())
        total_orders = len(rows)
        filled_orders = sum(1 for r in rows if r.filled_qty > 0)
        maker_attempts = sum(1 for r in rows if r.intended_order_type == "LIMIT_MAKER")
        maker_fills = sum(1 for r in rows if r.maker_filled)
        maker_timeouts = sum(1 for r in rows if r.maker_timed_out)
        total_notional = sum(float(r.notional_usd or 0.0) for r in rows)
        total_fee = sum(float(r.fee_usd or 0.0) for r in rows)
        slip_vals = [float(r.slippage_bps) for r in rows if r.slippage_bps is not None and r.filled_qty > 0]
        w_slip_num = sum(
            float(r.slippage_bps) * float(r.notional_usd)
            for r in rows
            if r.slippage_bps is not None and r.filled_qty > 0 and r.notional_usd > 0
        )
        w_slip_den = sum(
            float(r.notional_usd)
            for r in rows
            if r.slippage_bps is not None and r.filled_qty > 0 and r.notional_usd > 0
        )
        lat_vals = [float(r.latency_ms) for r in rows if r.latency_ms is not None]
        return {
            "total_orders": total_orders,
            "filled_orders": filled_orders,
            "maker_attempts": maker_attempts,
            "maker_fills": maker_fills,
            "maker_fill_rate": round(maker_fills / maker_attempts, 4) if maker_attempts > 0 else None,
            "maker_timeouts": maker_timeouts,
            "avg_slippage_bps": round(sum(slip_vals) / len(slip_vals), 3) if slip_vals else None,
            "weighted_slippage_bps": round(w_slip_num / w_slip_den, 3) if w_slip_den > 0 else None,
            "total_notional_usd": round(total_notional, 2),
            "total_fee_usd": round(total_fee, 4),
            "avg_latency_ms": round(sum(lat_vals) / len(lat_vals), 1) if lat_vals else None,
        }
