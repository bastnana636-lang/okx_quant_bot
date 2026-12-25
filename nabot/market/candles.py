"""Shared multi-pair, multi-timeframe OKX candle cache over a single Business WebSocket.

Directly lifts OKX v5 candle REST pagination (before/after ms timestamps, reverse ordering)
and WS candle frame parsing from okx_perpetual_candles.py, multiplexing all 44 feeds
(11 pairs x 4 intervals) onto ONE single WebSocket connection.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from nabot.okx import constants as C
from nabot.okx.client import OKXPerpClient, inst_id_to_pair, pair_to_inst_id
from nabot.okx.ws import OKXWebSocketStream
from nabot.types import CandlesConfig

logger = logging.getLogger(__name__)

CANDLE_COLUMNS = [
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_asset_volume",
    "n_trades",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
]


def ensure_timestamp_seconds(ts_raw: Any) -> float:
    ts = float(ts_raw)
    if ts > 1e12:
        return ts / 1000.0
    return ts


def parse_okx_candle_row(row: Sequence[Any]) -> List[float]:
    """Parse one OKX candle array [ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm]."""
    return [
        ensure_timestamp_seconds(row[0]),
        float(row[1]),
        float(row[2]),
        float(row[3]),
        float(row[4]),
        float(row[6]) if len(row) > 6 else float(row[5]),
        float(row[7]) if len(row) > 7 else 0.0,
        0.0,
        0.0,
        0.0,
    ]


class CandleSeries:
    """Bounded chronological OHLCV buffer for one (trading_pair, interval)."""

    def __init__(self, trading_pair: str, interval: str, max_records: int):
        self.trading_pair = trading_pair
        self.interval = interval
        self.interval_s = C.INTERVAL_SECONDS[interval]
        self.max_records = max_records
        self._candles: deque[List[float]] = deque(maxlen=max_records)
        self.last_update_time: float = 0.0

    @property
    def last_timestamp(self) -> Optional[float]:
        if not self._candles:
            return None
        return float(self._candles[-1][0])

    @property
    def ready(self) -> bool:
        return len(self._candles) >= max(1, self.max_records - 2)

    def __len__(self) -> int:
        return len(self._candles)

    def upsert_row(self, row: List[float]) -> None:
        ts = row[0]
        if not self._candles:
            self._candles.append(row)
        elif ts > self._candles[-1][0]:
            self._candles.append(row)
        elif ts == self._candles[-1][0]:
            self._candles[-1] = row
        else:
            # Out-of-order historical backfill: merge and sort once
            merged = {r[0]: r for r in self._candles}
            merged[ts] = row
            ordered = [merged[k] for k in sorted(merged.keys())[-self.max_records :]]
            self._candles = deque(ordered, maxlen=self.max_records)
        self.last_update_time = time.time()

    def load_bulk(self, rows: List[List[float]]) -> None:
        if not rows:
            return
        merged = {r[0]: r for r in self._candles}
        for row in rows:
            merged[row[0]] = row
        ordered = [merged[k] for k in sorted(merged.keys())[-self.max_records :]]
        self._candles = deque(ordered, maxlen=self.max_records)
        self.last_update_time = time.time()

    def as_array(self, cols: int = 5) -> np.ndarray:
        if not self._candles:
            return np.empty((0, cols), dtype=np.float64)
        arr = np.asarray(list(self._candles), dtype=np.float64)
        return arr[:, : min(cols, arr.shape[1])]

    @property
    def candles_df(self) -> pd.DataFrame:
        if not self._candles:
            return pd.DataFrame(columns=CANDLE_COLUMNS)
        df = pd.DataFrame(list(self._candles), columns=CANDLE_COLUMNS)
        return df.sort_values("timestamp").reset_index(drop=True)


class SharedCandleStore:
    """Preloads historical candles via REST and streams live updates over ONE Business WS."""

    def __init__(self, okx_client: OKXPerpClient, configs: Sequence[CandlesConfig]):
        self.okx = okx_client
        self.series: Dict[Tuple[str, str], CandleSeries] = {}
        for cfg in configs:
            key = (cfg.trading_pair, cfg.interval)
            existing = self.series.get(key)
            if existing is None or cfg.max_records > existing.max_records:
                self.series[key] = CandleSeries(cfg.trading_pair, cfg.interval, cfg.max_records)
        self._ws: Optional[OKXWebSocketStream] = None

    @property
    def ready(self) -> bool:
        return bool(self.series) and all(s.ready for s in self.series.values())

    def get(self, trading_pair: str, interval: str) -> Optional[CandleSeries]:
        return self.series.get((trading_pair, interval))

    def feeds_by_key(self, connector_name: str = C.EXCHANGE_NAME) -> Dict[str, CandleSeries]:
        """Expose dict keyed as '<connector>_<pair>_<interval>' matching legacy regime cache."""
        return {
            f"{connector_name}_{pair}_{interval}": ser
            for (pair, interval), ser in self.series.items()
        }

    async def start(self) -> None:
        # Start ONE Business WS for all (pair, interval) channels
        subs = [
            {"channel": f"candle{C.CANDLE_INTERVALS[interval]}", "instId": pair_to_inst_id(pair)}
            for (pair, interval) in sorted(self.series.keys())
        ]
        ws_url = C.WSS_BUSINESS_URLS.get(self.okx.domain, C.WSS_BUSINESS_URLS[C.DEFAULT_DOMAIN])
        self._ws = OKXWebSocketStream(
            name="okx-candles",
            url=ws_url,
            subscriptions=subs,
            on_message=self._handle_ws_message,
            on_reconnect=self._backfill_recent_all,
            session=self.okx._session,
        )
        self._ws.start()
        await self.preload_all()

    async def stop(self) -> None:
        if self._ws is not None:
            await self._ws.stop()
            self._ws = None

    async def preload_all(self, concurrency: int = 6) -> None:
        sem = asyncio.Semaphore(concurrency)

        async def _load_one(ser: CandleSeries) -> None:
            async with sem:
                try:
                    rows = await self.fetch_historical_candles(ser.trading_pair, ser.interval, ser.max_records)
                    ser.load_bulk(rows)
                except Exception as exc:
                    logger.warning("Failed to preload candles %s %s: %s", ser.trading_pair, ser.interval, exc)

        await asyncio.gather(*(_load_one(ser) for ser in self.series.values()))

    async def _backfill_recent_all(self) -> None:
        """After WS reconnect, fetch the latest 10 candles per series to close any gap."""
        sem = asyncio.Semaphore(6)

        async def _fill(ser: CandleSeries) -> None:
            async with sem:
                try:
                    rows = await self.fetch_historical_candles(ser.trading_pair, ser.interval, min(10, ser.max_records))
                    ser.load_bulk(rows)
                except Exception as exc:
                    logger.warning("Reconnect candle backfill failed for %s %s: %s", ser.trading_pair, ser.interval, exc)

        await asyncio.gather(*(_fill(ser) for ser in self.series.values()))

    async def backfill_stale_or_incomplete(self, now: Optional[float] = None, concurrency: int = 4) -> int:
        """Re-fetch any candle series that is incomplete or stale beyond interval_s + 120s."""
        ts_now = time.time() if now is None else now
        targets: List[Tuple[CandleSeries, int]] = []
        for ser in self.series.values():
            if not ser.ready:
                targets.append((ser, ser.max_records))
            elif ser.last_timestamp is not None and (ts_now - ser.last_timestamp - ser.interval_s) > (ser.interval_s + 120.0):
                targets.append((ser, min(20, ser.max_records)))
        if not targets:
            return 0
        sem = asyncio.Semaphore(concurrency)
        updated = 0

        async def _heal(ser: CandleSeries, limit: int) -> None:
            nonlocal updated
            async with sem:
                try:
                    rows = await self.fetch_historical_candles(ser.trading_pair, ser.interval, limit)
                    if rows:
                        ser.load_bulk(rows)
                        updated += 1
                except Exception as exc:
                    logger.warning("Candle health backfill failed for %s %s: %s", ser.trading_pair, ser.interval, exc)

        await asyncio.gather(*(_heal(ser, limit) for ser, limit in targets))
        return updated

    async def fetch_historical_candles(
        self,
        trading_pair: str,
        interval: str,
        limit: int,
    ) -> List[List[float]]:
        """Paginate GET /api/v5/market/candles backwards using OKX 'after' cursor (ms)."""
        inst_id = pair_to_inst_id(trading_pair)
        bar = C.CANDLE_INTERVALS[interval]
        collected: Dict[float, List[float]] = {}
        after_ms: Optional[int] = None
        max_pages = max(1, (limit // C.MAX_CANDLES_PER_REST) + 2)

        for _ in range(max_pages):
            req_limit = min(C.MAX_CANDLES_PER_REST, max(limit - len(collected) + 2, 10))
            params: Dict[str, Any] = {
                "instId": inst_id,
                "bar": bar,
                "limit": str(req_limit),
            }
            if after_ms is not None:
                params["after"] = str(after_ms)
            resp = await self.okx.rest_request("GET", C.EP_CANDLES, params=params)
            raw_rows = resp.get("data") or []
            if not raw_rows:
                break
            oldest_ms: Optional[int] = None
            for raw in raw_rows:
                parsed = parse_okx_candle_row(raw)
                collected[parsed[0]] = parsed
                raw_ms = int(float(raw[0]))
                if oldest_ms is None or raw_ms < oldest_ms:
                    oldest_ms = raw_ms
            if len(collected) >= limit or oldest_ms is None or len(raw_rows) < req_limit:
                break
            after_ms = oldest_ms

        ordered = [collected[k] for k in sorted(collected.keys())[-limit:]]
        return ordered

    async def _handle_ws_message(self, payload: Dict[str, Any]) -> None:
        arg = payload.get("arg") or {}
        channel = str(arg.get("channel") or "")
        inst_id = str(arg.get("instId") or "")
        data = payload.get("data") or []
        if not channel.startswith("candle") or not inst_id or not data:
            return
        bar_str = channel[len("candle") :]
        interval = next((k for k, v in C.CANDLE_INTERVALS.items() if v == bar_str), None)
        if interval is None:
            return
        pair = inst_id_to_pair(inst_id)
        ser = self.series.get((pair, interval))
        if ser is None:
            return
        for raw_row in data:
            ser.upsert_row(parse_okx_candle_row(raw_row))
