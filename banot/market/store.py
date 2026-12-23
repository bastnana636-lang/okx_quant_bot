"""Unified MarketDataStore: single Public WS (BBO/Mark/Funding) + SharedCandleStore + async FR history."""

from __future__ import annotations

import asyncio
import logging
import time
from decimal import Decimal
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from banot.market.candles import CandleSeries, SharedCandleStore
from banot.okx import constants as C
from banot.okx.client import OKXPerpClient, _safe_decimal, inst_id_to_pair, pair_to_inst_id
from banot.okx.ws import OKXWebSocketStream
from banot.types import BookTicker, CandlesConfig, FundingInfo, PriceType, TradingRule

logger = logging.getLogger(__name__)


class MarketDataStore:
    """Single source of truth for all market data shared across all trading-pair strategies."""

    def __init__(self, okx_client: OKXPerpClient, candles_configs: Sequence[CandlesConfig]):
        self.okx = okx_client
        self.candles = SharedCandleStore(okx_client, candles_configs)
        self.tickers: Dict[str, BookTicker] = {}
        self.funding_info: Dict[str, FundingInfo] = {}
        self._funding_history_cache: Dict[str, Tuple[float, np.ndarray]] = {}
        self._public_ws: Optional[OKXWebSocketStream] = None

        # Explicit shared cross-pair state (replaces dynamic private attributes on Hummingbot MDP)
        self.regime_cache: Optional[Dict[str, Any]] = None
        self.open_risk_meta: Dict[str, Dict[str, Any]] = {}
        self.xsec_scores: Dict[str, Tuple[float, float]] = {}
        self.equity_state: Optional[Dict[str, Any]] = None

    @property
    def ready(self) -> bool:
        has_tickers = all(
            pair in self.tickers and self.tickers[pair].mid_price > Decimal("0")
            for pair in self.okx.trading_pairs
        )
        return self.okx.ready and self.candles.ready and has_tickers

    @property
    def candles_feeds(self) -> Dict[str, CandleSeries]:
        return self.candles.feeds_by_key(self.okx.name)

    def time(self) -> float:
        return time.time()

    def get_connector(self, _name: str = C.EXCHANGE_NAME) -> OKXPerpClient:
        return self.okx

    def get_trading_rules(self, _connector_name: str, trading_pair: str) -> TradingRule:
        return self.okx.get_trading_rule(trading_pair)

    def quantize_order_price(self, _connector_name: str, trading_pair: str, price: Decimal) -> Decimal:
        return self.okx.quantize_order_price(trading_pair, price)

    def quantize_order_amount(self, _connector_name: str, trading_pair: str, amount: Decimal) -> Decimal:
        return self.okx.quantize_order_amount(trading_pair, amount)

    def get_price_by_type(
        self,
        _connector_name: str,
        trading_pair: str,
        price_type: PriceType = PriceType.MidPrice,
    ) -> Decimal:
        tk = self.tickers.get(trading_pair)
        if tk is None:
            return Decimal("NaN")
        if price_type == PriceType.BestBid:
            return tk.best_bid if tk.best_bid > 0 else Decimal("NaN")
        if price_type == PriceType.BestAsk:
            return tk.best_ask if tk.best_ask > 0 else Decimal("NaN")
        if price_type == PriceType.MarkPrice:
            return tk.mark_price if (tk.mark_price and tk.mark_price > 0) else tk.mid_price
        if price_type == PriceType.LastTrade:
            return tk.last_price if (tk.last_price and tk.last_price > 0) else tk.mid_price
        return tk.mid_price if tk.mid_price > 0 else Decimal("NaN")

    def get_candles_df(
        self,
        _connector_name: str,
        trading_pair: str,
        interval: str,
        max_records: Optional[int] = None,
    ) -> pd.DataFrame:
        ser = self.candles.get(trading_pair, interval)
        if ser is None:
            return pd.DataFrame()
        df = ser.candles_df
        if max_records is not None and len(df) > max_records:
            return df.iloc[-max_records:].reset_index(drop=True)
        return df

    def get_candles_array(self, trading_pair: str, interval: str, cols: int = 5) -> Optional[np.ndarray]:
        ser = self.candles.get(trading_pair, interval)
        if ser is None or len(ser) == 0:
            return None
        return ser.as_array(cols=cols)

    def get_funding_info(self, _connector_name: str, trading_pair: str) -> Optional[FundingInfo]:
        return self.funding_info.get(trading_pair)

    async def get_funding_rate_and_z(self, trading_pair: str, now: Optional[float] = None) -> Tuple[Optional[float], float]:
        """Async live funding rate + causal 90-period rolling z-score (replaces blocking requests.get)."""
        now_s = now if now is not None else time.time()
        finfo = self.funding_info.get(trading_pair)
        fr_val = float(finfo.rate) if (finfo is not None and finfo.rate is not None) else None

        cached = self._funding_history_cache.get(trading_pair)
        if cached is None or (now_s - cached[0]) >= 14400.0:
            rates: Optional[np.ndarray] = None
            try:
                resp = await self.okx.rest_request(
                    "GET",
                    C.EP_FUNDING_RATE_HISTORY,
                    params={"instId": pair_to_inst_id(trading_pair), "limit": "90"},
                )
                rows = resp.get("data") or []
                vals = [float(r["fundingRate"]) for r in rows if r.get("fundingRate") is not None]
                if len(vals) >= 10:
                    rates = np.asarray(vals, dtype=np.float64)
            except Exception as exc:
                logger.debug("Funding history fetch failed for %s: %s", trading_pair, exc)
            if rates is not None:
                self._funding_history_cache[trading_pair] = (now_s, rates)
                cached = (now_s, rates)
            elif cached is not None:
                self._funding_history_cache[trading_pair] = (now_s - 13500.0, cached[1])

        fz_val = 0.0
        if fr_val is not None and cached is not None and len(cached[1]) >= 10:
            hist = cached[1]
            mu = float(np.mean(hist))
            sd = float(np.std(hist))
            if sd > 0.0 or len(hist) >= 10:
                fz_val = (fr_val - mu) / max(sd, 1e-8)
        return fr_val, fz_val

    async def start(self) -> None:
        # 1. Bootstrap initial BBO/tickers & funding rates via REST so data is ready immediately
        await self._bootstrap_tickers_and_funding()

        # 2. Start ONE Public WS for bbo-tbt, mark-price, funding-rate across all trading pairs
        subs: List[Dict[str, Any]] = []
        for pair in self.okx.trading_pairs:
            inst_id = pair_to_inst_id(pair)
            subs.append({"channel": "bbo-tbt", "instId": inst_id})
            subs.append({"channel": "mark-price", "instId": inst_id})
            subs.append({"channel": "funding-rate", "instId": inst_id})

        ws_url = C.WSS_PUBLIC_URLS.get(self.okx.domain, C.WSS_PUBLIC_URLS[C.DEFAULT_DOMAIN])
        self._public_ws = OKXWebSocketStream(
            name="okx-public",
            url=ws_url,
            subscriptions=subs,
            on_message=self._handle_public_ws_message,
            on_reconnect=self._bootstrap_tickers_and_funding,
            session=self.okx._session,
        )
        self._public_ws.start()

        # 3. Start shared candles (1 Business WS + parallel REST preload)
        await self.candles.start()

    async def stop(self) -> None:
        await self.candles.stop()
        if self._public_ws is not None:
            await self._public_ws.stop()
            self._public_ws = None

    async def _bootstrap_tickers_and_funding(self) -> None:
        try:
            resp = await self.okx.rest_request("GET", C.EP_TICKERS, params={"instType": "SWAP"})
            now = time.time()
            wanted = set(self.okx.trading_pairs)
            for t in resp.get("data") or []:
                inst_id = t.get("instId", "")
                pair = inst_id_to_pair(inst_id)
                if pair not in wanted:
                    continue
                bid = _safe_decimal(t.get("bidPx"))
                ask = _safe_decimal(t.get("askPx"))
                last = _safe_decimal(t.get("last"))
                prev = self.tickers.get(pair)
                self.tickers[pair] = BookTicker(
                    trading_pair=pair,
                    best_bid=bid if bid > 0 else (prev.best_bid if prev else last),
                    best_ask=ask if ask > 0 else (prev.best_ask if prev else last),
                    best_bid_size=_safe_decimal(t.get("bidSz")),
                    best_ask_size=_safe_decimal(t.get("askSz")),
                    mark_price=prev.mark_price if prev else (last if last > 0 else None),
                    last_price=last if last > 0 else (prev.last_price if prev else None),
                    updated_at=now,
                )
        except Exception as exc:
            logger.warning("Failed to bootstrap OKX SWAP tickers: %s", exc)

        # Also prefetch current funding rates in parallel
        async def _fetch_fr(pair: str) -> None:
            try:
                resp = await self.okx.rest_request(
                    "GET",
                    C.EP_FUNDING_RATE,
                    params={"instId": pair_to_inst_id(pair)},
                )
                rows = resp.get("data") or []
                if rows:
                    row = rows[0]
                    self.funding_info[pair] = FundingInfo(
                        trading_pair=pair,
                        rate=_safe_decimal(row.get("fundingRate")),
                        next_funding_utc_timestamp=int(row.get("nextFundingTime") or 0) / 1000.0,
                        updated_at=time.time(),
                    )
            except Exception as exc:
                logger.debug("Initial funding rate fetch failed for %s: %s", pair, exc)

        await asyncio.gather(*(_fetch_fr(pair) for pair in self.okx.trading_pairs))

    async def _handle_public_ws_message(self, payload: Dict[str, Any]) -> None:
        arg = payload.get("arg") or {}
        channel = arg.get("channel")
        inst_id = arg.get("instId", "")
        data = payload.get("data") or []
        if not inst_id or not data:
            return
        pair = inst_id_to_pair(inst_id)
        now = time.time()

        if channel == "bbo-tbt":
            row = data[0]
            bids = row.get("bids") or []
            asks = row.get("asks") or []
            prev = self.tickers.get(pair)
            bid = _safe_decimal(bids[0][0], prev.best_bid if prev else Decimal("0")) if bids else (prev.best_bid if prev else Decimal("0"))
            bid_sz = _safe_decimal(bids[0][1], prev.best_bid_size if prev else Decimal("0")) if bids else (prev.best_bid_size if prev else Decimal("0"))
            ask = _safe_decimal(asks[0][0], prev.best_ask if prev else Decimal("0")) if asks else (prev.best_ask if prev else Decimal("0"))
            ask_sz = _safe_decimal(asks[0][1], prev.best_ask_size if prev else Decimal("0")) if asks else (prev.best_ask_size if prev else Decimal("0"))
            self.tickers[pair] = BookTicker(
                trading_pair=pair,
                best_bid=bid,
                best_ask=ask,
                best_bid_size=bid_sz,
                best_ask_size=ask_sz,
                mark_price=prev.mark_price if prev else None,
                last_price=prev.last_price if prev else None,
                updated_at=now,
            )
        elif channel == "mark-price":
            row = data[0]
            mark_px = _safe_decimal(row.get("markPx"))
            prev = self.tickers.get(pair)
            if mark_px > 0:
                self.tickers[pair] = BookTicker(
                    trading_pair=pair,
                    best_bid=prev.best_bid if prev else mark_px,
                    best_ask=prev.best_ask if prev else mark_px,
                    best_bid_size=prev.best_bid_size if prev else Decimal("0"),
                    best_ask_size=prev.best_ask_size if prev else Decimal("0"),
                    mark_price=mark_px,
                    last_price=prev.last_price if prev else mark_px,
                    updated_at=now,
                )
        elif channel == "funding-rate":
            row = data[0]
            self.funding_info[pair] = FundingInfo(
                trading_pair=pair,
                rate=_safe_decimal(row.get("fundingRate")),
                next_funding_utc_timestamp=int(row.get("nextFundingTime") or 0) / 1000.0,
                updated_at=now,
            )
