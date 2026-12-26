"""Wide-universe 1H OKX data feed (OHLCV + funding history + mark/index premium).

Provides a strictly causal completed-1H-bar panel across the 35-coin V3.1 universe
for ``Xsec4TrancheEngine``, ``TsmomLongOnlyEngine``, and ``DeltaNeutralCarryEngine``.
Filters dynamically against live ``okx.trading_rules`` so delisted pairs never block startup.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from nabot.okx import constants as C
from nabot.okx.client import OKXPerpClient, pair_to_inst_id
from nabot.types import BookTicker

logger = logging.getLogger(__name__)

DEFAULT_HISTORY_BARS = 740
FUNDING_ROUND_S = 3600


class Wide1HDataFeed:
    """Maintains 1H bars, funding rates, and mark/index basis premiums for V3.1 wide universe."""

    def __init__(
        self,
        okx_client: OKXPerpClient,
        universe_pairs: Sequence[str],
        *,
        history_bars: int = DEFAULT_HISTORY_BARS,
    ) -> None:
        self.okx = okx_client
        self.requested_pairs: List[str] = list(dict.fromkeys(universe_pairs))
        self.active_pairs: List[str] = []
        self.history_bars = max(400, int(history_bars))

        # pair -> {hour_ts_s: (o, h, l, c, vol_base, quote_vol)}
        self._bars: Dict[str, Dict[int, Tuple[float, float, float, float, float, float]]] = {}
        # pair -> {rounded_hour_ts_s: funding_rate}
        self._funding: Dict[str, Dict[int, float]] = {}
        # pair -> {hour_ts_s: premium}
        self._premiums: Dict[str, Dict[int, float]] = {}
        # Latest live tickers
        self.swap_tickers: Dict[str, BookTicker] = {}
        self.spot_tickers: Dict[str, BookTicker] = {}
        self.last_refresh_ts: float = 0.0
        self.last_completed_hour: Optional[int] = None
        self._preload_in_progress: bool = False

    @property
    def ready(self) -> bool:
        if self._preload_in_progress or not self.active_pairs:
            return False
        btc_bars = self._bars.get("BTC-USDT", {})
        if len(btc_bars) < 721:
            return False
        min_pairs_needed = min(len(self.active_pairs), max(4, int(len(self.active_pairs) * 0.8)))
        loaded_ok = sum(1 for p in self.active_pairs if len(self._bars.get(p, {})) >= 200)
        return loaded_ok >= min_pairs_needed

    def resolve_active_pairs(self) -> List[str]:
        """Keep only requested pairs that are currently live OKX linear USDT SWAPs."""
        if not self.okx.trading_rules:
            self.active_pairs = list(self.requested_pairs)
        else:
            self.active_pairs = [p for p in self.requested_pairs if p in self.okx.trading_rules]
        missing = sorted(set(self.requested_pairs) - set(self.active_pairs))
        if missing:
            logger.warning("Wide1HDataFeed skipping %d unlisted OKX SWAP pairs: %s", len(missing), missing)
        return list(self.active_pairs)

    async def _fetch_1h_bars(self, pair: str, limit: int) -> List[Tuple[int, float, float, float, float, float, float]]:
        inst_id = pair_to_inst_id(pair)
        collected: Dict[int, Tuple[float, float, float, float, float, float]] = {}
        after_ms: Optional[int] = None
        max_pages = max(1, (limit // C.MAX_CANDLES_PER_REST) + 2)
        for _ in range(max_pages):
            req_limit = min(C.MAX_CANDLES_PER_REST, max(limit - len(collected) + 2, 10))
            params: Dict[str, Any] = {"instId": inst_id, "bar": "1H", "limit": str(req_limit)}
            if after_ms is not None:
                params["after"] = str(after_ms)
            resp = await self.okx.rest_request("GET", C.EP_CANDLES, params=params)
            rows = resp.get("data") or []
            if not rows:
                break
            oldest_ms: Optional[int] = None
            for r in rows:
                ts_ms = int(float(r[0]))
                ts_s = (ts_ms // 1000 // FUNDING_ROUND_S) * FUNDING_ROUND_S
                vol_ccy = float(r[6]) if len(r) > 6 and r[6] not in (None, "") else float(r[5])
                qvol = float(r[7]) if len(r) > 7 and r[7] not in (None, "") else (vol_ccy * float(r[4]))
                collected[ts_s] = (float(r[1]), float(r[2]), float(r[3]), float(r[4]), vol_ccy, qvol)
                if oldest_ms is None or ts_ms < oldest_ms:
                    oldest_ms = ts_ms
            if len(collected) >= limit or oldest_ms is None or len(rows) < req_limit:
                break
            after_ms = oldest_ms
        keys = sorted(collected.keys())[-limit:]
        return [(k, *collected[k]) for k in keys]

    async def _fetch_funding_history(self, pair: str, limit: int = 100) -> Dict[int, float]:
        resp = await self.okx.rest_request(
            "GET",
            C.EP_FUNDING_RATE_HISTORY,
            params={"instId": pair_to_inst_id(pair), "limit": str(min(100, limit))},
        )
        out: Dict[int, float] = {}
        for r in resp.get("data") or []:
            raw_ts = r.get("fundingTime")
            raw_fr = r.get("fundingRate")
            if raw_ts is None or raw_fr is None:
                continue
            ts_s = int(round(float(raw_ts) / 1000.0 / FUNDING_ROUND_S)) * FUNDING_ROUND_S
            out[ts_s] = float(raw_fr)
        return out

    def _merge_bars(self, pair: str, rows: Sequence[Tuple[int, float, float, float, float, float, float]]) -> None:
        buf = self._bars.setdefault(pair, {})
        for ts_s, o, h, l, c, v, qv in rows:
            buf[ts_s] = (o, h, l, c, v, qv)
        if len(buf) > self.history_bars + 40:
            for k in sorted(buf.keys())[: len(buf) - (self.history_bars + 40)]:
                buf.pop(k, None)

    def _merge_funding(self, pair: str, fmap: Dict[int, float]) -> None:
        buf = self._funding.setdefault(pair, {})
        buf.update(fmap)
        if len(buf) > 400:
            for k in sorted(buf.keys())[: len(buf) - 400]:
                buf.pop(k, None)

    async def _fetch_premium_1h_history(self, pair: str, limit: int = 48) -> Dict[int, float]:
        """Fetch historical 1H mark/index candles and compute causal basis premium ``(mark - index) / index``."""
        req_limit = str(min(100, max(1, int(limit))))
        mark_resp, idx_resp = await asyncio.gather(
            self.okx.rest_request(
                "GET",
                C.EP_MARK_PRICE_CANDLES,
                params={"instId": pair_to_inst_id(pair), "bar": "1H", "limit": req_limit},
            ),
            self.okx.rest_request(
                "GET",
                C.EP_INDEX_CANDLES,
                params={"instId": pair, "bar": "1H", "limit": req_limit},
            ),
        )
        mark_map: Dict[int, float] = {}
        for r in mark_resp.get("data") or []:
            if len(r) < 5:
                continue
            mc = float(r[4])
            if mc <= 0.0 or not np.isfinite(mc):
                continue
            ts_s = (int(float(r[0])) // 1000 // FUNDING_ROUND_S) * FUNDING_ROUND_S
            mark_map[ts_s] = mc
        idx_map: Dict[int, float] = {}
        for r in idx_resp.get("data") or []:
            if len(r) < 5:
                continue
            ic = float(r[4])
            if ic <= 0.0 or not np.isfinite(ic):
                continue
            ts_s = (int(float(r[0])) // 1000 // FUNDING_ROUND_S) * FUNDING_ROUND_S
            idx_map[ts_s] = ic
        out: Dict[int, float] = {}
        for ts_s, mc in mark_map.items():
            ic = idx_map.get(ts_s)
            if ic is not None and ic > 0.0:
                prem = (mc - ic) / ic
                if np.isfinite(prem):
                    out[ts_s] = float(prem)
        return out

    def _merge_premiums(self, pair: str, pmap: Dict[int, float]) -> None:
        if not pmap:
            return
        buf = self._premiums.setdefault(pair, {})
        buf.update(pmap)
        if len(buf) > 240:
            for k in sorted(buf.keys())[: len(buf) - 240]:
                buf.pop(k, None)

    def record_premium_snapshot(self, now_s: float, premiums: Dict[str, float]) -> None:
        hour_ts = (int(now_s) // FUNDING_ROUND_S) * FUNDING_ROUND_S
        for pair, val in premiums.items():
            if not np.isfinite(val):
                continue
            buf = self._premiums.setdefault(pair, {})
            buf[hour_ts] = float(val)
            if len(buf) > 240:
                for k in sorted(buf.keys())[: len(buf) - 240]:
                    buf.pop(k, None)

    async def preload(
        self,
        *,
        pairs_override: Optional[Sequence[str]] = None,
        concurrency: int = 4,
        include_spot_tickers: bool = False,
    ) -> int:
        """Load initial 740h OHLCV, funding history, tickers, and mark/index premiums."""
        if pairs_override is not None:
            self.active_pairs = list(dict.fromkeys(pairs_override))
        else:
            self.resolve_active_pairs()
        self._preload_in_progress = True
        try:
            sem = asyncio.Semaphore(max(1, concurrency))

            async def _load_one(pair: str) -> None:
                async with sem:
                    try:
                        bars = await self._fetch_1h_bars(pair, self.history_bars)
                        self._merge_bars(pair, bars)
                    except Exception as exc:
                        logger.warning("Wide1HDataFeed preload 1H failed for %s: %s", pair, exc)
                    try:
                        fmap = await self._fetch_funding_history(pair, limit=100)
                        self._merge_funding(pair, fmap)
                    except Exception as exc:
                        logger.debug("Wide1HDataFeed preload funding failed for %s: %s", pair, exc)
                    try:
                        pmap = await self._fetch_premium_1h_history(pair, limit=48)
                        self._merge_premiums(pair, pmap)
                    except Exception as exc:
                        logger.debug("Wide1HDataFeed preload basis failed for %s: %s", pair, exc)

            await asyncio.gather(*(_load_one(p) for p in self.active_pairs))
            await self.refresh_tickers_and_premiums(include_spot_tickers=include_spot_tickers)
            now_s = time.time()
            self.last_refresh_ts = now_s
            self.last_completed_hour = ((int(now_s) // FUNDING_ROUND_S) - 1) * FUNDING_ROUND_S
            return sum(1 for p in self.active_pairs if len(self._bars.get(p, {})) >= 200)
        finally:
            self._preload_in_progress = False

    async def refresh_tickers_and_premiums(self, *, include_spot_tickers: bool = False) -> None:
        now_s = time.time()
        try:
            self.swap_tickers = await self.okx.fetch_swap_tickers_all()
        except Exception as exc:
            logger.warning("Wide1HDataFeed SWAP tickers refresh failed: %s", exc)
        if include_spot_tickers:
            try:
                self.spot_tickers = await self.okx.fetch_spot_tickers()
            except Exception as exc:
                logger.warning("Wide1HDataFeed SPOT tickers refresh failed: %s", exc)
        try:
            prems = await self.okx.fetch_mark_and_index_premiums()
            self.record_premium_snapshot(now_s, prems)
        except Exception as exc:
            logger.debug("Wide1HDataFeed mark/index premium refresh failed: %s", exc)

    async def refresh_latest(self, *, concurrency: int = 4, include_spot_tickers: bool = False) -> None:
        """Lightweight hourly refresh: latest 5 1H bars + recent funding + tickers/premiums."""
        if not self.active_pairs:
            self.resolve_active_pairs()
        sem = asyncio.Semaphore(max(1, concurrency))

        async def _upd(pair: str) -> None:
            async with sem:
                try:
                    bars = await self._fetch_1h_bars(pair, 5)
                    self._merge_bars(pair, bars)
                except Exception as exc:
                    logger.debug("Wide1HDataFeed refresh 1H failed for %s: %s", pair, exc)
                try:
                    fmap = await self._fetch_funding_history(pair, limit=12)
                    self._merge_funding(pair, fmap)
                except Exception as exc:
                    logger.debug("Wide1HDataFeed refresh funding failed for %s: %s", pair, exc)
                try:
                    pmap = await self._fetch_premium_1h_history(pair, limit=6)
                    self._merge_premiums(pair, pmap)
                except Exception as exc:
                    logger.debug("Wide1HDataFeed refresh basis failed for %s: %s", pair, exc)

        await asyncio.gather(*(_upd(p) for p in self.active_pairs))
        await self.refresh_tickers_and_premiums(include_spot_tickers=include_spot_tickers)
        now_s = time.time()
        self.last_refresh_ts = now_s
        self.last_completed_hour = ((int(now_s) // FUNDING_ROUND_S) - 1) * FUNDING_ROUND_S

    def build_panel(self, now_s: Optional[float] = None) -> Dict[str, Any]:
        """Build strictly causal completed-1H-bar panel (``bar_start + 3600 <= now_s``)."""
        ts_now = time.time() if now_s is None else float(now_s)
        cutoff_bar_start = int(ts_now) - FUNDING_ROUND_S

        all_hours: set[int] = set()
        for pair in self.active_pairs:
            for h in self._bars.get(pair, {}):
                if h <= cutoff_bar_start:
                    all_hours.add(h)
        if not all_hours:
            empty_idx = pd.DatetimeIndex([], tz="UTC")
            empty_df = pd.DataFrame(index=empty_idx)
            return {
                "index": empty_idx,
                "close": empty_df,
                "high": empty_df,
                "low": empty_df,
                "ret": empty_df,
                "qvol": empty_df,
                "prem": empty_df,
                "fund_rate": empty_df,
            }

        hours_sorted = sorted(all_hours)[-self.history_bars:]
        idx = pd.to_datetime(hours_sorted, unit="s", utc=True)
        h_to_i = {h: i for i, h in enumerate(hours_sorted)}
        n_t = len(hours_sorted)

        cols = [p for p in self.active_pairs if self._bars.get(p)]
        close_d: Dict[str, np.ndarray] = {}
        high_d: Dict[str, np.ndarray] = {}
        low_d: Dict[str, np.ndarray] = {}
        qvol_d: Dict[str, np.ndarray] = {}
        prem_d: Dict[str, np.ndarray] = {}
        fr_d: Dict[str, np.ndarray] = {}

        for pair in cols:
            c_arr = np.full(n_t, np.nan, dtype=np.float64)
            h_arr = np.full(n_t, np.nan, dtype=np.float64)
            l_arr = np.full(n_t, np.nan, dtype=np.float64)
            q_arr = np.full(n_t, np.nan, dtype=np.float64)
            for h, tup in self._bars.get(pair, {}).items():
                row_i = h_to_i.get(h)
                if row_i is not None:
                    h_arr[row_i] = tup[1]
                    l_arr[row_i] = tup[2]
                    c_arr[row_i] = tup[3]
                    q_arr[row_i] = tup[5]
            close_d[pair] = c_arr
            high_d[pair] = h_arr
            low_d[pair] = l_arr
            qvol_d[pair] = q_arr

            # Causal ffill of funding rates settled strictly BEFORE bar end (h + 3600)
            fmap = self._funding.get(pair, {})
            f_arr = np.zeros(n_t, dtype=np.float64)
            if fmap:
                f_keys = sorted(fmap.keys())
                fi = 0
                cur_val = 0.0
                for row_i, h in enumerate(hours_sorted):
                    bar_end_s = h + FUNDING_ROUND_S - 1
                    while fi < len(f_keys) and f_keys[fi] <= bar_end_s:
                        cur_val = fmap[f_keys[fi]]
                        fi += 1
                    f_arr[row_i] = cur_val
            fr_d[pair] = f_arr

            # Premium snapshot (NaN if unavailable so Carry treats missing prem neutrally)
            pmap = self._premiums.get(pair, {})
            p_arr = np.full(n_t, np.nan, dtype=np.float64)
            if pmap:
                for h, pv in pmap.items():
                    row_i = h_to_i.get(h)
                    if row_i is not None:
                        p_arr[row_i] = pv
            prem_d[pair] = p_arr

        close_df = pd.DataFrame(close_d, index=idx)
        high_df = pd.DataFrame(high_d, index=idx)
        low_df = pd.DataFrame(low_d, index=idx)
        qvol_df = pd.DataFrame(qvol_d, index=idx)
        prem_df = pd.DataFrame(prem_d, index=idx)
        fr_df = pd.DataFrame(fr_d, index=idx)
        ret_df = close_df.pct_change(fill_method=None).clip(-0.40, 0.60)

        return {
            "index": idx,
            "close": close_df,
            "high": high_df,
            "low": low_df,
            "ret": ret_df,
            "qvol": qvol_df,
            "prem": prem_df,
            "fund_rate": fr_df,
        }

    def export_premium_cache(self) -> Dict[str, Dict[str, float]]:
        return {pair: {str(h): float(v) for h, v in buf.items()} for pair, buf in self._premiums.items()}

    def import_premium_cache(self, data: Dict[str, Any]) -> None:
        if not isinstance(data, dict):
            return
        for pair, buf in data.items():
            if not isinstance(buf, dict):
                continue
            dst = self._premiums.setdefault(str(pair), {})
            for h_str, val in buf.items():
                try:
                    dst[int(h_str)] = float(val)
                except (TypeError, ValueError):
                    continue
