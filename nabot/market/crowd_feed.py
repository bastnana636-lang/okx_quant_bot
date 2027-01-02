"""Strictly causal async Binance Futures public account-ratio feed for V10_Mix35x_Clean.

Fetches hourly free positioning metrics across the wide universe:
  - ``globalLongShortAccountRatio`` (limit=220, supports 168h smoothed ``crowd_glob_168``)
  - ``topLongShortAccountRatio``    (limit=120, supports 72h smoothed ``crowd_top_72``)

Causal & fail-safe guarantees:
  - Every hourly observation stamped at UTC hour H becomes visible ONLY with a +1h
    dissemination shift (matching the V10 backtest's ``shift(1)`` on metrics before the
    bar-close decision, for total ``shift(2)`` zero-lookahead parity).
  - If fewer than ``MIN_VALID_COINS`` coins are fresh (age <= ``STALE_AFTER_HOURS``),
    returns all-NaN matrices so ``xsec_crowd_engine`` degrades cleanly to 0 weight.
  - Network/HTTP/parse errors are logged as warnings and never raise into the trading loop.
  - Persists an atomic JSON cache on disk for fast cold starts across restarts.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import aiohttp
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

BN_GLOB_LS_URL = "https://fapi.binance.com/futures/data/globalLongShortAccountRatio"
BN_TOP_ACC_LS_URL = "https://fapi.binance.com/futures/data/topLongShortAccountRatio"
OKX_LS_RATIO_URL = "https://www.okx.com/api/v5/rubik/stat/contracts/long-short-account-ratio"

DISSEMINATION_LAG_HOURS = 1  # matches backtest metrics.shift(1) before completed-bar decision
STALE_AFTER_HOURS = 12.0
MIN_VALID_COINS = 8
GLOB_LIMIT = 220
TOP_LIMIT = 120
DEFAULT_CACHE_PATH = Path("data/crowd_metrics_cache.json")


def _extract_base(pair: str) -> str:
    return str(pair).split("-", 1)[0].upper().strip()


class CrowdMetricsFeed:
    """Async causal Binance Futures public L/S account ratio feed with disk cache."""

    def __init__(
        self,
        universe_pairs: Sequence[str],
        *,
        cache_path: Optional[Path] = None,
        proxy: Optional[str] = None,
        timeout_s: float = 15.0,
        concurrency: int = 6,
    ) -> None:
        self.universe_pairs: List[str] = list(dict.fromkeys(_extract_base(p) for p in universe_pairs if str(p).strip()))
        self.cache_path = Path(cache_path) if cache_path is not None else DEFAULT_CACHE_PATH
        self.proxy = proxy if proxy is not None else (
            os.environ.get("OKX_HTTP_PROXY")
            or os.environ.get("HTTPS_PROXY")
            or os.environ.get("https_proxy")
            or os.environ.get("HTTP_PROXY")
            or os.environ.get("http_proxy")
        )
        self.timeout_s = float(timeout_s)
        self.concurrency = max(1, int(concurrency))

        # coin -> {hour_ts_s: ratio_float}
        self._glob_ls: Dict[str, Dict[int, float]] = {}
        self._top_acc_ls: Dict[str, Dict[int, float]] = {}
        self._last_refresh_ts: float = 0.0
        self._last_error: Optional[str] = None
        self._source_mode: str = "init"
        self._degraded_since: Optional[float] = None
        self._refresh_lock = asyncio.Lock()

        self._load_cache()

    @property
    def last_refresh_ts(self) -> float:
        return self._last_refresh_ts

    def _latest_obs_ts(self, store: Dict[str, Dict[int, float]]) -> Optional[int]:
        latest: Optional[int] = None
        for mp in store.values():
            if mp:
                mx = max(mp.keys())
                if latest is None or mx > latest:
                    latest = mx
        return latest

    def _fresh_coin_count(self, store: Dict[str, Dict[int, float]], now_s: float) -> int:
        cutoff = now_s - STALE_AFTER_HOURS * 3600.0
        return sum(1 for mp in store.values() if mp and max(mp.keys()) >= cutoff)

    @property
    def ready(self) -> bool:
        now_s = time.time()
        # Allow OKX Rubik fallback (which populates _glob_ls only) to keep xsec_crowd active
        # via crowd_glob_168 instead of permanently stalling when Binance is geo-blocked.
        return self._fresh_coin_count(self._glob_ls, now_s) >= MIN_VALID_COINS

    def _load_cache(self) -> None:
        if not self.cache_path.is_file():
            return
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            self._last_refresh_ts = float(raw.get("last_refresh_ts") or 0.0)
            for attr, key in (("_glob_ls", "glob_ls"), ("_top_acc_ls", "top_acc_ls")):
                parsed: Dict[str, Dict[int, float]] = {}
                for coin, mp in (raw.get(key) or {}).items():
                    if isinstance(mp, dict):
                        c_mp = {int(k): float(v) for k, v in mp.items() if float(v) > 0.0 and np.isfinite(float(v))}
                        if c_mp:
                            parsed[str(coin).upper()] = c_mp
                setattr(self, attr, parsed)
        except Exception as exc:
            logger.warning("CrowdMetricsFeed failed to load cache %s: %s", self.cache_path, exc)

    def _save_cache(self) -> None:
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(".tmp")
            payload = {
                "last_refresh_ts": self._last_refresh_ts,
                "glob_ls": {c: {str(k): v for k, v in sorted(mp.items())[-300:]} for c, mp in self._glob_ls.items()},
                "top_acc_ls": {c: {str(k): v for k, v in sorted(mp.items())[-200:]} for c, mp in self._top_acc_ls.items()},
            }
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp, self.cache_path)
        except Exception as exc:
            logger.warning("CrowdMetricsFeed failed to save cache %s: %s", self.cache_path, exc)

    async def _fetch_series(
        self,
        session: aiohttp.ClientSession,
        url: str,
        coin: str,
        limit: int,
    ) -> Tuple[str, Dict[int, float]]:
        params = {"symbol": f"{coin}USDT", "period": "1h", "limit": str(limit)}
        async with session.get(url, params=params, proxy=self.proxy) as resp:
            if resp.status in (400, 404):
                return coin, {}
            resp.raise_for_status()
            rows = await resp.json()
        out: Dict[int, float] = {}
        if isinstance(rows, list):
            for r in rows:
                try:
                    ts_s = (int(r["timestamp"]) // 1000 // 3600) * 3600
                    val = float(r["longShortRatio"])
                    if val > 0.0 and np.isfinite(val):
                        out[ts_s] = val
                except (KeyError, TypeError, ValueError):
                    continue
        return coin, out

    async def _fetch_okx_ls_series(
        self,
        session: aiohttp.ClientSession,
        coin: str,
    ) -> Tuple[str, Dict[int, float]]:
        out: Dict[int, float] = {}
        end_ms: Optional[int] = None
        # Fetch up to 2 pages (~190 hourly bars) so crowd_glob_168 (rolling 168h) has full history.
        for _ in range(2):
            params: Dict[str, str] = {"ccy": coin, "period": "1H"}
            if end_ms is not None:
                params["end"] = str(end_ms)
            async with session.get(OKX_LS_RATIO_URL, params=params, proxy=self.proxy) as resp:
                if resp.status in (400, 404):
                    break
                resp.raise_for_status()
                payload = await resp.json()
            rows = payload.get("data") if isinstance(payload, dict) else None
            if not isinstance(rows, list) or not rows:
                break
            oldest_ms: Optional[int] = None
            for r in rows:
                try:
                    # OKX Rubik format: [ts_ms, ratio]
                    raw_ms = int(r[0])
                    ts_s = (raw_ms // 1000 // 3600) * 3600
                    val = float(r[1])
                    if val > 0.0 and np.isfinite(val):
                        out[ts_s] = val
                    if oldest_ms is None or raw_ms < oldest_ms:
                        oldest_ms = raw_ms
                except (IndexError, TypeError, ValueError):
                    continue
            if oldest_ms is None or len(rows) < 50:
                break
            end_ms = oldest_ms - 1
        return coin, out

    async def refresh(self) -> bool:
        """Fetch latest hourly global & top-account L/S ratios across all universe coins."""
        async with self._refresh_lock:
            sem = asyncio.Semaphore(self.concurrency)
            timeout = aiohttp.ClientTimeout(total=self.timeout_s)
            ok_glob = 0
            ok_top = 0
            errors: List[str] = []
            used_okx_fallback = False

            async def _fetch_one(session: aiohttp.ClientSession, coin: str) -> None:
                nonlocal ok_glob, ok_top
                async with sem:
                    try:
                        _, g_map = await self._fetch_series(session, BN_GLOB_LS_URL, coin, GLOB_LIMIT)
                        if g_map:
                            buf = self._glob_ls.setdefault(coin, {})
                            buf.update(g_map)
                            if len(buf) > 360:
                                for k in sorted(buf.keys())[: len(buf) - 360]:
                                    buf.pop(k, None)
                            ok_glob += 1
                    except Exception as exc:
                        errors.append(f"{coin}.glob:{exc}")
                    try:
                        _, t_map = await self._fetch_series(session, BN_TOP_ACC_LS_URL, coin, TOP_LIMIT)
                        if t_map:
                            buf = self._top_acc_ls.setdefault(coin, {})
                            buf.update(t_map)
                            if len(buf) > 240:
                                for k in sorted(buf.keys())[: len(buf) - 240]:
                                    buf.pop(k, None)
                            ok_top += 1
                    except Exception as exc:
                        errors.append(f"{coin}.top:{exc}")

            async def _fetch_okx_one(session: aiohttp.ClientSession, coin: str) -> None:
                nonlocal ok_glob
                async with sem:
                    try:
                        _, g_map = await self._fetch_okx_ls_series(session, coin)
                        if g_map:
                            buf = self._glob_ls.setdefault(coin, {})
                            buf.update(g_map)
                            if len(buf) > 360:
                                for k in sorted(buf.keys())[: len(buf) - 360]:
                                    buf.pop(k, None)
                            ok_glob += 1
                    except Exception as exc:
                        errors.append(f"{coin}.okx:{exc}")

            try:
                async with aiohttp.ClientSession(timeout=timeout, headers={"User-Agent": "nabot-v10/1.0"}) as session:
                    await asyncio.gather(*(_fetch_one(session, c) for c in self.universe_pairs))
                    if ok_glob < MIN_VALID_COINS:
                        used_okx_fallback = True
                        logger.warning(
                            "CrowdMetricsFeed Binance glob_ls returned %d/%d; falling back to OKX Rubik",
                            ok_glob, len(self.universe_pairs),
                        )
                        await asyncio.gather(*(_fetch_okx_one(session, c) for c in self.universe_pairs))
                now_ts = time.time()
                self._last_refresh_ts = now_ts
                is_healthy = ok_glob >= MIN_VALID_COINS and ok_top >= MIN_VALID_COINS
                if is_healthy:
                    self._last_error = None
                    self._source_mode = "okx_fallback" if used_okx_fallback else "binance"
                    self._degraded_since = None
                else:
                    if used_okx_fallback and ok_glob >= MIN_VALID_COINS:
                        self._source_mode = "okx_fallback"
                    else:
                        self._source_mode = "degraded"
                    if self._degraded_since is None:
                        self._degraded_since = now_ts
                    if errors:
                        self._last_error = errors[0][:120]
                self._save_cache()
                logger.info(
                    "CrowdMetricsFeed refreshed (%s): glob=%d/%d top_acc=%d/%d (errors=%d)",
                    self._source_mode, ok_glob, len(self.universe_pairs), ok_top, len(self.universe_pairs), len(errors),
                )
                return is_healthy
            except Exception as exc:
                now_ts = time.time()
                self._last_error = str(exc)[:120]
                self._source_mode = "degraded"
                if self._degraded_since is None:
                    self._degraded_since = now_ts
                logger.warning("CrowdMetricsFeed refresh failed (degrading cleanly): %s", exc)
                return False

    def _build_matrix(
        self,
        store: Dict[str, Dict[int, float]],
        index: pd.DatetimeIndex,
        cols: Sequence[str],
        *,
        now_s: Optional[float] = None,
    ) -> pd.DataFrame:
        out = pd.DataFrame(np.nan, index=index, columns=list(cols), dtype=np.float64)
        if len(index) == 0 or not store:
            return out
        ref_now = float(index[-1].timestamp()) if now_s is None else float(now_s)
        if self._fresh_coin_count(store, ref_now) < MIN_VALID_COINS:
            return out

        lag_s = DISSEMINATION_LAG_HOURS * 3600
        for pair in cols:
            coin = _extract_base(pair)
            mp = store.get(coin)
            if not mp:
                continue
            # Strictly causal: observation stamped at hour H becomes visible at H + DISSEMINATION_LAG_HOURS
            shifted = {pd.Timestamp(int(k) + lag_s, unit="s", tz="UTC"): float(v) for k, v in mp.items()}
            ser = pd.Series(shifted, dtype=np.float64).sort_index()
            out[pair] = ser.reindex(index).to_numpy(dtype=np.float64)
        return out

    def glob_ls_matrix(self, index: pd.DatetimeIndex, cols: Sequence[str], *, now_s: Optional[float] = None) -> pd.DataFrame:
        return self._build_matrix(self._glob_ls, index, cols, now_s=now_s)

    def top_acc_ls_matrix(self, index: pd.DatetimeIndex, cols: Sequence[str], *, now_s: Optional[float] = None) -> pd.DataFrame:
        return self._build_matrix(self._top_acc_ls, index, cols, now_s=now_s)

    def get_status(self, now_s: Optional[float] = None) -> Dict[str, Any]:
        ts_now = time.time() if now_s is None else float(now_s)
        glob_n = self._fresh_coin_count(self._glob_ls, ts_now)
        top_n = self._fresh_coin_count(self._top_acc_ls, ts_now)
        latest_g = self._latest_obs_ts(self._glob_ls)
        latest_t = self._latest_obs_ts(self._top_acc_ls)
        ready = glob_n >= MIN_VALID_COINS
        stale = not ready
        degraded = (glob_n < MIN_VALID_COINS) or (top_n < MIN_VALID_COINS)
        return {
            "ready": ready,
            "stale": stale,
            "source_mode": self._source_mode,
            "degraded_since": self._degraded_since,
            "degraded_s": round(max(0.0, ts_now - self._degraded_since), 1) if (degraded and self._degraded_since is not None) else 0.0,
            "glob_coins": glob_n,
            "top_acc_coins": top_n,
            "coins_covered": glob_n if self._source_mode == "okx_fallback" else min(glob_n, top_n),
            "universe_size": len(self.universe_pairs),
            "latest_glob_ts": latest_g,
            "latest_top_ts": latest_t,
            "last_refresh_ts": self._last_refresh_ts or None,
            "last_error": self._last_error,
        }
