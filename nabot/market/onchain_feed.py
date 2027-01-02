"""Strictly causal async CoinMetrics Community API feed for V7_CEX_ADR_Blend65.

Fetches free daily on-chain observations (last ~90 days):
  - BTC, ETH: FlowInExUSD, FlowOutExUSD, SplyExNtv, AdrActCnt
  - 19 other CoinMetrics-supported wide-universe coins: AdrActCnt

Causal & fail-safe guarantees:
  - Daily observation for UTC date D becomes visible ONLY at (D + 1d, 02:00 UTC).
  - Observations older than 72h are treated as stale and degrade cleanly to neutral
    (cex_veto_multiplier -> Decimal("1"), adr_act_14d -> NaN).
  - Network/HTTP/parse errors are logged as warnings and never raise into the trading loop.
  - Persists an atomic JSON cache on disk for fast cold starts across restarts.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import aiohttp
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CM_BASE_URL = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
CM_CEX_ASSETS: Tuple[str, ...] = ("BTC", "ETH")
CM_ALL_ASSETS: Tuple[str, ...] = (
    "AAVE", "ADA", "ALGO", "BCH", "BNB", "BTC", "COMP", "CRV",
    "DOGE", "DOT", "ETC", "ETH", "ICP", "LDO", "LINK", "LTC",
    "MANA", "TRX", "UNI", "XRP", "ZEC",
)

CAUSAL_LAG_HOURS = 26  # D 00:00 UTC -> D+1 02:00 UTC (24h close + 2h dissemination buffer)
STALE_AFTER_HOURS = 72.0
LOOKBACK_DAYS = 90
DEFAULT_CACHE_PATH = Path("data/onchain_cache.json")

_DEC_1 = Decimal("1")
_DEC_HALF = Decimal("0.5")


def _extract_base(pair: str) -> str:
    return str(pair).split("-", 1)[0].upper().strip()


class OnChainDataFeed:
    """Async causal CoinMetrics feed with disk cache and neutral degradation."""

    def __init__(
        self,
        *,
        cache_path: Optional[Path] = None,
        proxy: Optional[str] = None,
        timeout_s: float = 20.0,
        lookback_days: int = LOOKBACK_DAYS,
    ) -> None:
        self.cache_path = Path(cache_path) if cache_path is not None else DEFAULT_CACHE_PATH
        self.proxy = proxy if proxy is not None else (
            os.environ.get("OKX_HTTP_PROXY")
            or os.environ.get("HTTPS_PROXY")
            or os.environ.get("https_proxy")
            or os.environ.get("HTTP_PROXY")
            or os.environ.get("http_proxy")
        )
        self.timeout_s = float(timeout_s)
        self.lookback_days = max(45, int(lookback_days))

        # Raw daily frames indexed by UTC midnight DatetimeIndex
        self._raw_assets: Dict[str, pd.DataFrame] = {}
        self._raw_records_cache: Dict[str, List[Dict[str, Any]]] = {}
        self._last_refresh_ts: float = 0.0
        self._last_error: Optional[str] = None
        self._refresh_lock = asyncio.Lock()

        # Precomputed daily series (unshifted, keyed by UTC date D)
        self._cex_nf_z3_daily: pd.Series = pd.Series(dtype=float)
        self._cex_sply_7d_daily: pd.Series = pd.Series(dtype=float)
        self._adr_act_14d_daily: Dict[str, pd.Series] = {}

        self._load_cache()

    @property
    def ready(self) -> bool:
        return bool(self._adr_act_14d_daily) or (not self._cex_nf_z3_daily.empty)

    @property
    def last_refresh_ts(self) -> float:
        return self._last_refresh_ts

    def _recompute_daily(self) -> None:
        """Compute daily derived metrics strictly backward-looking."""
        if not self._raw_assets:
            self._cex_nf_z3_daily = pd.Series(dtype=float)
            self._cex_sply_7d_daily = pd.Series(dtype=float)
            self._adr_act_14d_daily = {}
            return

        # 1. Active address momentum: log(7d MA / 30d MA) per coin
        adr_map: Dict[str, pd.Series] = {}
        for sym, df in self._raw_assets.items():
            if "AdrActCnt" not in df.columns:
                continue
            aa = pd.to_numeric(df["AdrActCnt"], errors="coerce").sort_index()
            aa = aa.where(aa > 0)
            mom = np.log(
                aa.rolling(7, min_periods=4).mean() / aa.rolling(30, min_periods=15).mean()
            ).replace([np.inf, -np.inf], np.nan)
            if mom.notna().any():
                adr_map[sym] = mom
        self._adr_act_14d_daily = adr_map

        # 2. BTC + ETH aggregate CEX netflow Z-score (3d sum vs 30d mean/std) & 7d exchange supply change
        btc = self._raw_assets.get("BTC")
        eth = self._raw_assets.get("ETH")
        if btc is not None and eth is not None:
            all_idx = btc.index.union(eth.index).sort_values()
            b = btc.reindex(all_idx)
            e = eth.reindex(all_idx)

            def _netflow(frame: pd.DataFrame) -> pd.Series:
                if "FlowInExUSD" not in frame.columns or "FlowOutExUSD" not in frame.columns:
                    return pd.Series(np.nan, index=all_idx, dtype=float)
                fi = pd.to_numeric(frame["FlowInExUSD"], errors="coerce")
                fo = pd.to_numeric(frame["FlowOutExUSD"], errors="coerce")
                return fi - fo

            nf_b = _netflow(b)
            nf_e = _netflow(e)
            nf_tot = (nf_b.fillna(0.0) + nf_e.fillna(0.0)).where(nf_b.notna() | nf_e.notna(), np.nan)
            nf3 = nf_tot.rolling(3, min_periods=2).sum()
            mu = nf3.rolling(30, min_periods=14).mean()
            sd = nf3.rolling(30, min_periods=14).std().replace(0.0, np.nan)
            self._cex_nf_z3_daily = ((nf3 - mu) / sd).replace([np.inf, -np.inf], np.nan)

            sp_parts: List[pd.Series] = []
            for frame in (b, e):
                if "SplyExNtv" in frame.columns:
                    sp = pd.to_numeric(frame["SplyExNtv"], errors="coerce")
                    sp = np.log(sp.where(sp > 0)).diff(7)
                    sp_parts.append(sp)
            if sp_parts:
                self._cex_sply_7d_daily = pd.concat(sp_parts, axis=1).mean(axis=1).replace([np.inf, -np.inf], np.nan)
            else:
                self._cex_sply_7d_daily = pd.Series(dtype=float)
        else:
            self._cex_nf_z3_daily = pd.Series(dtype=float)
            self._cex_sply_7d_daily = pd.Series(dtype=float)

    def load_records(
        self,
        asset_records: Dict[str, List[Dict[str, Any]]],
        *,
        updated_at: Optional[float] = None,
        merge: bool = False,
    ) -> None:
        """Load raw CoinMetrics records into memory (also useful for deterministic unit tests)."""
        parsed: Dict[str, pd.DataFrame] = dict(self._raw_assets) if merge else {}
        if not merge:
            self._raw_records_cache = {}
        updated_any = False
        for asset, recs in asset_records.items():
            if not recs:
                continue
            df = pd.DataFrame(recs)
            if "time" not in df.columns:
                continue
            df["time"] = pd.to_datetime(df["time"], utc=True).dt.normalize()
            df = df.drop_duplicates(subset=["time"], keep="last").set_index("time").sort_index()
            keep_cols = [c for c in ("FlowInExUSD", "FlowOutExUSD", "SplyExNtv", "AdrActCnt") if c in df.columns]
            if not keep_cols:
                continue
            for c in keep_cols:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            sym = asset.upper()
            parsed[sym] = df[keep_cols]
            self._raw_records_cache[sym] = list(recs)
            updated_any = True
        if updated_any:
            self._raw_assets = parsed
            self._last_refresh_ts = float(updated_at if updated_at is not None else time.time())
            self._recompute_daily()

    def _load_cache(self) -> None:
        if not self.cache_path.is_file():
            return
        try:
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
            assets = payload.get("assets") or {}
            updated_at = float(payload.get("updated_at") or 0.0)
            if isinstance(assets, dict) and assets:
                self.load_records(assets, updated_at=updated_at)
                logger.info(
                    "Loaded on-chain cache from %s (%d assets, updated_at=%.0f)",
                    self.cache_path, len(self._raw_assets), self._last_refresh_ts,
                )
        except Exception as exc:
            logger.warning("Failed to load on-chain cache %s: %s", self.cache_path, exc)

    def _save_cache(self, asset_records: Dict[str, List[Dict[str, Any]]]) -> None:
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(".tmp")
            payload = {"updated_at": self._last_refresh_ts, "assets": asset_records}
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            tmp.replace(self.cache_path)
        except Exception as exc:
            logger.warning("Failed to write on-chain cache %s: %s", self.cache_path, exc)

    async def _fetch_asset(
        self,
        session: aiohttp.ClientSession,
        asset: str,
        metrics: str,
        start_date: str,
        end_date: str,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        url: Optional[str] = (
            f"{CM_BASE_URL}?assets={asset.lower()}&metrics={metrics}"
            f"&start_time={start_date}&end_time={end_date}&page_size=1000"
        )
        records: List[Dict[str, Any]] = []
        while url:
            try:
                async with session.get(url, proxy=self.proxy or None) as resp:
                    if resp.status == 429:
                        logger.warning("CoinMetrics rate-limited (429) for %s", asset)
                        return asset, []
                    if resp.status != 200:
                        logger.warning("CoinMetrics HTTP %d for %s", resp.status, asset)
                        return asset, []
                    payload = await resp.json()
                    records.extend(payload.get("data") or [])
                    url = payload.get("next_page_url")
            except Exception as exc:
                logger.warning("CoinMetrics fetch failed for %s: %s", asset, exc)
                return asset, []
        return asset, records

    async def refresh(self) -> bool:
        """Fetch latest CoinMetrics daily observations without raising into callers."""
        if self._refresh_lock.locked():
            return False
        async with self._refresh_lock:
            now_dt = pd.Timestamp.now(tz="UTC").normalize()
            start_date = (now_dt - pd.Timedelta(days=self.lookback_days)).strftime("%Y-%m-%d")
            end_date = now_dt.strftime("%Y-%m-%d")

            timeout = aiohttp.ClientTimeout(total=self.timeout_s)
            sem = asyncio.Semaphore(2)
            fetched: Dict[str, List[Dict[str, Any]]] = {}

            async def _bounded(sess: aiohttp.ClientSession, sym: str) -> Tuple[str, List[Dict[str, Any]]]:
                metrics = "FlowInExUSD,FlowOutExUSD,SplyExNtv,AdrActCnt" if sym in CM_CEX_ASSETS else "AdrActCnt"
                async with sem:
                    res = await self._fetch_asset(sess, sym, metrics, start_date, end_date)
                    # Gentle pacing to stay below CoinMetrics Community free-tier ~10 req / 6s limit
                    await asyncio.sleep(0.35)
                    return res

            try:
                async with aiohttp.ClientSession(timeout=timeout, headers={"User-Agent": "nabot/1.0"}) as session:
                    results = await asyncio.gather(
                        *(_bounded(session, sym) for sym in CM_ALL_ASSETS),
                        return_exceptions=True,
                    )
                for res in results:
                    if isinstance(res, Exception):
                        logger.warning("CoinMetrics task error: %s", res)
                        continue
                    sym, recs = res
                    if recs:
                        fetched[sym] = recs
            except Exception as exc:
                self._last_error = str(exc)
                logger.warning("OnChainDataFeed refresh failed: %s", exc)
                return False

            if not fetched:
                self._last_error = "no records returned"
                logger.warning("OnChainDataFeed refresh returned 0 assets; keeping previous cache")
                return False

            # Merge into existing cached assets so partial HTTP 429s never wipe BTC/ETH or other cached coins!
            self.load_records(fetched, updated_at=time.time(), merge=True)
            self._save_cache(self._raw_records_cache)
            self._last_error = None
            logger.info(
                "OnChainDataFeed refreshed: %d/%d assets (adr=%d, cex_nf_z3=%s, cex_sply_7d=%s)",
                len(fetched), len(CM_ALL_ASSETS), len(self._adr_act_14d_daily),
                *_fmt_pair(self.cex_metrics(time.time())),
            )
            return True

    def _causal_value_at(self, daily: pd.Series, now_s: float) -> Optional[float]:
        """Return latest causally visible daily value (effective D + 1d 02:00 UTC), or None if stale."""
        if daily.empty:
            return None
        s = daily.dropna()
        if s.empty:
            return None
        now_ts = pd.Timestamp(now_s, unit="s", tz="UTC")
        eff_idx = pd.DatetimeIndex(s.index) + pd.Timedelta(hours=CAUSAL_LAG_HOURS)
        valid_mask = eff_idx <= now_ts
        if not valid_mask.any():
            return None
        last_pos = int(np.flatnonzero(valid_mask)[-1])
        age_hours = (now_ts - eff_idx[last_pos]).total_seconds() / 3600.0
        if age_hours > STALE_AFTER_HOURS:
            return None
        val = float(s.iloc[last_pos])
        return val if np.isfinite(val) else None

    def cex_metrics(self, now_s: float) -> Tuple[Optional[float], Optional[float]]:
        """Return causally visible (cex_nf_z3, cex_sply_7d); None if unavailable/stale."""
        return (
            self._causal_value_at(self._cex_nf_z3_daily, now_s),
            self._causal_value_at(self._cex_sply_7d_daily, now_s),
        )

    def cex_veto_multiplier(self, mode: str, is_buy: bool, now_s: float) -> Decimal:
        """Exact V6/V7 oc_cex_veto sizing multiplier (degrades to 1.0 when stale/missing)."""
        nf_z3, sply_7d = self.cex_metrics(now_s)
        if nf_z3 is None and sply_7d is None:
            return _DEC_1
        z_hi = nf_z3 is not None and nf_z3 > 1.5
        z_lo = nf_z3 is not None and nf_z3 < -1.5
        s_hi = sply_7d is not None and sply_7d > 0.01
        s_lo = sply_7d is not None and sply_7d < -0.01

        if mode == "SWING":
            if is_buy and (z_hi or s_hi):
                return _DEC_HALF
            if (not is_buy) and (z_lo and s_lo):
                return _DEC_HALF
        elif mode == "IDIO_SWING":
            if is_buy and (z_hi or s_hi):
                return _DEC_HALF
        return _DEC_1

    def adr_act_14d_matrix(self, idx: pd.DatetimeIndex, pairs: Sequence[str]) -> pd.DataFrame:
        """Align causal active-address momentum log(7d/30d) to a 1H DatetimeIndex."""
        out = pd.DataFrame(np.nan, index=idx, columns=list(pairs), dtype=np.float64)
        if len(idx) == 0 or not self._adr_act_14d_daily:
            return out
        target_idx = idx if idx.tz is not None else idx.tz_localize("UTC")
        for pair in pairs:
            base = _extract_base(pair)
            s = self._adr_act_14d_daily.get(base)
            if s is None or s.empty:
                continue
            shifted = s.copy()
            shifted.index = pd.DatetimeIndex(shifted.index) + pd.Timedelta(hours=CAUSAL_LAG_HOURS)
            shifted = shifted[~shifted.index.duplicated(keep="last")].sort_index()
            union_idx = target_idx.union(shifted.index)
            aligned = shifted.reindex(union_idx).ffill(limit=int(STALE_AFTER_HOURS)).reindex(target_idx)
            out[pair] = aligned.to_numpy(dtype=np.float64)
        return out

    def get_status(self, now_s: float) -> Dict[str, Any]:
        nf_z3, sply_7d = self.cex_metrics(now_s)
        return {
            "ready": self.ready,
            "assets_covered": len(self._raw_assets),
            "adr_assets": len(self._adr_act_14d_daily),
            "cex_nf_z3": round(nf_z3, 4) if nf_z3 is not None else None,
            "cex_sply_7d": round(sply_7d, 5) if sply_7d is not None else None,
            "last_refresh_ts": self._last_refresh_ts or None,
            "last_error": self._last_error,
        }


def _fmt_pair(pair: Tuple[Optional[float], Optional[float]]) -> Tuple[str, str]:
    a, b = pair
    return (f"{a:.3f}" if a is not None else "n/a", f"{b:.4f}" if b is not None else "n/a")
