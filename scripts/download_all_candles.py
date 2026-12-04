"""Cleanly re-download maximum-span non-overlapping 5m candles and 8h funding rates.

Downloads:
- OKX 5m perpetual swap candles (all 10 OKX-native symbols from 2023-05-05 UTC to latest closed bar)
- ZEC-USDT-SWAP: Binance Futures ZECUSDT pre-listing history (2023-05-05 .. OKX listing) +
  OKX native ZEC-USDT-SWAP (post-listing .. latest closed bar), spliced cleanly at OKX first bar
- Binance Futures 8h funding rates for all 11 symbols (2023-05-03 .. latest)

Outputs one canonical, deduplicated, strictly sorted CSV per symbol:
- data/okx_candles/{symbol}_5m_all.csv
- data/okx_candles/funding/{symbol}_funding_all.csv
"""

from __future__ import annotations

import argparse
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

DATA_DIR = Path("data/okx_candles")
FUNDING_DIR = DATA_DIR / "funding"

SYMBOLS = [
    "BTC-USDT-SWAP",
    "ETH-USDT-SWAP",
    "SOL-USDT-SWAP",
    "DOGE-USDT-SWAP",
    "XRP-USDT-SWAP",
    "ADA-USDT-SWAP",
    "SUI-USDT-SWAP",
    "LINK-USDT-SWAP",
    "LTC-USDT-SWAP",
    "AVAX-USDT-SWAP",
    "ZEC-USDT-SWAP",
]

# SUI-USDT-SWAP listed on OKX at 2023-05-05 03:55 UTC, which bounds the 11-symbol intersection.
DEFAULT_START_ISO = "2023-05-05T03:55:00Z"
FUNDING_START_ISO = "2023-05-03T00:00:00Z"

OKX_HISTORY_URL = "https://www.okx.com/api/v5/market/history-candles"
OKX_RECENT_URL = "https://www.okx.com/api/v5/market/candles"
BINANCE_KLINES_URL = "https://fapi.binance.com/fapi/v1/klines"
BINANCE_FUNDING_URL = "https://fapi.binance.com/fapi/v1/fundingRate"


class RateLimiter:
    """Thread-safe minimum-interval rate limiter with dynamic cooldown on 429."""

    def __init__(self, min_interval: float = 0.106) -> None:
        self._lock = threading.Lock()
        self._min_interval = min_interval
        self._next_allowed = time.monotonic()

    def wait(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                if now >= self._next_allowed:
                    self._next_allowed = now + self._min_interval
                    return
                delay = self._next_allowed - now
            time.sleep(delay)

    def backoff(self, seconds: float) -> None:
        with self._lock:
            target = time.monotonic() + seconds
            if target > self._next_allowed:
                self._next_allowed = target


def _to_ms(iso_str: str) -> int:
    return int(pd.Timestamp(iso_str).tz_convert("UTC").timestamp() * 1000) if pd.Timestamp(iso_str).tzinfo else int(
        pd.Timestamp(iso_str, tz="UTC").timestamp() * 1000
    )


def fetch_binance_funding(symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    """Download 8h funding rates from Binance Futures for [start_ms, end_ms]."""
    bn_sym = symbol.replace("-USDT-SWAP", "USDT")
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; QuantOKX/1.0)"})

    rows: List[dict] = []
    cur = start_ms
    while cur <= end_ms:
        params = {"symbol": bn_sym, "startTime": cur, "endTime": end_ms, "limit": 1000}
        for attempt in range(8):
            try:
                resp = session.get(BINANCE_FUNDING_URL, params=params, timeout=15)
                if resp.status_code == 429:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                resp.raise_for_status()
                batch = resp.json()
                break
            except Exception as exc:
                if attempt == 7:
                    raise RuntimeError(f"Failed Binance funding fetch for {bn_sym}: {exc}") from exc
                time.sleep(1.0 + attempt)
        if not batch:
            break
        rows.extend(batch)
        last_ts = int(batch[-1]["fundingTime"])
        if last_ts <= cur or len(batch) < 1000:
            break
        cur = last_ts + 1
        time.sleep(0.05)

    if not rows:
        return pd.DataFrame(columns=["symbol", "fundingTime", "fundingRate", "markPrice", "rateType", "dt"])

    df = pd.DataFrame(rows)
    df["fundingTime"] = df["fundingTime"].astype(np.int64)
    df["fundingRate"] = df["fundingRate"].astype(np.float64)
    if "markPrice" not in df.columns:
        df["markPrice"] = np.nan
    if "rateType" not in df.columns:
        df["rateType"] = "Regular"
    df = df.sort_values("fundingTime").drop_duplicates(subset=["fundingTime"]).reset_index(drop=True)
    df["dt"] = pd.to_datetime(df["fundingTime"], unit="ms", utc=True)
    return df[["symbol", "fundingTime", "fundingRate", "markPrice", "rateType", "dt"]]


def fetch_binance_5m_klines(bn_sym: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    """Download 5m klines from Binance Futures for [start_ms, end_ms] (inclusive)."""
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; QuantOKX/1.0)"})

    rows: List[list] = []
    cur = start_ms
    while cur <= end_ms:
        params = {"symbol": bn_sym, "interval": "5m", "startTime": cur, "endTime": end_ms, "limit": 1500}
        for attempt in range(8):
            try:
                resp = session.get(BINANCE_KLINES_URL, params=params, timeout=15)
                if resp.status_code == 429:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                resp.raise_for_status()
                batch = resp.json()
                break
            except Exception as exc:
                if attempt == 7:
                    raise RuntimeError(f"Failed Binance klines fetch for {bn_sym}: {exc}") from exc
                time.sleep(1.0 + attempt)
        if not batch:
            break
        rows.extend(batch)
        last_open_ms = int(batch[-1][0])
        if last_open_ms <= cur or len(batch) < 1500:
            break
        cur = last_open_ms + 300_000
        time.sleep(0.05)

    if not rows:
        return pd.DataFrame(columns=["ts", "o", "h", "l", "c", "vol", "vol_ccy", "vol_quote", "confirm", "dt"])

    df = pd.DataFrame(
        [
            {
                "ts": int(r[0]),
                "o": float(r[1]),
                "h": float(r[2]),
                "l": float(r[3]),
                "c": float(r[4]),
                "vol": float(r[5]),
                "vol_ccy": float(r[5]),
                "vol_quote": float(r[7]),
                "confirm": "1",
            }
            for r in rows
        ]
    )
    df["dt"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df = df.sort_values("ts").drop_duplicates(subset=["ts"]).reset_index(drop=True)
    return df[(df["ts"] >= start_ms) & (df["ts"] <= end_ms)].reset_index(drop=True)


def fetch_okx_5m_candles(
    symbol: str,
    start_ms: int,
    end_ms: int,
    limiter: RateLimiter,
    progress_cb=None,
) -> pd.DataFrame:
    """Download confirmed 5m OKX candles in [start_ms, end_ms] using limit=300 backward pagination."""
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; QuantOKX/1.0)"})

    rows: List[list] = []
    # Fetch latest window from /candles first to ensure unarchived bars are captured.
    limiter.wait()
    try:
        resp = session.get(OKX_RECENT_URL, params={"instId": symbol, "bar": "5m", "limit": "300"}, timeout=15)
        if resp.status_code == 200:
            j = resp.json()
            if j.get("code") == "0" and j.get("data"):
                rows.extend(j["data"])
    except Exception:
        pass

    cursor_ms = end_ms + 300_000
    consecutive_errors = 0
    reqs = 0
    while cursor_ms > start_ms:
        limiter.wait()
        params = {"instId": symbol, "bar": "5m", "limit": "300", "after": str(cursor_ms)}
        try:
            resp = session.get(OKX_HISTORY_URL, params=params, timeout=15)
            if resp.status_code == 429:
                consecutive_errors += 1
                limiter.backoff(min(5.0, 0.8 * consecutive_errors))
                continue
            payload = resp.json()
            if payload.get("code") == "50011":
                consecutive_errors += 1
                limiter.backoff(min(5.0, 0.8 * consecutive_errors))
                continue
            if payload.get("code") != "0":
                consecutive_errors += 1
                if consecutive_errors > 12:
                    raise RuntimeError(f"OKX API error for {symbol}: {payload}")
                time.sleep(min(3.0, 0.4 * consecutive_errors))
                continue
            batch = payload.get("data", [])
            if not batch:
                break
            rows.extend(batch)
            oldest_ms = int(batch[-1][0])
            if oldest_ms >= cursor_ms:
                break
            cursor_ms = oldest_ms
            consecutive_errors = 0
            reqs += 1
            if progress_cb is not None and reqs % 100 == 0:
                progress_cb(symbol, len(rows), oldest_ms)
        except requests.RequestException as exc:
            consecutive_errors += 1
            if consecutive_errors > 12:
                raise RuntimeError(f"Network error fetching {symbol}: {exc}") from exc
            time.sleep(1.5)

    if not rows:
        return pd.DataFrame(columns=["ts", "o", "h", "l", "c", "vol", "vol_ccy", "vol_quote", "confirm", "dt"])

    df = pd.DataFrame(rows, columns=["ts", "o", "h", "l", "c", "vol", "vol_ccy", "vol_quote", "confirm"])
    df["ts"] = df["ts"].astype(np.int64)
    for col in ("o", "h", "l", "c", "vol", "vol_ccy", "vol_quote"):
        df[col] = df[col].astype(np.float64)
    df["confirm"] = df["confirm"].astype(str)
    # Keep only confirmed closed bars to avoid partial live-candle distortion.
    df = df[df["confirm"] == "1"].copy()
    df["dt"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df = df.sort_values("ts").drop_duplicates(subset=["ts"], keep="last").reset_index(drop=True)
    return df[(df["ts"] >= start_ms) & (df["ts"] <= end_ms)].reset_index(drop=True)


def validate_candles(df: pd.DataFrame, symbol: str) -> Dict[str, object]:
    """Check strict monotonicity, zero duplicates, and any 5m gaps."""
    dups = int(df["ts"].duplicated().sum())
    diffs = df["ts"].diff().dropna()
    gaps = diffs[diffs != 300_000]
    return {
        "symbol": symbol,
        "rows": len(df),
        "dups": dups,
        "gaps": len(gaps),
        "min_dt": str(df["dt"].iloc[0]) if len(df) else None,
        "max_dt": str(df["dt"].iloc[-1]) if len(df) else None,
    }


def download_symbol_full(
    symbol: str,
    start_ms: int,
    end_ms: int,
    limiter: RateLimiter,
    force: bool = True,
) -> Dict[str, object]:
    """Download and save clean full-history 5m candles for one symbol."""
    out_path = DATA_DIR / f"{symbol}_5m_all.csv"
    if not force and out_path.exists():
        df_existing = pd.read_csv(out_path)
        df_existing["dt"] = pd.to_datetime(df_existing["dt"], utc=True)
        return validate_candles(df_existing, symbol)

    last_log = [time.monotonic()]

    def _on_prog(sym: str, n_rows: int, oldest_ms: int) -> None:
        now = time.monotonic()
        if now - last_log[0] >= 25.0:
            dt_str = pd.Timestamp(oldest_ms, unit="ms", tz="UTC").strftime("%Y-%m-%d %H:%M")
            print(f"  [{sym}] fetched ~{n_rows:,} bars, reached {dt_str} UTC", flush=True)
            last_log[0] = now

    if symbol == "ZEC-USDT-SWAP":
        # OKX listed ZEC-USDT-SWAP at 2025-11-06 03:15 UTC; fetch native OKX post-listing + Binance pre-listing.
        okx_zec_start = _to_ms("2025-11-06T03:15:00Z")
        df_okx = fetch_okx_5m_candles(symbol, okx_zec_start, end_ms, limiter, progress_cb=_on_prog)
        okx_first_ts = int(df_okx["ts"].iloc[0])
        df_bn = fetch_binance_5m_klines("ZECUSDT", start_ms, okx_first_ts)
        # Use Binance through OKX first bar (<= okx_first_ts) to skip OKX listing auction spike.
        df = (
            pd.concat(
                [df_bn[df_bn["ts"] <= okx_first_ts], df_okx[df_okx["ts"] > okx_first_ts]],
                ignore_index=True,
            )
            .sort_values("ts")
            .drop_duplicates(subset=["ts"], keep="last")
            .reset_index(drop=True)
        )
    else:
        df = fetch_okx_5m_candles(symbol, start_ms, end_ms, limiter, progress_cb=_on_prog)

    tmp_path = DATA_DIR / f".{symbol}_5m_all.csv.tmp"
    df.to_csv(tmp_path, index=False)
    tmp_path.replace(out_path)
    stats = validate_candles(df, symbol)
    print(
        f"[DONE] {symbol}: {stats['rows']:,} bars | {stats['min_dt']} -> {stats['max_dt']} | "
        f"dups={stats['dups']} gaps={stats['gaps']}",
        flush=True,
    )
    return stats


def clean_legacy_overlapping_files() -> int:
    """Remove old overlapping slice CSVs and directories while preserving *_all.csv."""
    removed = 0
    legacy_patterns = [
        "*_5m_2years.csv",
        "*_5m_prev_year.csv",
        "*_5m_1year.csv",
        "*_5m_6months.csv",
        "*_5m_last_month.csv",
        "*_5m_cache.csv",
        "ZECUSDT_binance_5m_2years.csv",
    ]
    for pat in legacy_patterns:
        for p in DATA_DIR.glob(pat):
            p.unlink()
            removed += 1
    latest_dir = DATA_DIR / "latest_15d"
    if latest_dir.exists() and latest_dir.is_dir():
        shutil.rmtree(latest_dir)
        removed += 1
    for p in FUNDING_DIR.glob("*_funding_2years.csv"):
        p.unlink()
        removed += 1
    return removed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=DEFAULT_START_ISO, help="UTC start ISO timestamp (default: 2023-05-05T03:55:00Z)")
    parser.add_argument("--funding-start", default=FUNDING_START_ISO, help="Funding UTC start ISO (default: 2023-05-03T00:00:00Z)")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent OKX download threads (default: 6)")
    parser.add_argument("--interval", type=float, default=0.106, help="Min global interval between OKX requests in seconds (default: 0.106)")
    parser.add_argument("--resume", action="store_true", help="Skip symbols whose *_5m_all.csv already exists")
    parser.add_argument("--keep-legacy", action="store_true", help="Do not delete legacy overlapping slice files after completion")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FUNDING_DIR.mkdir(parents=True, exist_ok=True)

    now_closed_ms = int((pd.Timestamp.now(tz="UTC").floor("5min") - pd.Timedelta(minutes=5)).timestamp() * 1000)
    start_ms = _to_ms(args.start)
    funding_start_ms = _to_ms(args.funding_start)

    print(
        f"Starting full non-overlapping download for {len(SYMBOLS)} symbols: "
        f"{pd.Timestamp(start_ms, unit='ms', tz='UTC')} -> {pd.Timestamp(now_closed_ms, unit='ms', tz='UTC')}",
        flush=True,
    )

    # 1. Funding rates (fast Binance Futures fetch)
    print("\n[Step 1/3] Downloading 8h historical funding rates...", flush=True)
    for sym in SYMBOLS:
        fp = FUNDING_DIR / f"{sym}_funding_all.csv"
        if args.resume and fp.exists():
            fdf = pd.read_csv(fp)
            print(f"  [funding] {sym}: cached {len(fdf)} rows", flush=True)
            continue
        fdf = fetch_binance_funding(sym, funding_start_ms, now_closed_ms)
        tmp_fp = FUNDING_DIR / f".{sym}_funding_all.csv.tmp"
        fdf.to_csv(tmp_fp, index=False)
        tmp_fp.replace(fp)
        print(
            f"  [funding] {sym}: {len(fdf)} rows | {fdf['dt'].iloc[0]} -> {fdf['dt'].iloc[-1]}",
            flush=True,
        )

    # 2. 5m Candles (rate-limited concurrent OKX + Binance ZEC pre-listing)
    print(f"\n[Step 2/3] Downloading 5m candles ({args.workers} workers, min_interval={args.interval}s)...", flush=True)
    limiter = RateLimiter(min_interval=args.interval)
    t0 = time.monotonic()
    results: List[Dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(download_symbol_full, sym, start_ms, now_closed_ms, limiter, not args.resume): sym
            for sym in SYMBOLS
        }
        for fut in as_completed(futs):
            results.append(fut.result())

    elapsed = time.monotonic() - t0
    print(f"\nAll 11 symbols downloaded in {elapsed/60:.2f} min.", flush=True)

    # 3. Clean legacy overlapping slice files once all symbols succeeded with 0 duplicates
    assert len(results) == len(SYMBOLS)
    assert all(r["dups"] == 0 and r["rows"] > 300000 for r in results), f"Validation failed: {results}"
    if not args.keep_legacy:
        removed = clean_legacy_overlapping_files()
        print(f"[Step 3/3] Removed {removed} legacy overlapping slice files/directories.", flush=True)

    # Verify strict common timestamp intersection
    common: Optional[set] = None
    for sym in SYMBOLS:
        df = pd.read_csv(DATA_DIR / f"{sym}_5m_all.csv", usecols=["ts"])
        ts_set = set(df["ts"].tolist())
        common = ts_set if common is None else common.intersection(ts_set)
    common_sorted = sorted(common) if common else []
    print(
        f"[VERIFIED] Aligned common 5m bars across all {len(SYMBOLS)} symbols: {len(common_sorted):,} "
        f"({pd.Timestamp(common_sorted[0], unit='ms', tz='UTC')} -> {pd.Timestamp(common_sorted[-1], unit='ms', tz='UTC')})",
        flush=True,
    )


if __name__ == "__main__":
    main()
