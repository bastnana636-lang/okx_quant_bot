"""Fetch genuinely new non-OHLCV & expanded 65-coin historical datasets for V9 research.

Strictly isolated inside data/exp_v9/ (ZERO modifications to production files or data/okx_candles/).
Supports `--part a,b,c,d`:
  a: Deribit ETH DVOL (hourly) + Yahoo Finance daily Macro (^VIX, QQQ, DX-Y.NYB, ^TNX, GLD, MSTR)
  b: CoinMetrics Community free fundamental metrics (CapMVRVCur, CapMrktCurUSD, AdrBalCnt, TxCnt, AdrActCnt)
  c: Binance Vision 35-coin hourly positioning & OI metrics (in-memory zip parse, per-coin cache)
  d: Expanded 65-coin legacy Binance USDT-M perp 1H panel (pre-2022-06-01 onboarded, anti-survivorship)
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "scripts/exp_v8", ROOT / "scripts/exp_v4", ROOT / "scripts/exp_v3", ROOT):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from engines_v4 import load_1h_panel_v4  # noqa: E402

D9 = ROOT / "data/exp_v9"
MCACHE = D9 / "metrics_cache"
ECACHE = D9 / "extra_1h_cache"
for _d in (D9, MCACHE, ECACHE):
    _d.mkdir(parents=True, exist_ok=True)

WIDE_35 = [
    "BTC", "ETH", "SOL", "DOGE", "XRP", "ADA", "SUI", "LINK", "LTC", "AVAX", "ZEC",
    "BNB", "TRX", "BCH", "NEAR", "APT", "ARB", "OP", "UNI", "AAVE", "ATOM", "FIL",
    "ETC", "INJ", "DOT", "ICP", "ALGO", "VET", "SAND", "MANA", "GALA", "CRV", "LDO",
    "COMP", "DYDX",
]

CM_ASSETS = [
    "AAVE", "ADA", "ALGO", "BCH", "BNB", "BTC", "COMP", "CRV",
    "DOGE", "DOT", "ETC", "ETH", "ICP", "LDO", "LINK", "LTC",
    "MANA", "TRX", "UNI", "XRP", "ZEC",
]

EXTRA_CANDIDATES = [
    "XLM", "HBAR", "CHZ", "AXS", "APE", "GRT", "SNX", "SUSHI", "THETA", "RUNE",
    "KAVA", "KSM", "NEO", "QTUM", "XTZ", "ZIL", "1INCH", "BAT", "ENJ", "IOST",
    "IOTA", "ONT", "RVN", "STORJ", "ZRX", "EGLD", "FLOW", "ROSE", "WOO", "MASK",
    "CELO", "ONE", "KNC", "REN", "SKL", "ANKR", "OGN", "MTL", "C98", "HOT",
]

_TLS = threading.local()


def _get_session(pool_size: int = 32) -> requests.Session:
    s = getattr(_TLS, "sess", None)
    if s is None:
        s = requests.Session()
        ad = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=2)
        s.mount("https://", ad)
        s.mount("http://", ad)
        s.headers.update({"User-Agent": "Mozilla/5.0 (compatible; NabotV9/1.0)"})
        _TLS.sess = s
    return s


# ==================== PART A: Deribit ETH DVOL + Yahoo Macro ====================

def fetch_part_a() -> None:
    print("\n=== PART A: Deribit ETH DVOL + Yahoo Macro ===", flush=True)
    panel = load_1h_panel_v4()
    ix = panel["index"]
    pub = pd.read_pickle(ROOT / "data/exp_v5/public.pkl").reindex(ix)
    df = pd.DataFrame(index=ix)
    df["btc_dvol"] = pub["iv"].astype(np.float64)

    # Fetch ETH DVOL monthly
    eth_rows: List[Tuple[int, float]] = []
    sess = _get_session(8)
    for t in pd.date_range("2021-12-01", "2026-12-01", freq="MS", tz="UTC"):
        a = int(t.timestamp() * 1000)
        b = int((t + pd.offsets.MonthBegin(1)).timestamp() * 1000) - 1
        url = f"https://www.deribit.com/api/v2/public/get_volatility_index_data?currency=ETH&start_timestamp={a}&end_timestamp={b}&resolution=3600"
        for att in range(3):
            try:
                r = sess.get(url, timeout=15)
                if r.status_code == 200:
                    data = r.json().get("result", {}).get("data", [])
                    for row in data:
                        eth_rows.append((int(row[0]), float(row[4])))
                    break
            except Exception:
                time.sleep(1.5 * (att + 1))
    if eth_rows:
        s_eth = pd.Series({pd.to_datetime(ts, unit="ms", utc=True): val for ts, val in eth_rows}).sort_index()
        s_eth = s_eth[~s_eth.index.duplicated(keep="last")].resample("1h").last()
        df["eth_dvol"] = s_eth.reindex(ix).ffill()
    else:
        df["eth_dvol"] = np.nan
    print(f"  eth_dvol coverage: {df['eth_dvol'].notna().mean()*100:.1f}%  btc_dvol: {df['btc_dvol'].notna().mean()*100:.1f}%", flush=True)

    # Yahoo Finance daily macro (effective D+1 00:00 UTC)
    yahoo_syms = {
        "vix": "^VIX",
        "qqq": "QQQ",
        "dxy": "DX-Y.NYB",
        "tnx": "^TNX",
        "gld": "GLD",
        "mstr": "MSTR",
    }
    p1 = int(pd.Timestamp("2021-11-01", tz="UTC").timestamp())
    p2 = int(pd.Timestamp("2026-12-28", tz="UTC").timestamp())
    for col, sym in yahoo_syms.items():
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1={p1}&period2={p2}&interval=1d"
        try:
            r = sess.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code == 200:
                res = r.json()["chart"]["result"][0]
                ts_list = res.get("timestamp", [])
                closes = res["indicators"]["quote"][0].get("close", [])
                ser = {}
                for ts, val in zip(ts_list, closes):
                    if val is not None and np.isfinite(val):
                        # Strictly causal: US close on UTC date D -> effective D+1 00:00 UTC
                        dt = pd.to_datetime(ts, unit="s", utc=True).normalize() + pd.Timedelta(days=1)
                        ser[dt] = float(val)
                s = pd.Series(ser).sort_index()
                s = s[~s.index.duplicated(keep="last")]
                df[col] = s.reindex(ix, method="ffill")
                print(f"  yahoo {col:5s} ({sym:8s}): n_days={len(s):4d}  cov={df[col].notna().mean()*100:.1f}%", flush=True)
            else:
                print(f"  [WARN] yahoo {sym}: HTTP {r.status_code}", flush=True)
        except Exception as exc:
            print(f"  [WARN] yahoo {sym}: {exc}", flush=True)

    df.to_pickle(D9 / "macro_vol.pkl")
    df_lag = df.shift(24)
    df_lag.to_pickle(D9 / "macro_vol_lag24.pkl")
    print(f"  Saved macro_vol.pkl ({df.shape}) & macro_vol_lag24.pkl", flush=True)


# ==================== PART B: CoinMetrics Free Fundamental Metrics ====================

def fetch_part_b() -> None:
    print("\n=== PART B: CoinMetrics Free Fundamental Metrics ===", flush=True)
    panel = load_1h_panel_v4()
    ix = panel["index"]
    sess = _get_session(12)
    target_metrics = ["CapMVRVCur", "CapMrktCurUSD", "AdrBalCnt", "TxCnt", "AdrActCnt"]

    # Check catalog per asset first so we only request available free metrics
    cat_map: Dict[str, List[str]] = {}
    url_cat = f"https://community-api.coinmetrics.io/v4/catalog/assets?assets={','.join(a.lower() for a in CM_ASSETS)}"
    try:
        r = sess.get(url_cat, timeout=20)
        if r.status_code == 200:
            for item in r.json().get("data", []):
                a_up = item["asset"].upper()
                avail = {m["metric"] for m in item.get("metrics", [])}
                cat_map[a_up] = [m for m in target_metrics if m in avail]
    except Exception as exc:
        print(f"  [WARN] catalog error: {exc}", flush=True)

    out_dict: Dict[str, pd.Series] = {}

    def _fetch_asset(asset: str) -> List[Tuple[str, pd.Series]]:
        mets = cat_map.get(asset, target_metrics)
        if not mets:
            return []
        s_local = _get_session(12)
        res_pairs: List[Tuple[str, pd.Series]] = []
        # Fetch one metric at a time so 403 on one never blocks others
        for met in mets:
            url = (
                f"https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
                f"?assets={asset.lower()}&metrics={met}&frequency=1d"
                f"&start_time=2021-10-01&end_time=2026-12-26&page_size=10000"
            )
            try:
                rr = s_local.get(url, timeout=20)
                if rr.status_code != 200:
                    continue
                rows = rr.json().get("data", [])
                kv = {}
                for row in rows:
                    v = row.get(met)
                    if v is not None:
                        try:
                            fv = float(v)
                            if np.isfinite(fv):
                                # Strictly causal: UTC day D mapped to D + 1d 02:00 UTC
                                dt = pd.Timestamp(row["time"]).tz_convert("UTC").normalize() + pd.Timedelta(hours=26)
                                kv[dt] = fv
                        except ValueError:
                            pass
                if kv:
                    ser = pd.Series(kv).sort_index()
                    ser = ser[~ser.index.duplicated(keep="last")]
                    res_pairs.append((f"{met}_{asset}", ser))
            except Exception:
                continue
        return res_pairs

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_fetch_asset, a) for a in CM_ASSETS]
        for fut in as_completed(futs):
            for k, ser in fut.result():
                out_dict[k] = ser

    # Align to 1H panel index
    cm_df = pd.DataFrame({k: s.reindex(ix, method="ffill") for k, s in sorted(out_dict.items())}, index=ix)
    cm_df.to_pickle(D9 / "cm_fund.pkl")
    cm_df.shift(24).to_pickle(D9 / "cm_fund_lag24.pkl")
    for met in target_metrics:
        cols_m = [c for c in cm_df.columns if c.startswith(met + "_")]
        print(f"  {met:15s}: {len(cols_m):2d}/{len(CM_ASSETS)} assets", flush=True)
    print(f"  Saved cm_fund.pkl ({cm_df.shape}) & cm_fund_lag24.pkl", flush=True)


# ==================== PART C: Binance Vision 35-Coin Metrics ====================

def _download_coin_metrics(coin: str, dates: pd.DatetimeIndex) -> Tuple[str, pd.DataFrame, int]:
    cache_fp = MCACHE / f"{coin}.pkl"
    if cache_fp.exists():
        df = pd.read_pickle(cache_fp)
        return coin, df, -1

    sym = f"{coin}USDT"
    base = f"https://data.binance.vision/data/futures/um/daily/metrics/{sym}/{sym}-metrics-"
    cols_keep = {
        "sum_open_interest_value": "oi_usd",
        "count_toptrader_long_short_ratio": "top_acc_ls",
        "sum_toptrader_long_short_ratio": "top_pos_ls",
        "count_long_short_ratio": "glob_ls",
        "sum_taker_long_short_vol_ratio": "taker_ls",
    }

    def _one_day(d_str: str) -> Optional[pd.DataFrame]:
        url = f"{base}{d_str}.zip"
        sess = _get_session(32)
        for att in range(2):
            try:
                r = sess.get(url, timeout=10)
                if r.status_code == 404:
                    return None
                if r.status_code != 200:
                    time.sleep(0.5 * (att + 1))
                    continue
                with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                    nm = zf.namelist()[0]
                    with zf.open(nm) as fh:
                        tdf = pd.read_csv(fh, usecols=["create_time"] + list(cols_keep.keys()))
                tdf["dt"] = pd.to_datetime(tdf["create_time"], utc=True)
                tdf = tdf.rename(columns=cols_keep).drop(columns=["create_time"]).set_index("dt")
                # Resample to hourly last value immediately (tiny RAM/disk footprint)
                return tdf.resample("1h").last()
            except Exception:
                time.sleep(0.3 * (att + 1))
        return None

    parts: List[pd.DataFrame] = []
    d_strs = [d.strftime("%Y-%m-%d") for d in dates]
    with ThreadPoolExecutor(max_workers=24) as ex:
        for res in ex.map(_one_day, d_strs):
            if res is not None and len(res) > 0:
                parts.append(res)
    if parts:
        out = pd.concat(parts).sort_index()
        out = out[~out.index.duplicated(keep="last")]
    else:
        out = pd.DataFrame(columns=list(cols_keep.values()))
    out.to_pickle(cache_fp)
    return coin, out, len(parts)


def fetch_part_c(coins: Optional[List[str]] = None) -> None:
    print("\n=== PART C: Binance Vision 35-Coin Metrics (OI + L/S Ratios) ===", flush=True)
    panel = load_1h_panel_v4()
    ix = panel["index"]
    target_coins = coins if coins else WIDE_35
    dates = pd.date_range("2021-12-01", "2026-12-21", freq="D")

    t0 = time.time()
    data_map: Dict[str, pd.DataFrame] = {}
    for i, coin in enumerate(target_coins, 1):
        tc = time.time()
        _, df_c, n_days = _download_coin_metrics(coin, dates)
        data_map[coin] = df_c
        tag = "cached" if n_days == -1 else f"{n_days}d in {time.time()-tc:.1f}s"
        cov = df_c["oi_usd"].reindex(ix).notna().mean() * 100 if "oi_usd" in df_c.columns and len(df_c) else 0.0
        print(f"  [{i:2d}/{len(target_coins)}] {coin:5s}: {tag:18s} cov={cov:5.1f}%", flush=True)

    fields = ["oi_usd", "top_acc_ls", "top_pos_ls", "glob_ls", "taker_ls"]
    assembled: Dict[str, pd.DataFrame] = {}
    for fld in fields:
        assembled[fld] = pd.DataFrame(
            {c: (data_map[c][fld].reindex(ix) if (c in data_map and fld in data_map[c].columns and len(data_map[c]) > 0) else np.nan) for c in target_coins},
            index=ix,
            dtype=np.float64,
        )
    pd.to_pickle(assembled, D9 / "metrics_35_1h.pkl")
    print(f"  Saved metrics_35_1h.pkl in {time.time()-t0:.1f}s", flush=True)


# ==================== PART D: Expanded 65-Coin Legacy 1H Panel ====================

def _fetch_binance_zip_csv(url: str, skip_header: bool = False) -> Optional[pd.DataFrame]:
    sess = _get_session(24)
    for att in range(2):
        try:
            r = sess.get(url, timeout=15)
            if r.status_code == 404:
                return None
            if r.status_code != 200:
                time.sleep(0.4 * (att + 1))
                continue
            with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                nm = zf.namelist()[0]
                with zf.open(nm) as fh:
                    # Peek first line to detect header
                    raw = fh.read()
            first_line = raw.splitlines()[0].decode("utf-8", errors="ignore")
            has_hdr = not first_line[0].isdigit()
            return pd.read_csv(io.BytesIO(raw), header=0 if has_hdr else None)
        except Exception:
            time.sleep(0.4 * (att + 1))
    return None


def _download_extra_coin(coin: str, ix: pd.DatetimeIndex) -> Tuple[str, Optional[Dict[str, pd.Series]]]:
    cache_fp = ECACHE / f"{coin}.pkl"
    if cache_fp.exists():
        return coin, pd.read_pickle(cache_fp)

    sym = f"{coin}USDT"
    months = pd.date_range("2022-01-01", "2026-11-01", freq="MS")
    days = pd.date_range("2026-12-01", "2026-12-21", freq="D")

    k_urls = [
        f"https://data.binance.vision/data/futures/um/monthly/klines/{sym}/1h/{sym}-1h-{m:%Y-%m}.zip" for m in months
    ] + [
        f"https://data.binance.vision/data/futures/um/daily/klines/{sym}/1h/{sym}-1h-{d:%Y-%m-%d}.zip" for d in days
    ]
    p_urls = [
        f"https://data.binance.vision/data/futures/um/monthly/premiumIndexKlines/{sym}/1h/{sym}-1h-{m:%Y-%m}.zip" for m in months
    ] + [
        f"https://data.binance.vision/data/futures/um/daily/premiumIndexKlines/{sym}/1h/{sym}-1h-{d:%Y-%m-%d}.zip" for d in days
    ]
    f_urls = [
        f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{m:%Y-%m}.zip" for m in months
    ]

    with ThreadPoolExecutor(max_workers=16) as ex:
        k_parts = [df for df in ex.map(_fetch_binance_zip_csv, k_urls) if df is not None and len(df) > 0]
        if len(k_parts) < 36:
            return coin, None
        p_parts = [df for df in ex.map(_fetch_binance_zip_csv, p_urls) if df is not None and len(df) > 0]
        f_parts = [df for df in ex.map(_fetch_binance_zip_csv, f_urls) if df is not None and len(df) > 0]

    # Normalize klines columns
    k_rows = []
    for df in k_parts:
        df = df.iloc[:, :11].copy()
        df.columns = ["ts", "o", "h", "l", "c", "vol", "ct", "qvol", "ntrades", "tb_vol", "tb_qvol"]
        k_rows.append(df)
    kdf = pd.concat(k_rows, ignore_index=True)
    kdf["dt"] = pd.to_datetime(kdf["ts"].astype(np.int64), unit="ms", utc=True).dt.floor("h")
    for col in ("o", "h", "l", "c", "qvol", "ntrades", "tb_qvol"):
        kdf[col] = pd.to_numeric(kdf[col], errors="coerce")
    kdf = kdf.drop_duplicates("dt", keep="last").set_index("dt").sort_index()

    # Premium index
    prem_s = pd.Series(0.0, index=ix, dtype=np.float64)
    if p_parts:
        p_rows = []
        for df in p_parts:
            df = df.iloc[:, :5].copy()
            df.columns = ["ts", "po", "ph", "pl", "pc"]
            p_rows.append(df)
        pdf = pd.concat(p_rows, ignore_index=True)
        pdf["dt"] = pd.to_datetime(pdf["ts"].astype(np.int64), unit="ms", utc=True).dt.floor("h")
        pdf["pc"] = pd.to_numeric(pdf["pc"], errors="coerce")
        pdf = pdf.drop_duplicates("dt", keep="last").set_index("dt").sort_index()
        prem_s = pdf["pc"].reindex(ix).fillna(0.0)

    # Funding rate
    fr_settle = pd.Series(0.0, index=ix, dtype=np.float64)
    if f_parts:
        f_rows = []
        for df in f_parts:
            # columns: calc_time, funding_interval_hours, last_funding_rate (or 2-col legacy)
            ts_c = df.iloc[:, 0]
            rate_c = df.iloc[:, -1]
            f_rows.append(pd.DataFrame({"ts": ts_c, "rate": rate_c}))
        fdf = pd.concat(f_rows, ignore_index=True)
        fdf["dt"] = pd.to_datetime(fdf["ts"].astype(np.int64), unit="ms", utc=True).dt.round("h")
        fdf["rate"] = pd.to_numeric(fdf["rate"], errors="coerce")
        fdf = fdf.dropna().drop_duplicates("dt", keep="last").set_index("dt").sort_index()
        fr_settle = fdf["rate"].reindex(ix).fillna(0.0)
    fr_rate = fr_settle.replace(0.0, np.nan).ffill().fillna(0.0)

    # Align klines
    o = kdf["o"].reindex(ix)
    h = kdf["h"].reindex(ix)
    l = kdf["l"].reindex(ix)
    c = kdf["c"].reindex(ix)
    qv = kdf["qvol"].reindex(ix)
    nt = kdf["ntrades"].reindex(ix)
    tbq = kdf["tb_qvol"].reindex(ix)
    ret = c.pct_change(fill_method=None)
    imb = ((2.0 * tbq - qv) / qv.replace(0.0, np.nan)).clip(-1.0, 1.0)

    out = dict(
        open=o, high=h, low=l, close=c, ret=ret, qvol=qv, ntrades=nt,
        prem=prem_s, taker_imb=imb, fund_rate=fr_rate, fund_settle=fr_settle,
    )
    pd.to_pickle(out, cache_fp)
    return coin, out


def fetch_part_d(target_extra: int = 30) -> None:
    print(f"\n=== PART D: Expanded Legacy 65-Coin 1H Panel (target +{target_extra} coins) ===", flush=True)
    p35 = load_1h_panel_v4()
    ix = p35["index"]
    existing = set(p35["close"].columns)

    t0 = time.time()
    extras: Dict[str, Dict[str, pd.Series]] = {}
    cand_list = [c for c in EXTRA_CANDIDATES if c not in existing]
    for coin in cand_list:
        if len(extras) >= target_extra:
            break
        tc = time.time()
        nm, res = _download_extra_coin(coin, ix)
        if res is not None:
            extras[nm] = res
            cov = res["close"].notna().mean() * 100
            print(f"  [{len(extras):2d}/{target_extra}] {nm:6s}: OK cov={cov:5.1f}% ({time.time()-tc:.1f}s)", flush=True)
        else:
            print(f"  [skip] {nm:6s}: insufficient history", flush=True)

    # Merge cleanly into panel_65.pkl
    all_keys = ["open", "high", "low", "close", "ret", "qvol", "ntrades", "prem", "taker_imb", "fund_rate", "fund_settle"]
    p65: Dict[str, object] = {"index": ix}
    for k in all_keys:
        add_df = pd.DataFrame({c: extras[c][k] for c in sorted(extras.keys())}, index=ix)
        p65[k] = pd.concat([p35[k], add_df], axis=1)
    pd.to_pickle(p65, D9 / "panel_65.pkl")
    print(f"  Saved panel_65.pkl: {len(p65['close'].columns)} coins x {len(ix)} hours in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="a,b,c,d")
    args = ap.parse_args()
    parts = {x.strip().lower() for x in args.part.split(",")}
    if "a" in parts:
        fetch_part_a()
    if "b" in parts:
        fetch_part_b()
    if "d" in parts:
        fetch_part_d(target_extra=30)
    if "c" in parts:
        fetch_part_c()


if __name__ == "__main__":
    main()
