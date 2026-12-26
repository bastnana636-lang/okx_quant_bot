"""Fetch and causally align point-in-time on-chain flow data for V6 experiments.

All daily on-chain observations for UTC date D represent end-of-day state and
are mapped to (D + 1 day, 02:00 UTC) so that no look-ahead leakage occurs.
Also saves a +24h extra-lagged panel (onchain_panel_lag24.pkl) for lag stress testing.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/exp_v4"), str(ROOT / "scripts/exp_v3"), str(ROOT)]

from engines_v4 import load_1h_panel_v4  # noqa: E402

D = ROOT / "data/exp_v6"
RAW = D / "raw"
RAW.mkdir(parents=True, exist_ok=True)

START_DATE = "2021-10-01"
END_DATE = "2026-12-26"

CHAIN_STAB_MAP = {
    "ETH": "Ethereum",
    "SOL": "Solana",
    "ARB": "Arbitrum",
    "OP": "Optimism",
    "AVAX": "Avalanche",
    "BNB": "BSC",
    "TRX": "Tron",
    "SUI": "Sui",
    "APT": "Aptos",
    "NEAR": "Near",
    "ADA": "Cardano",
    "ALGO": "Algorand",
    "INJ": "Injective",
    "ICP": "ICP",
    "FIL": "Filecoin",
    "ATOM": "CosmosHub",
    "DOT": "Polkadot",
    "VET": "VeChain",
}

PROTOCOL_MAP = {
    "AAVE": "aave",
    "UNI": "uniswap",
    "LDO": "lido",
    "CRV": "curve-dex",
    "COMP": "compound-finance",
    "DYDX": "dydx",
}

CM_ASSETS = [
    "AAVE", "ADA", "ALGO", "BCH", "BNB", "BTC", "COMP", "CRV",
    "DOGE", "DOT", "ETC", "ETH", "ICP", "LDO", "LINK", "LTC",
    "MANA", "TRX", "UNI", "XRP", "ZEC",
]


def fetch_json(url: str, cache_path: Path, retries: int = 3, timeout: int = 20) -> Optional[Any]:
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text())
        except Exception:
            cache_path.unlink(missing_ok=True)
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=timeout, headers={"User-Agent": "nabot-research/1.0"})
            if r.status_code == 404:
                return None
            if r.status_code == 429:
                time.sleep(3 * (attempt + 1))
                continue
            r.raise_for_status()
            data = r.json()
            cache_path.write_text(json.dumps(data))
            return data
        except Exception as exc:
            if attempt == retries - 1:
                print(f"[WARN] failed {url}: {str(exc)[:100]}", flush=True)
            time.sleep(1.5 * (attempt + 1))
    return None


def _parse_stablecoin_chart(raw: Any) -> pd.Series:
    if not raw or not isinstance(raw, list):
        return pd.Series(dtype=float)
    rows = {}
    for item in raw:
        d = item.get("date")
        if d is None:
            continue
        ts = pd.to_datetime(int(d), unit="s", utc=True).normalize()
        circ = item.get("totalCirculatingUSD") or item.get("totalCirculating") or {}
        val = circ.get("peggedUSD")
        if val is None and isinstance(circ, dict) and circ:
            val = sum(float(v) for v in circ.values() if isinstance(v, (int, float)))
        if val is not None and float(val) > 0:
            rows[ts] = float(val)
    if not rows:
        return pd.Series(dtype=float)
    s = pd.Series(rows).sort_index()
    return s[~s.index.duplicated(keep="last")]


def _parse_chain_tvl(raw: Any) -> pd.Series:
    if not raw or not isinstance(raw, list):
        return pd.Series(dtype=float)
    rows = {}
    for item in raw:
        d = item.get("date")
        v = item.get("tvl")
        if d is not None and v is not None and float(v) > 0:
            ts = pd.to_datetime(int(d), unit="s", utc=True).normalize()
            rows[ts] = float(v)
    if not rows:
        return pd.Series(dtype=float)
    s = pd.Series(rows).sort_index()
    return s[~s.index.duplicated(keep="last")]


def _parse_protocol_tvl(raw: Any) -> pd.Series:
    if not raw or not isinstance(raw, dict):
        return pd.Series(dtype=float)
    arr = raw.get("tvl")
    if isinstance(arr, list) and arr:
        rows = {}
        for item in arr:
            d = item.get("date")
            v = item.get("totalLiquidityUSD")
            if d is not None and v is not None and float(v) > 0:
                ts = pd.to_datetime(int(d), unit="s", utc=True).normalize()
                rows[ts] = float(v)
        if rows:
            s = pd.Series(rows).sort_index()
            return s[~s.index.duplicated(keep="last")]
    return pd.Series(dtype=float)


def fetch_coinmetrics_asset(asset: str, metrics: str) -> pd.DataFrame:
    cache_path = RAW / f"cm_{asset.lower()}.json"
    if cache_path.exists():
        try:
            records = json.loads(cache_path.read_text())
        except Exception:
            records = []
    else:
        records = []
        url: Optional[str] = (
            f"https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
            f"?assets={asset.lower()}&metrics={metrics}"
            f"&start_time={START_DATE}&end_time={END_DATE}&page_size=10000"
        )
        while url:
            for attempt in range(3):
                try:
                    r = requests.get(url, timeout=25)
                    if r.status_code == 429:
                        time.sleep(3 * (attempt + 1))
                        continue
                    r.raise_for_status()
                    payload = r.json()
                    records.extend(payload.get("data", []))
                    url = payload.get("next_page_url")
                    break
                except Exception as exc:
                    if attempt == 2:
                        print(f"[WARN] CM {asset} failed: {str(exc)[:100]}", flush=True)
                        url = None
                    time.sleep(1.5 * (attempt + 1))
        if records:
            cache_path.write_text(json.dumps(records))
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    df["time"] = pd.to_datetime(df["time"], utc=True).dt.normalize()
    df = df.drop_duplicates(subset=["time"], keep="last").set_index("time").sort_index()
    for col in df.columns:
        if col != "asset":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _to_causal_1h(daily_df: pd.DataFrame, idx_1h: pd.DatetimeIndex, extra_lag_hours: int = 0) -> pd.DataFrame:
    shifted = daily_df.copy()
    shifted.index = pd.DatetimeIndex(shifted.index) + pd.Timedelta(days=1, hours=2 + extra_lag_hours)
    if shifted.index.tz is None:
        shifted.index = shifted.index.tz_localize("UTC")
    else:
        shifted.index = shifted.index.tz_convert("UTC")
    shifted = shifted[~shifted.index.duplicated(keep="last")].sort_index()
    # ffill up to 72h to avoid leaking stale numbers across long outages
    return shifted.reindex(idx_1h).ffill(limit=72)


def main() -> None:
    print("1. Fetching DefiLlama global stablecoin supply...", flush=True)
    global_raw = fetch_json(
        "https://stablecoins.llama.fi/stablecoincharts/all",
        RAW / "dl_stables_all.json",
    )
    global_stab = _parse_stablecoin_chart(global_raw)
    print(f"   global_stab: {len(global_stab)} days ({global_stab.index.min()} -> {global_stab.index.max()})", flush=True)

    print("2. Fetching DefiLlama chain stablecoins & chain/protocol TVL...", flush=True)
    chain_stab_daily: Dict[str, pd.Series] = {}
    raw_tvl_daily: Dict[str, pd.Series] = {}

    def _get_chain(sym_chain):
        sym, chain = sym_chain
        cs = fetch_json(
            f"https://stablecoins.llama.fi/stablecoincharts/{chain}",
            RAW / f"dl_stab_{sym}.json",
        )
        tv = fetch_json(
            f"https://api.llama.fi/v2/historicalChainTvl/{chain}",
            RAW / f"dl_tvl_{sym}.json",
        )
        return sym, _parse_stablecoin_chart(cs), _parse_chain_tvl(tv)

    def _get_proto(sym_slug):
        sym, slug = sym_slug
        pr = fetch_json(
            f"https://api.llama.fi/protocol/{slug}",
            RAW / f"dl_proto_{sym}.json",
            timeout=30,
        )
        return sym, _parse_protocol_tvl(pr)

    with ThreadPoolExecutor(6) as pool:
        futs = [pool.submit(_get_chain, item) for item in CHAIN_STAB_MAP.items()]
        for f in as_completed(futs):
            sym, cs, tv = f.result()
            if len(cs) > 30:
                chain_stab_daily[sym] = cs
            if len(tv) > 30:
                raw_tvl_daily[sym] = tv
        pfuts = [pool.submit(_get_proto, item) for item in PROTOCOL_MAP.items()]
        for f in as_completed(pfuts):
            sym, tv = f.result()
            if len(tv) > 30:
                raw_tvl_daily[sym] = tv

    print(f"   chain_stab covered: {len(chain_stab_daily)} -> {sorted(chain_stab_daily.keys())}", flush=True)
    print(f"   raw_tvl covered:    {len(raw_tvl_daily)} -> {sorted(raw_tvl_daily.keys())}", flush=True)

    print("3. Fetching CoinMetrics exchange flows & active addresses...", flush=True)
    cm_frames: Dict[str, pd.DataFrame] = {}

    def _get_cm(asset):
        metrics = "FlowInExUSD,FlowOutExUSD,SplyExNtv,AdrActCnt" if asset in ("BTC", "ETH") else "AdrActCnt"
        return asset, fetch_coinmetrics_asset(asset, metrics)

    with ThreadPoolExecutor(4) as pool:
        for asset, df in pool.map(_get_cm, CM_ASSETS):
            if not df.empty:
                cm_frames[asset] = df

    print(f"   CoinMetrics covered: {len(cm_frames)} -> {sorted(cm_frames.keys())}", flush=True)

    print("4. Loading 1h close prices to deflate TVL (remove price momentum)...", flush=True)
    p1h = load_1h_panel_v4()
    close_1h = p1h["close"]
    daily_close = close_1h.resample("1D").last()
    # Keep UTC midnight normalized index
    daily_close.index = pd.DatetimeIndex(daily_close.index).tz_convert("UTC").normalize()

    daily_idx = pd.date_range(START_DATE, END_DATE, freq="1D", tz="UTC")
    daily = pd.DataFrame(index=daily_idx)

    # Global stablecoin features
    gs = global_stab.reindex(daily_idx).ffill(limit=5)
    daily["global_stab_usd"] = gs
    daily["global_stab_14d"] = np.log(gs / gs.shift(14))
    daily["global_stab_30d"] = np.log(gs / gs.shift(30))

    # Coin-level chain stablecoins
    for sym, s in chain_stab_daily.items():
        cs = s.reindex(daily_idx).ffill(limit=5)
        cs = cs.where(cs > 1e5, np.nan)  # ignore dust chains (<$100k)
        daily[f"chain_stab_14d_{sym}"] = np.log(cs / cs.shift(14))

    # Coin-level price-deflated real TVL
    for sym, s in raw_tvl_daily.items():
        tv = s.reindex(daily_idx).ffill(limit=5)
        if sym in daily_close.columns:
            px = daily_close[sym].reindex(daily_idx).ffill(limit=5)
            real_tvl = (tv / px.replace(0, np.nan)).where(tv > 1e5, np.nan)
            daily[f"real_tvl_14d_{sym}"] = np.log(real_tvl / real_tvl.shift(14))
        else:
            print(f"   [SKIP] no close price for real_tvl {sym}", flush=True)

    # CoinMetrics BTC/ETH exchange netflow & supply
    if "BTC" in cm_frames and "ETH" in cm_frames:
        btc = cm_frames["BTC"].reindex(daily_idx)
        eth = cm_frames["ETH"].reindex(daily_idx)
        nf_btc = btc.get("FlowInExUSD", pd.Series(dtype=float)) - btc.get("FlowOutExUSD", pd.Series(dtype=float))
        nf_eth = eth.get("FlowInExUSD", pd.Series(dtype=float)) - eth.get("FlowOutExUSD", pd.Series(dtype=float))
        nf_tot = nf_btc.fillna(0) + nf_eth.fillna(0)
        nf_tot = nf_tot.where(nf_btc.notna() | nf_eth.notna(), np.nan)
        nf3 = nf_tot.rolling(3, min_periods=2).sum()
        nf3_mu = nf3.rolling(30, min_periods=14).mean()
        nf3_sd = nf3.rolling(30, min_periods=14).std().replace(0, np.nan)
        daily["cex_netflow_usd"] = nf_tot
        daily["cex_nf_z3"] = (nf3 - nf3_mu) / nf3_sd

        sp_btc = np.log(btc["SplyExNtv"].where(btc["SplyExNtv"] > 0)).diff(7)
        sp_eth = np.log(eth["SplyExNtv"].where(eth["SplyExNtv"] > 0)).diff(7)
        daily["cex_sply_7d"] = pd.concat([sp_btc, sp_eth], axis=1).mean(axis=1)

    # CoinMetrics active addresses momentum
    for sym, df in cm_frames.items():
        if "AdrActCnt" in df.columns:
            aa = df["AdrActCnt"].reindex(daily_idx).where(lambda x: x > 0)
            daily[f"adr_act_14d_{sym}"] = np.log(
                aa.rolling(7, min_periods=4).mean() / aa.rolling(30, min_periods=15).mean()
            )

    # Drop completely empty columns
    daily = daily.replace([np.inf, -np.inf], np.nan)
    daily = daily.dropna(axis=1, how="all")

    # Coverage diagnostics
    print("\n=== DAILY COVERAGE SUMMARY ===", flush=True)
    core_cols = [c for c in ["global_stab_14d", "global_stab_30d", "cex_nf_z3", "cex_sply_7d"] if c in daily.columns]
    for c in core_cols:
        by_y = daily[c].notna().groupby(daily.index.year).sum().to_dict()
        print(f"  {c:20s}: total={int(daily[c].notna().sum()):4d}  by_year={by_y}", flush=True)

    cs_cols = [c for c in daily.columns if c.startswith("chain_stab_14d_")]
    tv_cols = [c for c in daily.columns if c.startswith("real_tvl_14d_")]
    aa_cols = [c for c in daily.columns if c.startswith("adr_act_14d_")]
    print(f"  chain_stab_14d cols: {len(cs_cols)}  {[c.replace('chain_stab_14d_','') for c in cs_cols]}", flush=True)
    print(f"  real_tvl_14d cols:   {len(tv_cols)}  {[c.replace('real_tvl_14d_','') for c in tv_cols]}", flush=True)
    print(f"  adr_act_14d cols:    {len(aa_cols)}  {[c.replace('adr_act_14d_','') for c in aa_cols]}", flush=True)

    idx_1h = pd.date_range(START_DATE, END_DATE, freq="1h", tz="UTC")
    panel = _to_causal_1h(daily, idx_1h, extra_lag_hours=0)
    panel_lag24 = _to_causal_1h(daily, idx_1h, extra_lag_hours=24)

    panel.to_pickle(D / "onchain_panel.pkl")
    panel_lag24.to_pickle(D / "onchain_panel_lag24.pkl")
    daily.to_pickle(D / "onchain_daily.pkl")

    meta = {
        "core_cols": core_cols,
        "chain_stab_coins": [c.replace("chain_stab_14d_", "") for c in cs_cols],
        "real_tvl_coins": [c.replace("real_tvl_14d_", "") for c in tv_cols],
        "adr_act_coins": [c.replace("adr_act_14d_", "") for c in aa_cols],
        "total_cols": len(panel.columns),
        "rows_1h": len(panel),
        "start_1h": str(panel.index.min()),
        "end_1h": str(panel.index.max()),
        "causal_alignment": "daily D -> (D + 1d 02:00 UTC) -> ffill(limit=72)",
    }
    (D / "onchain_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nSaved {D / 'onchain_panel.pkl'} ({panel.shape}) and lag24 version.", flush=True)


if __name__ == "__main__":
    main()
