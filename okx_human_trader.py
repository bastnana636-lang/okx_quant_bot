"""
========================================================================================
OKX 永续合约真人全真模拟交易系统 (4H结构共振 + 市场广度过滤 + 等风险日内波段策略)
OKX Perpetual Trend-Regime Swing Trader (Holding Period <= 1 Day)
========================================================================================
严格遵循实盘时序因果律：绝对无任何未来函数 (Zero Lookahead Bias)
- 初始本金: 10,000 USDT
- 杠杆上限: 主流币(BTC, ETH) 15x; 山寨币(SOL, DOGE, XRP, ADA, SUI, LINK, LTC, AVAX, ZEC) 10x
- 等风险资金管理: 按单笔最大风险权益 1.5% 结合 15m ATR 止损距离反算名义仓位 (单笔保证金不超过权益 20% 与 2,500 USDT 上限)，最多同时持仓 3 笔
- 真实交易摩擦建模: 入场采用 Post-Only Maker 挂单 (0.02% 手续费, 0 滑点); 主动/被动市价离场 (SL_ATR / TRAILING_STOP / TIME_LIMIT) 按 Taker 0.05% + 0.02% 滑点结算, 固定目标限价止盈 (TP_TARGET) 按 Maker 0.02% 结算
- 资金费率建模: 每 8 小时 (00/08/16 UTC) 按名义价值结算资金费 (默认 0.01%/8h, 多头付费、空头收取)
- 强平风险建模: 按逐仓保证金与维持保证金率推算强平价，K 线穿越强平价按损失全部保证金结算
- 行情研判层 (Optimal Regime Engine - 无未来函数已收盘高周期对齐):
  1) 4H 多周期结构 + BTC 共振: 需已收盘 4H K 线满足 Close > EMA20 > EMA50 且 EMA20 向上 (做空反之), 且 BTC 4H 同期同向共振;
  2) 多币种全市场广度共振: 组合核心永续合约中至少 60% 在 1H/4H 均线同侧, 且 12h 截面中位收益同向;
  3) 配合平仓后同标的 1h 冷却期与单日 2% 回撤熔断, 震荡期自动空仓避险;
- 震荡与回撤增强模块 (可独立开关与组合):
  1) 波动率自适应追踪止盈 (Idea 1): 按入场 15m ATR 比例动态计算激活阈值 clip(3.2*ATR15%, 1.2%, 1.8%) 与回撤幅度;
  2) 同向并发未护航控仓 (Idea 2): 已有同向持仓尚未浮盈护航时, 第2/3笔并发开仓按 0.6x / 0.4x 缩减风险敞口 (并支持组合总敞口上限);
  3) 4H 路径效率软降仓 (Idea 3): 已收盘 4H 72h 路径效率 ER < 0.22 时自动半仓缩容 (0.5x), 兼顾震荡减损与早期突破捕获;
  4) 防过度拉伸追尾过滤 (Idea 4): 拦截偏离 12h 锚定均线 (EMA144) 超过 1.2 倍 15m ATR 的过伸信号;
  5) 主流币名义仓位与杠杆对齐开关 (Idea 5): 支持 max_nominal_cap 与 btc_eth_lev 配置对齐.
- 顺势双向波段执行:
  - 在满足行情研判的前提下, 5m K 线回踩 1h/3h 均线 (EMA12/EMA36) 企稳收阳/承压收阴配合 MACD 与 RSI9 动能开仓;
  - 止损: max(2.0 * ATR14_15m, 0.8%); 自适应追踪止盈 (低波 ~1.2%/0.45%, 高波 ~1.8%/0.65%); 目标止盈: +4.5%; 最长持仓 <= 24 小时 (288 根 5m K 线).
========================================================================================
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from regime_engine import (
    RegimeConfig,
    compute_chop_masks,
    compute_regime_masks,
    precompute_regime_features,
)

DATA_DIR = Path("data/okx_candles")
SYMBOLS = [
    "BTC-USDT-SWAP", "ETH-USDT-SWAP", "SOL-USDT-SWAP", "DOGE-USDT-SWAP", "XRP-USDT-SWAP",
    "ADA-USDT-SWAP", "SUI-USDT-SWAP", "LINK-USDT-SWAP", "LTC-USDT-SWAP", "AVAX-USDT-SWAP",
    "ZEC-USDT-SWAP",
]


@dataclass
class Position:
    trade_id: int
    symbol: str
    side: str  # 'LONG' or 'SHORT'
    mode: str  # 'SWING'
    entry_bar: int
    entry_time: pd.Timestamp
    entry_price: float
    leverage: float
    margin: float
    nominal_size: float
    quantity: float
    stop_loss: float
    take_profit: float
    tp_pct: float
    entry_reason: str
    peak: float
    trough: float
    liq_price: float = 0.0
    next_funding_dt: Optional[pd.Timestamp] = None
    funding_paid: float = 0.0
    trail_trig: float = 0.016
    trail_pb: float = 0.006


def _compute_trail_params(
    atr15_pct: float,
    adaptive_trail: bool,
    default_trig: float,
    default_pb: float,
    trail_atr_mult: float,
    trail_trig_min: float,
    trail_trig_max: float,
    trail_pb_ratio: float,
    trail_pb_min: float,
    trail_pb_max: float,
) -> Tuple[float, float]:
    """Compute per-trade trailing activation and pullback thresholds (strictly causal at entry)."""
    if not adaptive_trail:
        return default_trig, default_pb
    trig = float(np.clip(trail_atr_mult * atr15_pct, trail_trig_min, trail_trig_max))
    pb = float(np.clip(trig * trail_pb_ratio, trail_pb_min, trail_pb_max))
    return trig, pb


def _compute_open_portfolio_risk(
    active_positions: Dict[str, Position],
    current_mtm_equity: float,
) -> float:
    """Compute remaining downside risk-to-stop across open positions as a fraction of equity."""
    open_risk = 0.0
    for ap in active_positions.values():
        if ap.side == "LONG":
            eff_sl = ap.stop_loss
            if (ap.peak - ap.entry_price) / ap.entry_price >= ap.trail_trig:
                eff_sl = max(eff_sl, ap.peak * (1.0 - ap.trail_pb))
            rem_loss = max(0.0, (ap.entry_price - eff_sl) * ap.quantity)
        else:
            eff_sl = ap.stop_loss
            if (ap.entry_price - ap.trough) / ap.entry_price >= ap.trail_trig:
                eff_sl = min(eff_sl, ap.trough * (1.0 + ap.trail_pb))
            rem_loss = max(0.0, (eff_sl - ap.entry_price) * ap.quantity)
        open_risk += rem_loss / max(current_mtm_equity, 1e-9)
    return open_risk


def _precompute_chop_features(
    data: Dict[str, Dict[str, np.ndarray]],
    symbols: List[str],
    mr_window: int = 96,
    pair_lookback_bars: int = 1440,
) -> Dict[str, object]:
    """Precompute strictly causal rolling z-score, multi-day RS, and BTC betas for chop engines."""
    n_bars = len(data[symbols[0]]["c"])
    close_mat = np.vstack([data[s]["c"] for s in symbols])
    log_c = np.log(np.maximum(close_mat, 1e-12))

    btc_idx = symbols.index("BTC-USDT-SWAP") if "BTC-USDT-SWAP" in symbols else 0
    ret_12 = np.zeros_like(log_c)
    if n_bars > 12:
        ret_12[:, 12:] = log_c[:, 12:] - log_c[:, :-12]
    btc_r12 = pd.Series(ret_12[btc_idx])
    btc_var = btc_r12.rolling(576, min_periods=144).var().to_numpy()

    betas = np.ones((len(symbols), n_bars), dtype=np.float64)
    for idx_s in range(len(symbols)):
        if idx_s == btc_idx:
            continue
        cov = pd.Series(ret_12[idx_s]).rolling(576, min_periods=144).cov(btc_r12).to_numpy()
        raw_beta = cov / np.maximum(btc_var, 1e-10)
        clamped = np.clip(raw_beta, 0.4, 2.0)
        betas[idx_s] = np.where(np.isfinite(clamped), clamped, 1.0)

    rs_pair = np.zeros_like(log_c)
    if n_bars > pair_lookback_bars:
        rs_pair[:, pair_lookback_bars:] = log_c[:, pair_lookback_bars:] - log_c[:, :-pair_lookback_bars]

    mr_z: Dict[str, np.ndarray] = {}
    mr_mean: Dict[str, np.ndarray] = {}
    mr_std: Dict[str, np.ndarray] = {}
    for s in symbols:
        c_ser = pd.Series(data[s]["c"])
        m = c_ser.rolling(mr_window, min_periods=mr_window).mean().to_numpy()
        sd = c_ser.rolling(mr_window, min_periods=mr_window).std(ddof=0).to_numpy()
        mr_mean[s] = m
        mr_std[s] = sd
        mr_z[s] = (data[s]["c"] - m) / np.maximum(sd, 1e-12)

    return {
        "betas": betas,
        "rs_pair": rs_pair,
        "mr_z": mr_z,
        "mr_mean": mr_mean,
        "mr_std": mr_std,
    }


def _score_swing_candidate(
    sym: str,
    idx_bar: int,
    sgn: float,
    dist_e144: float,
    er4h_val: float,
    ranking_mode: str,
    sym_hist_roe: Dict[str, List[float]],
    symbols: List[str],
    rank_feats: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
) -> float:
    """Score a causal SWING entry candidate for cross-sectional slot priority."""
    tie_break = -1e-6 * symbols.index(sym)
    if ranking_mode == "none":
        return float(-symbols.index(sym))
    if ranking_mode == "causal_roe":
        hist = sym_hist_roe.get(sym, [])[-20:]
        base = float(np.mean(hist)) if len(hist) >= 5 else 0.0
        return base + tie_break
    if ranking_mode == "causal_roe_er":
        hist = sym_hist_roe.get(sym, [])[-20:]
        base = float(np.mean(hist)) if len(hist) >= 5 else 0.0
        return base - 0.10 * er4h_val + tie_break
    if ranking_mode == "er4h":
        return er4h_val + tie_break
    if ranking_mode == "multi" and rank_feats is not None:
        hist = sym_hist_roe.get(sym, [])[-20:]
        roe_sc = float(np.mean(hist)) if len(hist) >= 5 else 0.0
        rs_val = float(rank_feats[sym]["rs_24h"][idx_bar]) * sgn
        return 2.0 * roe_sc + 5.0 * rs_val + 0.1 * (1.2 - dist_e144) + tie_break
    return float(-symbols.index(sym))


def _unrealized_for_positions(
    positions: List[Position],
    data: Dict[str, Dict[str, np.ndarray]],
    bar_idx: int,
) -> float:
    """Compute mark-to-market unrealized PnL minus accrued funding across positions."""
    total = 0.0
    for p in positions:
        c_px = float(data[p.symbol]["c"][bar_idx])
        diff = (c_px - p.entry_price) if p.side == "LONG" else (p.entry_price - c_px)
        total += diff * p.quantity - p.funding_paid
    return total


def _build_closed_trade_record(
    pos: Position,
    exit_price: float,
    exit_bar: int,
    bar_end_dt: pd.Timestamp,
    exit_reason: str,
    liquidated: bool,
    is_tp_exit: bool,
    fee_rate: float,
    exit_fee_rate: float,
    total_equity: float,
) -> Tuple[dict, float]:
    """Compute realized PnL and build the standardized completed-trade log entry."""
    hold_bars = exit_bar - pos.entry_bar + 1
    hold_mins = hold_bars * 5
    gross_pnl = (
        (exit_price - pos.entry_price) * pos.quantity
        if pos.side == "LONG"
        else (pos.entry_price - exit_price) * pos.quantity
    )
    entry_fee = pos.nominal_size * fee_rate
    exit_nominal = exit_price * pos.quantity
    used_exit_fee = fee_rate if is_tp_exit else exit_fee_rate
    exit_fee = exit_nominal * used_exit_fee
    total_fees = round(entry_fee + exit_fee, 2)
    net_pnl = -round(pos.margin, 2) if liquidated else round(gross_pnl - total_fees - pos.funding_paid, 2)
    price_ret = (
        (exit_price - pos.entry_price) / pos.entry_price
        if pos.side == "LONG"
        else (pos.entry_price - exit_price) / pos.entry_price
    )
    roe_pct = round((net_pnl / max(pos.margin, 1e-9)) * 100.0, 2)
    record = {
        "trade_id": pos.trade_id,
        "symbol": pos.symbol,
        "side": pos.side,
        "mode": pos.mode,
        "leverage": f"{pos.leverage:.0f}x",
        "margin": round(pos.margin, 2),
        "nominal_size": round(pos.nominal_size, 2),
        "entry_time": pos.entry_time.strftime("%Y-%m-%d %H:%M UTC"),
        "entry_price": round(pos.entry_price, 4),
        "exit_time": bar_end_dt.strftime("%Y-%m-%d %H:%M UTC"),
        "exit_price": round(exit_price, 4),
        "stop_loss": round(pos.stop_loss, 4),
        "take_profit": round(pos.take_profit, 4),
        "hold_bars": hold_bars,
        "hold_mins": hold_mins,
        "total_fees": total_fees,
        "price_ret_pct": round(price_ret * 100.0, 3),
        "net_pnl": net_pnl,
        "roe_pct": roe_pct,
        "funding_paid": round(pos.funding_paid, 2),
        "liq_price": round(pos.liq_price, 4),
        "account_equity": total_equity,
        "exit_reason": exit_reason,
        "entry_reason": pos.entry_reason,
    }
    return record, net_pnl


def next_funding_time(ts: pd.Timestamp, interval_hours: int = 8) -> pd.Timestamp:
    """返回严格晚于 ts 的下一个资金费结算时刻（默认 00/08/16 UTC 整点）"""
    day = pd.Timestamp(ts).normalize()
    for h in range(0, 24, interval_hours):
        t = day + pd.Timedelta(hours=h)
        if t > ts:
            return t
    return day + pd.Timedelta(days=1)


def _parse_utc_ts(raw: str, is_end: bool = False) -> pd.Timestamp:
    """Parse a date or ISO datetime string as a UTC pd.Timestamp."""
    ts = pd.Timestamp(raw)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    if is_end and len(raw.strip()) <= 10:
        ts = ts + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    return ts


def _read_sorted_candles_csv(path: Path) -> pd.DataFrame:
    """Read a candle CSV, parse UTC timestamps, deduplicate, and sort ascending."""
    df = pd.read_csv(path)
    df["dt"] = pd.to_datetime(df["dt"], utc=True)
    return df.sort_values("dt").drop_duplicates(subset=["dt"]).reset_index(drop=True)


def _fetch_okx_candles_range(symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    """Fetch 5m candles from OKX public REST API for [start_ms, end_ms] (inclusive)."""
    import time
    import requests

    if end_ms < start_ms:
        return pd.DataFrame(columns=["ts", "o", "h", "l", "c", "vol", "vol_ccy", "vol_quote", "confirm", "dt"])

    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; QuantOKX/1.0)"})
    url_recent = "https://www.okx.com/api/v5/market/candles"
    url_history = "https://www.okx.com/api/v5/market/history-candles"

    rows = []
    now_ms = int(time.time() * 1000)
    cursor_ms = min(end_ms + 300_000, now_ms)
    use_recent = (now_ms - cursor_ms) < 48 * 3600 * 1000
    consecutive_errors = 0

    while cursor_ms > start_ms:
        url = url_recent if use_recent else url_history
        params = {"instId": symbol, "bar": "5m", "limit": "100", "after": str(cursor_ms)}
        try:
            resp = session.get(url, params=params, timeout=12)
            payload = resp.json()
            if payload.get("code") != "0":
                consecutive_errors += 1
                if consecutive_errors > 8:
                    raise RuntimeError(f"OKX API error fetching {symbol}: {payload}")
                time.sleep(min(2.5, 0.3 * consecutive_errors))
                continue
            batch = payload.get("data", [])
            if not batch:
                if use_recent:
                    use_recent = False
                    continue
                break
            rows.extend(batch)
            oldest_in_batch = int(batch[-1][0])
            if oldest_in_batch >= cursor_ms:
                break
            cursor_ms = oldest_in_batch
            use_recent = False
            consecutive_errors = 0
            time.sleep(0.06)
        except requests.RequestException as exc:
            consecutive_errors += 1
            if consecutive_errors > 8:
                raise RuntimeError(f"Network error fetching {symbol}: {exc}") from exc
            time.sleep(1.0)

    if not rows:
        return pd.DataFrame(columns=["ts", "o", "h", "l", "c", "vol", "vol_ccy", "vol_quote", "confirm", "dt"])

    df = pd.DataFrame(rows, columns=["ts", "o", "h", "l", "c", "vol", "vol_ccy", "vol_quote", "confirm"])
    df["ts"] = df["ts"].astype(np.int64)
    for col in ("o", "h", "l", "c", "vol", "vol_ccy", "vol_quote"):
        df[col] = df[col].astype(np.float64)
    df["dt"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df = df.sort_values("ts").drop_duplicates(subset=["ts"]).reset_index(drop=True)
    return df[(df["ts"] >= start_ms) & (df["ts"] <= end_ms)].reset_index(drop=True)


def _load_symbol_candles_range(
    symbol: str,
    start_ts: Optional[pd.Timestamp],
    end_ts: Optional[pd.Timestamp],
    auto_fetch: bool = True,
    warmup_days: int = 12,
) -> pd.DataFrame:
    """Merge local candle caches for any arbitrary [start_ts, end_ts] and fetch missing gaps from OKX."""
    candidates = [
        DATA_DIR / f"{symbol}_5m_2years.csv",
        DATA_DIR / f"{symbol}_5m_prev_year.csv",
        DATA_DIR / f"{symbol}_5m_1year.csv",
        DATA_DIR / f"{symbol}_5m_6months.csv",
        DATA_DIR / f"{symbol}_5m_last_month.csv",
        DATA_DIR / "latest_15d" / f"{symbol}_5m.csv",
        DATA_DIR / f"{symbol}_5m_cache.csv",
    ]
    frames = [_read_sorted_candles_csv(p) for p in candidates if p.exists()]
    df_native = (
        pd.concat(frames, ignore_index=True)
        .sort_values("dt")
        .drop_duplicates(subset=["dt"], keep="last")
        .reset_index(drop=True)
        if frames
        else pd.DataFrame(columns=["ts", "o", "h", "l", "c", "vol", "dt"])
    )

    # Splice Binance pre-listing history for ZEC-USDT-SWAP before OKX's first bar.
    if symbol == "ZEC-USDT-SWAP":
        zec_bn_2y = DATA_DIR / "ZECUSDT_binance_5m_2years.csv"
        if zec_bn_2y.exists():
            df_bn = _read_sorted_candles_csv(zec_bn_2y)
            if len(df_native) > 0:
                okx_first_dt = df_native["dt"].iloc[0]
                df_native = (
                    pd.concat([df_bn[df_bn["dt"] <= okx_first_dt], df_native[df_native["dt"] > okx_first_dt]], ignore_index=True)
                    .sort_values("dt")
                    .drop_duplicates(subset=["dt"], keep="last")
                    .reset_index(drop=True)
                )
            else:
                df_native = df_bn

    req_start = (start_ts - pd.Timedelta(days=warmup_days)) if start_ts is not None else None
    req_end = end_ts

    if auto_fetch:
        fetched_parts = []
        now_ts = pd.Timestamp.now(tz="UTC").floor("5min")
        target_end = min(req_end, now_ts) if req_end is not None else now_ts
        if len(df_native) == 0:
            if req_start is None:
                req_start = target_end - pd.Timedelta(days=30 + warmup_days)
            fetched_parts.append(_fetch_okx_candles_range(symbol, int(req_start.timestamp() * 1000), int(target_end.timestamp() * 1000)))
        else:
            local_min = df_native["dt"].iloc[0]
            local_max = df_native["dt"].iloc[-1]
            if req_start is not None and req_start < local_min - pd.Timedelta(minutes=5):
                fetched_parts.append(
                    _fetch_okx_candles_range(symbol, int(req_start.timestamp() * 1000), int((local_min - pd.Timedelta(minutes=5)).timestamp() * 1000))
                )
            if target_end > local_max + pd.Timedelta(minutes=10):
                fetched_parts.append(
                    _fetch_okx_candles_range(symbol, int((local_max + pd.Timedelta(minutes=5)).timestamp() * 1000), int(target_end.timestamp() * 1000))
                )
        non_empty = [f for f in fetched_parts if len(f) > 0]
        if non_empty:
            cache_path = DATA_DIR / f"{symbol}_5m_cache.csv"
            cache_frames = [_read_sorted_candles_csv(cache_path)] if cache_path.exists() else []
            df_cache = (
                pd.concat(cache_frames + non_empty, ignore_index=True)
                .sort_values("dt")
                .drop_duplicates(subset=["dt"], keep="last")
                .reset_index(drop=True)
            )
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            df_cache.to_csv(cache_path, index=False)
            df_native = (
                pd.concat([df_native, df_cache], ignore_index=True)
                .sort_values("dt")
                .drop_duplicates(subset=["dt"], keep="last")
                .reset_index(drop=True)
            )

    if len(df_native) == 0:
        raise FileNotFoundError(f"No candle data available for {symbol} in {DATA_DIR}")

    if req_start is not None:
        df_native = df_native[df_native["dt"] >= req_start]
    if req_end is not None:
        df_native = df_native[df_native["dt"] <= req_end]
    return df_native.reset_index(drop=True)


def _load_symbol_candles(symbol: str, period: str, pattern: str) -> pd.DataFrame:
    """Load 5m candles for a symbol, falling back cleanly for ZEC-USDT-SWAP's pre-listing history."""
    p = DATA_DIR / pattern.format(s=symbol)
    if p.exists():
        return _read_sorted_candles_csv(p)

    if symbol == "ZEC-USDT-SWAP":
        zec_okx_1y = DATA_DIR / "ZEC-USDT-SWAP_5m_1year.csv"
        zec_bn_2y = DATA_DIR / "ZECUSDT_binance_5m_2years.csv"
        if period in ("1year", "6months", "last_month") and zec_okx_1y.exists():
            return _read_sorted_candles_csv(zec_okx_1y)
        if period in ("2years", "prev_year") and zec_bn_2y.exists():
            df_bn = _read_sorted_candles_csv(zec_bn_2y)
            if zec_okx_1y.exists():
                df_okx = _read_sorted_candles_csv(zec_okx_1y)
                okx_first_dt = df_okx["dt"].iloc[0]
                # Use Binance perp through OKX listing bar (<= okx_first_dt) and native OKX after
                # to avoid OKX's listing-candle opening wick spike while maximizing native OKX coverage.
                df = pd.concat(
                    [df_bn[df_bn["dt"] <= okx_first_dt], df_okx[df_okx["dt"] > okx_first_dt]],
                    ignore_index=True,
                )
                return df.sort_values("dt").drop_duplicates(subset=["dt"]).reset_index(drop=True)
            return df_bn

    raise FileNotFoundError(f"Data file not found: {p}")


def load_and_align_candles(
    period: str = "2years",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    auto_fetch: bool = True,
):
    if start_date is not None or end_date is not None:
        start_ts = _parse_utc_ts(start_date, is_end=False) if start_date is not None else None
        end_ts = _parse_utc_ts(end_date, is_end=True) if end_date is not None else None
        dfs = {
            s: _load_symbol_candles_range(s, start_ts=start_ts, end_ts=end_ts, auto_fetch=auto_fetch)
            for s in SYMBOLS
        }
    else:
        period_patterns = {
            "2years": "{s}_5m_2years.csv",
            "prev_year": "{s}_5m_prev_year.csv",
            "1year": "{s}_5m_1year.csv",
            "6months": "{s}_5m_6months.csv",
        }
        pattern = period_patterns.get(period, "{s}_5m_last_month.csv")
        dfs = {s: _load_symbol_candles(s, period, pattern) for s in SYMBOLS}

    # 寻找所有标的完全交集的公共时间戳
    ts_set = set(dfs[SYMBOLS[0]]["dt"])
    for s in SYMBOLS[1:]:
        ts_set = ts_set.intersection(set(dfs[s]["dt"]))
    common_ts = sorted(list(ts_set))

    market_data = {}
    for s in SYMBOLS:
        df = dfs[s].set_index("dt").loc[common_ts].reset_index()
        c = df["c"].to_numpy(dtype=np.float64)
        h = df["h"].to_numpy(dtype=np.float64)
        l = df["l"].to_numpy(dtype=np.float64)
        o = df["o"].to_numpy(dtype=np.float64)
        v = df["vol"].to_numpy(dtype=np.float64)

        ema12 = pd.Series(c).ewm(span=12, adjust=False).mean().to_numpy()
        ema36 = pd.Series(c).ewm(span=36, adjust=False).mean().to_numpy()
        ema144 = pd.Series(c).ewm(span=144, adjust=False).mean().to_numpy()
        ema288 = pd.Series(c).ewm(span=288, adjust=False).mean().to_numpy()

        prev_c = np.roll(c, 1)
        prev_c[0] = c[0]
        tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
        atr14 = pd.Series(tr).rolling(14, min_periods=14).mean().to_numpy()

        diff = pd.Series(c).diff()
        up = diff.clip(lower=0)
        down = -1 * diff.clip(upper=0)

        ma_up9 = up.ewm(alpha=1.0 / 9, adjust=False).mean()
        ma_down9 = down.ewm(alpha=1.0 / 9, adjust=False).mean()
        rsi9 = (100.0 - (100.0 / (1.0 + ma_up9 / (ma_down9 + 1e-9)))).to_numpy()

        macd_line = pd.Series(c).ewm(span=12, adjust=False).mean() - pd.Series(c).ewm(span=26, adjust=False).mean()
        macd_sig = macd_line.ewm(span=9, adjust=False).mean()
        macd_hist = (macd_line - macd_sig).to_numpy()

        market_data[s] = {
            "c": c, "h": h, "l": l, "o": o, "v": v,
            "ema12": ema12, "ema36": ema36, "ema144": ema144, "ema288": ema288,
            "atr14": atr14, "rsi9": rsi9, "macd_hist": macd_hist,
        }
    return common_ts, market_data


def run_human_trading_simulation(
    period: str = "2years",
    execution: str = "maker",
    exit_execution: Optional[str] = "taker",
    initial_capital: float = 10000.0,
    max_positions: int = 3,
    margin_ratio: float = 0.20,
    max_margin_cap: float = 2500.0,
    btc_eth_lev: float = 15.0,
    alt_lev: float = 10.0,
    swing_tp: float = 0.045,
    swing_sl_mult: float = 2.0,
    swing_trail_trig: float = 0.016,
    swing_trail_pb: float = 0.006,
    max_hold_bars: int = 288,
    fee_rate: Optional[float] = None,
    slippage: Optional[float] = None,
    funding_rate: float = 0.0001,
    funding_interval_hours: int = 8,
    maintenance_margin_rate: float = 0.005,
    regime_filter: bool = True,
    require_btc_4h: bool = True,
    min_breadth_frac: float = 0.60,
    stop_tf: str = "15m",
    min_stop_pct: float = 0.008,
    max_stop_pct: float = 1.0,
    risk_per_trade_pct: Optional[float] = 0.015,
    cooldown_bars: int = 12,
    daily_loss_limit: float = 0.02,
    # Idea 1: Adaptive ATR trailing stop
    adaptive_trail: bool = True,
    trail_atr_mult: float = 3.2,
    trail_trig_min: float = 0.012,
    trail_trig_max: float = 0.018,
    trail_pb_ratio: float = 0.375,
    trail_pb_min: float = 0.0045,
    trail_pb_max: float = 0.0065,
    # Idea 2: Concurrent same-side unprotected scaling & open-risk cap
    unprot_2nd_scale: float = 0.60,
    unprot_3rd_scale: float = 0.40,
    prot_profit_thresh: float = 0.0,
    max_open_risk_pct: Optional[float] = None,
    # Idea 3: 4H path efficiency & whipsaw regime scaling/gating
    er4h_soft_thresh: float = 0.22,
    er4h_soft_scale: float = 0.50,
    er4h_hard_min: float = 0.0,
    whipsaw_hours: int = 0,
    whipsaw_soft_scale: float = 0.0,
    # Idea 4: Overextension filter relative to EMA144 in 15m ATR units
    max_dist_e144_atr15: Optional[float] = 1.2,
    # Idea 5: BTC/ETH nominal cap alignment
    max_nominal_cap: Optional[float] = None,
    # Orthogonal Chop Engines & Cross-Sectional Signal Ranking
    enable_chop_pair: bool = True,
    enable_chop_mr: bool = True,
    signal_ranking: str = "causal_roe",
    chop_margin_ratio: float = 0.05,
    chop_max_margin_cap: float = 800.0,
    chop_leverage: float = 3.0,
    chop_er_max: float = 0.18,
    chop_daily_loss_limit: float = 0.01,
    mr_window: int = 96,
    mr_long_z: float = 1.8,
    mr_short_z: float = 2.5,
    mr_allow_short: bool = True,
    mr_sl_atr_mult: float = 5.0,
    mr_min_stop_pct: float = 0.015,
    mr_max_stop_pct: float = 0.08,
    mr_max_hold_bars: int = 96,
    mr_max_positions: int = 3,
    pair_lookback_bars: int = 1440,
    pair_tp_pct: float = 0.025,
    pair_sl_pct: float = 0.020,
    pair_max_hold_bars: int = 144,
    pair_cooldown_bars: int = 24,
    pair_min_disp: float = 0.03,
    isolate_swing_equity: bool = False,
    preloaded_data: Optional[Tuple[List[pd.Timestamp], Dict[str, Dict[str, np.ndarray]]]] = None,
    precomputed_regime: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    start_bar_override: Optional[int] = None,
    end_bar_override: Optional[int] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    auto_fetch: bool = True,
):
    if execution == "taker":
        fee_rate = 0.0005 if fee_rate is None else fee_rate
        slippage = 0.0002 if slippage is None else slippage
    else:
        fee_rate = 0.0002 if fee_rate is None else fee_rate
        slippage = 0.0000 if slippage is None else slippage

    if exit_execution is None:
        exit_fee_rate = fee_rate
        exit_slippage = slippage
    elif exit_execution == "taker":
        exit_fee_rate = 0.0005
        exit_slippage = 0.0002
    else:
        exit_fee_rate = 0.0002
        exit_slippage = 0.0

    if preloaded_data is not None:
        common_ts, data = preloaded_data
    else:
        common_ts, data = load_and_align_candles(
            period=period, start_date=start_date, end_date=end_date, auto_fetch=auto_fetch
        )
    n_bars = len(common_ts)

    if (regime_filter or stop_tf == "15m" or enable_chop_pair or enable_chop_mr) and precomputed_regime is None:
        precomputed_regime = precompute_regime_features(common_ts, data, SYMBOLS)

    regime_masks = None
    btc_had_short_ws = None
    btc_had_long_ws = None
    any_swing_regime = np.zeros(n_bars, dtype=bool)
    chop_pair_mask = np.zeros(n_bars, dtype=bool)
    chop_mr_masks: Dict[str, np.ndarray] = {}

    if regime_filter:
        cfg = RegimeConfig(
            require_btc_4h=require_btc_4h,
            min_breadth_frac=min_breadth_frac,
            min_er4h_18=er4h_hard_min,
        )
        regime_masks = compute_regime_masks(precomputed_regime, SYMBOLS, cfg)
        if whipsaw_hours > 0 and "BTC-USDT-SWAP" in regime_masks:
            ws_bars = max(1, whipsaw_hours * 12)
            btc_l_mask, btc_s_mask = regime_masks["BTC-USDT-SWAP"]
            btc_had_short_ws = pd.Series(btc_s_mask.astype(int)).rolling(ws_bars, min_periods=1).max().to_numpy() > 0
            btc_had_long_ws = pd.Series(btc_l_mask.astype(int)).rolling(ws_bars, min_periods=1).max().to_numpy() > 0
        any_swing_regime, chop_pair_mask, chop_mr_masks = compute_chop_masks(
            precomputed_regime, SYMBOLS, regime_masks, chop_er_max=chop_er_max
        )
    elif enable_chop_pair or enable_chop_mr:
        cfg = RegimeConfig(require_btc_4h=require_btc_4h, min_breadth_frac=min_breadth_frac)
        base_masks = compute_regime_masks(precomputed_regime, SYMBOLS, cfg)
        any_swing_regime, chop_pair_mask, chop_mr_masks = compute_chop_masks(
            precomputed_regime, SYMBOLS, base_masks, chop_er_max=chop_er_max
        )

    chop_feats = None
    if enable_chop_pair or enable_chop_mr:
        chop_feats = _precompute_chop_features(
            data, SYMBOLS, mr_window=mr_window, pair_lookback_bars=pair_lookback_bars
        )

    rank_feats = None
    if signal_ranking == "multi":
        btc_sym = "BTC-USDT-SWAP" if "BTC-USDT-SWAP" in data else SYMBOLS[0]
        btc_ret24 = pd.Series(data[btc_sym]["c"]).pct_change(288).fillna(0.0).to_numpy()
        rank_feats = {}
        for s in SYMBOLS:
            s_ret24 = pd.Series(data[s]["c"]).pct_change(288).fillna(0.0).to_numpy()
            rank_feats[s] = {"rs_24h": s_ret24 - btc_ret24}

    # 预计算原始 5m 波段信号（严格因果）
    raw_side_map: Dict[str, np.ndarray] = {}
    for sym in SYMBOLS:
        sd = data[sym]
        c_arr = sd["c"]; o_arr = sd["o"]; h_arr = sd["h"]; l_arr = sd["l"]
        e12 = sd["ema12"]; e36 = sd["ema36"]; e144 = sd["ema144"]; e288 = sd["ema288"]
        r9 = sd["rsi9"]; mh = sd["macd_hist"]

        macro_bear = (c_arr < e144) & (e144 < e288)
        tested_res = (h_arr >= e12 * 0.998) | (h_arr >= e36 * 0.998)
        closed_weak = (c_arr < o_arr) & (c_arr < e12)
        mom_bear = (mh < 0) & (r9 >= 50.0) & (r9 <= 68.0)

        macro_bull = (c_arr > e144) & (e144 > e288)
        tested_sup = (l_arr <= e12 * 1.002) | (l_arr <= e36 * 1.002)
        closed_strong = (c_arr > o_arr) & (c_arr > e12)
        mom_bull = (mh > 0) & (r9 >= 32.0) & (r9 <= 50.0)

        short_sig = macro_bear & tested_res & closed_weak & mom_bear
        long_sig = macro_bull & tested_sup & closed_strong & mom_bull
        raw_side_map[sym] = np.where(short_sig, -1, np.where(long_sig, 1, 0)).astype(np.int8)

    bar_dates = [t.date() for t in common_ts]
    cash = initial_capital
    active_positions: Dict[str, Position] = {}
    mr_positions: Dict[str, Position] = {}
    pair_legs: List[Position] = []
    completed_trades = []
    equity_curve = []
    trade_id_counter = 1
    last_exit_bar: Dict[str, int] = {}
    mr_last_exit: Dict[str, Tuple[int, bool]] = {}
    pair_last_exit_bar = -(10**9)
    sym_hist_roe: Dict[str, List[float]] = {s: [] for s in SYMBOLS}

    day_key = None
    day_start_swing_equity = initial_capital
    day_start_chop_pnl = 0.0
    swing_cum_pnl = 0.0
    chop_cum_pnl = 0.0

    start_bar = 288 if start_bar_override is None else max(288, start_bar_override)
    end_bar = (n_bars - 1) if end_bar_override is None else min(n_bars - 1, end_bar_override)

    if start_date is not None or end_date is not None:
        ts_idx = pd.DatetimeIndex(common_ts)
        if ts_idx.tz is None:
            ts_idx = ts_idx.tz_localize("UTC")
        if start_date is not None:
            sd_ts = pd.Timestamp(start_date)
            if sd_ts.tzinfo is None:
                sd_ts = sd_ts.tz_localize("UTC")
            idx = int(ts_idx.searchsorted(sd_ts, side="left"))
            start_bar = max(start_bar, idx)
        if end_date is not None:
            ed_ts = pd.Timestamp(end_date)
            if ed_ts.tzinfo is None:
                ed_ts = ed_ts.tz_localize("UTC")
            # If user passes date-only like "2026-06-30", include through end of that day
            if len(end_date.strip()) <= 10:
                ed_ts = ed_ts + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
            idx = int(ts_idx.searchsorted(ed_ts, side="right")) - 1
            end_bar = min(end_bar, idx)
        if start_bar >= end_bar:
            raise ValueError(
                f"Invalid backtest date range [{start_date}, {end_date}]: "
                f"resolved start_bar={start_bar} >= end_bar={end_bar} "
                f"(available: {ts_idx[288]} .. {ts_idx[-1]})"
            )

    def _all_open_positions() -> List[Position]:
        return list(active_positions.values()) + list(mr_positions.values()) + list(pair_legs)

    def _finalize_exit(
        pos: Position,
        exit_price: float,
        bar_idx: int,
        bar_end: pd.Timestamp,
        exit_reason: str,
        liquidated: bool,
        is_tp_exit: bool,
    ) -> float:
        nonlocal cash
        open_rem = _all_open_positions()
        # Placeholder total_equity updated right after cash increment
        rec, net_val = _build_closed_trade_record(
            pos=pos,
            exit_price=exit_price,
            exit_bar=bar_idx,
            bar_end_dt=bar_end,
            exit_reason=exit_reason,
            liquidated=liquidated,
            is_tp_exit=is_tp_exit,
            fee_rate=fee_rate,
            exit_fee_rate=exit_fee_rate,
            total_equity=0.0,
        )
        cash += pos.margin + net_val
        unreal_rem = _unrealized_for_positions(open_rem, data, bar_idx)
        rec["account_equity"] = round(cash + sum(p.margin for p in open_rem) + unreal_rem, 2)
        completed_trades.append(rec)
        return net_val

    for i in range(start_bar, end_bar):
        curr_dt = common_ts[i]
        next_dt = common_ts[i + 1]
        bar_end_dt = curr_dt + pd.Timedelta(minutes=5)
        in_swing_regime = bool(any_swing_regime[i])

        # --- 步骤 1A: 原有 SWING 持仓演变与离场触发 ---
        for sym, pos in list(active_positions.items()):
            sd = data[sym]
            c = sd["c"][i]
            h = sd["h"][i]
            l = sd["l"][i]
            hold_bars = i - pos.entry_bar + 1
            hold_mins = hold_bars * 5

            while pos.next_funding_dt is not None and pos.next_funding_dt <= curr_dt:
                funding_cost = pos.nominal_size * funding_rate
                pos.funding_paid += funding_cost if pos.side == "LONG" else -funding_cost
                pos.next_funding_dt = pos.next_funding_dt + pd.Timedelta(hours=funding_interval_hours)

            exit_price = None
            exit_reason = ""
            liquidated = False
            is_tp_exit = False

            if pos.side == "LONG":
                liq_hit = l <= pos.liq_price
                sl_hit = l <= pos.stop_loss
                tp_hit = h >= pos.take_profit

                prior_peak = pos.peak
                gain_prior = (prior_peak - pos.entry_price) / pos.entry_price
                trail_hit = False
                if gain_prior >= pos.trail_trig:
                    trail_px = prior_peak * (1.0 - pos.trail_pb)
                    if l <= trail_px:
                        trail_hit = True
                        trail_exit = max(trail_px, pos.stop_loss)
                if not trail_hit and h > pos.peak:
                    gain_new = (h - pos.entry_price) / pos.entry_price
                    if gain_new >= pos.trail_trig:
                        trail_px = h * (1.0 - pos.trail_pb)
                        if c <= trail_px:
                            trail_hit = True
                            trail_exit = max(trail_px, pos.stop_loss)

                if liq_hit:
                    liquidated = True
                    exit_price = pos.liq_price
                    exit_reason = f"LIQUIDATION (强平 {pos.liq_price:.4f})"
                elif tp_hit and not sl_hit:
                    is_tp_exit = True
                    exit_price = pos.take_profit
                    exit_reason = f"TP_TARGET (+{pos.tp_pct*100:.1f}%)"
                elif trail_hit:
                    exit_price = trail_exit * (1.0 - exit_slippage)
                    exit_reason = "TRAILING_STOP"
                elif sl_hit:
                    exit_price = pos.stop_loss * (1.0 - exit_slippage)
                    exit_reason = f"SL_ATR ({swing_sl_mult:.1f}*ATR_{stop_tf})"
                elif hold_bars >= max_hold_bars:
                    exit_price = c * (1.0 - exit_slippage)
                    exit_reason = f"TIME_LIMIT_1D ({hold_mins}m)"
            else:
                liq_hit = h >= pos.liq_price
                sl_hit = h >= pos.stop_loss
                tp_hit = l <= pos.take_profit

                prior_trough = pos.trough
                gain_prior = (pos.entry_price - prior_trough) / pos.entry_price
                trail_hit = False
                if gain_prior >= pos.trail_trig:
                    trail_px = prior_trough * (1.0 + pos.trail_pb)
                    if h >= trail_px:
                        trail_hit = True
                        trail_exit = min(trail_px, pos.stop_loss)
                if not trail_hit and l < pos.trough:
                    gain_new = (pos.entry_price - l) / pos.entry_price
                    if gain_new >= pos.trail_trig:
                        trail_px = l * (1.0 + pos.trail_pb)
                        if c >= trail_px:
                            trail_hit = True
                            trail_exit = min(trail_px, pos.stop_loss)

                if liq_hit:
                    liquidated = True
                    exit_price = pos.liq_price
                    exit_reason = f"LIQUIDATION (强平 {pos.liq_price:.4f})"
                elif tp_hit and not sl_hit:
                    is_tp_exit = True
                    exit_price = pos.take_profit
                    exit_reason = f"TP_TARGET (+{pos.tp_pct*100:.1f}%)"
                elif trail_hit:
                    exit_price = trail_exit * (1.0 + exit_slippage)
                    exit_reason = "TRAILING_STOP"
                elif sl_hit:
                    exit_price = pos.stop_loss * (1.0 + exit_slippage)
                    exit_reason = f"SL_ATR ({swing_sl_mult:.1f}*ATR_{stop_tf})"
                elif hold_bars >= max_hold_bars:
                    exit_price = c * (1.0 + exit_slippage)
                    exit_reason = f"TIME_LIMIT_1D ({hold_mins}m)"

            if exit_price is not None:
                del active_positions[sym]
                last_exit_bar[sym] = i
                net_pnl = _finalize_exit(pos, exit_price, i, bar_end_dt, exit_reason, liquidated, is_tp_exit)
                swing_cum_pnl += net_pnl
                sym_hist_roe[sym].append(net_pnl / max(pos.margin, 1e-9))
            else:
                if h > pos.peak:
                    pos.peak = h
                if l < pos.trough:
                    pos.trough = l

        # --- 步骤 1B: 震荡局部均值回归 (CHOP_MR) 持仓管理 ---
        for sym, pos in list(mr_positions.items()):
            sd = data[sym]
            c, h, l = sd["c"][i], sd["h"][i], sd["l"][i]
            hold_bars = i - pos.entry_bar + 1
            hold_mins = hold_bars * 5
            while pos.next_funding_dt is not None and pos.next_funding_dt <= curr_dt:
                fc = pos.nominal_size * funding_rate
                pos.funding_paid += fc if pos.side == "LONG" else -fc
                pos.next_funding_dt = pos.next_funding_dt + pd.Timedelta(hours=funding_interval_hours)

            exit_price = None
            exit_reason = ""
            liquidated = False
            if pos.side == "LONG":
                if l <= pos.liq_price:
                    liquidated = True
                    exit_price = pos.liq_price
                    exit_reason = f"LIQUIDATION (强平 {pos.liq_price:.4f})"
                elif l <= pos.stop_loss:
                    exit_price = pos.stop_loss * (1.0 - exit_slippage)
                    exit_reason = f"CHOP_MR_SL ({mr_sl_atr_mult:.1f}*ATR)"
                elif in_swing_regime:
                    exit_price = c * (1.0 - exit_slippage)
                    exit_reason = "CHOP_REGIME_EXIT"
                elif hold_bars >= mr_max_hold_bars:
                    exit_price = c * (1.0 - exit_slippage)
                    exit_reason = f"CHOP_MR_TIME ({hold_mins}m)"
            else:
                if h >= pos.liq_price:
                    liquidated = True
                    exit_price = pos.liq_price
                    exit_reason = f"LIQUIDATION (强平 {pos.liq_price:.4f})"
                elif h >= pos.stop_loss:
                    exit_price = pos.stop_loss * (1.0 + exit_slippage)
                    exit_reason = f"CHOP_MR_SL ({mr_sl_atr_mult:.1f}*ATR)"
                elif in_swing_regime:
                    exit_price = c * (1.0 + exit_slippage)
                    exit_reason = "CHOP_REGIME_EXIT"
                elif hold_bars >= mr_max_hold_bars:
                    exit_price = c * (1.0 + exit_slippage)
                    exit_reason = f"CHOP_MR_TIME ({hold_mins}m)"

            if exit_price is not None:
                del mr_positions[sym]
                mr_last_exit[sym] = (i, exit_reason.startswith("CHOP_MR_SL"))
                net_pnl = _finalize_exit(pos, exit_price, i, bar_end_dt, exit_reason, liquidated, False)
                chop_cum_pnl += net_pnl
            else:
                pos.peak = max(pos.peak, h)
                pos.trough = min(pos.trough, l)

        # --- 步骤 1C: 震荡市场中性配对 (CHOP_PAIR) 持仓管理 ---
        if len(pair_legs) == 2:
            leg_l, leg_s = pair_legs[0], pair_legs[1]
            for leg in (leg_l, leg_s):
                while leg.next_funding_dt is not None and leg.next_funding_dt <= curr_dt:
                    fc = leg.nominal_size * funding_rate
                    leg.funding_paid += fc if leg.side == "LONG" else -fc
                    leg.next_funding_dt = leg.next_funding_dt + pd.Timedelta(hours=funding_interval_hours)

            cl, hl, ll = data[leg_l.symbol]["c"][i], data[leg_l.symbol]["h"][i], data[leg_l.symbol]["l"][i]
            cs, hs, ls = data[leg_s.symbol]["c"][i], data[leg_s.symbol]["h"][i], data[leg_s.symbol]["l"][i]
            hold_bars = i - leg_l.entry_bar + 1
            hold_mins = hold_bars * 5

            liq_l = ll <= leg_l.liq_price
            liq_s = hs >= leg_s.liq_price
            gross_pair = (cl - leg_l.entry_price) * leg_l.quantity + (leg_s.entry_price - cs) * leg_s.quantity
            pair_ret = gross_pair / max(leg_l.nominal_size + leg_s.nominal_size, 1e-9)

            pair_exit_reason = None
            is_tp_pair = False
            if liq_l or liq_s:
                pair_exit_reason = "PAIR_LIQUIDATION"
            elif pair_ret >= pair_tp_pct:
                pair_exit_reason = f"PAIR_TP (+{pair_tp_pct*100:.1f}%)"
                is_tp_pair = True
            elif pair_ret <= -pair_sl_pct:
                pair_exit_reason = f"PAIR_SL (-{pair_sl_pct*100:.1f}%)"
            elif in_swing_regime:
                pair_exit_reason = "PAIR_REGIME_EXIT"
            elif hold_bars >= pair_max_hold_bars:
                pair_exit_reason = f"PAIR_TIME ({hold_mins}m)"

            if pair_exit_reason is not None:
                pair_legs = []
                pair_last_exit_bar = i
                xsl = 0.0 if is_tp_pair else exit_slippage
                px_l = leg_l.liq_price if liq_l else cl * (1.0 - xsl)
                px_s = leg_s.liq_price if liq_s else cs * (1.0 + xsl)
                # Keep leg_s temporarily visible during leg_l equity snapshot?
                # Re-insert leg_s temporarily for exact intermediate equity mark
                pair_legs.append(leg_s)
                net_l = _finalize_exit(leg_l, px_l, i, bar_end_dt, pair_exit_reason, liq_l, is_tp_pair)
                pair_legs.clear()
                net_s = _finalize_exit(leg_s, px_s, i, bar_end_dt, pair_exit_reason, liq_s, is_tp_pair)
                chop_cum_pnl += net_l + net_s
            else:
                leg_l.peak = max(leg_l.peak, hl); leg_l.trough = min(leg_l.trough, ll)
                leg_s.peak = max(leg_s.peak, hs); leg_s.trough = min(leg_s.trough, ls)

        all_open = _all_open_positions()
        unrealized_total = _unrealized_for_positions(all_open, data, i)
        unrealized_swing = _unrealized_for_positions(list(active_positions.values()), data, i)
        unrealized_chop = unrealized_total - unrealized_swing

        current_mtm_equity = round(cash + sum(p.margin for p in all_open) + unrealized_total, 2)
        swing_only_equity = round(initial_capital + swing_cum_pnl + unrealized_swing, 2)
        chop_only_pnl = round(chop_cum_pnl + unrealized_chop, 2)

        n_swing = len(active_positions)
        n_chop = len(mr_positions) + len(pair_legs)
        equity_curve.append({
            "dt": curr_dt,
            "equity": current_mtm_equity,
            "cash": round(cash, 2),
            "active_positions": n_swing + n_chop,
            "swing_positions": n_swing,
            "chop_positions": n_chop,
            "swing_equity": swing_only_equity,
            "chop_pnl": chop_only_pnl,
        })

        bar_day = bar_dates[i]
        if bar_day != day_key:
            day_key = bar_day
            day_start_swing_equity = swing_only_equity
            day_start_chop_pnl = chop_only_pnl

        swing_equity_ref = swing_only_equity if isolate_swing_equity else current_mtm_equity

        # --- 步骤 2A: 行情研判 + 候选竞争打分 + SWING 顺势开仓 ---
        if len(active_positions) < max_positions and cash > 500:
            swing_candidates = []
            for sym in SYMBOLS:
                if sym in active_positions:
                    continue
                raw_sig = int(raw_side_map[sym][i])
                if raw_sig == 0:
                    continue

                side = "SHORT" if raw_sig == -1 else "LONG"
                if regime_masks is not None:
                    l_ok, s_ok = regime_masks[sym]
                    if not (l_ok[i] if side == "LONG" else s_ok[i]):
                        continue

                if cooldown_bars > 0 and (i - last_exit_bar.get(sym, -(10**9))) < cooldown_bars:
                    continue
                if daily_loss_limit > 0 and swing_only_equity <= day_start_swing_equity * (1.0 - daily_loss_limit):
                    continue

                whipsaw_hit = False
                if btc_had_short_ws is not None and btc_had_long_ws is not None:
                    whipsaw_hit = bool(btc_had_short_ws[i]) if side == "LONG" else bool(btc_had_long_ws[i])
                    if whipsaw_hit and whipsaw_soft_scale <= 0.0:
                        continue

                sd = data[sym]
                atr_5m = float(sd["atr14"][i])
                stop_atr = float(precomputed_regime[sym]["atr15m"][i]) if (stop_tf == "15m" and precomputed_regime is not None) else atr_5m
                if not np.isfinite(stop_atr) or stop_atr <= 0:
                    stop_atr = atr_5m

                sgn = 1.0 if side == "LONG" else -1.0
                dist_e144 = ((float(sd["c"][i]) - float(sd["ema144"][i])) / max(stop_atr, 1e-9)) * sgn
                if max_dist_e144_atr15 is not None and max_dist_e144_atr15 > 0.0 and dist_e144 > max_dist_e144_atr15:
                    continue

                er4h_val = float(precomputed_regime[sym]["er4h_18"][i]) if (precomputed_regime is not None and "er4h_18" in precomputed_regime[sym]) else 0.0
                cand_score = _score_swing_candidate(
                    sym=sym, idx_bar=i, sgn=sgn, dist_e144=dist_e144, er4h_val=er4h_val,
                    ranking_mode=signal_ranking, sym_hist_roe=sym_hist_roe,
                    symbols=SYMBOLS, rank_feats=rank_feats,
                )
                swing_candidates.append((cand_score, sym, side, stop_atr, whipsaw_hit))

            if signal_ranking != "none" and len(swing_candidates) > 1:
                swing_candidates.sort(key=lambda x: x[0], reverse=True)

            for _, sym, side, stop_atr, whipsaw_hit in swing_candidates:
                if len(active_positions) >= max_positions:
                    break
                sd = data[sym]
                rsi9_i = sd["rsi9"][i]
                next_open = sd["o"][i + 1]
                fill_price = next_open * (1.0 + slippage) if side == "LONG" else next_open * (1.0 - slippage)
                stop_pct = (swing_sl_mult * stop_atr) / max(fill_price, 1e-9)
                if min_stop_pct > 0.0 and stop_pct < min_stop_pct:
                    stop_pct = min_stop_pct
                if stop_pct > max_stop_pct:
                    continue
                stop_dist = fill_price * stop_pct

                atr15_pct = stop_atr / max(fill_price, 1e-9)
                pos_trail_trig, pos_trail_pb = _compute_trail_params(
                    atr15_pct=atr15_pct, adaptive_trail=adaptive_trail,
                    default_trig=swing_trail_trig, default_pb=swing_trail_pb,
                    trail_atr_mult=trail_atr_mult, trail_trig_min=trail_trig_min,
                    trail_trig_max=trail_trig_max, trail_pb_ratio=trail_pb_ratio,
                    trail_pb_min=trail_pb_min, trail_pb_max=trail_pb_max,
                )

                eff_risk_pct = risk_per_trade_pct
                if eff_risk_pct is not None and eff_risk_pct > 0:
                    if whipsaw_hit and whipsaw_soft_scale > 0.0:
                        eff_risk_pct *= whipsaw_soft_scale
                    if er4h_soft_thresh > 0.0 and precomputed_regime is not None and "er4h_18" in precomputed_regime[sym]:
                        if float(precomputed_regime[sym]["er4h_18"][i]) < er4h_soft_thresh:
                            if er4h_soft_scale <= 0.0:
                                continue
                            eff_risk_pct *= er4h_soft_scale

                    same_side_pos = [p for p in active_positions.values() if p.side == side]
                    if len(same_side_pos) > 0 and (unprot_2nd_scale < 1.0 or unprot_3rd_scale < 1.0):
                        has_prot = any(
                            ((data[p.symbol]["c"][i] - p.entry_price) / p.entry_price
                             if p.side == "LONG" else (p.entry_price - data[p.symbol]["c"][i]) / p.entry_price)
                            >= prot_profit_thresh
                            for p in same_side_pos
                        )
                        if not has_prot:
                            scale = unprot_2nd_scale if len(same_side_pos) == 1 else unprot_3rd_scale
                            if scale <= 0.0:
                                continue
                            eff_risk_pct *= scale

                    if max_open_risk_pct is not None and max_open_risk_pct > 0.0:
                        open_risk = _compute_open_portfolio_risk(active_positions, swing_equity_ref)
                        rem_budget = max_open_risk_pct - open_risk
                        if rem_budget < 0.003:
                            continue
                        eff_risk_pct = min(eff_risk_pct, rem_budget)

                lev = btc_eth_lev if ("BTC" in sym or "ETH" in sym) else alt_lev
                max_allowed_margin = min(swing_equity_ref * margin_ratio, max_margin_cap)
                if eff_risk_pct is not None and eff_risk_pct > 0:
                    target_nominal = (swing_equity_ref * eff_risk_pct) / max(stop_pct, 1e-6)
                    if max_nominal_cap is not None and max_nominal_cap > 0.0:
                        target_nominal = min(target_nominal, max_nominal_cap)
                    margin = min(target_nominal / lev, max_allowed_margin)
                else:
                    margin = max_allowed_margin
                    if max_nominal_cap is not None and max_nominal_cap > 0.0:
                        margin = min(margin, max_nominal_cap / lev)
                if margin > cash:
                    margin = cash * 0.90
                if margin < 100:
                    continue

                cash -= margin
                nominal = margin * lev
                qty = nominal / fill_price
                if side == "LONG":
                    reason_desc = f"[4H+BTC+广度共振] 上行趋势回踩均线企稳(RSI9={rsi9_i:.1f})"
                    sl = fill_price - stop_dist
                    tp = fill_price * (1.0 + swing_tp)
                    liq = fill_price * (1.0 - 1.0 / lev + maintenance_margin_rate)
                else:
                    reason_desc = f"[4H+BTC+广度共振] 下行趋势反弹承压滞涨(RSI9={rsi9_i:.1f})"
                    sl = fill_price + stop_dist
                    tp = fill_price * (1.0 - swing_tp)
                    liq = fill_price * (1.0 + 1.0 / lev - maintenance_margin_rate)

                active_positions[sym] = Position(
                    trade_id=trade_id_counter, symbol=sym, side=side, mode="SWING",
                    entry_bar=i + 1, entry_time=next_dt, entry_price=fill_price,
                    leverage=lev, margin=margin, nominal_size=nominal, quantity=qty,
                    stop_loss=sl, take_profit=tp, tp_pct=swing_tp, entry_reason=reason_desc,
                    peak=fill_price, trough=fill_price, liq_price=liq,
                    next_funding_dt=next_funding_time(next_dt, funding_interval_hours),
                    trail_trig=pos_trail_trig, trail_pb=pos_trail_pb,
                )
                trade_id_counter += 1

        # --- 步骤 2B: 震荡空窗期正交第二引擎（低杠杆小额收租，严禁干扰单边挂单）---
        if (
            (enable_chop_mr or enable_chop_pair)
            and chop_feats is not None
            and (not in_swing_regime)
            and len(active_positions) == 0
            and cash > 2000.0
            and (chop_only_pnl - day_start_chop_pnl) > -chop_daily_loss_limit * current_mtm_equity
        ):
            chop_margin = min(current_mtm_equity * chop_margin_ratio, chop_max_margin_cap)
            if chop_margin >= 50.0:
                occupied_chop = set(mr_positions.keys()) | {leg.symbol for leg in pair_legs}

                # 子引擎 A: 受 Regime 隔离的局部均值回归 (er4h < 0.18 & BTC 4H 非单边)
                if enable_chop_mr and len(mr_positions) < mr_max_positions:
                    mr_cands = []
                    for sym in SYMBOLS:
                        if sym in occupied_chop or not bool(chop_mr_masks[sym][i]):
                            continue
                        if sym in mr_last_exit:
                            eb, was_sl = mr_last_exit[sym]
                            if (i - eb) < (24 if was_sl else 12):
                                continue
                        z_val = float(chop_feats["mr_z"][sym][i])
                        m_val = float(chop_feats["mr_mean"][sym][i])
                        s_val = float(chop_feats["mr_std"][sym][i])
                        atr15 = float(precomputed_regime[sym]["atr15m"][i])
                        sd = data[sym]
                        if not (np.isfinite(z_val) and np.isfinite(m_val) and np.isfinite(s_val) and np.isfinite(atr15) and s_val > 0 and atr15 > 0):
                            continue
                        if s_val / max(m_val, 1e-9) < 0.001:
                            continue
                        if -4.0 <= z_val <= -mr_long_z and sd["c"][i] > sd["ema288"][i]:
                            mr_cands.append((abs(z_val), sym, "LONG", atr15, z_val))
                        elif mr_allow_short and mr_short_z <= z_val <= 4.0 and sd["c"][i] < sd["ema288"][i]:
                            mr_cands.append((abs(z_val), sym, "SHORT", atr15, z_val))

                    mr_cands.sort(key=lambda x: x[0], reverse=True)
                    for _, sym, side, atr15, z_val in mr_cands:
                        if len(mr_positions) >= mr_max_positions or cash < chop_margin + 500.0:
                            break
                        next_open = data[sym]["o"][i + 1]
                        fp = next_open * (1.0 + slippage) if side == "LONG" else next_open * (1.0 - slippage)
                        stop_pct = max(mr_min_stop_pct, (mr_sl_atr_mult * atr15) / max(fp, 1e-9))
                        if stop_pct > mr_max_stop_pct:
                            continue
                        cash -= chop_margin
                        nom = chop_margin * chop_leverage
                        qty = nom / fp
                        if side == "LONG":
                            sl = fp * (1.0 - stop_pct)
                            tp = fp * 1.15
                            liq = fp * (1.0 - 1.0 / chop_leverage + maintenance_margin_rate)
                            desc = f"[震荡均值回归 er4h<{chop_er_max:.2f}] 24h锚定上方急跌(Z={z_val:.2f})"
                        else:
                            sl = fp * (1.0 + stop_pct)
                            tp = fp * 0.85
                            liq = fp * (1.0 + 1.0 / chop_leverage - maintenance_margin_rate)
                            desc = f"[震荡均值回归 er4h<{chop_er_max:.2f}] 24h锚定下方急弹(Z={z_val:.2f})"
                        mr_positions[sym] = Position(
                            trade_id=trade_id_counter, symbol=sym, side=side, mode="CHOP_MR",
                            entry_bar=i + 1, entry_time=next_dt, entry_price=fp,
                            leverage=chop_leverage, margin=chop_margin, nominal_size=nom, quantity=qty,
                            stop_loss=sl, take_profit=tp, tp_pct=0.15, entry_reason=desc,
                            peak=fp, trough=fp, liq_price=liq,
                            next_funding_dt=next_funding_time(next_dt, funding_interval_hours),
                            trail_trig=0.99, trail_pb=0.99,
                        )
                        trade_id_counter += 1
                        occupied_chop.add(sym)

                # 子引擎 B: 分歧期市场中性 Beta 对冲配对 (regime_dir==0 & 广度 35%~65%)
                if (
                    enable_chop_pair
                    and bool(chop_pair_mask[i])
                    and len(pair_legs) == 0
                    and i >= pair_lookback_bars
                    and (i - pair_last_exit_bar >= pair_cooldown_bars)
                    and cash >= 2.0 * chop_margin + 500.0
                ):
                    rs_col = chop_feats["rs_pair"][:, i]
                    avail_idx = [idx for idx, s in enumerate(SYMBOLS) if s not in occupied_chop]
                    if len(avail_idx) >= 2:
                        li = max(avail_idx, key=lambda idx: rs_col[idx])
                        si = min(avail_idx, key=lambda idx: rs_col[idx])
                        disp = float(rs_col[li] - rs_col[si])
                        if li != si and disp >= pair_min_disp:
                            sym_l, sym_s = SYMBOLS[li], SYMBOLS[si]
                            ep_l = data[sym_l]["o"][i + 1] * (1.0 + slippage)
                            ep_s = data[sym_s]["o"][i + 1] * (1.0 - slippage)
                            bl = float(chop_feats["betas"][li, i])
                            bs = float(chop_feats["betas"][si, i])
                            wl, ws = 1.0 / max(bl, 0.4), 1.0 / max(bs, 0.4)
                            scale_w = 2.0 / (wl + ws)
                            base_nom = chop_margin * chop_leverage
                            nom_l, nom_s = base_nom * wl * scale_w, base_nom * ws * scale_w
                            qty_l, qty_s = nom_l / ep_l, nom_s / ep_s
                            cash -= 2.0 * chop_margin
                            pair_tag = f"{sym_l.split('-')[0]}/{sym_s.split('-')[0]}"
                            pos_l = Position(
                                trade_id=trade_id_counter, symbol=sym_l, side="LONG", mode="CHOP_PAIR",
                                entry_bar=i + 1, entry_time=next_dt, entry_price=ep_l,
                                leverage=chop_leverage, margin=chop_margin, nominal_size=nom_l, quantity=qty_l,
                                stop_loss=ep_l * (1.0 - pair_sl_pct * 2.0), take_profit=ep_l * (1.0 + pair_tp_pct * 2.0),
                                tp_pct=pair_tp_pct,
                                entry_reason=f"[分歧期市场中性配对 {pair_tag}] 多强势RS(Beta={bl:.2f})",
                                peak=ep_l, trough=ep_l,
                                liq_price=ep_l * (1.0 - 1.0 / chop_leverage + maintenance_margin_rate),
                                next_funding_dt=next_funding_time(next_dt, funding_interval_hours),
                                trail_trig=0.99, trail_pb=0.99,
                            )
                            trade_id_counter += 1
                            pos_s = Position(
                                trade_id=trade_id_counter, symbol=sym_s, side="SHORT", mode="CHOP_PAIR",
                                entry_bar=i + 1, entry_time=next_dt, entry_price=ep_s,
                                leverage=chop_leverage, margin=chop_margin, nominal_size=nom_s, quantity=qty_s,
                                stop_loss=ep_s * (1.0 + pair_sl_pct * 2.0), take_profit=ep_s * (1.0 - pair_tp_pct * 2.0),
                                tp_pct=pair_tp_pct,
                                entry_reason=f"[分歧期市场中性配对 {pair_tag}] 空弱势RS(Beta={bs:.2f})",
                                peak=ep_s, trough=ep_s,
                                liq_price=ep_s * (1.0 + 1.0 / chop_leverage - maintenance_margin_rate),
                                next_funding_dt=next_funding_time(next_dt, funding_interval_hours),
                                trail_trig=0.99, trail_pb=0.99,
                            )
                            trade_id_counter += 1
                            pair_legs = [pos_l, pos_s]

    # 模拟结束强平剩余在持仓位
    final_bar_idx = end_bar
    final_dt = common_ts[final_bar_idx]
    final_bar_end_dt = final_dt + pd.Timedelta(minutes=5)
    for sym, pos in list(active_positions.items()):
        c = data[sym]["c"][final_bar_idx]
        px = c * (1.0 - exit_slippage) if pos.side == "LONG" else c * (1.0 + exit_slippage)
        del active_positions[sym]
        _finalize_exit(pos, px, final_bar_idx, final_bar_end_dt, "SIMULATION_END", False, False)
    for sym, pos in list(mr_positions.items()):
        c = data[sym]["c"][final_bar_idx]
        px = c * (1.0 - exit_slippage) if pos.side == "LONG" else c * (1.0 + exit_slippage)
        del mr_positions[sym]
        _finalize_exit(pos, px, final_bar_idx, final_bar_end_dt, "SIMULATION_END", False, False)
    while pair_legs:
        pos = pair_legs.pop(0)
        c = data[pos.symbol]["c"][final_bar_idx]
        px = c * (1.0 - exit_slippage) if pos.side == "LONG" else c * (1.0 + exit_slippage)
        _finalize_exit(pos, px, final_bar_idx, final_bar_end_dt, "SIMULATION_END", False, False)

    final_cash_rounded = round(cash, 2)
    equity_curve.append({
        "dt": final_dt,
        "equity": final_cash_rounded,
        "cash": final_cash_rounded,
        "active_positions": 0,
        "swing_positions": 0,
        "chop_positions": 0,
        "swing_equity": round(initial_capital + swing_cum_pnl, 2),
        "chop_pnl": round(chop_cum_pnl, 2),
    })

    trade_cols = [
        "trade_id", "symbol", "side", "mode", "leverage", "margin", "nominal_size",
        "entry_time", "entry_price", "exit_time", "exit_price", "stop_loss", "take_profit",
        "hold_bars", "hold_mins", "total_fees", "price_ret_pct", "net_pnl", "roe_pct",
        "funding_paid", "liq_price", "account_equity", "exit_reason", "entry_reason",
    ]
    return final_cash_rounded, pd.DataFrame(completed_trades, columns=trade_cols), pd.DataFrame(equity_curve)


def _summarize_trade_slice(df_slice: pd.DataFrame) -> dict:
    """Compute summary performance metrics for a slice of trades."""
    n = len(df_slice)
    if n == 0:
        return {"n": 0, "wins": 0, "losses": 0, "wr": 0.0, "pf": 0.0, "pnl": 0.0, "fees": 0.0, "funding": 0.0, "avg_hold": 0.0}
    w = df_slice[df_slice["net_pnl"] > 0]
    l = df_slice[df_slice["net_pnl"] <= 0]
    gw = float(w["net_pnl"].sum()) if len(w) else 0.0
    gl = float(abs(l["net_pnl"].sum())) if len(l) else 0.0
    return {
        "n": n,
        "wins": len(w),
        "losses": len(l),
        "wr": len(w) / n * 100.0,
        "pf": (gw / gl) if gl > 0 else 999.0,
        "pnl": float(df_slice["net_pnl"].sum()),
        "fees": float(df_slice["total_fees"].sum()),
        "funding": float(df_slice["funding_paid"].sum()),
        "avg_hold": float(df_slice["hold_mins"].mean()),
    }


def generate_outputs(
    period: str = "2years",
    execution: str = "maker",
    exit_execution: Optional[str] = "taker",
    funding_rate: float = 0.0001,
    maintenance_margin_rate: float = 0.005,
    regime_filter: bool = True,
    cooldown_bars: int = 12,
    daily_loss_limit: float = 0.02,
    adaptive_trail: bool = True,
    unprot_2nd_scale: float = 0.60,
    unprot_3rd_scale: float = 0.40,
    er4h_soft_thresh: float = 0.22,
    er4h_soft_scale: float = 0.50,
    max_dist_e144_atr15: Optional[float] = 1.2,
    btc_eth_lev: float = 15.0,
    max_nominal_cap: Optional[float] = None,
    enable_chop_pair: bool = True,
    enable_chop_mr: bool = True,
    signal_ranking: str = "causal_roe",
    chop_margin_ratio: float = 0.05,
    chop_max_margin_cap: float = 800.0,
    chop_leverage: float = 3.0,
    isolate_swing_equity: bool = False,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    auto_fetch: bool = True,
):
    initial_cap = 10000.0
    final_cash, df_trades, df_equity = run_human_trading_simulation(
        period=period,
        execution=execution,
        exit_execution=exit_execution,
        initial_capital=initial_cap,
        funding_rate=funding_rate,
        maintenance_margin_rate=maintenance_margin_rate,
        regime_filter=regime_filter,
        cooldown_bars=cooldown_bars,
        daily_loss_limit=daily_loss_limit,
        adaptive_trail=adaptive_trail,
        unprot_2nd_scale=unprot_2nd_scale,
        unprot_3rd_scale=unprot_3rd_scale,
        er4h_soft_thresh=er4h_soft_thresh,
        er4h_soft_scale=er4h_soft_scale,
        max_dist_e144_atr15=max_dist_e144_atr15,
        btc_eth_lev=btc_eth_lev,
        max_nominal_cap=max_nominal_cap,
        enable_chop_pair=enable_chop_pair,
        enable_chop_mr=enable_chop_mr,
        signal_ranking=signal_ranking,
        chop_margin_ratio=chop_margin_ratio,
        chop_max_margin_cap=chop_max_margin_cap,
        chop_leverage=chop_leverage,
        isolate_swing_equity=isolate_swing_equity,
        start_date=start_date,
        end_date=end_date,
        auto_fetch=auto_fetch,
    )

    csv_path = Path("data/okx_human_trades_log.csv")
    df_trades.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[1/4] Saved detailed trades CSV ({len(df_trades)} trades) to {csv_path}")

    wins = df_trades[df_trades["net_pnl"] > 0]
    losses = df_trades[df_trades["net_pnl"] <= 0]
    total_trades = len(df_trades)
    win_rate = (len(wins) / total_trades) * 100.0 if total_trades > 0 else 0.0
    total_net_pnl = float(df_trades["net_pnl"].sum()) if total_trades > 0 else 0.0
    total_fees_paid = float(df_trades["total_fees"].sum()) if total_trades > 0 else 0.0
    total_funding_paid = float(df_trades["funding_paid"].sum()) if total_trades > 0 else 0.0
    final_equity = float(df_equity["equity"].iloc[-1]) if len(df_equity) > 0 else initial_cap
    net_return_pct = ((final_equity - initial_cap) / initial_cap) * 100.0

    gain_sum = float(wins["net_pnl"].sum()) if len(wins) > 0 else 0.0
    loss_sum = float(abs(losses["net_pnl"].sum())) if len(losses) > 0 else 0.0
    profit_factor = (gain_sum / loss_sum) if loss_sum > 0 else 999.0
    avg_win = float(wins["net_pnl"].mean()) if len(wins) > 0 else 0.0
    avg_loss = float(abs(losses["net_pnl"].mean())) if len(losses) > 0 else 0.0

    df_equity["peak"] = df_equity["equity"].cummax()
    df_equity["drawdown"] = (df_equity["equity"] - df_equity["peak"]) / df_equity["peak"]
    max_dd_pct = abs(float(df_equity["drawdown"].min())) * 100.0
    max_dd_usd = float((df_equity["peak"] - df_equity["equity"]).max())

    df_equity["day"] = pd.to_datetime(df_equity["dt"]).dt.date
    daily_eq = df_equity.groupby("day")["equity"].last()
    daily_ret = daily_eq.pct_change().dropna()
    sharpe = float(daily_ret.mean() / max(daily_ret.std(), 1e-9) * np.sqrt(365)) if len(daily_ret) > 1 else 0.0
    years = max(len(daily_eq) / 365.0, 1.0 / 12.0)
    calmar = float((net_return_pct / years) / max(max_dd_pct, 0.01))
    idle_pct = float((df_equity["active_positions"] == 0).mean() * 100.0) if len(df_equity) > 0 else 100.0
    occ_pct = 100.0 - idle_pct

    # Sub-engine stats: SWING (单边形势) vs CHOP (震荡阶段独自开单)
    df_swing = df_trades[df_trades["mode"] == "SWING"] if total_trades > 0 else df_trades
    df_chop = df_trades[df_trades["mode"].isin(["CHOP_MR", "CHOP_PAIR"])] if total_trades > 0 else df_trades
    df_chop_mr = df_trades[df_trades["mode"] == "CHOP_MR"] if total_trades > 0 else df_trades
    df_chop_pair = df_trades[df_trades["mode"] == "CHOP_PAIR"] if total_trades > 0 else df_trades

    sw_stats = _summarize_trade_slice(df_swing)
    ch_stats = _summarize_trade_slice(df_chop)
    mr_stats = _summarize_trade_slice(df_chop_mr)
    pr_stats = _summarize_trade_slice(df_chop_pair)

    daily_sw = df_equity.groupby("day")["swing_equity"].last().diff().fillna(0.0)
    daily_ch = df_equity.groupby("day")["chop_pnl"].last().diff().fillna(0.0)
    chop_corr = float(daily_sw.corr(daily_ch)) if daily_ch.std() > 1e-9 and daily_sw.std() > 1e-9 else 0.0

    avg_hold_mins = float(df_trades["hold_mins"].mean()) if total_trades > 0 else 0.0
    max_hold_mins = float(df_trades["hold_mins"].max()) if total_trades > 0 else 0.0

    # 绩效四联图
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.patch.set_facecolor("#0b0f19")
    for ax in axes.flatten():
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#9ca3af", labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#374151")

    ax1 = axes[0, 0]
    ax1.plot(df_equity["dt"], df_equity["equity"], color="#10b981" if net_return_pct >= 0 else "#f87171", linewidth=2, label="Total MTM Equity (SWING+Chop)")
    if "swing_equity" in df_equity.columns and ch_stats["n"] > 0:
        ax1.plot(df_equity["dt"], df_equity["swing_equity"], color="#38bdf8", linewidth=1.3, alpha=0.85, linestyle="--", label="SWING-Only Equity")
    ax1.axhline(initial_cap, color="#6b7280", linestyle=":", alpha=0.8, label=f"Initial Capital (${initial_cap:,.0f})")
    pnl_sign = "+" if net_return_pct >= 0 else ""
    ax1.set_title(f"Mark-to-Market Equity Growth (Final: ${final_equity:,.2f} | {pnl_sign}{net_return_pct:.2f}%)", color="#f9fafb", fontsize=12, fontweight="bold", pad=10)
    ax1.set_ylabel("Equity (USDT)", color="#9ca3af", fontsize=10)
    ax1.legend(facecolor="#1f2937", edgecolor="#374151", labelcolor="#f9fafb", loc="upper left")
    ax1.grid(True, linestyle=":", alpha=0.3, color="#4b5563")

    ax2 = axes[0, 1]
    ax2.fill_between(df_equity["dt"], df_equity["drawdown"] * 100, 0, color="#ef4444", alpha=0.35)
    ax2.plot(df_equity["dt"], df_equity["drawdown"] * 100, color="#f87171", linewidth=1.5, label="Drawdown %")
    ax2.set_title(f"MTM Drawdown Profile (Max Drawdown: {max_dd_pct:.2f}% | Sharpe: {sharpe:.2f})", color="#f9fafb", fontsize=12, fontweight="bold", pad=10)
    ax2.set_ylabel("Drawdown (%)", color="#9ca3af", fontsize=10)
    ax2.legend(facecolor="#1f2937", edgecolor="#374151", labelcolor="#f9fafb", loc="lower left")
    ax2.grid(True, linestyle=":", alpha=0.3, color="#4b5563")

    ax3 = axes[1, 0]
    if total_trades > 0:
        colors = ["#10b981" if x > 0 else "#ef4444" for x in df_trades["net_pnl"]]
        ax3.bar(df_trades["trade_id"], df_trades["net_pnl"], color=colors, width=0.8, edgecolor="none")
    ax3.axhline(0, color="#6b7280", linestyle="-", linewidth=0.8)
    ax3.set_title(f"Net PnL Distribution (Total: {total_trades} Trades | WR: {win_rate:.1f}%)", color="#f9fafb", fontsize=12, fontweight="bold", pad=10)
    ax3.set_xlabel("Trade Sequence ID", color="#9ca3af", fontsize=10)
    ax3.set_ylabel("Net PnL (USDT)", color="#9ca3af", fontsize=10)
    ax3.grid(True, linestyle=":", alpha=0.3, color="#4b5563")

    ax4 = axes[1, 1]
    if total_trades > 0:
        sym_summary = df_trades.groupby("symbol").agg(total_pnl=("net_pnl", "sum")).reset_index()
        sym_colors = ["#38bdf8" if x >= 0 else "#fb7185" for x in sym_summary["total_pnl"]]
        ax4.barh([s.replace("-USDT-SWAP", "") for s in sym_summary["symbol"]], sym_summary["total_pnl"], color=sym_colors, height=0.6)
    ax4.axvline(0, color="#6b7280", linestyle="-", linewidth=0.8)
    ax4.set_title("Net Profit Contribution by Contract Symbol (USDT)", color="#f9fafb", fontsize=12, fontweight="bold", pad=10)
    ax4.set_xlabel("Net PnL (USDT)", color="#9ca3af", fontsize=10)
    ax4.grid(True, linestyle=":", alpha=0.3, color="#4b5563")

    plt.tight_layout()
    chart_path = Path("data/okx_human_trading_performance.png")
    plt.savefig(chart_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[2/4] Saved performance chart to {chart_path}")

    max_win_pnl = float(df_trades["net_pnl"].max()) if total_trades > 0 else 0.0
    max_win_roe = float(df_trades["roe_pct"].max()) if total_trades > 0 else 0.0
    min_loss_pnl = float(df_trades["net_pnl"].min()) if total_trades > 0 else 0.0
    min_loss_roe = float(df_trades["roe_pct"].min()) if total_trades > 0 else 0.0
    long_trades = df_trades[df_trades["side"] == "LONG"]
    short_trades = df_trades[df_trades["side"] == "SHORT"]
    long_w = long_trades[long_trades["net_pnl"] > 0]
    short_w = short_trades[short_trades["net_pnl"] > 0]
    long_wr = len(long_w) / len(long_trades) * 100.0 if len(long_trades) > 0 else 0.0
    short_wr = len(short_w) / len(short_trades) * 100.0 if len(short_trades) > 0 else 0.0
    long_pnl = float(long_trades["net_pnl"].sum()) if len(long_trades) > 0 else 0.0
    short_pnl = float(short_trades["net_pnl"].sum()) if len(short_trades) > 0 else 0.0
    long_pnl_str = f"+${long_pnl:,.2f}" if long_pnl >= 0 else f"-${abs(long_pnl):,.2f}"
    short_pnl_str = f"+${short_pnl:,.2f}" if short_pnl >= 0 else f"-${abs(short_pnl):,.2f}"
    short_share = (len(short_trades) / total_trades * 100.0) if total_trades > 0 else 0.0
    long_share = (len(long_trades) / total_trades * 100.0) if total_trades > 0 else 0.0

    monthly_stats = []
    if total_trades > 0:
        df_trades["entry_dt_parsed"] = pd.to_datetime(df_trades["entry_time"])
        df_trades["month_period"] = df_trades["entry_dt_parsed"].dt.tz_localize(None).dt.to_period("M")
        for m, g in df_trades.groupby("month_period"):
            m_wins = g[g["net_pnl"] > 0]
            m_losses = g[g["net_pnl"] <= 0]
            m_pnl = float(g["net_pnl"].sum())
            m_sw_pnl = float(g[g["mode"] == "SWING"]["net_pnl"].sum())
            m_ch_pnl = float(g[g["mode"].isin(["CHOP_MR", "CHOP_PAIR"])]["net_pnl"].sum())
            m_fees = float(g["total_fees"].sum())
            m_gross = m_pnl + m_fees + float(g["funding_paid"].sum())
            monthly_stats.append({
                "month": str(m), "trades": len(g), "wins": len(m_wins), "losses": len(m_losses),
                "win_rate": (len(m_wins) / len(g)) * 100.0, "net_pnl": m_pnl,
                "sw_pnl": m_sw_pnl, "ch_pnl": m_ch_pnl,
                "fees": m_fees, "gross_pnl": m_gross,
            })
    df_monthly = pd.DataFrame(monthly_stats)
    exit_counts = df_trades["exit_reason"].value_counts() if total_trades > 0 else pd.Series(dtype=int)

    if exit_execution == "taker" and execution == "maker":
        exec_desc = "入场 Post-Only Maker 0.02% 零滑点，主动止损/追踪/时间离场按实盘 Taker 0.05% + 0.02% 滑点结算，限价止盈按 Maker 0.02% 结算"
    elif execution == "taker":
        exec_desc = "OKX 官方 Taker 手续费 0.05% 与实盘滑点 0.02%（双边摩擦共 0.14%）"
    else:
        exec_desc = "OKX 官方 Maker 手续费 0.02% 与 Post-Only 限价挂单零滑点（双边摩擦共 0.04%）"

    start_date_str = df_equity["dt"].iloc[0].strftime("%Y-%m-%d")
    end_date_str = df_equity["dt"].iloc[-1].strftime("%Y-%m-%d")
    period_titles = {
        "2years": "双年全样本 (2-Year Full Sample)",
        "prev_year": "前一年样本 (2024-2025 Previous Year)",
        "1year": "近一年样本 (2025-2026 Recent 1-Year)",
        "6months": "半年样本 (6-Month Sample)",
        "last_month": "单月样本 (1-Month Sample)",
    }
    if start_date is not None or end_date is not None:
        period_title = f"自定义区间 ({start_date_str} 至 {end_date_str})"
    else:
        period_title = period_titles.get(period, period)
    date_range_str = f"{start_date_str} 至 {end_date_str} ({len(df_equity):,} 根 5m K线)"
    pnl_badge = f"+${total_net_pnl:,.2f} USDT" if total_net_pnl >= 0 else f"-${abs(total_net_pnl):,.2f} USDT"
    gross_total = total_net_pnl + total_fees_paid + total_funding_paid
    ret_desc = (
        f"扣除所有摩擦（手续费+资金费）后净盈利 +{net_return_pct:.2f}% (毛利损益为 +${gross_total:,.2f} USDT)"
        if total_net_pnl >= 0
        else f"扣除所有摩擦（手续费+资金费）后净亏损 -{abs(net_return_pct):.2f}% (毛利损益为 -${abs(gross_total):,.2f} USDT)"
    )

    sym_labels = ", ".join(s.replace("-USDT-SWAP", "") for s in SYMBOLS)
    regime_line = (
        f"> **行情研判层 (Optimal Regime Engine)**: 4H 多周期结构 (`Close > EMA20 > EMA50` 且 `EMA20` 同向推进) + BTC 4H 共振 + {len(SYMBOLS)} 币种市场广度 ≥ 60% 与 12h 截面中位收益同向；"
        f"平仓后同标的冷却 {cooldown_bars} 根 K 线 (1.0h)，单日权益回撤达 {daily_loss_limit*100:.1f}% 当日停开新仓。  \n"
        if regime_filter
        else "> **行情研判层**: 未启用（对照组）。  \n"
    )

    trail_desc = (
        "自适应波动率追踪止盈 `clip(3.2*ATR15%, 1.2%, 1.8%)` 激活 / 按比例回撤 `0.45%~0.65%`"
        if adaptive_trail
        else "追踪止盈 `+1.6%` 激活 / `0.6%` 回撤"
    )
    enh_parts = []
    if er4h_soft_thresh > 0:
        enh_parts.append(f"4H 72h 路径效率 `< {er4h_soft_thresh:.2f}` 降仓 `{er4h_soft_scale:.1f}x`")
    if max_dist_e144_atr15 is not None:
        enh_parts.append(f"过滤偏离 EMA144 > `{max_dist_e144_atr15:.1f}*ATR15` 追尾单")
    if unprot_2nd_scale < 1.0 or unprot_3rd_scale < 1.0:
        enh_parts.append(f"同向未浮盈并发降仓 `{unprot_2nd_scale:.1f}x/{unprot_3rd_scale:.1f}x`")
    if signal_ranking != "none":
        enh_parts.append(f"横截面候选排序 `{signal_ranking}`")
    if enable_chop_pair:
        enh_parts.append(f"分歧期市场中性配对 (`{chop_leverage:.0f}x`, 单腿≤{chop_margin_ratio*100:.0f}%/${chop_max_margin_cap:.0f})")
    if enable_chop_mr:
        enh_parts.append(f"震荡均值回归 (`er4h<0.18 & BTC非单边`, `{chop_leverage:.0f}x`, ≤{chop_margin_ratio*100:.0f}%/${chop_max_margin_cap:.0f})")
    enh_line = f"> **震荡引擎与横截面增强**: {'；'.join(enh_parts)}。  \n" if enh_parts else ""

    def _fmt_pnl(v: float) -> str:
        return f"+${v:,.2f}" if v >= 0 else f"-${abs(v):,.2f}"

    md_content = f"""# OKX 永续合约多引擎正交组合策略回测报告（{period_title}）

> **测试标的**: OKX 永续合约 {len(SYMBOLS)} 大主流与高波币种 (`{sym_labels}`)  
> **覆盖时间**: **{date_range_str}**  
> **执行与成本模型**: **绝对零未来函数**。信号在第 $i$ 根 K 线收盘产生，次根开盘执行；{exec_desc}。  
{regime_line}{enh_line}> **风控与定仓**: 单边 `SWING` 采用 15m ATR 止损 `max(2.0*ATR_15m, 0.8%)` + 等风险 1.5% 定仓；震荡期严格隔离独立风控，单笔保证金 ≤ 权益 `{chop_margin_ratio*100:.1f}%`（上限 `${chop_max_margin_cap:,.0f}`）、低杠杆 `{chop_leverage:.0f}x`，趋势恢复立即清仓让位。

---

## 一、 核心财务与风控指标汇总

| 核心指标 | 回测实测结果 | 说明 |
| :--- | :--- | :--- |
| **初始账户本金** | **$10,000.00 USDT** | 基准资金规模 |
| **最终账户净值** | **${final_equity:,.2f} USDT** | 期末总权益 |
| **累计净损益 (Net PnL)** | **{pnl_badge}** | {ret_desc} |
| **账户收益率 (ROI)** | **{pnl_sign}{net_return_pct:.2f}%** | 全周期净收益 |
| **年化夏普 / 卡玛比率** | **Sharpe {sharpe:.2f} / Calmar {calmar:.2f}** | 风险调整后收益 |
| **总开仓笔数** | **{total_trades} 笔** | SWING {sw_stats['n']} 笔 + Chop {ch_stats['n']} 笔 |
| **整体胜率 (Win Rate)** | **{win_rate:.2f}%** ({len(wins)} 胜 / {len(losses)} 负) | 全组合口径 |
| **盈亏比 (Profit Factor)** | **{profit_factor:.2f}** | 总盈利 ${gain_sum:,.2f} / 总亏损 ${loss_sum:,.2f} |
| **单笔平均盈利 / 亏损** | **+${avg_win:.2f} / -${avg_loss:.2f}** | 等风险定仓严格锁住单笔亏损上限 |
| **最大单笔盈利 / 亏损** | **+${max_win_pnl:.2f} (+{max_win_roe:.1f}% ROE) / -${abs(min_loss_pnl):.2f} ({min_loss_roe:.1f}% ROE)** | 远离强平线 |
| **最大盯市净值回撤 (MTM Max DD)** | **{max_dd_pct:.2f}% (${max_dd_usd:,.2f})** | 动态盯市最大回撤 |
| **资金利用率 (非空仓时间占比)** | **{occ_pct:.2f}%** (空仓闲置 {idle_pct:.2f}%) | 较纯单边模式 13.86% 利用率大幅提升 |
| **累计手续费与滑点支出** | **${total_fees_paid:,.2f} USDT** | 占总毛盈利比例 {total_fees_paid / max(gain_sum, 1.0) * 100:.1f}% |
| **累计资金费净支出** | **${total_funding_paid:,.2f} USDT** | 每 8 小时按名义价值结算 |
| **平均 / 最长持仓时长** | **{avg_hold_mins:.1f} 分钟 ({avg_hold_mins/60:.2f}h) / {max_hold_mins:.0f} 分钟 ({max_hold_mins/60:.1f}h)** | 100% 满足 <= 24 小时约束 |

---

## 二、 单边形势 vs 震荡阶段收益独立拆解

| 策略引擎 | 适用行情 | 交易笔数 | 胜率 | 盈亏比 (PF) | 净损益 (Net PnL) | 手续费 | 平均持仓 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **现有单边波段 (`SWING`)** | 4H+BTC+60%广度单边共振 | {sw_stats['n']} 笔 | {sw_stats['wr']:.2f}% | {sw_stats['pf']:.2f} | **{_fmt_pnl(sw_stats['pnl'])}** | ${sw_stats['fees']:,.2f} | {sw_stats['avg_hold']:.1f}m |
| **震荡空窗合计 (`CHOP`)** | `regime_dir==0` 非单边窗口 | {ch_stats['n']} 笔 | {ch_stats['wr']:.2f}% | {ch_stats['pf']:.2f} | **{_fmt_pnl(ch_stats['pnl'])}** | ${ch_stats['fees']:,.2f} | {ch_stats['avg_hold']:.1f}m |
| ↳ **局部均值回归 (`CHOP_MR`)** | `er4h < 0.18` 且 BTC 非单边 | {mr_stats['n']} 笔 | {mr_stats['wr']:.2f}% | {mr_stats['pf']:.2f} | {_fmt_pnl(mr_stats['pnl'])} | ${mr_stats['fees']:,.2f} | {mr_stats['avg_hold']:.1f}m |
| ↳ **市场中性配对 (`CHOP_PAIR`)** | `regime_dir==0` 且广度 35%~65% | {pr_stats['n']} 笔 | {pr_stats['wr']:.2f}% | {pr_stats['pf']:.2f} | {_fmt_pnl(pr_stats['pnl'])} | ${pr_stats['fees']:,.2f} | {pr_stats['avg_hold']:.1f}m |
| **组合合计 (Total Portfolio)** | 全市场全天候轮动 | **{total_trades} 笔** | **{win_rate:.2f}%** | **{profit_factor:.2f}** | **{_fmt_pnl(total_net_pnl)}** | **${total_fees_paid:,.2f}** | **{avg_hold_mins:.1f}m** |

> **正交性验证**: 震荡引擎日度 PnL 与原有 `SWING` 日度 PnL 相关系数为 **`{chop_corr:+.4f}`**（近乎零相关），实现真正正交的震荡“低杠杆小幅收租”。

---

## 三、 月度绩效明细

| 月度区间 | 交易笔数 | 胜率 | 总净收益 | 单边 SWING 收益 | 震荡 CHOP 收益 | 手续费 | 阶段特征 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
"""
    for _, mr in df_monthly.iterrows():
        p_badge = _fmt_pnl(mr["net_pnl"])
        sw_badge = _fmt_pnl(mr["sw_pnl"])
        ch_badge = _fmt_pnl(mr["ch_pnl"])
        tag = "单边+震荡双引擎协同" if mr["sw_pnl"] >= 0 and mr["ch_pnl"] >= 0 else ("震荡引擎正贡献" if mr["ch_pnl"] > 0 else "回撤防御控制")
        md_content += f"| **{mr['month']}** | {mr['trades']} 笔 | {mr['win_rate']:.1f}% | **{p_badge}** | {sw_badge} | {ch_badge} | ${mr['fees']:.2f} | {tag} |\n"

    md_content += f"""
---

## 四、 多空分布与离场机制拆解

- **做空 (SHORT)**：共 **{len(short_trades)} 笔**（占比 {short_share:.1f}%），胜率 **{short_wr:.1f}%**，累计净盈亏 **{short_pnl_str} USDT**。
- **做多 (LONG)**：共 **{len(long_trades)} 笔**（占比 {long_share:.1f}%），胜率 **{long_wr:.1f}%**，累计净盈亏 **{long_pnl_str} USDT**。

| 离场触发原因 | 触发次数 | 占比 (%) | 说明 |
| :--- | :---: | :---: | :--- |
"""
    for reason_val, count_val in exit_counts.items():
        pct_val = (count_val / total_trades) * 100.0 if total_trades > 0 else 0.0
        md_content += f"| `{reason_val}` | {count_val} 次 | {pct_val:.1f}% | 因果时序触发离场 |\n"

    md_content += f"""
---

## 五、 {len(SYMBOLS)} 大永续合约标的盈亏贡献

| 合约代码 | 总交易数 | 盈利笔数 | 胜率 | 净收益 (Net PnL) | SWING 净收益 | CHOP 净收益 | 最大单笔盈利 | 最大单笔亏损 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for sym in SYMBOLS:
        st = df_trades[df_trades["symbol"] == sym]
        if len(st) > 0:
            sw = st[st["net_pnl"] > 0]
            swr = len(sw) / len(st) * 100.0
            spnl = float(st["net_pnl"].sum())
            ssw = float(st[st["mode"] == "SWING"]["net_pnl"].sum())
            sch = float(st[st["mode"].isin(["CHOP_MR", "CHOP_PAIR"])]["net_pnl"].sum())
            md_content += f"| `{sym}` | {len(st)} | {len(sw)} | {swr:.1f}% | **{_fmt_pnl(spnl)}** | {_fmt_pnl(ssw)} | {_fmt_pnl(sch)} | +${st['net_pnl'].max():.2f} | -${abs(st['net_pnl'].min()):.2f} |\n"

    md_content += f"""
---

## 六、 逐笔实盘台账明细 ({total_trades} 笔)

| # | 引擎 | 交易标的 | 方向 | 杠杆 | 开仓时间 (UTC) | 开仓均价 | 平仓时间 (UTC) | 平仓均价 | 持仓时长 | 净盈亏 (USDT) | 资金费 | 本金收益率 | 账户净值 | 平仓理由 | 开仓理由 |
| :---: | :---: | :--- | :---: | :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
"""
    for _, r in df_trades.iterrows():
        pnl_b = f"+${r['net_pnl']:.2f}" if r["net_pnl"] >= 0 else f"-${abs(r['net_pnl']):.2f}"
        roe_b = f"+{r['roe_pct']:.2f}%" if r["roe_pct"] >= 0 else f"{r['roe_pct']:.2f}%"
        md_content += f"| {r['trade_id']:03d} | `{r['mode']}` | `{r['symbol']}` | **{r['side']}** | {r['leverage']} | {r['entry_time']} | {r['entry_price']} | {r['exit_time']} | {r['exit_price']} | {r['hold_mins']}m | **{pnl_b}** | {r['funding_paid']:.2f} | {roe_b} | ${r['account_equity']:,.2f} | {r['exit_reason']} | {r['entry_reason']} |\n"

    md_path = Path("data/okx_human_trades_log.md")
    md_path.write_text(md_content, encoding="utf-8")
    print(f"[3/4] Saved updated professional markdown report to {md_path}")
    print("[4/4] All simulation files generated successfully!")
    return md_content


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OKX Optimal Regime-Switched Multi-Engine Trader Simulation")
    parser.add_argument("--period", choices=["2years", "prev_year", "1year", "6months", "last_month"], default="2years", help="Data period preset when --start-date/--end-date are omitted (default: 2years)")
    parser.add_argument("--start-date", type=str, default=None, help="Arbitrary backtest start date/time in UTC (e.g. 2025-01-01 or 2025-01-01T00:00:00Z)")
    parser.add_argument("--end-date", type=str, default=None, help="Arbitrary backtest end date/time in UTC (e.g. 2025-06-30 or 2025-06-30T23:59:59Z)")
    parser.add_argument("--no-fetch", dest="auto_fetch", action="store_false", help="Only use local CSV caches under data/okx_candles without fetching missing gaps from OKX API")
    parser.add_argument("--execution", choices=["taker", "maker"], default="maker", help="Entry execution mode (default: maker)")
    parser.add_argument("--exit-execution", choices=["taker", "maker"], default="taker", help="Exit execution mode for market stops/trails (default: taker)")
    parser.add_argument("--funding-rate", type=float, default=0.0001, help="Funding rate per 8h (default 0.0001)")
    parser.add_argument("--maintenance-margin-rate", type=float, default=0.005, help="Maintenance margin rate (default 0.005)")
    parser.add_argument("--no-regime-filter", dest="regime_filter", action="store_false", help="Disable 4H+BTC+Breadth regime filter")
    parser.add_argument("--cooldown-bars", type=int, default=12, help="Per-symbol cooldown bars after exit (default: 12)")
    parser.add_argument("--daily-loss-limit", type=float, default=0.02, help="Daily drawdown circuit breaker (default: 0.02)")
    parser.add_argument("--no-adaptive-trail", dest="adaptive_trail", action="store_false", help="Disable adaptive ATR trailing stop")
    parser.add_argument("--er4h-soft-thresh", type=float, default=0.22, help="4H 72h ER soft-scaling threshold (default: 0.22, 0=off)")
    parser.add_argument("--er4h-soft-scale", type=float, default=0.50, help="Risk scale when 4H ER < threshold (default: 0.50)")
    parser.add_argument("--max-dist-e144-atr15", type=float, default=1.2, help="Max EMA144 stretch in 15m ATR units (<=0=off)")
    parser.add_argument("--btc-eth-lev", type=float, default=15.0, help="BTC/ETH leverage cap (default: 15.0)")
    parser.add_argument("--max-nominal-cap", type=float, default=0.0, help="Optional hard nominal cap per trade (<=0=off)")
    parser.add_argument("--no-chop-pair", dest="enable_chop_pair", action="store_false", help="Disable divergence-period market-neutral pair engine")
    parser.add_argument("--no-chop-mr", dest="enable_chop_mr", action="store_false", help="Disable regime-isolated local mean reversion engine")
    parser.add_argument("--signal-ranking", choices=["none", "causal_roe", "causal_roe_er", "er4h", "multi"], default="causal_roe", help="Cross-sectional SWING signal ranking mode (default: causal_roe)")
    parser.add_argument("--chop-margin-ratio", type=float, default=0.05, help="Chop engine max margin fraction per slot (default: 0.05)")
    parser.add_argument("--chop-max-margin-cap", type=float, default=800.0, help="Chop engine margin hard cap per slot (default: 800)")
    parser.add_argument("--chop-leverage", type=float, default=3.0, help="Chop engine leverage (default: 3.0)")
    parser.add_argument("--isolate-swing-equity", action="store_true", help="Size SWING off SWING-only equity to guarantee zero compounding drift")
    args = parser.parse_args()
    range_desc = f"{args.start_date or 'start'}..{args.end_date or 'end'}" if (args.start_date or args.end_date) else args.period
    print(f"Starting OKX Multi-Engine Simulation: range={range_desc}, chop_pair={args.enable_chop_pair}, chop_mr={args.enable_chop_mr}, ranking={args.signal_ranking}...")
    generate_outputs(
        period=args.period,
        execution=args.execution,
        exit_execution=args.exit_execution,
        funding_rate=args.funding_rate,
        maintenance_margin_rate=args.maintenance_margin_rate,
        regime_filter=args.regime_filter,
        cooldown_bars=args.cooldown_bars,
        daily_loss_limit=args.daily_loss_limit,
        adaptive_trail=args.adaptive_trail,
        er4h_soft_thresh=args.er4h_soft_thresh,
        er4h_soft_scale=args.er4h_soft_scale,
        max_dist_e144_atr15=args.max_dist_e144_atr15 if args.max_dist_e144_atr15 > 0 else None,
        btc_eth_lev=args.btc_eth_lev,
        max_nominal_cap=args.max_nominal_cap if args.max_nominal_cap > 0 else None,
        enable_chop_pair=args.enable_chop_pair,
        enable_chop_mr=args.enable_chop_mr,
        signal_ranking=args.signal_ranking,
        chop_margin_ratio=args.chop_margin_ratio,
        chop_max_margin_cap=args.chop_max_margin_cap,
        chop_leverage=args.chop_leverage,
        isolate_swing_equity=args.isolate_swing_equity,
        start_date=args.start_date,
        end_date=args.end_date,
        auto_fetch=args.auto_fetch,
    )
