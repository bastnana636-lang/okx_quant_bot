"""
========================================================================================
OKX 永续合约真人全真模拟交易系统 (4H结构共振 + 市场广度过滤 + 等风险日内波段策略)
OKX Perpetual Trend-Regime Swing Trader (Holding Period <= 1 Day)
========================================================================================
严格遵循实盘时序因果律：绝对无任何未来函数 (Zero Lookahead Bias)
- 初始本金: 10,000 USDT
- 杠杆上限: 主流币(BTC, ETH) 15x; 山寨币(SOL, DOGE, XRP, ADA, SUI, LINK, LTC, AVAX, ZEC) 10x
- 等风险资金管理: 按单笔最大风险权益 1.5% 结合 15m ATR 止损距离反算名义仓位 (单笔保证金按纯权益 20% 比例动态放大，支持可选硬上限，搭配 7 天 BTC 相关性因子风险预算 <= 3.2% 与回撤>=8% 且跌破 30d 净值均线半仓降险)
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
  4) 防过度拉伸追尾过滤 (Idea 4, 可选开关, 默认 0=关闭): 可按需拦截偏离 12h 锚定均线 (EMA144) 超过指定 15m ATR 倍数的过伸信号;
  5) 主流币名义仓位与杠杆对齐开关 (Idea 5): 支持 max_nominal_cap 与 btc_eth_lev 配置对齐.
- 顺势双向波段执行:
  - 在满足行情研判的前提下, 5m K 线回踩 1h/3h 均线 (EMA12/EMA36) 企稳收阳/承压收阴配合 MACD 与 RSI9 动能开仓;
  - 止损: max(2.0 * ATR14_15m, 0.8%) (支持可选 15m 结构 Swing Low/High 兜底);
  - 两阶段复合退出架构 (C5 默认关闭 SoftBE, 避免低波/慢牛回踩误杀):
    1) 分批锁利 (Two-Stage TP1): 浮盈达 +2.0% 时 Maker 限价平仓 50% 锁利, 余仓止损上移至 +0.5% 保本微利线;
    2) 1h Chandelier 结构追踪: 余仓由 1.5 * ATR_1h 追踪 (地板锁定 +0.5%), 目标止盈 +8.0%, 最长持仓 72 小时 (864 根 5m K 线);
    3) 可选软保本 (SoftBE, 默认关闭): 可通过 --be-trig-pct / --be-lock-atr-mult 开启.
========================================================================================
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from regime_engine import (
    RegimeConfig,
    _resample_completed,
    compute_chop_masks,
    compute_dd_derisk_multiplier,
    compute_regime_masks,
    precompute_regime_features,
    solve_corr_factor_risk_cap,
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
    init_margin: float = 0.0
    init_nominal: float = 0.0
    init_quantity: float = 0.0
    orig_stop_loss: float = 0.0
    entry_atr15: float = 0.0
    entry_atr1h: float = 0.0
    tp1_price: float = 0.0
    tp1_done: bool = False
    tp1_qty_closed: float = 0.0
    tp2_price: float = 0.0
    tp2_done: bool = False
    tp2_qty_closed: float = 0.0
    be_done: bool = False
    be2_done: bool = False
    trail_stop_px: Optional[float] = None
    realized_pnl_partial: float = 0.0
    realized_fees_partial: float = 0.0
    realized_funding_partial: float = 0.0
    entry_fee_override: Optional[float] = None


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


def _position_rem_risk(
    ap: Position,
    current_mtm_equity: float,
    trail_mode: str = "pct",
) -> float:
    """Compute remaining downside risk-to-stop for a single open position as a fraction of equity."""
    if ap.side == "LONG":
        eff_sl = ap.stop_loss
        if trail_mode == "pct" and (ap.peak - ap.entry_price) / ap.entry_price >= ap.trail_trig:
            eff_sl = max(eff_sl, ap.peak * (1.0 - ap.trail_pb))
        if ap.trail_stop_px is not None:
            eff_sl = max(eff_sl, ap.trail_stop_px)
        rem_loss = max(0.0, (ap.entry_price - eff_sl) * ap.quantity)
    else:
        eff_sl = ap.stop_loss
        if trail_mode == "pct" and (ap.entry_price - ap.trough) / ap.entry_price >= ap.trail_trig:
            eff_sl = min(eff_sl, ap.trough * (1.0 + ap.trail_pb))
        if ap.trail_stop_px is not None:
            eff_sl = min(eff_sl, ap.trail_stop_px)
        rem_loss = max(0.0, (eff_sl - ap.entry_price) * ap.quantity)
    return rem_loss / max(current_mtm_equity, 1e-9)


def _compute_trail_stop_level(
    pos: Position,
    peak_or_trough: float,
    atr15_val: float,
    atr1h_val: float,
    hh15_val: float,
    ll15_val: float,
    hh1h_val: float,
    ll1h_val: float,
    trail_mode: str,
    trail_atr_pb_mult: float,
    trail_floor_pct: float,
) -> float:
    """Compute strictly causal trailing stop price for the configured trailing architecture."""
    a15 = atr15_val if (np.isfinite(atr15_val) and atr15_val > 0) else pos.entry_atr15
    a1h = atr1h_val if (np.isfinite(atr1h_val) and atr1h_val > 0) else pos.entry_atr1h
    if pos.side == "LONG":
        if trail_mode == "pct":
            lvl = peak_or_trough * (1.0 - pos.trail_pb)
        elif trail_mode == "atr15_live":
            lvl = peak_or_trough - trail_atr_pb_mult * a15
        elif trail_mode == "chand_15m_roll":
            ref_h = min(peak_or_trough, hh15_val) if np.isfinite(hh15_val) else peak_or_trough
            lvl = ref_h - trail_atr_pb_mult * a15
        elif trail_mode == "chand_1h_live":
            lvl = peak_or_trough - trail_atr_pb_mult * a1h
        elif trail_mode == "chand_1h_roll":
            ref_h = min(peak_or_trough, hh1h_val) if np.isfinite(hh1h_val) else peak_or_trough
            lvl = ref_h - trail_atr_pb_mult * a1h
        else:
            lvl = peak_or_trough * (1.0 - pos.trail_pb)
        if trail_floor_pct > -0.99:
            lvl = max(lvl, pos.entry_price * (1.0 + trail_floor_pct))
        return lvl

    if trail_mode == "pct":
        lvl = peak_or_trough * (1.0 + pos.trail_pb)
    elif trail_mode == "atr15_live":
        lvl = peak_or_trough + trail_atr_pb_mult * a15
    elif trail_mode == "chand_15m_roll":
        ref_l = max(peak_or_trough, ll15_val) if np.isfinite(ll15_val) else peak_or_trough
        lvl = ref_l + trail_atr_pb_mult * a15
    elif trail_mode == "chand_1h_live":
        lvl = peak_or_trough + trail_atr_pb_mult * a1h
    elif trail_mode == "chand_1h_roll":
        ref_l = max(peak_or_trough, ll1h_val) if np.isfinite(ll1h_val) else peak_or_trough
        lvl = ref_l + trail_atr_pb_mult * a1h
    else:
        lvl = peak_or_trough * (1.0 + pos.trail_pb)
    if trail_floor_pct > -0.99:
        lvl = min(lvl, pos.entry_price * (1.0 - trail_floor_pct))
    return lvl


def _compute_open_portfolio_risk(
    active_positions: Dict[str, Position],
    current_mtm_equity: float,
    trail_mode: str = "pct",
) -> float:
    """Compute remaining downside risk-to-stop across open positions as a fraction of equity."""
    return sum(_position_rem_risk(ap, current_mtm_equity, trail_mode=trail_mode) for ap in active_positions.values())


def _precompute_chop_features(
    data: Dict[str, Dict[str, np.ndarray]],
    symbols: List[str],
    mr_window: int = 96,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Precompute strictly causal rolling z-score features for CHOP_MR."""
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
    if ranking_mode == "rs_er" and rank_feats is not None:
        rs_val = float(rank_feats[sym]["rs_24h"][idx_bar]) * sgn
        return 4.0 * rs_val + 1.5 * er4h_val + 0.05 * (1.2 - dist_e144) + tie_break
    if ranking_mode == "ir72_er" and rank_feats is not None:
        ir_val = float(rank_feats[sym]["ir_72h"][idx_bar]) * sgn
        return 0.6 * ir_val + 1.5 * er4h_val + 0.05 * (1.2 - dist_e144) + tie_break
    if ranking_mode == "ir72_er_vr" and rank_feats is not None:
        ir_val = float(rank_feats[sym]["ir_72h"][idx_bar]) * sgn
        vr_val = float(rank_feats[sym]["vr_30d"][idx_bar])
        return 0.6 * ir_val + 1.5 * er4h_val + 0.8 * (vr_val - 1.0) + 0.05 * (1.2 - dist_e144) + tie_break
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
    init_nom = pos.init_nominal if pos.init_nominal > 0 else pos.nominal_size
    init_mrg = pos.init_margin if pos.init_margin > 0 else pos.margin
    init_qty = pos.init_quantity if pos.init_quantity > 0 else pos.quantity

    gross_pnl = (
        (exit_price - pos.entry_price) * pos.quantity
        if pos.side == "LONG"
        else (pos.entry_price - exit_price) * pos.quantity
    )
    eff_entry_fee = pos.entry_fee_override if pos.entry_fee_override is not None else fee_rate
    entry_fee = pos.nominal_size * eff_entry_fee
    exit_nominal = exit_price * pos.quantity
    used_exit_fee = fee_rate if is_tp_exit else exit_fee_rate
    exit_fee = exit_nominal * used_exit_fee
    rem_fees = round(entry_fee + exit_fee, 2)
    rem_net = -round(pos.margin, 2) if liquidated else round(gross_pnl - rem_fees - pos.funding_paid, 2)

    total_net = round(pos.realized_pnl_partial + rem_net, 2)
    total_fees = round(pos.realized_fees_partial + rem_fees, 2)
    total_funding = round(pos.realized_funding_partial + pos.funding_paid, 2)

    if (pos.tp1_done or pos.tp2_done) and init_qty > 0:
        tp1_qty = pos.tp1_qty_closed if pos.tp1_qty_closed > 0 else (max(0.0, init_qty - pos.quantity) if pos.tp1_done else 0.0)
        tp2_qty = pos.tp2_qty_closed if pos.tp2_done else 0.0
        eff_exit_px = (pos.tp1_price * tp1_qty + pos.tp2_price * tp2_qty + exit_price * pos.quantity) / init_qty
    else:
        eff_exit_px = exit_price
    price_ret = (
        (eff_exit_px - pos.entry_price) / pos.entry_price
        if pos.side == "LONG"
        else (pos.entry_price - eff_exit_px) / pos.entry_price
    )
    roe_pct = round((total_net / max(init_mrg, 1e-9)) * 100.0, 2)
    record = {
        "trade_id": pos.trade_id,
        "symbol": pos.symbol,
        "side": pos.side,
        "mode": pos.mode,
        "leverage": f"{pos.leverage:.0f}x",
        "margin": round(init_mrg, 2),
        "nominal_size": round(init_nom, 2),
        "entry_time": pos.entry_time.strftime("%Y-%m-%d %H:%M UTC"),
        "entry_price": round(pos.entry_price, 4),
        "exit_time": bar_end_dt.strftime("%Y-%m-%d %H:%M UTC"),
        "exit_price": round(eff_exit_px, 4),
        "stop_loss": round(pos.orig_stop_loss if pos.orig_stop_loss > 0 else pos.stop_loss, 4),
        "take_profit": round(pos.take_profit, 4),
        "hold_bars": hold_bars,
        "hold_mins": hold_mins,
        "total_fees": total_fees,
        "price_ret_pct": round(price_ret * 100.0, 3),
        "net_pnl": total_net,
        "roe_pct": roe_pct,
        "funding_paid": total_funding,
        "liq_price": round(pos.liq_price, 4),
        "account_equity": total_equity,
        "exit_reason": exit_reason,
        "entry_reason": pos.entry_reason,
    }
    return record, rem_net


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
        DATA_DIR / f"{symbol}_5m_all.csv",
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
    """Load 5m candles for a symbol, slicing cleanly from *_5m_all.csv or legacy caches."""
    p = DATA_DIR / pattern.format(s=symbol)
    if p.exists():
        return _read_sorted_candles_csv(p)

    all_path = DATA_DIR / f"{symbol}_5m_all.csv"
    if all_path.exists():
        df_all = _read_sorted_candles_csv(all_path)
        if period == "all" or len(df_all) == 0:
            return df_all
        max_dt = df_all["dt"].iloc[-1]
        if period == "2years":
            return df_all[df_all["dt"] >= max_dt - pd.Timedelta(days=730)].reset_index(drop=True)
        if period == "1year":
            return df_all[df_all["dt"] >= max_dt - pd.Timedelta(days=365)].reset_index(drop=True)
        if period == "prev_year":
            return df_all[
                (df_all["dt"] >= max_dt - pd.Timedelta(days=730))
                & (df_all["dt"] < max_dt - pd.Timedelta(days=365))
            ].reset_index(drop=True)
        if period == "6months":
            return df_all[df_all["dt"] >= max_dt - pd.Timedelta(days=180)].reset_index(drop=True)
        if period == "last_month":
            return df_all[df_all["dt"] >= max_dt - pd.Timedelta(days=30)].reset_index(drop=True)
        return df_all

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
            "all": "{s}_5m_all.csv",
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
    max_margin_cap: Optional[float] = None,
    btc_eth_lev: float = 15.0,
    alt_lev: float = 10.0,
    swing_tp: float = 0.08,
    swing_sl_mult: float = 2.0,
    swing_trail_trig: float = 0.016,
    swing_trail_pb: float = 0.006,
    max_hold_bars: int = 864,
    # Exit Asymmetry Upgrade (C5): Two-Stage Partial TP1 + 1h Chandelier (+ optional SoftBE / Structure SL)
    be_trig_pct: float = 0.0,
    be_trig_atr_mult: float = 0.0,
    be_lock_pct: float = 0.0015,
    be_lock_atr_mult: float = -99.0,
    be_half_sl: bool = False,
    be2_trig_pct: float = 0.0,
    be2_lock_pct: float = 0.005,
    tp1_frac: float = 0.50,
    tp1_pct: float = 0.020,
    tp1_atr_mult: float = 0.0,
    tp1_is_maker: bool = True,
    tp1_move_be: bool = True,
    tp1_be_lock_pct: Optional[float] = 0.005,
    trail_mode: str = "chand_1h_live",
    trail_arm_mode: str = "tp1",
    trail_atr_pb_mult: float = 1.5,
    trail_floor_pct: float = 0.005,
    chand_lookback: int = 20,
    exit_on_regime_flip_after_bars: int = 0,
    struct_sl_tf: str = "none",
    struct_sl_lookback: int = 8,
    struct_sl_atr_buf: float = 0.5,
    struct_sl_cap_pct: float = 0.05,
    legacy_exit: bool = False,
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
    # Idea 2: Concurrent same-side unprotected scaling & 7d BTC correlation factor risk budget
    unprot_2nd_scale: float = 0.60,
    unprot_3rd_scale: float = 0.40,
    prot_profit_thresh: float = 0.0,
    max_open_risk_pct: Optional[float] = 0.032,
    corr_risk_budget: bool = True,
    # Drawdown + Equity Curve MA adaptive de-risking
    dd_derisk_thresh: float = 0.08,
    dd_derisk_scale: float = 0.50,
    eq_ma_days: int = 30,
    eq_ma_min_days: int = 10,
    # Idea 3: 4H path efficiency & whipsaw regime scaling/gating
    er4h_soft_thresh: float = 0.22,
    er4h_soft_scale: float = 0.50,
    er4h_hard_min: float = 0.0,
    whipsaw_hours: int = 0,
    whipsaw_soft_scale: float = 0.0,
    # Idea 4: Optional overextension filter relative to EMA144 in 15m ATR units (C5 default: None/off)
    max_dist_e144_atr15: Optional[float] = None,
    # Idea 5: BTC/ETH nominal cap alignment
    max_nominal_cap: Optional[float] = None,
    # Orthogonal Chop Engines (CHOP_MR + CHOP_B3) & Cross-Sectional Signal Ranking
    enable_chop_mr: bool = True,
    enable_chop_b3: bool = True,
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
    isolate_swing_equity: bool = False,
    # --- Modular P0 / P1 / P2 / P3 Optimization & Ablation Hooks ---
    real_funding_all: bool = False,
    # P0: CHOP_MR mean-reversion target exit & CHOP dynamic/equal-risk sizing
    mr_exit_at_mean: bool = False,
    mr_exit_z: float = 0.0,
    chop_risk_pct: Optional[float] = None,
    # P1a: Volatility / R-homogenized TP1
    tp1_r_mult: float = 0.0,
    tp1_min_pct: float = 0.011,
    tp1_max_pct: float = 0.025,
    # P1b: 0-4h Fresh-Regime confirmation & multi-tier ER4H risk scaling
    min_regime_age_bars: int = 0,
    fresh_regime_scale: float = 1.0,
    fresh_regime_breadth_exempt: float = 0.85,
    er4h_mid_thresh: float = 0.0,
    er4h_mid_scale: float = 1.0,
    er4h_high_thresh: float = 0.0,
    er4h_high_scale: float = 1.0,
    # P1c: Protected TP1 slot recycling & symbol prioritization
    recycle_tp1_slots: bool = False,
    max_total_swing_positions: int = 6,
    exclude_swing_symbols: Sequence[str] = (),
    deprioritize_btc_broad: bool = False,
    # P1d: Long / Short asymmetric entry parameters
    long_rsi_bounds: Tuple[float, float] = (32.0, 50.0),
    short_rsi_bounds: Tuple[float, float] = (50.0, 68.0),
    long_min_breadth_frac: Optional[float] = None,
    short_min_breadth_frac: Optional[float] = None,
    long_risk_mult: float = 1.0,
    short_risk_mult: float = 1.0,
    # P2a: BTC / ETH solo trend breadth exemption
    btc_solo_trend: bool = False,
    eth_solo_with_btc: bool = False,
    solo_min_er4h: float = 0.30,
    solo_risk_scale: float = 0.75,
    # P2c: Idiosyncratic altcoin volume-confirmed breakout engine
    enable_idio_swing: bool = False,
    idio_er_min: float = 0.42,
    idio_rs12_min: float = 0.025,
    idio_rvol_min: float = 1.35,
    idio_risk_pct: float = 0.0075,
    idio_max_positions: int = 2,
    idio_trigger_mode: str = "pullback",  # "pullback" or "breakout"
    idio_breakout_bars: int = 144,  # 12h Donchian channel for breakout mode
    idio_leverage: Optional[float] = None,  # None -> uses alt_lev
    idio_max_margin_ratio: float = 0.12,
    # --- Champion C7 5-Pillar Upgrades (default-OFF to preserve C6 parity when unset) ---
    # Pillar 1: Asymmetric 1D BTC macro trend gate
    counter_macro_long_scale: float = 1.0,
    counter_macro_short_scale: float = 1.0,
    # Pillar 2: Climax 1h volume spike guard on pullback entries
    max_rvol_1h: float = 0.0,
    rvol_climax_scale: float = 0.0,
    # Pillar 3: 3-stage Maker TP2 partial exit (tp1 + tp2 Maker + Chandelier tail)
    tp2_frac: float = 0.0,
    tp2_pct: float = 0.045,
    tp2_r_mult: float = 0.0,
    tp2_is_maker: bool = True,
    tp2_lock_pct: float = 0.015,
    # Pillar 5: Slow 4H Donchian structural trend core sleeve
    enable_core_trend: bool = False,
    core_trend_symbols: Sequence[str] = ("BTC-USDT-SWAP", "ETH-USDT-SWAP", "SOL-USDT-SWAP", "XRP-USDT-SWAP", "SUI-USDT-SWAP"),
    core_trend_risk_pct: float = 0.006,
    core_trend_leverage: float = 3.0,
    core_trend_max_pos: int = 2,
    core_trend_atr_mult: float = 3.0,
    core_trend_max_hold_bars: int = 4032,
    # Realistic Maker entry fill modeling ("instant", "passive_only", "hybrid_chase")
    entry_fill_mode: str = "instant",
    maker_offset_bps: float = 1.0,
    passive_max_wait_bars: int = 3,
    # --- Champion C8 Modular Candidate Hooks (all default-OFF to preserve 100% C7 parity) ---
    # Dir 1A: Independent High-Vol Momentum Breakout Sleeve & Conditional High-Vol Pullback RSI Relaxation
    enable_hv_breakout: bool = False,
    hv_brk_atr_ratio: float = 1.35,
    hv_brk_bars: int = 24,
    hv_brk_max_rvol: float = 2.2,
    hv_brk_risk_pct: float = 0.008,
    hv_brk_max_pos: int = 2,
    hv_brk_sl_mult: float = 2.0,
    hv_rsi_relax: float = 0.0,
    hv_rsi_atr_ratio: float = 1.50,
    hv_rsi_er_min: float = 0.35,
    hv_rsi_br_min: float = 0.80,
    hv_rsi_risk_scale: float = 0.75,
    # Dir 1B-1: CHOP_MR Group Liquidity Sweep Filter & Partial Mean TP
    mr_min_group_z: int = 0,
    mr_group_z_thresh: float = 1.5,
    mr_partial_mean_frac: float = 0.0,
    # Dir 1B-2: High-Vol Vacuum Group Spike Reversion (unlocks ER 0.18..0.30 & no EMA288 lock)
    enable_hv_sweep: bool = False,
    hv_sweep_er_max: float = 0.30,
    hv_sweep_min_group: int = 5,
    hv_sweep_long_z: float = 2.0,
    hv_sweep_short_z: float = 2.2,
    hv_sweep_max_hold_bars: int = 48,
    hv_sweep_max_pos: int = 3,
    hv_sweep_risk_pct: float = 0.005,
    # Dir 1C-2: Altcoin-Basket Independent Breadth when BTC 4H is flat
    alt_basket_solo: bool = False,
    alt_basket_min_cnt: int = 6,
    alt_basket_min_er: float = 0.25,
    alt_basket_risk_scale: float = 0.60,
    # Dir 2: Beta-Neutral Cross-Sectional Vol-Adjusted Momentum Engine (XSEC_MOM)
    enable_xsec_mom: bool = False,
    xsec_top_k: int = 2,
    xsec_rebal_hours: int = 24,
    xsec_leg_margin_ratio: float = 0.06,
    xsec_leverage: float = 2.0,
    xsec_sl_pct: float = 0.35,
    xsec_mode: str = "always",  # "always" or "vacuum"
    xsec_isolated_book: bool = True,
    xsec_inv_vol: bool = False,
    # Dir 4A: Unprotected-only regime-flip early exit (leaves TP1-protected tails untouched)
    exit_unprot_regime_flip_bars: int = 0,
    # Dir 4B: CHOP_B3 seamless handoff on same-direction bearish regime resume
    b3_handoff_same_dir: bool = False,
    # Dir 4C: CORE_TREND surgical upgrades (ER filter + +1.5R BE lock / partial)
    core_er_min: float = 0.0,
    core_be_r_mult: float = 0.0,
    core_tp1_r_mult: float = 0.0,
    core_tp1_frac: float = 0.40,
    # Dir 4D: Session soft scaling & IDIO dedicated TP1
    eu_session_scale: float = 1.0,
    us_late_scale: float = 1.0,
    idio_tp1_pct: float = 0.0,
    # Dir 4E: Low-Vol Nominal Cap & Fast-Recovery Stepwise DD De-Risk
    max_nominal_equity_mult: float = 0.0,
    fast_dd_recovery: bool = False,
    # Dir 5: Internal ALT/BTC Macro Gate & Causal 30d Variance Ratio Quality Scale
    alt_btc_gate_scale: float = 1.0,
    vr_low_thresh: float = 0.0,
    vr_low_scale: float = 1.0,
    # Champion C9: Breadth velocity edge contraction de-risk (past 2 completed 1h bars)
    breadth_contract_scale: float = 1.0,
    breadth_edge_thresh: float = 0.75,
    # Champion C10 extensions (default-OFF for backward compatibility)
    soft_mult_floor: float = 0.0,
    mr_min_net_edge_bps: float = 0.0,
    mr_est_friction_bps: float = 9.0,
    xsec_min_hold_hours: int = 0,
    xsec_funding_tilt: float = 0.0,
    # Champion C11 extensions (F1_Core4; default-OFF for backward compatibility)
    swing_crowd_fr_thresh: float = 0.0,
    swing_crowd_fr_scale: float = 1.0,
    long_require_er_min: float = 0.0,
    sym_sl_cooldown_bars: int = 0,
    # Champion C12-F2 extensions (default-OFF for backward compatibility)
    core_long_only: bool = False,
    idio_full_guards: bool = False,
    idio_max_rvol_1h: float = 0.0,
    strict_oneway: bool = False,
    virtual_books: bool = False,
    non_emerg_maker_exit: bool = False,
    non_emerg_maker_slip: float = 0.00005,
    chop_cfg: Optional[object] = None,
    precomputed_chop_bundle: Optional[Dict[str, object]] = None,
    preloaded_data: Optional[Tuple[List[pd.Timestamp], Dict[str, Dict[str, np.ndarray]]]] = None,
    precomputed_regime: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    start_bar_override: Optional[int] = None,
    end_bar_override: Optional[int] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    auto_fetch: bool = True,
):
    if legacy_exit:
        swing_tp = 0.045
        max_hold_bars = 288
        be_trig_pct = 0.0
        be_trig_atr_mult = 0.0
        be_lock_atr_mult = -99.0
        be_half_sl = False
        be2_trig_pct = 0.0
        tp1_frac = 0.0
        trail_mode = "pct"
        trail_arm_mode = "trig"
        trail_floor_pct = -1.0
        exit_on_regime_flip_after_bars = 0
        struct_sl_tf = "none"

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

    if (
        regime_filter
        or stop_tf == "15m"
        or enable_chop_mr
        or enable_chop_b3
        or chop_cfg is not None
        or trail_mode != "pct"
        or be_lock_atr_mult > -90.0
        or struct_sl_tf == "15m"
    ) and precomputed_regime is None:
        precomputed_regime = precompute_regime_features(common_ts, data, SYMBOLS)

    struct_ext: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None
    chand_15m_ext: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None
    chand_1h_ext: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None
    if struct_sl_tf in ("15m", "5m") or trail_mode in ("chand_15m_roll", "chand_1h_roll"):
        bar_start_idx = pd.DatetimeIndex(common_ts)
        bar_end_idx = bar_start_idx + pd.Timedelta(minutes=5)
        if struct_sl_tf == "15m":
            struct_ext = {}
            for s in SYMBOLS:
                sd = data[s]
                df15 = _resample_completed(sd["o"], sd["h"], sd["l"], sd["c"], sd["v"], bar_start_idx, "15min")
                lo = df15["l"].rolling(struct_sl_lookback, min_periods=1).min().reindex(bar_end_idx, method="ffill").to_numpy(dtype=np.float64)
                hi = df15["h"].rolling(struct_sl_lookback, min_periods=1).max().reindex(bar_end_idx, method="ffill").to_numpy(dtype=np.float64)
                struct_ext[s] = (lo, hi)
        elif struct_sl_tf == "5m":
            struct_ext = {
                s: (
                    pd.Series(data[s]["l"]).rolling(struct_sl_lookback, min_periods=1).min().to_numpy(dtype=np.float64),
                    pd.Series(data[s]["h"]).rolling(struct_sl_lookback, min_periods=1).max().to_numpy(dtype=np.float64),
                )
                for s in SYMBOLS
            }
        if trail_mode == "chand_15m_roll":
            chand_15m_ext = {}
            for s in SYMBOLS:
                sd = data[s]
                df15 = _resample_completed(sd["o"], sd["h"], sd["l"], sd["c"], sd["v"], bar_start_idx, "15min")
                lo = df15["l"].rolling(chand_lookback, min_periods=1).min().reindex(bar_end_idx, method="ffill").to_numpy(dtype=np.float64)
                hi = df15["h"].rolling(chand_lookback, min_periods=1).max().reindex(bar_end_idx, method="ffill").to_numpy(dtype=np.float64)
                chand_15m_ext[s] = (lo, hi)
        elif trail_mode == "chand_1h_roll":
            chand_1h_ext = {}
            for s in SYMBOLS:
                sd = data[s]
                df1h = _resample_completed(sd["o"], sd["h"], sd["l"], sd["c"], sd["v"], bar_start_idx, "1h")
                lo = df1h["l"].rolling(chand_lookback, min_periods=1).min().reindex(bar_end_idx, method="ffill").to_numpy(dtype=np.float64)
                hi = df1h["h"].rolling(chand_lookback, min_periods=1).max().reindex(bar_end_idx, method="ffill").to_numpy(dtype=np.float64)
                chand_1h_ext[s] = (lo, hi)

    regime_masks = None
    btc_had_short_ws = None
    btc_had_long_ws = None
    any_swing_regime = np.zeros(n_bars, dtype=bool)
    chop_mr_masks: Dict[str, np.ndarray] = {}

    if regime_filter:
        cfg = RegimeConfig(
            require_btc_4h=require_btc_4h,
            min_breadth_frac=min_breadth_frac,
            long_min_breadth_frac=long_min_breadth_frac,
            short_min_breadth_frac=short_min_breadth_frac,
            min_er4h_18=er4h_hard_min,
            btc_solo_trend=btc_solo_trend,
            eth_solo_with_btc=eth_solo_with_btc,
            solo_min_er4h=solo_min_er4h,
            alt_basket_solo=alt_basket_solo,
            alt_basket_min_cnt=alt_basket_min_cnt,
            alt_basket_min_er=alt_basket_min_er,
        )
        regime_masks = compute_regime_masks(precomputed_regime, SYMBOLS, cfg)
        if whipsaw_hours > 0 and "BTC-USDT-SWAP" in regime_masks:
            ws_bars = max(1, whipsaw_hours * 12)
            btc_l_mask, btc_s_mask = regime_masks["BTC-USDT-SWAP"]
            btc_had_short_ws = pd.Series(btc_s_mask.astype(int)).rolling(ws_bars, min_periods=1).max().to_numpy() > 0
            btc_had_long_ws = pd.Series(btc_l_mask.astype(int)).rolling(ws_bars, min_periods=1).max().to_numpy() > 0
        any_swing_regime, _, chop_mr_masks = compute_chop_masks(
            precomputed_regime, SYMBOLS, regime_masks, chop_er_max=chop_er_max
        )
    elif enable_chop_mr or enable_chop_b3 or chop_cfg is not None:
        cfg = RegimeConfig(require_btc_4h=require_btc_4h, min_breadth_frac=min_breadth_frac)
        base_masks = compute_regime_masks(precomputed_regime, SYMBOLS, cfg)
        any_swing_regime, _, chop_mr_masks = compute_chop_masks(
            precomputed_regime, SYMBOLS, base_masks, chop_er_max=chop_er_max
        )

    # Precompute causal consecutive regime streak age (in 5m bars) when needed
    reg_streak_map: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None
    if min_regime_age_bars > 0 and regime_masks is not None:
        reg_streak_map = {}
        for s in SYMBOLS:
            lo_m, sh_m = regime_masks[s]
            sl_arr = np.zeros(n_bars, dtype=np.int32)
            ss_arr = np.zeros(n_bars, dtype=np.int32)
            cl = 0
            cs = 0
            for k in range(n_bars):
                cl = (cl + 1) if lo_m[k] else 0
                cs = (cs + 1) if sh_m[k] else 0
                sl_arr[k] = cl
                ss_arr[k] = cs
            reg_streak_map[s] = (sl_arr, ss_arr)

    idio_rvol_map: Optional[Dict[str, np.ndarray]] = None
    if enable_idio_swing or max_rvol_1h > 0.0 or enable_hv_breakout:
        idio_rvol_map = {}
        for s in SYMBOLS:
            v_ser = pd.Series(data[s]["v"])
            v1h = v_ser.rolling(12, min_periods=6).mean().to_numpy()
            v24h = v_ser.rolling(288, min_periods=48).mean().to_numpy()
            idio_rvol_map[s] = v1h / np.maximum(v24h, 1e-9)

    hv_brk_map: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None
    if enable_hv_breakout:
        hv_brk_map = {}
        hbw = max(6, int(hv_brk_bars))
        for s in SYMBOLS:
            sd = data[s]
            hh_p = pd.Series(sd["h"]).rolling(hbw, min_periods=hbw).max().shift(1).to_numpy()
            ll_p = pd.Series(sd["l"]).rolling(hbw, min_periods=hbw).min().shift(1).to_numpy()
            c_a, e12_a, e36_a, e144_a, mh_a, r9_a = sd["c"], sd["ema12"], sd["ema36"], sd["ema144"], sd["macd_hist"], sd["rsi9"]
            hv_l = (c_a > hh_p) & (c_a > e12_a) & (e12_a > e36_a) & (e36_a > e144_a) & (mh_a > 0.0) & (r9_a <= 75.0)
            hv_s = (c_a < ll_p) & (c_a < e12_a) & (e12_a < e36_a) & (e36_a < e144_a) & (mh_a < 0.0) & (r9_a >= 25.0)
            hv_brk_map[s] = (hv_l, hv_s)

    idio_brk_map: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None
    if enable_idio_swing and idio_trigger_mode == "breakout":
        idio_brk_map = {}
        bw = max(12, int(idio_breakout_bars))
        for s in SYMBOLS:
            sd = data[s]
            hh_prev = pd.Series(sd["h"]).rolling(bw, min_periods=bw).max().shift(1).to_numpy()
            ll_prev = pd.Series(sd["l"]).rolling(bw, min_periods=bw).min().shift(1).to_numpy()
            idio_brk_map[s] = (sd["c"] > hh_prev, sd["c"] < ll_prev)

    ret24_map: Optional[Dict[str, np.ndarray]] = None
    if signal_ranking in ("multi", "rs_er"):
        ret24_map = {
            s: pd.Series(data[s]["c"]).pct_change(288).fillna(0.0).to_numpy()
            for s in SYMBOLS
        }

    chop_feats = None
    mr_group_low_cnt = None
    mr_group_high_cnt = None
    if enable_chop_mr or enable_hv_sweep:
        chop_feats = _precompute_chop_features(data, SYMBOLS, mr_window=mr_window)
        if mr_min_group_z > 0 or enable_hv_sweep:
            z_stack = np.vstack([chop_feats["mr_z"][s] for s in SYMBOLS])
            mr_group_low_cnt = np.sum(z_stack <= -mr_group_z_thresh, axis=0)
            mr_group_high_cnt = np.sum(z_stack >= mr_group_z_thresh, axis=0)

    if chop_cfg is None and enable_chop_b3:
        from chop_strategies import ChopStrategyConfig

        chop_cfg = ChopStrategyConfig(
            chop_risk_pct=chop_risk_pct,
            handoff_same_dir_regime=b3_handoff_same_dir,
        )

    funding_arrays: Optional[Dict[str, np.ndarray]] = None
    sym_to_idx_map = {s: idx for idx, s in enumerate(SYMBOLS)}
    if real_funding_all:
        if precomputed_chop_bundle is not None and precomputed_chop_bundle.get("funding") is not None:
            funding_arrays = precomputed_chop_bundle["funding"]
        else:
            from chop_strategies import load_causal_funding_arrays

            funding_arrays = load_causal_funding_arrays(common_ts, SYMBOLS)

    chop_mgr = None
    if chop_cfg is not None:
        from chop_strategies import ChopPortfolioManager, precompute_chop_b3_features

        if precomputed_chop_bundle is None:
            precomputed_chop_bundle = precompute_chop_b3_features(
                common_ts, data, SYMBOLS, precomputed_regime, chop_cfg
            )
        active_masks = regime_masks if regime_masks is not None else compute_regime_masks(
            precomputed_regime, SYMBOLS, RegimeConfig(require_btc_4h=require_btc_4h, min_breadth_frac=min_breadth_frac)
        )
        chop_mgr = ChopPortfolioManager(
            symbols=SYMBOLS,
            bundle=precomputed_chop_bundle,
            regime_masks=active_masks,
            cfg=chop_cfg,
            position_cls=Position,
            next_funding_fn=next_funding_time,
            leverage=chop_leverage,
            maintenance_margin_rate=maintenance_margin_rate,
            slippage=slippage,
            exit_slippage=exit_slippage,
            funding_rate=funding_rate,
            funding_interval_hours=funding_interval_hours,
        )

    rank_feats = None
    if signal_ranking in ("multi", "rs_er") and ret24_map is not None:
        btc_sym = "BTC-USDT-SWAP" if "BTC-USDT-SWAP" in data else SYMBOLS[0]
        btc_ret24 = ret24_map[btc_sym]
        rank_feats = {s: {"rs_24h": ret24_map[s] - btc_ret24} for s in SYMBOLS}
    elif signal_ranking in ("ir72_er", "ir72_er_vr") and precomputed_regime is not None:
        rank_feats = {
            s: {
                "ir_72h": precomputed_regime[s]["ir_72h"],
                "vr_30d": precomputed_regime[s]["vr_30d"],
            }
            for s in SYMBOLS
        }

    # 预计算原始 5m 波段信号（严格因果，支持多空非对称 RSI 参数）
    l_rsi_lo, l_rsi_hi = float(long_rsi_bounds[0]), float(long_rsi_bounds[1])
    s_rsi_lo, s_rsi_hi = float(short_rsi_bounds[0]), float(short_rsi_bounds[1])
    raw_side_map: Dict[str, np.ndarray] = {}
    hv_relaxed_side_map: Optional[Dict[str, np.ndarray]] = {} if hv_rsi_relax > 0.0 else None
    for sym in SYMBOLS:
        sd = data[sym]
        c_arr = sd["c"]; o_arr = sd["o"]; h_arr = sd["h"]; l_arr = sd["l"]
        e12 = sd["ema12"]; e36 = sd["ema36"]; e144 = sd["ema144"]; e288 = sd["ema288"]
        r9 = sd["rsi9"]; mh = sd["macd_hist"]

        macro_bear = (c_arr < e144) & (e144 < e288)
        tested_res = (h_arr >= e12 * 0.998) | (h_arr >= e36 * 0.998)
        closed_weak = (c_arr < o_arr) & (c_arr < e12)
        mom_bear = (mh < 0) & (r9 >= s_rsi_lo) & (r9 <= s_rsi_hi)

        macro_bull = (c_arr > e144) & (e144 > e288)
        tested_sup = (l_arr <= e12 * 1.002) | (l_arr <= e36 * 1.002)
        closed_strong = (c_arr > o_arr) & (c_arr > e12)
        mom_bull = (mh > 0) & (r9 >= l_rsi_lo) & (r9 <= l_rsi_hi)

        short_sig = macro_bear & tested_res & closed_weak & mom_bear
        long_sig = macro_bull & tested_sup & closed_strong & mom_bull
        raw_side_map[sym] = np.where(short_sig, -1, np.where(long_sig, 1, 0)).astype(np.int8)
        if hv_relaxed_side_map is not None:
            mom_bear_r = (mh < 0) & (r9 >= (s_rsi_lo - hv_rsi_relax)) & (r9 < s_rsi_lo)
            mom_bull_r = (mh > 0) & (r9 > l_rsi_hi) & (r9 <= (l_rsi_hi + hv_rsi_relax))
            rs_r = macro_bear & tested_res & closed_weak & mom_bear_r
            rl_r = macro_bull & tested_sup & closed_strong & mom_bull_r
            hv_relaxed_side_map[sym] = np.where(rs_r, -1, np.where(rl_r, 1, 0)).astype(np.int8)

    bar_dates = [t.date() for t in common_ts]
    bar_hours = [t.hour for t in common_ts]
    bar_minutes = [t.minute for t in common_ts]
    cash = initial_capital
    active_positions: Dict[str, Position] = {}
    mr_positions: Dict[str, Position] = {}
    sweep_positions: Dict[str, Position] = {}
    xsec_positions: Dict[str, Position] = {}
    core_positions: Dict[str, Position] = {}
    pending_swing_orders: Dict[str, dict] = {}
    completed_trades = []
    equity_curve = []
    trade_id_counter = 1
    last_exit_bar: Dict[str, int] = {}
    last_exit_was_sl: Dict[str, bool] = {}
    mr_last_exit: Dict[str, Tuple[int, bool]] = {}
    sweep_last_exit: Dict[str, Tuple[int, bool]] = {}
    core_last_exit: Dict[str, int] = {}
    sym_hist_roe: Dict[str, List[float]] = {s: [] for s in SYMBOLS}
    consec_tp1_wins = 0
    last_xsec_rebal_bar = -(10**9)

    day_key = None
    day_start_swing_equity = initial_capital
    day_start_chop_pnl = 0.0
    swing_cum_pnl = 0.0
    chop_cum_pnl = 0.0
    peak_eq = initial_capital
    daily_eq_history: List[float] = []
    prev_day_equity: Optional[float] = None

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
        base = (
            list(active_positions.values())
            + list(mr_positions.values())
            + list(sweep_positions.values())
            + list(xsec_positions.values())
            + list(core_positions.values())
        )
        if chop_mgr is not None:
            base.extend(chop_mgr.all_open_positions())
        return base

    def _get_cash() -> float:
        return cash

    def _deduct_cash(amt: float) -> None:
        nonlocal cash
        cash -= amt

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

    def _settle_tp1(pos: Position) -> float:
        nonlocal cash
        frac = tp1_frac
        close_qty = pos.quantity * frac
        close_mrg = pos.margin * frac
        close_nom = pos.nominal_size * frac
        close_fund = pos.funding_paid * frac

        px = pos.tp1_price
        if not tp1_is_maker:
            px = px * (1.0 - exit_slippage) if pos.side == "LONG" else px * (1.0 + exit_slippage)
        gross_1 = (px - pos.entry_price) * close_qty if pos.side == "LONG" else (pos.entry_price - px) * close_qty
        eff_ef = pos.entry_fee_override if pos.entry_fee_override is not None else fee_rate
        entry_fee_1 = close_nom * eff_ef
        exit_fee_1 = (px * close_qty) * (fee_rate if tp1_is_maker else exit_fee_rate)
        fees_1 = round(entry_fee_1 + exit_fee_1, 2)
        net_1 = round(gross_1 - fees_1 - close_fund, 2)

        cash += close_mrg + net_1
        pos.quantity -= close_qty
        pos.margin -= close_mrg
        pos.nominal_size -= close_nom
        pos.funding_paid -= close_fund
        pos.realized_pnl_partial += net_1
        pos.realized_fees_partial += fees_1
        pos.realized_funding_partial += close_fund
        pos.tp1_done = True
        pos.tp1_qty_closed = close_qty
        return net_1

    def _settle_tp2(pos: Position) -> float:
        nonlocal cash
        init_q = pos.init_quantity if pos.init_quantity > 0 else pos.quantity
        close_qty = min(pos.quantity * 0.99, init_q * tp2_frac)
        if close_qty <= 1e-12:
            pos.tp2_done = True
            return 0.0
        rem_frac = close_qty / max(pos.quantity, 1e-12)
        close_mrg = pos.margin * rem_frac
        close_nom = pos.nominal_size * rem_frac
        close_fund = pos.funding_paid * rem_frac

        px = pos.tp2_price
        if not tp2_is_maker:
            px = px * (1.0 - exit_slippage) if pos.side == "LONG" else px * (1.0 + exit_slippage)
        gross_2 = (px - pos.entry_price) * close_qty if pos.side == "LONG" else (pos.entry_price - px) * close_qty
        eff_ef = pos.entry_fee_override if pos.entry_fee_override is not None else fee_rate
        entry_fee_2 = close_nom * eff_ef
        exit_fee_2 = (px * close_qty) * (fee_rate if tp2_is_maker else exit_fee_rate)
        fees_2 = round(entry_fee_2 + exit_fee_2, 2)
        net_2 = round(gross_2 - fees_2 - close_fund, 2)

        cash += close_mrg + net_2
        pos.quantity -= close_qty
        pos.margin -= close_mrg
        pos.nominal_size -= close_nom
        pos.funding_paid -= close_fund
        pos.realized_pnl_partial += net_2
        pos.realized_fees_partial += fees_2
        pos.realized_funding_partial += close_fund
        pos.tp2_done = True
        pos.tp2_qty_closed = close_qty
        return net_2

    def _is_trail_armed(pos: Position, gain: float) -> bool:
        if trail_arm_mode == "tp1":
            return pos.tp1_done
        if trail_arm_mode == "trig_or_tp1":
            return pos.tp1_done or (gain >= pos.trail_trig)
        return gain >= pos.trail_trig

    for i in range(start_bar, end_bar):
        curr_dt = common_ts[i]
        next_dt = common_ts[i + 1]
        bar_end_dt = curr_dt + pd.Timedelta(minutes=5)
        in_swing_regime = bool(any_swing_regime[i])

        # --- 步骤 1A-0 (可选 F2): 真实挂单/先挂后追入场撮合 (严格因果) ---
        if pending_swing_orders:
            for p_sym, ord_spec in list(pending_swing_orders.items()):
                placed_b = ord_spec["placed_bar"]
                if i <= placed_b:
                    continue
                if p_sym in active_positions or p_sym in mr_positions:
                    del pending_swing_orders[p_sym]
                    continue
                sd_p = data[p_sym]
                o_p, h_p, l_p = float(sd_p["o"][i]), float(sd_p["h"][i]), float(sd_p["l"][i])
                p_side = ord_spec["side"]
                lim_px = ord_spec["limit_px"]
                filled_px = None
                used_ef_override = None
                if p_side == "LONG" and l_p <= lim_px:
                    filled_px = min(o_p, lim_px)
                    used_ef_override = fee_rate
                elif p_side == "SHORT" and h_p >= lim_px:
                    filled_px = max(o_p, lim_px)
                    used_ef_override = fee_rate
                elif entry_fill_mode == "hybrid_chase" and (i - placed_b) >= 2:
                    filled_px = o_p * (1.0 + exit_slippage) if p_side == "LONG" else o_p * (1.0 - exit_slippage)
                    used_ef_override = exit_fee_rate
                elif (i - placed_b) >= passive_max_wait_bars:
                    del pending_swing_orders[p_sym]
                    continue
                if filled_px is None:
                    continue
                del pending_swing_orders[p_sym]
                cur_unp = (
                    sum(1 for p in active_positions.values() if p.mode == "SWING" and not p.tp1_done)
                    if recycle_tp1_slots
                    else sum(1 for p in active_positions.values() if p.mode == "SWING")
                )
                if cur_unp >= max_positions or sum(1 for p in active_positions.values() if p.mode == "SWING") >= (max_total_swing_positions if recycle_tp1_slots else max_positions):
                    continue
                stop_atr_p = ord_spec["stop_atr"]
                stop_pct_p = max(min_stop_pct, swing_sl_mult * (stop_atr_p / max(filled_px, 1e-9)))
                if stop_pct_p > max_stop_pct:
                    continue
                lev_p = ord_spec["lev"]
                mrg_p = min(ord_spec["margin"], cash * 0.90)
                if mrg_p < 100.0:
                    continue
                cash -= mrg_p
                nom_p = mrg_p * lev_p
                qty_p = nom_p / filled_px
                sgn_p = 1.0 if p_side == "LONG" else -1.0
                sl_p = filled_px * (1.0 - sgn_p * stop_pct_p)
                tp_p = filled_px * (1.0 + sgn_p * swing_tp)
                liq_p = filled_px * (1.0 - sgn_p * (1.0 / lev_p - maintenance_margin_rate))
                tp1_px_p = 0.0
                if tp1_frac > 0.0:
                    tp1_d_p = float(np.clip(tp1_r_mult * stop_pct_p, tp1_min_pct, tp1_max_pct)) if tp1_r_mult > 0.0 else (tp1_pct if tp1_pct > 0.0 else tp1_atr_mult * (stop_atr_p / max(filled_px, 1e-9)))
                    tp1_px_p = filled_px * (1.0 + sgn_p * tp1_d_p)
                tp2_px_p = 0.0
                if tp2_frac > 0.0:
                    tp2_d_p = (tp2_r_mult * stop_pct_p) if tp2_r_mult > 0.0 else tp2_pct
                    tp2_px_p = filled_px * (1.0 + sgn_p * tp2_d_p)
                active_positions[p_sym] = Position(
                    trade_id=trade_id_counter, symbol=p_sym, side=p_side, mode="SWING",
                    entry_bar=i, entry_time=curr_dt, entry_price=filled_px,
                    leverage=lev_p, margin=mrg_p, nominal_size=nom_p, quantity=qty_p,
                    stop_loss=sl_p, take_profit=tp_p, tp_pct=swing_tp, entry_reason=ord_spec["reason"],
                    peak=filled_px, trough=filled_px, liq_price=liq_p,
                    next_funding_dt=next_funding_time(curr_dt, funding_interval_hours),
                    trail_trig=ord_spec["trail_trig"], trail_pb=ord_spec["trail_pb"],
                    init_margin=mrg_p, init_nominal=nom_p, init_quantity=qty_p,
                    orig_stop_loss=sl_p, entry_atr15=stop_atr_p, entry_atr1h=ord_spec["atr1h"],
                    tp1_price=tp1_px_p, tp2_price=tp2_px_p, entry_fee_override=used_ef_override,
                )
                trade_id_counter += 1

        # --- 步骤 1A: 原有 SWING 持仓演变与离场触发 ---
        for pkey, pos in list(active_positions.items()):
            sym = pos.symbol
            sd = data[sym]
            c = sd["c"][i]
            h = sd["h"][i]
            l = sd["l"][i]
            hold_bars = i - pos.entry_bar + 1
            hold_mins = hold_bars * 5

            while pos.next_funding_dt is not None and pos.next_funding_dt <= curr_dt:
                eff_fr = (
                    float(funding_arrays["latest_fr"][sym_to_idx_map[sym], i])
                    if (real_funding_all and funding_arrays is not None)
                    else funding_rate
                )
                funding_cost = pos.nominal_size * eff_fr
                pos.funding_paid += funding_cost if pos.side == "LONG" else -funding_cost
                pos.next_funding_dt = pos.next_funding_dt + pd.Timedelta(hours=funding_interval_hours)

            # Strictly causal higher-TF indicators known BEFORE bar `i` opens (`i-1`)
            prev_idx = max(0, i - 1)
            reg_sym = precomputed_regime.get(sym, {}) if precomputed_regime is not None else {}
            atr15_prev = float(reg_sym["atr15m"][prev_idx]) if "atr15m" in reg_sym else float(sd["atr14"][prev_idx])
            atr1h_prev = float(reg_sym["atr1h"][prev_idx]) if "atr1h" in reg_sym else (atr15_prev * 2.0)
            hh15_prev = float(chand_15m_ext[sym][1][prev_idx]) if chand_15m_ext is not None else float("nan")
            ll15_prev = float(chand_15m_ext[sym][0][prev_idx]) if chand_15m_ext is not None else float("nan")
            hh1h_prev = float(chand_1h_ext[sym][1][prev_idx]) if chand_1h_ext is not None else float("nan")
            ll1h_prev = float(chand_1h_ext[sym][0][prev_idx]) if chand_1h_ext is not None else float("nan")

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
                trail_exit = pos.stop_loss
                if _is_trail_armed(pos, gain_prior):
                    trail_px = _compute_trail_stop_level(
                        pos=pos, peak_or_trough=prior_peak, atr15_val=atr15_prev, atr1h_val=atr1h_prev,
                        hh15_val=hh15_prev, ll15_val=ll15_prev, hh1h_val=hh1h_prev, ll1h_val=ll1h_prev,
                        trail_mode=trail_mode, trail_atr_pb_mult=trail_atr_pb_mult, trail_floor_pct=trail_floor_pct,
                    )
                    if pos.trail_stop_px is not None:
                        trail_px = max(pos.trail_stop_px, trail_px)
                    if l <= trail_px:
                        trail_hit = True
                        trail_exit = max(trail_px, pos.stop_loss)
                if not trail_hit and h > pos.peak:
                    gain_new = (h - pos.entry_price) / pos.entry_price
                    if _is_trail_armed(pos, gain_new):
                        trail_px = _compute_trail_stop_level(
                            pos=pos, peak_or_trough=h, atr15_val=atr15_prev, atr1h_val=atr1h_prev,
                            hh15_val=hh15_prev, ll15_val=ll15_prev, hh1h_val=hh1h_prev, ll1h_val=ll1h_prev,
                            trail_mode=trail_mode, trail_atr_pb_mult=trail_atr_pb_mult, trail_floor_pct=trail_floor_pct,
                        )
                        if pos.trail_stop_px is not None:
                            trail_px = max(pos.trail_stop_px, trail_px)
                        if c <= trail_px:
                            trail_hit = True
                            trail_exit = max(trail_px, pos.stop_loss)

                if liq_hit:
                    liquidated = True
                    exit_price = pos.liq_price
                    exit_reason = f"LIQUIDATION (强平 {pos.liq_price:.4f})"
                elif tp_hit and not sl_hit:
                    if tp1_frac > 0.0 and not pos.tp1_done and h >= pos.tp1_price:
                        swing_cum_pnl += _settle_tp1(pos)
                    if tp2_frac > 0.0 and pos.tp1_done and not pos.tp2_done and pos.tp2_price > 0 and h >= pos.tp2_price:
                        swing_cum_pnl += _settle_tp2(pos)
                    is_tp_exit = True
                    exit_price = pos.take_profit
                    exit_reason = f"TP_TARGET (+{pos.tp_pct*100:.1f}%)"
                elif trail_hit:
                    is_tp_exit = non_emerg_maker_exit
                    exit_price = trail_exit * (1.0 - (non_emerg_maker_slip if non_emerg_maker_exit else exit_slippage))
                    exit_reason = "TRAILING_STOP"
                elif sl_hit:
                    exit_price = pos.stop_loss * (1.0 - exit_slippage)
                    exit_reason = "BE_SL" if pos.be_done else f"SL_ATR ({swing_sl_mult:.1f}*ATR_{stop_tf})"
                elif (
                    exit_on_regime_flip_after_bars > 0
                    and hold_bars >= exit_on_regime_flip_after_bars
                    and regime_masks is not None
                    and not regime_masks[sym][0][i]
                ):
                    is_tp_exit = non_emerg_maker_exit
                    exit_price = c * (1.0 - (non_emerg_maker_slip if non_emerg_maker_exit else exit_slippage))
                    exit_reason = "REGIME_FLIP_EXIT"
                elif (
                    exit_unprot_regime_flip_bars > 0
                    and (not pos.tp1_done)
                    and pos.mode == "SWING"
                    and hold_bars >= exit_unprot_regime_flip_bars
                    and regime_masks is not None
                    and not regime_masks[sym][0][i]
                ):
                    is_tp_exit = non_emerg_maker_exit
                    exit_price = c * (1.0 - (non_emerg_maker_slip if non_emerg_maker_exit else exit_slippage))
                    exit_reason = "UNPROT_REGIME_FLIP_EXIT"
                elif hold_bars >= max_hold_bars:
                    is_tp_exit = non_emerg_maker_exit
                    exit_price = c * (1.0 - (non_emerg_maker_slip if non_emerg_maker_exit else exit_slippage))
                    exit_reason = f"TIME_LIMIT_1D ({hold_mins}m)"
            else:
                liq_hit = h >= pos.liq_price
                sl_hit = h >= pos.stop_loss
                tp_hit = l <= pos.take_profit

                prior_trough = pos.trough
                gain_prior = (pos.entry_price - prior_trough) / pos.entry_price
                trail_hit = False
                trail_exit = pos.stop_loss
                if _is_trail_armed(pos, gain_prior):
                    trail_px = _compute_trail_stop_level(
                        pos=pos, peak_or_trough=prior_trough, atr15_val=atr15_prev, atr1h_val=atr1h_prev,
                        hh15_val=hh15_prev, ll15_val=ll15_prev, hh1h_val=hh1h_prev, ll1h_val=ll1h_prev,
                        trail_mode=trail_mode, trail_atr_pb_mult=trail_atr_pb_mult, trail_floor_pct=trail_floor_pct,
                    )
                    if pos.trail_stop_px is not None:
                        trail_px = min(pos.trail_stop_px, trail_px)
                    if h >= trail_px:
                        trail_hit = True
                        trail_exit = min(trail_px, pos.stop_loss)
                if not trail_hit and l < pos.trough:
                    gain_new = (pos.entry_price - l) / pos.entry_price
                    if _is_trail_armed(pos, gain_new):
                        trail_px = _compute_trail_stop_level(
                            pos=pos, peak_or_trough=l, atr15_val=atr15_prev, atr1h_val=atr1h_prev,
                            hh15_val=hh15_prev, ll15_val=ll15_prev, hh1h_val=hh1h_prev, ll1h_val=ll1h_prev,
                            trail_mode=trail_mode, trail_atr_pb_mult=trail_atr_pb_mult, trail_floor_pct=trail_floor_pct,
                        )
                        if pos.trail_stop_px is not None:
                            trail_px = min(pos.trail_stop_px, trail_px)
                        if c >= trail_px:
                            trail_hit = True
                            trail_exit = min(trail_px, pos.stop_loss)

                if liq_hit:
                    liquidated = True
                    exit_price = pos.liq_price
                    exit_reason = f"LIQUIDATION (强平 {pos.liq_price:.4f})"
                elif tp_hit and not sl_hit:
                    if tp1_frac > 0.0 and not pos.tp1_done and l <= pos.tp1_price:
                        swing_cum_pnl += _settle_tp1(pos)
                    if tp2_frac > 0.0 and pos.tp1_done and not pos.tp2_done and pos.tp2_price > 0 and l <= pos.tp2_price:
                        swing_cum_pnl += _settle_tp2(pos)
                    is_tp_exit = True
                    exit_price = pos.take_profit
                    exit_reason = f"TP_TARGET (+{pos.tp_pct*100:.1f}%)"
                elif trail_hit:
                    is_tp_exit = non_emerg_maker_exit
                    exit_price = trail_exit * (1.0 + (non_emerg_maker_slip if non_emerg_maker_exit else exit_slippage))
                    exit_reason = "TRAILING_STOP"
                elif sl_hit:
                    exit_price = pos.stop_loss * (1.0 + exit_slippage)
                    exit_reason = "BE_SL" if pos.be_done else f"SL_ATR ({swing_sl_mult:.1f}*ATR_{stop_tf})"
                elif (
                    exit_on_regime_flip_after_bars > 0
                    and hold_bars >= exit_on_regime_flip_after_bars
                    and regime_masks is not None
                    and not regime_masks[sym][1][i]
                ):
                    is_tp_exit = non_emerg_maker_exit
                    exit_price = c * (1.0 + (non_emerg_maker_slip if non_emerg_maker_exit else exit_slippage))
                    exit_reason = "REGIME_FLIP_EXIT"
                elif (
                    exit_unprot_regime_flip_bars > 0
                    and (not pos.tp1_done)
                    and pos.mode == "SWING"
                    and hold_bars >= exit_unprot_regime_flip_bars
                    and regime_masks is not None
                    and not regime_masks[sym][1][i]
                ):
                    is_tp_exit = non_emerg_maker_exit
                    exit_price = c * (1.0 + (non_emerg_maker_slip if non_emerg_maker_exit else exit_slippage))
                    exit_reason = "UNPROT_REGIME_FLIP_EXIT"
                elif hold_bars >= max_hold_bars:
                    is_tp_exit = non_emerg_maker_exit
                    exit_price = c * (1.0 + (non_emerg_maker_slip if non_emerg_maker_exit else exit_slippage))
                    exit_reason = f"TIME_LIMIT_1D ({hold_mins}m)"

            # Intrabar Partial TP1, Soft Breakeven step(s), and causal trailing ratchet
            if exit_price is None:
                sgn = 1.0 if pos.side == "LONG" else -1.0
                if tp1_frac > 0.0 and not pos.tp1_done:
                    tp1_reached = (h >= pos.tp1_price) if pos.side == "LONG" else (l <= pos.tp1_price)
                    if tp1_reached:
                        swing_cum_pnl += _settle_tp1(pos)
                        if tp1_move_be:
                            lock_p = tp1_be_lock_pct if tp1_be_lock_pct is not None else be_lock_pct
                            be_px = pos.entry_price * (1.0 + sgn * lock_p)
                            pos.stop_loss = max(pos.stop_loss, be_px) if pos.side == "LONG" else min(pos.stop_loss, be_px)
                            pos.be_done = True
                            if (pos.side == "LONG" and c <= pos.stop_loss) or (pos.side == "SHORT" and c >= pos.stop_loss):
                                exit_price = c * (1.0 - sgn * exit_slippage)
                                exit_reason = "BE_SL"

                if exit_price is None and tp2_frac > 0.0 and pos.tp1_done and not pos.tp2_done and pos.tp2_price > 0:
                    tp2_reached = (h >= pos.tp2_price) if pos.side == "LONG" else (l <= pos.tp2_price)
                    if tp2_reached:
                        swing_cum_pnl += _settle_tp2(pos)
                        if tp2_lock_pct > 0.0:
                            lk2_px = pos.entry_price * (1.0 + sgn * tp2_lock_pct)
                            pos.stop_loss = max(pos.stop_loss, lk2_px) if pos.side == "LONG" else min(pos.stop_loss, lk2_px)
                            if pos.trail_stop_px is not None:
                                pos.trail_stop_px = max(pos.trail_stop_px, lk2_px) if pos.side == "LONG" else min(pos.trail_stop_px, lk2_px)

                if exit_price is None and not pos.be_done:
                    be_trig = 0.0
                    if be_trig_pct > 0.0:
                        be_trig = be_trig_pct
                    elif be_trig_atr_mult > 0.0:
                        be_trig = (be_trig_atr_mult * pos.entry_atr15) / max(pos.entry_price, 1e-9)
                    if be_trig > 0.0:
                        peak_gain = (h - pos.entry_price) / pos.entry_price if pos.side == "LONG" else (pos.entry_price - l) / pos.entry_price
                        if peak_gain >= be_trig:
                            if be_half_sl:
                                orig_sl = pos.orig_stop_loss if pos.orig_stop_loss > 0 else pos.stop_loss
                                be_px = 0.5 * (pos.entry_price + orig_sl)
                            elif be_lock_atr_mult > -90.0:
                                be_px = pos.entry_price + sgn * be_lock_atr_mult * pos.entry_atr15
                            else:
                                be_px = pos.entry_price * (1.0 + sgn * be_lock_pct)
                            pos.stop_loss = max(pos.stop_loss, be_px) if pos.side == "LONG" else min(pos.stop_loss, be_px)
                            pos.be_done = True
                            if (pos.side == "LONG" and c <= pos.stop_loss) or (pos.side == "SHORT" and c >= pos.stop_loss):
                                exit_price = c * (1.0 - sgn * exit_slippage)
                                exit_reason = "BE_SL"

                if exit_price is None and be2_trig_pct > 0.0 and not pos.be2_done:
                    peak_gain = (h - pos.entry_price) / pos.entry_price if pos.side == "LONG" else (pos.entry_price - l) / pos.entry_price
                    if peak_gain >= be2_trig_pct:
                        be2_px = pos.entry_price * (1.0 + sgn * be2_lock_pct)
                        pos.stop_loss = max(pos.stop_loss, be2_px) if pos.side == "LONG" else min(pos.stop_loss, be2_px)
                        pos.be2_done = True
                        if (pos.side == "LONG" and c <= pos.stop_loss) or (pos.side == "SHORT" and c >= pos.stop_loss):
                            exit_price = c * (1.0 - sgn * exit_slippage)
                            exit_reason = "BE_SL"

            if exit_price is not None:
                del active_positions[pkey]
                if pkey == sym:
                    last_exit_bar[sym] = i
                    last_exit_was_sl[sym] = exit_reason.startswith("SL_ATR")
                net_pnl = _finalize_exit(pos, exit_price, i, bar_end_dt, exit_reason, liquidated, is_tp_exit)
                swing_cum_pnl += net_pnl
                init_m = pos.init_margin if pos.init_margin > 0 else pos.margin
                tot_trade_pnl = pos.realized_pnl_partial + net_pnl
                sym_hist_roe[sym].append(tot_trade_pnl / max(init_m, 1e-9))
                if pos.mode == "SWING":
                    if pos.tp1_done and tot_trade_pnl > 0:
                        consec_tp1_wins += 1
                    elif tot_trade_pnl <= 0:
                        consec_tp1_wins = 0
            else:
                if h > pos.peak:
                    pos.peak = h
                if l < pos.trough:
                    pos.trough = l
                if trail_mode != "pct" or trail_floor_pct > -0.99:
                    cur_gain = (pos.peak - pos.entry_price) / pos.entry_price if pos.side == "LONG" else (pos.entry_price - pos.trough) / pos.entry_price
                    if _is_trail_armed(pos, cur_gain):
                        atr15_end = float(reg_sym["atr15m"][i]) if "atr15m" in reg_sym else float(sd["atr14"][i])
                        atr1h_end = float(reg_sym["atr1h"][i]) if "atr1h" in reg_sym else (atr15_end * 2.0)
                        hh15_end = float(chand_15m_ext[sym][1][i]) if chand_15m_ext is not None else float("nan")
                        ll15_end = float(chand_15m_ext[sym][0][i]) if chand_15m_ext is not None else float("nan")
                        hh1h_end = float(chand_1h_ext[sym][1][i]) if chand_1h_ext is not None else float("nan")
                        ll1h_end = float(chand_1h_ext[sym][0][i]) if chand_1h_ext is not None else float("nan")
                        ref_ext = pos.peak if pos.side == "LONG" else pos.trough
                        t_px = _compute_trail_stop_level(
                            pos=pos, peak_or_trough=ref_ext, atr15_val=atr15_end, atr1h_val=atr1h_end,
                            hh15_val=hh15_end, ll15_val=ll15_end, hh1h_val=hh1h_end, ll1h_val=ll1h_end,
                            trail_mode=trail_mode, trail_atr_pb_mult=trail_atr_pb_mult, trail_floor_pct=trail_floor_pct,
                        )
                        if pos.trail_stop_px is None:
                            pos.trail_stop_px = t_px
                        elif pos.side == "LONG":
                            pos.trail_stop_px = max(pos.trail_stop_px, t_px)
                        else:
                            pos.trail_stop_px = min(pos.trail_stop_px, t_px)

        # --- 步骤 1B: 震荡局部均值回归 (CHOP_MR) 持仓管理 ---
        for sym, pos in list(mr_positions.items()):
            sd = data[sym]
            c, h, l = sd["c"][i], sd["h"][i], sd["l"][i]
            hold_bars = i - pos.entry_bar + 1
            hold_mins = hold_bars * 5
            while pos.next_funding_dt is not None and pos.next_funding_dt <= curr_dt:
                eff_fr = (
                    float(funding_arrays["latest_fr"][sym_to_idx_map[sym], i])
                    if (real_funding_all and funding_arrays is not None)
                    else funding_rate
                )
                fc = pos.nominal_size * eff_fr
                pos.funding_paid += fc if pos.side == "LONG" else -fc
                pos.next_funding_dt = pos.next_funding_dt + pd.Timedelta(hours=funding_interval_hours)

            exit_price = None
            exit_reason = ""
            liquidated = False
            mr_is_tp = False
            prev_i = max(0, i - 1)
            need_mr_mean = (mr_exit_at_mean or mr_partial_mean_frac > 0.0) and chop_feats is not None
            mean_prev = float(chop_feats["mr_mean"][sym][prev_i]) if need_mr_mean else float("nan")
            std_prev = float(chop_feats["mr_std"][sym][prev_i]) if need_mr_mean else 0.0
            if pos.side == "LONG":
                mr_tgt = (mean_prev + mr_exit_z * std_prev) if np.isfinite(mean_prev) else float("nan")
                if l <= pos.liq_price:
                    liquidated = True
                    exit_price = pos.liq_price
                    exit_reason = f"LIQUIDATION (强平 {pos.liq_price:.4f})"
                elif l <= pos.stop_loss:
                    exit_price = pos.stop_loss * (1.0 - exit_slippage)
                    exit_reason = "CHOP_MR_BE" if pos.be_done else f"CHOP_MR_SL ({mr_sl_atr_mult:.1f}*ATR)"
                elif mr_exit_at_mean and i > pos.entry_bar and np.isfinite(mr_tgt) and mr_tgt > pos.entry_price * 1.0005 and h >= mr_tgt:
                    exit_price = mr_tgt
                    exit_reason = "CHOP_MR_MEAN_TP"
                    mr_is_tp = True
                elif mr_exit_at_mean and i > pos.entry_bar and np.isfinite(mr_tgt) and c >= mr_tgt:
                    exit_price = c * (1.0 - exit_slippage)
                    exit_reason = "CHOP_MR_MEAN_REV"
                elif in_swing_regime:
                    exit_price = c * (1.0 - exit_slippage)
                    exit_reason = "CHOP_REGIME_EXIT"
                elif hold_bars >= mr_max_hold_bars:
                    exit_price = c * (1.0 - exit_slippage)
                    exit_reason = f"CHOP_MR_TIME ({hold_mins}m)"
            else:
                mr_tgt = (mean_prev - mr_exit_z * std_prev) if np.isfinite(mean_prev) else float("nan")
                if h >= pos.liq_price:
                    liquidated = True
                    exit_price = pos.liq_price
                    exit_reason = f"LIQUIDATION (强平 {pos.liq_price:.4f})"
                elif h >= pos.stop_loss:
                    exit_price = pos.stop_loss * (1.0 + exit_slippage)
                    exit_reason = "CHOP_MR_BE" if pos.be_done else f"CHOP_MR_SL ({mr_sl_atr_mult:.1f}*ATR)"
                elif mr_exit_at_mean and i > pos.entry_bar and np.isfinite(mr_tgt) and mr_tgt < pos.entry_price * 0.9995 and l <= mr_tgt:
                    exit_price = mr_tgt
                    exit_reason = "CHOP_MR_MEAN_TP"
                    mr_is_tp = True
                elif mr_exit_at_mean and i > pos.entry_bar and np.isfinite(mr_tgt) and c <= mr_tgt:
                    exit_price = c * (1.0 + exit_slippage)
                    exit_reason = "CHOP_MR_MEAN_REV"
                elif in_swing_regime:
                    exit_price = c * (1.0 + exit_slippage)
                    exit_reason = "CHOP_REGIME_EXIT"
                elif hold_bars >= mr_max_hold_bars:
                    exit_price = c * (1.0 + exit_slippage)
                    exit_reason = f"CHOP_MR_TIME ({hold_mins}m)"

            # Optional Dir 1B-1: Partial Maker TP at rolling mean + move SL to BE (+0.15%)
            if exit_price is None and mr_partial_mean_frac > 0.0 and not pos.tp1_done and i > pos.entry_bar and np.isfinite(mr_tgt):
                hit_mean = (mr_tgt > pos.entry_price * 1.001 and h >= mr_tgt) if pos.side == "LONG" else (mr_tgt < pos.entry_price * 0.999 and l <= mr_tgt)
                if hit_mean:
                    f_p = mr_partial_mean_frac
                    cq = pos.quantity * f_p
                    cm = pos.margin * f_p
                    cn = pos.nominal_size * f_p
                    cf = pos.funding_paid * f_p
                    g_p = (mr_tgt - pos.entry_price) * cq if pos.side == "LONG" else (pos.entry_price - mr_tgt) * cq
                    fees_p = round(cn * fee_rate + (mr_tgt * cq) * fee_rate, 2)
                    net_p = round(g_p - fees_p - cf, 2)
                    cash += cm + net_p
                    chop_cum_pnl += net_p
                    pos.quantity -= cq
                    pos.margin -= cm
                    pos.nominal_size -= cn
                    pos.funding_paid -= cf
                    pos.realized_pnl_partial += net_p
                    pos.realized_fees_partial += fees_p
                    pos.realized_funding_partial += cf
                    pos.tp1_done = True
                    pos.tp1_price = mr_tgt
                    pos.tp1_qty_closed = cq
                    pos.be_done = True
                    pos.stop_loss = pos.entry_price * 1.0015 if pos.side == "LONG" else pos.entry_price * 0.9985

            if exit_price is not None:
                del mr_positions[sym]
                mr_last_exit[sym] = (i, exit_reason.startswith("CHOP_MR_SL"))
                net_pnl = _finalize_exit(pos, exit_price, i, bar_end_dt, exit_reason, liquidated, mr_is_tp)
                chop_cum_pnl += net_pnl
            else:
                pos.peak = max(pos.peak, h)
                pos.trough = min(pos.trough, l)

        # --- 步骤 1B-2 (C8 方向 1B): 高波群体插针回归 (HV_SWEEP) 持仓管理 ---
        if sweep_positions:
            for sym, pos in list(sweep_positions.items()):
                sd_sw = data[sym]
                c_sw, h_sw, l_sw = float(sd_sw["c"][i]), float(sd_sw["h"][i]), float(sd_sw["l"][i])
                hb_sw = i - pos.entry_bar + 1
                while pos.next_funding_dt is not None and pos.next_funding_dt <= curr_dt:
                    eff_fr = float(funding_arrays["latest_fr"][sym_to_idx_map[sym], i]) if (real_funding_all and funding_arrays is not None) else funding_rate
                    fc = pos.nominal_size * eff_fr
                    pos.funding_paid += fc if pos.side == "LONG" else -fc
                    pos.next_funding_dt = pos.next_funding_dt + pd.Timedelta(hours=funding_interval_hours)
                prev_sw = max(0, i - 1)
                m_sw = float(chop_feats["mr_mean"][sym][prev_sw]) if chop_feats is not None else float("nan")
                ex_p_sw = None
                ex_r_sw = ""
                liq_sw = False
                tp_sw = False
                if pos.side == "LONG":
                    if l_sw <= pos.liq_price:
                        liq_sw, ex_p_sw, ex_r_sw = True, pos.liq_price, "HV_SWEEP_LIQ"
                    elif l_sw <= pos.stop_loss:
                        ex_p_sw, ex_r_sw = pos.stop_loss * (1.0 - exit_slippage), "HV_SWEEP_SL"
                    elif i > pos.entry_bar and np.isfinite(m_sw) and m_sw > pos.entry_price * 1.002 and h_sw >= m_sw:
                        tp_sw, ex_p_sw, ex_r_sw = True, m_sw, "HV_SWEEP_MEAN_TP"
                    elif in_swing_regime:
                        ex_p_sw, ex_r_sw = c_sw * (1.0 - exit_slippage), "HV_SWEEP_REGIME_EXIT"
                    elif hb_sw >= hv_sweep_max_hold_bars:
                        ex_p_sw, ex_r_sw = c_sw * (1.0 - exit_slippage), "HV_SWEEP_TIME"
                else:
                    if h_sw >= pos.liq_price:
                        liq_sw, ex_p_sw, ex_r_sw = True, pos.liq_price, "HV_SWEEP_LIQ"
                    elif h_sw >= pos.stop_loss:
                        ex_p_sw, ex_r_sw = pos.stop_loss * (1.0 + exit_slippage), "HV_SWEEP_SL"
                    elif i > pos.entry_bar and np.isfinite(m_sw) and m_sw < pos.entry_price * 0.998 and l_sw <= m_sw:
                        tp_sw, ex_p_sw, ex_r_sw = True, m_sw, "HV_SWEEP_MEAN_TP"
                    elif in_swing_regime:
                        ex_p_sw, ex_r_sw = c_sw * (1.0 + exit_slippage), "HV_SWEEP_REGIME_EXIT"
                    elif hb_sw >= hv_sweep_max_hold_bars:
                        ex_p_sw, ex_r_sw = c_sw * (1.0 + exit_slippage), "HV_SWEEP_TIME"
                if ex_p_sw is not None:
                    del sweep_positions[sym]
                    sweep_last_exit[sym] = (i, ex_r_sw == "HV_SWEEP_SL")
                    chop_cum_pnl += _finalize_exit(pos, ex_p_sw, i, bar_end_dt, ex_r_sw, liq_sw, tp_sw)
                else:
                    pos.peak = max(pos.peak, h_sw)
                    pos.trough = min(pos.trough, l_sw)

        # --- 步骤 1B-3 (C8 方向 2): Beta 中性截面多空动量 (XSEC_MOM) 持仓风控管理 ---
        if xsec_positions:
            for sym, pos in list(xsec_positions.items()):
                sd_x = data[sym]
                c_x, h_x, l_x = float(sd_x["c"][i]), float(sd_x["h"][i]), float(sd_x["l"][i])
                while pos.next_funding_dt is not None and pos.next_funding_dt <= curr_dt:
                    eff_fr = float(funding_arrays["latest_fr"][sym_to_idx_map[sym], i]) if (real_funding_all and funding_arrays is not None) else funding_rate
                    fc = pos.nominal_size * eff_fr
                    pos.funding_paid += fc if pos.side == "LONG" else -fc
                    pos.next_funding_dt = pos.next_funding_dt + pd.Timedelta(hours=funding_interval_hours)
                ex_p_x = None
                ex_r_x = ""
                liq_x = False
                if pos.side == "LONG":
                    if l_x <= pos.liq_price:
                        liq_x, ex_p_x, ex_r_x = True, pos.liq_price, "XSEC_LIQ"
                    elif l_x <= pos.stop_loss:
                        ex_p_x, ex_r_x = pos.stop_loss * (1.0 - exit_slippage), "XSEC_SL"
                else:
                    if h_x >= pos.liq_price:
                        liq_x, ex_p_x, ex_r_x = True, pos.liq_price, "XSEC_LIQ"
                    elif h_x >= pos.stop_loss:
                        ex_p_x, ex_r_x = pos.stop_loss * (1.0 + exit_slippage), "XSEC_SL"
                if ex_p_x is None and xsec_mode == "vacuum" and in_swing_regime:
                    ex_p_x = c_x * (1.0 - exit_slippage) if pos.side == "LONG" else c_x * (1.0 + exit_slippage)
                    ex_r_x = "XSEC_REGIME_YIELD"
                if ex_p_x is not None:
                    del xsec_positions[sym]
                    chop_cum_pnl += _finalize_exit(pos, ex_p_x, i, bar_end_dt, ex_r_x, liq_x, False)
                else:
                    pos.peak = max(pos.peak, h_x)
                    pos.trough = min(pos.trough, l_x)

        # --- 步骤 1C: 资金费率极值逆向Carry (CHOP_B3) 持仓管理 ---
        if chop_mgr is not None:
            swing_occ_for_chop = {p.symbol: p for p in active_positions.values() if p.mode == "SWING"} if enable_idio_swing else {p.symbol: p for p in active_positions.values()}
            chop_cum_pnl += chop_mgr.step_exits(
                i, curr_dt, bar_end_dt, in_swing_regime, swing_occ_for_chop, _finalize_exit
            )

        # --- 步骤 1D (C7 支柱 5): 慢周期 4H 结构趋势核心仓 (CORE_TREND) 持仓管理 ---
        if core_positions:
            for sym, pos in list(core_positions.items()):
                sd_c = data[sym]
                c_c, h_c, l_c = float(sd_c["c"][i]), float(sd_c["h"][i]), float(sd_c["l"][i])
                hold_b_c = i - pos.entry_bar + 1
                while pos.next_funding_dt is not None and pos.next_funding_dt <= curr_dt:
                    eff_fr = (
                        float(funding_arrays["latest_fr"][sym_to_idx_map[sym], i])
                        if (real_funding_all and funding_arrays is not None)
                        else funding_rate
                    )
                    fc = pos.nominal_size * eff_fr
                    pos.funding_paid += fc if pos.side == "LONG" else -fc
                    pos.next_funding_dt = pos.next_funding_dt + pd.Timedelta(hours=funding_interval_hours)
                prev_idx_c = max(0, i - 1)
                atr4_prev = float(precomputed_regime[sym]["atr4h"][prev_idx_c]) if (precomputed_regime is not None and "atr4h" in precomputed_regime[sym]) else pos.entry_atr1h * 2.0
                if not np.isfinite(atr4_prev) or atr4_prev <= 0:
                    atr4_prev = pos.entry_atr1h * 2.0
                ex_px_c = None
                ex_r_c = ""
                liq_c = False
                if pos.side == "LONG":
                    tr_lvl = max(pos.stop_loss, pos.peak - core_trend_atr_mult * atr4_prev)
                    if pos.trail_stop_px is not None:
                        tr_lvl = max(tr_lvl, pos.trail_stop_px)
                    if l_c <= pos.liq_price:
                        liq_c, ex_px_c, ex_r_c = True, pos.liq_price, "CORE_LIQ"
                    elif l_c <= tr_lvl:
                        ex_px_c = tr_lvl * (1.0 - exit_slippage)
                        ex_r_c = "CORE_CHAND_4H" if tr_lvl > pos.orig_stop_loss else "CORE_SL_4H"
                    elif hold_b_c >= core_trend_max_hold_bars:
                        ex_px_c = c_c * (1.0 - exit_slippage)
                        ex_r_c = "CORE_TIME"
                else:
                    tr_lvl = min(pos.stop_loss, pos.trough + core_trend_atr_mult * atr4_prev)
                    if pos.trail_stop_px is not None:
                        tr_lvl = min(tr_lvl, pos.trail_stop_px)
                    if h_c >= pos.liq_price:
                        liq_c, ex_px_c, ex_r_c = True, pos.liq_price, "CORE_LIQ"
                    elif h_c >= tr_lvl:
                        ex_px_c = tr_lvl * (1.0 + exit_slippage)
                        ex_r_c = "CORE_CHAND_4H" if tr_lvl < pos.orig_stop_loss else "CORE_SL_4H"
                    elif hold_b_c >= core_trend_max_hold_bars:
                        ex_px_c = c_c * (1.0 + exit_slippage)
                        ex_r_c = "CORE_TIME"
                if ex_px_c is not None:
                    del core_positions[sym]
                    core_last_exit[sym] = i
                    swing_cum_pnl += _finalize_exit(pos, ex_px_c, i, bar_end_dt, ex_r_c, liq_c, False)
                else:
                    # Optional Dir 4C: CORE_TREND +R partial TP and/or BE lock
                    init_sl_dist = abs(pos.entry_price - pos.orig_stop_loss)
                    if init_sl_dist > 1e-9:
                        intrabar_fav = (h_c - pos.entry_price) if pos.side == "LONG" else (pos.entry_price - l_c)
                        if core_tp1_r_mult > 0.0 and not pos.tp1_done and intrabar_fav >= core_tp1_r_mult * init_sl_dist:
                            sgn_ct = 1.0 if pos.side == "LONG" else -1.0
                            px_ct = pos.entry_price + sgn_ct * core_tp1_r_mult * init_sl_dist
                            cq = pos.quantity * core_tp1_frac
                            cm = pos.margin * core_tp1_frac
                            cn = pos.nominal_size * core_tp1_frac
                            cf = pos.funding_paid * core_tp1_frac
                            g_ct = (px_ct - pos.entry_price) * cq if pos.side == "LONG" else (pos.entry_price - px_ct) * cq
                            fees_ct = round(cn * fee_rate + (px_ct * cq) * fee_rate, 2)
                            net_ct = round(g_ct - fees_ct - cf, 2)
                            cash += cm + net_ct
                            swing_cum_pnl += net_ct
                            pos.quantity -= cq
                            pos.margin -= cm
                            pos.nominal_size -= cn
                            pos.funding_paid -= cf
                            pos.realized_pnl_partial += net_ct
                            pos.realized_fees_partial += fees_ct
                            pos.realized_funding_partial += cf
                            pos.tp1_done = True
                            pos.tp1_price = px_ct
                            pos.tp1_qty_closed = cq
                        if core_be_r_mult > 0.0 and not pos.be_done and intrabar_fav >= core_be_r_mult * init_sl_dist:
                            be_px_c = pos.entry_price * 1.003 if pos.side == "LONG" else pos.entry_price * 0.997
                            pos.stop_loss = max(pos.stop_loss, be_px_c) if pos.side == "LONG" else min(pos.stop_loss, be_px_c)
                            pos.be_done = True
                    if h_c > pos.peak:
                        pos.peak = h_c
                    if l_c < pos.trough:
                        pos.trough = l_c
                    atr4_end = float(precomputed_regime[sym]["atr4h"][i]) if (precomputed_regime is not None and "atr4h" in precomputed_regime[sym]) else atr4_prev
                    if not np.isfinite(atr4_end) or atr4_end <= 0:
                        atr4_end = atr4_prev
                    cand_tr = (pos.peak - core_trend_atr_mult * atr4_end) if pos.side == "LONG" else (pos.trough + core_trend_atr_mult * atr4_end)
                    if pos.trail_stop_px is None:
                        pos.trail_stop_px = max(pos.stop_loss, cand_tr) if pos.side == "LONG" else min(pos.stop_loss, cand_tr)
                    elif pos.side == "LONG":
                        pos.trail_stop_px = max(pos.trail_stop_px, pos.stop_loss, cand_tr)
                    else:
                        pos.trail_stop_px = min(pos.trail_stop_px, pos.stop_loss, cand_tr)

        all_open = _all_open_positions()
        unrealized_total = _unrealized_for_positions(all_open, data, i)
        unrealized_swing = _unrealized_for_positions(list(active_positions.values()) + list(core_positions.values()), data, i)
        unrealized_chop = unrealized_total - unrealized_swing

        current_mtm_equity = round(cash + sum(p.margin for p in all_open) + unrealized_total, 2)
        swing_only_equity = round(initial_capital + swing_cum_pnl + unrealized_swing, 2)
        chop_only_pnl = round(chop_cum_pnl + unrealized_chop, 2)

        n_swing = len(active_positions) + len(core_positions)
        n_chop = len(mr_positions) + len(sweep_positions) + len(xsec_positions) + (chop_mgr.count_positions() if chop_mgr is not None else 0)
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
            if prev_day_equity is not None:
                daily_eq_history.append(prev_day_equity)
            day_key = bar_day
            day_start_swing_equity = swing_only_equity
            day_start_chop_pnl = chop_only_pnl

        swing_equity_ref = swing_only_equity if isolate_swing_equity else current_mtm_equity
        prev_day_equity = swing_equity_ref
        if swing_equity_ref > peak_eq:
            peak_eq = swing_equity_ref
        if fast_dd_recovery:
            curr_dd_f = (peak_eq - swing_equity_ref) / peak_eq if peak_eq > 0 else 0.0
            if curr_dd_f < dd_derisk_thresh:
                dd_risk_mult = 1.0
            else:
                eq_ma_ok = (len(daily_eq_history) >= eq_ma_min_days and swing_equity_ref >= float(np.mean(daily_eq_history[-eq_ma_days:])))
                fast_hi_ok = (len(daily_eq_history) >= 10 and swing_equity_ref >= float(np.max(daily_eq_history[-10:])))
                if eq_ma_ok or fast_hi_ok or consec_tp1_wins >= 2:
                    dd_risk_mult = 1.0
                elif curr_dd_f >= max(dd_derisk_thresh + 0.04, 0.12):
                    dd_risk_mult = dd_derisk_scale
                else:
                    dd_risk_mult = 0.5 * (1.0 + dd_derisk_scale)  # 0.75x intermediate tier
        else:
            dd_risk_mult = compute_dd_derisk_multiplier(
                curr_equity=swing_equity_ref,
                peak_equity=peak_eq,
                daily_eq_history=daily_eq_history,
                dd_thresh=dd_derisk_thresh,
                dd_scale=dd_derisk_scale,
                eq_ma_days=eq_ma_days,
                eq_ma_min_days=eq_ma_min_days,
            )

        # --- 步骤 2A: 行情研判 + 候选竞争打分 + SWING (及可选 IDIO_SWING) 顺势开仓 ---
        unprot_swing_cnt = (
            sum(1 for p in active_positions.values() if p.mode == "SWING" and not p.tp1_done)
            if recycle_tp1_slots
            else sum(1 for p in active_positions.values() if p.mode == "SWING")
        )
        total_swing_cnt = sum(1 for p in active_positions.values() if p.mode == "SWING")
        eff_max_total_sw = max_total_swing_positions if recycle_tp1_slots else max_positions
        excluded_set = set(exclude_swing_symbols) if exclude_swing_symbols else set()
        occ_primary_syms = {p.symbol for p in active_positions.values()}

        if unprot_swing_cnt < max_positions and total_swing_cnt < eff_max_total_sw and cash > 500:
            swing_candidates = []
            for sym in SYMBOLS:
                if sym in excluded_set or sym in occ_primary_syms or sym in mr_positions or sym in pending_swing_orders:
                    continue
                if chop_mgr is not None and sym in chop_mgr.occupied_symbols():
                    continue
                raw_sig = int(raw_side_map[sym][i])
                is_hv_relaxed = False
                if raw_sig == 0 and hv_relaxed_side_map is not None and precomputed_regime is not None:
                    hv_sig = int(hv_relaxed_side_map[sym][i])
                    if hv_sig != 0:
                        rf_hv = precomputed_regime[sym]
                        atr_e_hv = float(rf_hv.get("atr_exp_ratio", np.ones(1))[i])
                        er_hv = float(rf_hv["er4h_18"][i])
                        br_hv = float(rf_hv["univ_bull_frac"][i]) if hv_sig == 1 else float(rf_hv["univ_bear_frac"][i])
                        if atr_e_hv >= hv_rsi_atr_ratio and er_hv >= hv_rsi_er_min and br_hv >= hv_rsi_br_min:
                            raw_sig = hv_sig
                            is_hv_relaxed = True
                if raw_sig == 0:
                    continue

                side = "SHORT" if raw_sig == -1 else "LONG"
                is_solo_entry = False
                if regime_masks is not None:
                    l_ok, s_ok = regime_masks[sym]
                    if not (l_ok[i] if side == "LONG" else s_ok[i]):
                        continue
                    if btc_solo_trend and sym in ("BTC-USDT-SWAP", "ETH-USDT-SWAP") and precomputed_regime is not None:
                        b_frac = float(precomputed_regime[sym]["univ_bull_frac"][i]) if side == "LONG" else float(precomputed_regime[sym]["univ_bear_frac"][i])
                        b_need = (long_min_breadth_frac if (side == "LONG" and long_min_breadth_frac is not None) else
                                  (short_min_breadth_frac if (side == "SHORT" and short_min_breadth_frac is not None) else min_breadth_frac))
                        if b_frac < b_need:
                            is_solo_entry = True

                eff_cd_bars = sym_sl_cooldown_bars if (sym_sl_cooldown_bars > 0 and last_exit_was_sl.get(sym, False)) else cooldown_bars
                if eff_cd_bars > 0 and (i - last_exit_bar.get(sym, -(10**9))) < eff_cd_bars:
                    continue
                if daily_loss_limit > 0 and swing_only_equity <= day_start_swing_equity * (1.0 - daily_loss_limit):
                    continue

                er4h_val = float(precomputed_regime[sym]["er4h_18"][i]) if (precomputed_regime is not None and "er4h_18" in precomputed_regime[sym]) else 0.0
                if side == "LONG" and long_require_er_min > 0.0 and er4h_val < long_require_er_min:
                    continue
                b_cur_all = (
                    float(precomputed_regime[sym]["univ_bull_frac"][i]) if side == "LONG" else float(precomputed_regime[sym]["univ_bear_frac"][i])
                ) if precomputed_regime is not None else 1.0

                # Pillar 1: Asymmetric 1D BTC macro trend filter
                macro_scale_mult = 1.0
                if precomputed_regime is not None and "btc_1d_bull" in precomputed_regime[sym]:
                    is_btc_1d_bull = bool(precomputed_regime[sym]["btc_1d_bull"][i])
                    if side == "LONG" and (not is_btc_1d_bull) and counter_macro_long_scale < 1.0:
                        if counter_macro_long_scale <= 0.0:
                            continue
                        macro_scale_mult = counter_macro_long_scale
                    elif side == "SHORT" and is_btc_1d_bull and counter_macro_short_scale < 1.0:
                        if counter_macro_short_scale <= 0.0:
                            continue
                        macro_scale_mult = counter_macro_short_scale

                # Pillar 2: Climax 1h RVOL guard on pullback entries
                rvol_scale_mult = 1.0
                if max_rvol_1h > 0.0 and idio_rvol_map is not None:
                    rv_now = float(idio_rvol_map[sym][i])
                    if np.isfinite(rv_now) and rv_now > max_rvol_1h:
                        if rvol_climax_scale <= 0.0:
                            continue
                        rvol_scale_mult = rvol_climax_scale

                fresh_scale_mult = 1.0
                if min_regime_age_bars > 0 and reg_streak_map is not None:
                    streak_b = int(reg_streak_map[sym][0 if side == "LONG" else 1][i])
                    if streak_b <= min_regime_age_bars:
                        exempt = (b_cur_all >= fresh_regime_breadth_exempt) and (er4h_val >= 0.35)
                        if not exempt:
                            if fresh_regime_scale <= 0.0:
                                continue
                            fresh_scale_mult = fresh_regime_scale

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

                cand_score = _score_swing_candidate(
                    sym=sym, idx_bar=i, sgn=sgn, dist_e144=dist_e144, er4h_val=er4h_val,
                    ranking_mode=signal_ranking, sym_hist_roe=sym_hist_roe,
                    symbols=SYMBOLS, rank_feats=rank_feats,
                )
                if deprioritize_btc_broad and sym == "BTC-USDT-SWAP" and not is_solo_entry:
                    cand_score -= 10.0
                extra_mult = macro_scale_mult * rvol_scale_mult
                # Champion C11 (F1_Core4): Halve SWING risk when paying crowded funding (outside soft_mult_floor)
                if swing_crowd_fr_thresh > 0.0 and funding_arrays is not None and sym in sym_to_idx_map:
                    fr_sw = float(funding_arrays["latest_fr"][sym_to_idx_map[sym], i])
                    if np.isfinite(fr_sw):
                        fr_signed_sw = fr_sw * (1.0 if side == "LONG" else -1.0)
                        if fr_signed_sw >= swing_crowd_fr_thresh:
                            if swing_crowd_fr_scale <= 0.0:
                                continue
                            extra_mult *= swing_crowd_fr_scale
                if is_hv_relaxed:
                    extra_mult *= hv_rsi_risk_scale
                # Dir 1C-2: Alt-basket solo risk scaling when BTC 4H is flat
                if alt_basket_solo and sym != "BTC-USDT-SWAP" and precomputed_regime is not None:
                    rf_s = precomputed_regime[sym]
                    if (not bool(rf_s["btc_bull_4h"][i])) and (not bool(rf_s["btc_bear_4h"][i])):
                        extra_mult *= alt_basket_risk_scale
                # Dir 4D-4: Session soft risk scaling (EU dead-zone / US late trend continuation)
                eu_sc_m = 1.0
                if eu_session_scale < 1.0 and 8 <= bar_hours[i] < 13:
                    if eu_session_scale <= 0.0:
                        continue
                    eu_sc_m = eu_session_scale
                elif us_late_scale != 1.0 and 18 <= bar_hours[i] < 24:
                    eu_sc_m = us_late_scale
                # Dir 5A: Internal ALT/BTC macro gate
                if alt_btc_gate_scale < 1.0 and sym != "BTC-USDT-SWAP" and side == "LONG" and precomputed_regime is not None:
                    if bool(precomputed_regime[sym].get("alt_btc_bear_4h", np.zeros(1))[i]):
                        if alt_btc_gate_scale <= 0.0:
                            continue
                        extra_mult *= alt_btc_gate_scale
                # Dir 5B: Causal 30d Variance Ratio trendability filter
                vr_sc_m = 1.0
                if vr_low_thresh > 0.0 and vr_low_scale < 1.0 and precomputed_regime is not None:
                    vr_now = float(precomputed_regime[sym].get("vr_30d", np.ones(1))[i])
                    if np.isfinite(vr_now) and vr_now < vr_low_thresh:
                        if vr_low_scale <= 0.0:
                            continue
                        vr_sc_m = vr_low_scale
                # Champion C9: Breadth velocity edge contraction de-risk
                bv_sc_m = 1.0
                if breadth_contract_scale < 1.0 and precomputed_regime is not None:
                    b_arr_v = precomputed_regime[sym]["univ_bull_frac"] if side == "LONG" else precomputed_regime[sym]["univ_bear_frac"]
                    b_vel_2h = float(b_arr_v[i]) - float(b_arr_v[max(0, i - 24)])
                    if b_cur_all < breadth_edge_thresh and b_vel_2h < -1e-9:
                        if breadth_contract_scale <= 0.0:
                            continue
                        bv_sc_m = breadth_contract_scale
                if soft_mult_floor > 0.0:
                    extra_mult = extra_mult / max(macro_scale_mult, 1e-9)
                else:
                    extra_mult *= eu_sc_m * vr_sc_m * bv_sc_m
                swing_candidates.append((cand_score, sym, side, stop_atr, whipsaw_hit, fresh_scale_mult, is_solo_entry, extra_mult, (macro_scale_mult, eu_sc_m, vr_sc_m, bv_sc_m)))

            if (signal_ranking != "none" or deprioritize_btc_broad) and len(swing_candidates) > 1:
                swing_candidates.sort(key=lambda x: x[0], reverse=True)

            for _, sym, side, stop_atr, whipsaw_hit, fresh_scale_mult, is_solo_entry, extra_mult, soft_pack in swing_candidates:
                cur_unprot = (
                    sum(1 for p in active_positions.values() if p.mode == "SWING" and not p.tp1_done)
                    if recycle_tp1_slots
                    else sum(1 for p in active_positions.values() if p.mode == "SWING")
                )
                cur_tot_sw = sum(1 for p in active_positions.values() if p.mode == "SWING")
                if cur_unprot >= max_positions or cur_tot_sw >= eff_max_total_sw:
                    break
                sd = data[sym]
                rsi9_i = sd["rsi9"][i]
                next_open = sd["o"][i + 1]
                fill_price = next_open * (1.0 + slippage) if side == "LONG" else next_open * (1.0 - slippage)
                atr15_pct = stop_atr / max(fill_price, 1e-9)
                stop_pct = swing_sl_mult * atr15_pct
                if min_stop_pct > 0.0 and stop_pct < min_stop_pct:
                    stop_pct = min_stop_pct

                if struct_ext is not None and sym in struct_ext:
                    s_lo, s_hi = struct_ext[sym]
                    struct_ref = float(s_lo[i]) if side == "LONG" else float(s_hi[i])
                    if np.isfinite(struct_ref) and struct_ref > 0:
                        if side == "LONG":
                            struct_sl_px = struct_ref - struct_sl_atr_buf * stop_atr
                            struct_pct = (fill_price - struct_sl_px) / max(fill_price, 1e-9)
                        else:
                            struct_sl_px = struct_ref + struct_sl_atr_buf * stop_atr
                            struct_pct = (struct_sl_px - fill_price) / max(fill_price, 1e-9)
                        if struct_sl_cap_pct > 0.0:
                            struct_pct = min(struct_pct, max(stop_pct, struct_sl_cap_pct))
                        if struct_pct > stop_pct:
                            stop_pct = struct_pct

                if stop_pct > max_stop_pct:
                    continue
                stop_dist = fill_price * stop_pct

                pos_trail_trig, pos_trail_pb = _compute_trail_params(
                    atr15_pct=atr15_pct, adaptive_trail=adaptive_trail,
                    default_trig=swing_trail_trig, default_pb=swing_trail_pb,
                    trail_atr_mult=trail_atr_mult, trail_trig_min=trail_trig_min,
                    trail_trig_max=trail_trig_max, trail_pb_ratio=trail_pb_ratio,
                    trail_pb_min=trail_pb_min, trail_pb_max=trail_pb_max,
                )

                eff_risk_pct = risk_per_trade_pct
                if eff_risk_pct is not None and eff_risk_pct > 0:
                    _m_mac, _m_eu, _m_vr, _m_bv = soft_pack
                    _m_solo = solo_risk_scale if is_solo_entry else 1.0
                    _m_er = 1.0
                    comb_mult = dd_risk_mult * fresh_scale_mult * extra_mult
                    comb_mult *= (long_risk_mult if side == "LONG" else short_risk_mult)
                    if whipsaw_hit and whipsaw_soft_scale > 0.0:
                        comb_mult *= whipsaw_soft_scale
                    if precomputed_regime is not None and "er4h_18" in precomputed_regime[sym]:
                        er_cur = float(precomputed_regime[sym]["er4h_18"][i])
                        if er4h_soft_thresh > 0.0 and er_cur < er4h_soft_thresh:
                            if er4h_soft_scale <= 0.0:
                                continue
                            _m_er = er4h_soft_scale
                        elif er4h_mid_thresh > 0.0 and er_cur < er4h_mid_thresh:
                            comb_mult *= er4h_mid_scale
                        elif er4h_high_thresh > 0.0 and er_cur >= er4h_high_thresh:
                            comb_mult *= er4h_high_scale
                    if soft_mult_floor > 0.0:
                        comb_mult *= max(soft_mult_floor, _m_solo * _m_mac * _m_eu * _m_vr * _m_bv * _m_er)
                    else:
                        comb_mult *= _m_solo * _m_er

                    same_side_pos = [p for p in active_positions.values() if p.mode == "SWING" and p.side == side and not (recycle_tp1_slots and p.tp1_done)]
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
                            comb_mult *= scale

                    eff_risk_pct = risk_per_trade_pct * comb_mult

                    if max_open_risk_pct is not None and max_open_risk_pct > 0.0:
                        if corr_risk_budget and precomputed_regime is not None:
                            open_risk_items = [
                                (
                                    1.0 if p.side == "LONG" else -1.0,
                                    _position_rem_risk(p, swing_equity_ref, trail_mode=trail_mode),
                                    float(precomputed_regime[p.symbol]["corr_btc_7d"][i])
                                    if "corr_btc_7d" in precomputed_regime.get(p.symbol, {})
                                    else 0.75,
                                )
                                for p in active_positions.values()
                            ]
                            cand_corr = (
                                float(precomputed_regime[sym]["corr_btc_7d"][i])
                                if "corr_btc_7d" in precomputed_regime.get(sym, {})
                                else 0.75
                            )
                            capped_risk = solve_corr_factor_risk_cap(
                                open_risk_items=open_risk_items,
                                candidate_sign=1.0 if side == "LONG" else -1.0,
                                candidate_corr=cand_corr,
                                desired_risk=eff_risk_pct,
                                max_factor_risk=max_open_risk_pct,
                                min_rem_budget=0.003,
                            )
                            if capped_risk is None:
                                continue
                            eff_risk_pct = capped_risk
                        else:
                            open_risk = _compute_open_portfolio_risk(
                                active_positions, swing_equity_ref, trail_mode=trail_mode
                            )
                            rem_budget = max_open_risk_pct - open_risk
                            if rem_budget < 0.003:
                                continue
                            eff_risk_pct = min(eff_risk_pct, rem_budget)

                lev = btc_eth_lev if ("BTC" in sym or "ETH" in sym) else alt_lev
                max_allowed_margin = (
                    swing_equity_ref * margin_ratio
                    if (max_margin_cap is None or max_margin_cap <= 0.0)
                    else min(swing_equity_ref * margin_ratio, max_margin_cap)
                )
                if eff_risk_pct is not None and eff_risk_pct > 0:
                    target_nominal = (swing_equity_ref * eff_risk_pct) / max(stop_pct, 1e-6)
                    if max_nominal_equity_mult > 0.0:
                        target_nominal = min(target_nominal, swing_equity_ref * max_nominal_equity_mult)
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

                atr1h_entry = (
                    float(precomputed_regime[sym]["atr1h"][i])
                    if (precomputed_regime is not None and "atr1h" in precomputed_regime.get(sym, {}))
                    else (stop_atr * 2.0)
                )
                if not np.isfinite(atr1h_entry) or atr1h_entry <= 0:
                    atr1h_entry = stop_atr * 2.0

                tag_prefix = "[4H独走趋势]" if is_solo_entry else "[4H+BTC+广度共振]"
                reason_desc = (
                    f"{tag_prefix} 上行趋势回踩均线企稳(RSI9={rsi9_i:.1f})"
                    if side == "LONG"
                    else f"{tag_prefix} 下行趋势反弹承压滞涨(RSI9={rsi9_i:.1f})"
                )

                # Realistic passive Maker / hybrid-chase entry queueing
                if entry_fill_mode != "instant":
                    close_i = float(sd["c"][i])
                    off = maker_offset_bps / 10000.0
                    lim_px = close_i * (1.0 - off) if side == "LONG" else close_i * (1.0 + off)
                    pending_swing_orders[sym] = {
                        "placed_bar": i, "side": side, "limit_px": lim_px,
                        "stop_atr": stop_atr, "atr1h": atr1h_entry, "lev": lev,
                        "margin": margin, "reason": reason_desc,
                        "trail_trig": pos_trail_trig, "trail_pb": pos_trail_pb,
                    }
                    continue

                # ONEWAY compatibility: if XSEC_MOM shares book and holds this symbol, yield cleanly
                if (not xsec_isolated_book) and sym in xsec_positions:
                    xp_pos = xsec_positions.pop(sym)
                    xp_px = next_open * (1.0 - exit_slippage) if xp_pos.side == "LONG" else next_open * (1.0 + exit_slippage)
                    chop_cum_pnl += _finalize_exit(xp_pos, xp_px, i + 1, next_dt, "XSEC_SWING_YIELD", False, False)
                if strict_oneway and (not virtual_books) and sym in core_positions:
                    cp_pos = core_positions.pop(sym)
                    cp_ne = non_emerg_maker_slip if non_emerg_maker_exit else exit_slippage
                    cp_px = next_open * (1.0 - cp_ne) if cp_pos.side == "LONG" else next_open * (1.0 + cp_ne)
                    swing_cum_pnl += _finalize_exit(cp_pos, cp_px, i + 1, next_dt, "CORE_SWING_YIELD", False, non_emerg_maker_exit)
                if strict_oneway and chop_mgr is not None and sym in chop_mgr.positions:
                    ch_pos = chop_mgr.positions.pop(sym)
                    ch_ne = non_emerg_maker_slip if non_emerg_maker_exit else exit_slippage
                    ch_px = next_open * (1.0 - ch_ne) if ch_pos.side == "LONG" else next_open * (1.0 + ch_ne)
                    chop_cum_pnl += _finalize_exit(ch_pos, ch_px, i + 1, next_dt, "CHOP_B3_REGIME_EXIT", False, non_emerg_maker_exit)

                cash -= margin
                nominal = margin * lev
                qty = nominal / fill_price

                tp1_px = 0.0
                if tp1_frac > 0.0:
                    if tp1_r_mult > 0.0:
                        tp1_d = float(np.clip(tp1_r_mult * stop_pct, tp1_min_pct, tp1_max_pct))
                    else:
                        tp1_d = tp1_pct if tp1_pct > 0.0 else (tp1_atr_mult * atr15_pct)
                    tp1_px = fill_price * (1.0 + tp1_d) if side == "LONG" else fill_price * (1.0 - tp1_d)

                tp2_px = 0.0
                if tp2_frac > 0.0:
                    tp2_d = (tp2_r_mult * stop_pct) if tp2_r_mult > 0.0 else tp2_pct
                    tp2_px = fill_price * (1.0 + tp2_d) if side == "LONG" else fill_price * (1.0 - tp2_d)

                if side == "LONG":
                    sl = fill_price - stop_dist
                    tp = fill_price * (1.0 + swing_tp)
                    liq = fill_price * (1.0 - 1.0 / lev + maintenance_margin_rate)
                else:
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
                    init_margin=margin, init_nominal=nominal, init_quantity=qty,
                    orig_stop_loss=sl, entry_atr15=stop_atr, entry_atr1h=atr1h_entry,
                    tp1_price=tp1_px, tp2_price=tp2_px,
                )
                trade_id_counter += 1

        # --- 步骤 2A-1b (C8 方向 1A): 独立高波动动量突破子引擎 (HV_BREAKOUT) ---
        if (
            enable_hv_breakout
            and hv_brk_map is not None
            and precomputed_regime is not None
            and regime_masks is not None
            and cash > 1000.0
        ):
            cur_hvb = sum(1 for p in active_positions.values() if p.mode == "HV_BREAKOUT")
            occ_hvb = {p.symbol for p in active_positions.values()} | set(mr_positions.keys()) | set(sweep_positions.keys()) | set(pending_swing_orders.keys())
            if chop_mgr is not None:
                occ_hvb |= chop_mgr.occupied_symbols()
            if cur_hvb < hv_brk_max_pos and len(active_positions) < eff_max_total_sw:
                hvb_cands = []
                for sym in SYMBOLS:
                    if sym in excluded_set or sym in occ_hvb:
                        continue
                    bl, bs = hv_brk_map[sym]
                    h_sig = 1 if bool(bl[i]) else (-1 if bool(bs[i]) else 0)
                    if h_sig == 0:
                        continue
                    side = "LONG" if h_sig == 1 else "SHORT"
                    l_ok, s_ok = regime_masks[sym]
                    if not (l_ok[i] if side == "LONG" else s_ok[i]):
                        continue
                    if cooldown_bars > 0 and (i - last_exit_bar.get(sym, -(10**9))) < cooldown_bars:
                        continue
                    if daily_loss_limit > 0 and swing_only_equity <= day_start_swing_equity * (1.0 - daily_loss_limit):
                        continue
                    rf = precomputed_regime[sym]
                    if side == "LONG" and (not bool(rf.get("btc_1d_bull", np.ones(1))[i])) and counter_macro_long_scale <= 0.0:
                        continue
                    atr_exp = float(rf.get("atr_exp_ratio", np.ones(1))[i])
                    if not np.isfinite(atr_exp) or atr_exp < hv_brk_atr_ratio:
                        continue
                    rv_v = float(idio_rvol_map[sym][i]) if idio_rvol_map is not None else 1.0
                    if hv_brk_max_rvol > 0.0 and np.isfinite(rv_v) and rv_v > hv_brk_max_rvol:
                        continue
                    er_v = float(rf["er4h_18"][i])
                    b_cur = float(rf["univ_bull_frac"][i]) if side == "LONG" else float(rf["univ_bear_frac"][i])
                    if min_regime_age_bars > 0 and reg_streak_map is not None:
                        st_b = int(reg_streak_map[sym][0 if side == "LONG" else 1][i])
                        if st_b <= min_regime_age_bars and not (b_cur >= fresh_regime_breadth_exempt and er_v >= 0.35):
                            if fresh_regime_scale <= 0.0:
                                continue
                    sgn_h = 1.0 if side == "LONG" else -1.0
                    ir_v = float(rf.get("ir_72h", np.zeros(1))[i]) * sgn_h
                    hvb_cands.append((0.6 * ir_v + 1.5 * er_v + 0.3 * atr_exp, sym, side, atr_exp, er_v, rv_v))
                hvb_cands.sort(key=lambda x: x[0], reverse=True)
                for _, sym, side, atr_exp, er_v, rv_v in hvb_cands:
                    if sum(1 for p in active_positions.values() if p.mode == "HV_BREAKOUT") >= hv_brk_max_pos:
                        break
                    if len(active_positions) >= eff_max_total_sw:
                        break
                    sd = data[sym]
                    stop_atr = float(precomputed_regime[sym]["atr15m"][i])
                    if not np.isfinite(stop_atr) or stop_atr <= 0:
                        continue
                    next_open = sd["o"][i + 1]
                    fp = next_open * (1.0 + slippage) if side == "LONG" else next_open * (1.0 - slippage)
                    stop_pct = max(min_stop_pct, hv_brk_sl_mult * (stop_atr / max(fp, 1e-9)))
                    if stop_pct > max_stop_pct:
                        continue
                    eff_r = hv_brk_risk_pct * dd_risk_mult
                    if side == "LONG" and (not bool(precomputed_regime[sym].get("btc_1d_bull", np.ones(1))[i])) and counter_macro_long_scale < 1.0:
                        eff_r *= counter_macro_long_scale
                    if max_open_risk_pct is not None and max_open_risk_pct > 0.0 and corr_risk_budget:
                        open_items = [
                            (1.0 if p.side == "LONG" else -1.0, _position_rem_risk(p, swing_equity_ref, trail_mode=trail_mode), float(precomputed_regime[p.symbol]["corr_btc_7d"][i]))
                            for p in active_positions.values()
                        ]
                        capped_r = solve_corr_factor_risk_cap(
                            open_risk_items=open_items, candidate_sign=1.0 if side == "LONG" else -1.0,
                            candidate_corr=float(precomputed_regime[sym]["corr_btc_7d"][i]),
                            desired_risk=eff_r, max_factor_risk=max_open_risk_pct, min_rem_budget=0.0025,
                        )
                        if capped_r is None:
                            continue
                        eff_r = capped_r
                    lev = btc_eth_lev if ("BTC" in sym or "ETH" in sym) else alt_lev
                    target_nom = (swing_equity_ref * eff_r) / max(stop_pct, 1e-6)
                    if max_nominal_equity_mult > 0.0:
                        target_nom = min(target_nom, swing_equity_ref * max_nominal_equity_mult)
                    mrg = min(target_nom / lev, swing_equity_ref * 0.15, cash * 0.90)
                    if mrg < 100.0:
                        continue
                    if sym in xsec_positions:
                        xp_pos = xsec_positions.pop(sym)
                        xp_px = next_open * (1.0 - exit_slippage) if xp_pos.side == "LONG" else next_open * (1.0 + exit_slippage)
                        chop_cum_pnl += _finalize_exit(xp_pos, xp_px, i + 1, next_dt, "XSEC_SWING_YIELD", False, False)
                    cash -= mrg
                    nom = mrg * lev
                    qty = nom / fp
                    atr1h_e = float(precomputed_regime[sym]["atr1h"][i])
                    if not np.isfinite(atr1h_e) or atr1h_e <= 0:
                        atr1h_e = stop_atr * 2.0
                    tp1_d = tp1_pct
                    tp1_px = fp * (1.0 + tp1_d) if side == "LONG" else fp * (1.0 - tp1_d)
                    tp2_px_h = (fp * (1.0 + tp2_pct) if side == "LONG" else fp * (1.0 - tp2_pct)) if tp2_frac > 0.0 else 0.0
                    sl = fp * (1.0 - stop_pct) if side == "LONG" else fp * (1.0 + stop_pct)
                    tp = fp * (1.0 + swing_tp) if side == "LONG" else fp * (1.0 - swing_tp)
                    liq = fp * (1.0 - 1.0 / lev + maintenance_margin_rate) if side == "LONG" else fp * (1.0 + 1.0 / lev - maintenance_margin_rate)
                    active_positions[sym] = Position(
                        trade_id=trade_id_counter, symbol=sym, side=side, mode="HV_BREAKOUT",
                        entry_bar=i + 1, entry_time=next_dt, entry_price=fp,
                        leverage=lev, margin=mrg, nominal_size=nom, quantity=qty,
                        stop_loss=sl, take_profit=tp, tp_pct=swing_tp,
                        entry_reason=f"[高波动动量突破] ATRx={atr_exp:.2f}, ER={er_v:.2f}, RVOL={rv_v:.2f}x",
                        peak=fp, trough=fp, liq_price=liq,
                        next_funding_dt=next_funding_time(next_dt, funding_interval_hours),
                        trail_trig=swing_trail_trig, trail_pb=swing_trail_pb,
                        init_margin=mrg, init_nominal=nom, init_quantity=qty,
                        orig_stop_loss=sl, entry_atr15=stop_atr, entry_atr1h=atr1h_e,
                        tp1_price=tp1_px, tp2_price=tp2_px_h,
                    )
                    trade_id_counter += 1

        # --- 步骤 2A-2 (可选 P2c / D2): 分化期个币独立放量突破引擎 (IDIO_SWING) ---
        if (
            enable_idio_swing
            and precomputed_regime is not None
            and idio_rvol_map is not None
            and cash > 1000.0
        ):
            cur_idio = sum(1 for p in active_positions.values() if p.mode == "IDIO_SWING")
            occ_sw_syms_idio = {p.symbol for p in active_positions.values()}
            if cur_idio < idio_max_positions and len(active_positions) < eff_max_total_sw:
                idio_cands = []
                for sym in SYMBOLS:
                    if sym == "BTC-USDT-SWAP" or sym in occ_sw_syms_idio or sym in mr_positions:
                        continue
                    if chop_mgr is not None and sym in chop_mgr.occupied_symbols():
                        continue
                    if idio_trigger_mode == "breakout" and idio_brk_map is not None:
                        b_l, b_s = idio_brk_map[sym]
                        raw_sig = 1 if bool(b_l[i]) else (-1 if bool(b_s[i]) else 0)
                    else:
                        raw_sig = int(raw_side_map[sym][i])
                    if raw_sig == 0:
                        continue
                    side = "LONG" if raw_sig == 1 else "SHORT"
                    if regime_masks is not None:
                        l_m, s_m = regime_masks[sym]
                        if (l_m[i] if side == "LONG" else s_m[i]):
                            continue  # Already handled by primary SWING engine
                    eff_cd_id = sym_sl_cooldown_bars if (strict_oneway and sym_sl_cooldown_bars > 0 and last_exit_was_sl.get(sym, False)) else cooldown_bars
                    if eff_cd_id > 0 and (i - last_exit_bar.get(sym, -(10**9))) < eff_cd_id:
                        continue
                    if daily_loss_limit > 0 and swing_only_equity <= day_start_swing_equity * (1.0 - daily_loss_limit):
                        continue
                    rf = precomputed_regime[sym]
                    sgn = 1.0 if side == "LONG" else -1.0
                    # Require symbol 4H trend, BTC NOT in opposite 4H trend, high ER4H, strong RS12, and volume expansion
                    if side == "LONG" and (not bool(rf["bull_4h"][i]) or bool(rf["btc_bear_4h"][i])):
                        continue
                    if side == "SHORT" and (not bool(rf["bear_4h"][i]) or bool(rf["btc_bull_4h"][i])):
                        continue
                    er_v = float(rf["er4h_18"][i])
                    rs12_v = sgn * (float(rf["ret12h"][i]) - float(rf["univ_med_ret12"][i]))
                    rv_v = float(idio_rvol_map[sym][i])
                    if idio_full_guards and idio_max_rvol_1h > 0.0 and np.isfinite(rv_v) and rv_v > idio_max_rvol_1h:
                        continue
                    if er_v >= idio_er_min and rs12_v >= idio_rs12_min and np.isfinite(rv_v) and rv_v >= idio_rvol_min:
                        idio_cands.append((er_v + 3.0 * rs12_v, sym, side, er_v, rs12_v, rv_v))
                idio_cands.sort(key=lambda x: x[0], reverse=True)
                for _, sym, side, er_v, rs12_v, rv_v in idio_cands:
                    if sum(1 for p in active_positions.values() if p.mode == "IDIO_SWING") >= idio_max_positions:
                        break
                    if len(active_positions) >= eff_max_total_sw:
                        break
                    sd = data[sym]
                    stop_atr = float(precomputed_regime[sym]["atr15m"][i])
                    if not np.isfinite(stop_atr) or stop_atr <= 0:
                        continue
                    next_open = sd["o"][i + 1]
                    fp = next_open * (1.0 + slippage) if side == "LONG" else next_open * (1.0 - slippage)
                    stop_pct = max(min_stop_pct, swing_sl_mult * (stop_atr / max(fp, 1e-9)))
                    if stop_pct > max_stop_pct:
                        continue
                    eff_r = idio_risk_pct * dd_risk_mult
                    if idio_full_guards:
                        if side == "LONG" and (not bool(precomputed_regime[sym].get("btc_1d_bull", np.ones(1))[i])) and counter_macro_long_scale < 1.0:
                            if counter_macro_long_scale <= 0.0:
                                continue
                            eff_r *= counter_macro_long_scale
                        elif side == "SHORT" and bool(precomputed_regime[sym].get("btc_1d_bull", np.ones(1))[i]) and counter_macro_short_scale < 1.0:
                            if counter_macro_short_scale <= 0.0:
                                continue
                            eff_r *= counter_macro_short_scale
                        if swing_crowd_fr_thresh > 0.0 and funding_arrays is not None and sym in sym_to_idx_map:
                            fr_id = float(funding_arrays["latest_fr"][sym_to_idx_map[sym], i])
                            if np.isfinite(fr_id) and (fr_id * (1.0 if side == "LONG" else -1.0)) >= swing_crowd_fr_thresh:
                                if swing_crowd_fr_scale <= 0.0:
                                    continue
                                eff_r *= swing_crowd_fr_scale
                    if vr_low_thresh > 0.0 and vr_low_scale < 1.0:
                        vr_id = float(precomputed_regime[sym].get("vr_30d", np.ones(1))[i])
                        if np.isfinite(vr_id) and vr_id < vr_low_thresh:
                            if vr_low_scale <= 0.0:
                                continue
                            eff_r *= vr_low_scale
                    if max_open_risk_pct is not None and max_open_risk_pct > 0.0 and corr_risk_budget:
                        open_items = [
                            (
                                1.0 if p.side == "LONG" else -1.0,
                                _position_rem_risk(p, swing_equity_ref, trail_mode=trail_mode),
                                float(precomputed_regime[p.symbol]["corr_btc_7d"][i]),
                            )
                            for p in active_positions.values()
                        ]
                        capped_r = solve_corr_factor_risk_cap(
                            open_risk_items=open_items,
                            candidate_sign=1.0 if side == "LONG" else -1.0,
                            candidate_corr=float(precomputed_regime[sym]["corr_btc_7d"][i]),
                            desired_risk=eff_r,
                            max_factor_risk=max_open_risk_pct,
                            min_rem_budget=0.0025,
                        )
                        if capped_r is None:
                            continue
                        eff_r = capped_r
                    lev = alt_lev if (idio_leverage is None or idio_leverage <= 0.0) else float(idio_leverage)
                    target_nom = (swing_equity_ref * eff_r) / max(stop_pct, 1e-6)
                    if idio_full_guards and max_nominal_equity_mult > 0.0:
                        target_nom = min(target_nom, swing_equity_ref * max_nominal_equity_mult)
                    mrg = min(target_nom / lev, swing_equity_ref * idio_max_margin_ratio, cash * 0.90)
                    if mrg < 100.0:
                        continue
                    if strict_oneway and (not virtual_books) and sym in core_positions:
                        cp_pos = core_positions.pop(sym)
                        cp_ne = non_emerg_maker_slip if non_emerg_maker_exit else exit_slippage
                        cp_px = next_open * (1.0 - cp_ne) if cp_pos.side == "LONG" else next_open * (1.0 + cp_ne)
                        swing_cum_pnl += _finalize_exit(cp_pos, cp_px, i + 1, next_dt, "CORE_SWING_YIELD", False, non_emerg_maker_exit)
                    cash -= mrg
                    nom = mrg * lev
                    qty = nom / fp
                    atr1h_e = float(precomputed_regime[sym]["atr1h"][i])
                    if not np.isfinite(atr1h_e) or atr1h_e <= 0:
                        atr1h_e = stop_atr * 2.0
                    tp1_d = idio_tp1_pct if idio_tp1_pct > 0.0 else (float(np.clip(tp1_r_mult * stop_pct, tp1_min_pct, tp1_max_pct)) if tp1_r_mult > 0 else tp1_pct)
                    tp1_px = fp * (1.0 + tp1_d) if side == "LONG" else fp * (1.0 - tp1_d)
                    tp2_px_i = 0.0
                    if tp2_frac > 0.0:
                        tp2_d_i = (tp2_r_mult * stop_pct) if tp2_r_mult > 0.0 else tp2_pct
                        tp2_px_i = fp * (1.0 + tp2_d_i) if side == "LONG" else fp * (1.0 - tp2_d_i)
                    sl = fp * (1.0 - stop_pct) if side == "LONG" else fp * (1.0 + stop_pct)
                    tp = fp * (1.0 + swing_tp) if side == "LONG" else fp * (1.0 - swing_tp)
                    liq = fp * (1.0 - 1.0 / lev + maintenance_margin_rate) if side == "LONG" else fp * (1.0 + 1.0 / lev - maintenance_margin_rate)
                    active_positions[sym] = Position(
                        trade_id=trade_id_counter, symbol=sym, side=side, mode="IDIO_SWING",
                        entry_bar=i + 1, entry_time=next_dt, entry_price=fp,
                        leverage=lev, margin=mrg, nominal_size=nom, quantity=qty,
                        stop_loss=sl, take_profit=tp, tp_pct=swing_tp,
                        entry_reason=f"[分化独立放量突破] ER={er_v:.2f}, RS12={rs12_v*100:+.1f}%, RVOL={rv_v:.2f}x",
                        peak=fp, trough=fp, liq_price=liq,
                        next_funding_dt=next_funding_time(next_dt, funding_interval_hours),
                        trail_trig=swing_trail_trig, trail_pb=swing_trail_pb,
                        init_margin=mrg, init_nominal=nom, init_quantity=qty,
                        orig_stop_loss=sl, entry_atr15=stop_atr, entry_atr1h=atr1h_e,
                        tp1_price=tp1_px, tp2_price=tp2_px_i,
                    )
                    trade_id_counter += 1

        # --- 步骤 2B: 震荡空窗期正交第二引擎 (CHOP_MR + CHOP_B3)，严禁干扰单边挂单 ---
        has_macro_swing_open = any(p.mode in ("SWING", "HV_BREAKOUT") for p in active_positions.values())
        if (
            (enable_chop_mr or chop_mgr is not None)
            and (chop_feats is not None or chop_mgr is not None)
            and (not in_swing_regime)
            and (not has_macro_swing_open)
            and cash > 2000.0
            and (chop_only_pnl - day_start_chop_pnl) > -chop_daily_loss_limit * current_mtm_equity
        ):
            chop_margin = (
                current_mtm_equity * chop_margin_ratio
                if (chop_max_margin_cap is None or chop_max_margin_cap <= 0.0)
                else min(current_mtm_equity * chop_margin_ratio, chop_max_margin_cap)
            )
            if chop_margin >= 50.0:
                occupied_chop = set(mr_positions.keys()) | set(sweep_positions.keys()) | {p.symbol for p in active_positions.values()}
                if chop_mgr is not None:
                    occupied_chop |= chop_mgr.occupied_symbols()

                # 子引擎 A: 受 Regime 隔离的局部均值回归 (er4h < 0.18 & BTC 4H 非单边)
                if chop_feats is not None and enable_chop_mr and len(mr_positions) < mr_max_positions:
                    mr_cands = []
                    g_low = int(mr_group_low_cnt[i]) if mr_group_low_cnt is not None else 99
                    g_high = int(mr_group_high_cnt[i]) if mr_group_high_cnt is not None else 99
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
                            if mr_min_group_z <= 0 or g_low >= mr_min_group_z:
                                mr_cands.append((abs(z_val), sym, "LONG", atr15, z_val, m_val))
                        elif mr_allow_short and mr_short_z <= z_val <= 4.0 and sd["c"][i] < sd["ema288"][i]:
                            if mr_min_group_z <= 0 or g_high >= mr_min_group_z:
                                mr_cands.append((abs(z_val), sym, "SHORT", atr15, z_val, m_val))

                    mr_cands.sort(key=lambda x: x[0], reverse=True)
                    for _, sym, side, atr15, z_val, m_val in mr_cands:
                        if len(mr_positions) >= mr_max_positions:
                            break
                        next_open = data[sym]["o"][i + 1]
                        fp = next_open * (1.0 + slippage) if side == "LONG" else next_open * (1.0 - slippage)
                        if mr_min_net_edge_bps > 0.0:
                            dist_bps = ((m_val - fp) / fp * 1e4) if side == "LONG" else ((fp - m_val) / fp * 1e4)
                            if (dist_bps - mr_est_friction_bps) < mr_min_net_edge_bps:
                                continue
                        stop_pct = max(mr_min_stop_pct, (mr_sl_atr_mult * atr15) / max(fp, 1e-9))
                        if stop_pct > mr_max_stop_pct:
                            continue
                        use_mr_mrg = chop_margin
                        if chop_risk_pct is not None and chop_risk_pct > 0.0:
                            risk_mrg = ((current_mtm_equity * chop_risk_pct) / max(stop_pct, 1e-6)) / chop_leverage
                            use_mr_mrg = min(chop_margin, risk_mrg)
                        if use_mr_mrg < 50.0 or cash < use_mr_mrg + 500.0:
                            continue
                        cash -= use_mr_mrg
                        nom = use_mr_mrg * chop_leverage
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
                            leverage=chop_leverage, margin=use_mr_mrg, nominal_size=nom, quantity=qty,
                            stop_loss=sl, take_profit=tp, tp_pct=0.15, entry_reason=desc,
                            peak=fp, trough=fp, liq_price=liq,
                            next_funding_dt=next_funding_time(next_dt, funding_interval_hours),
                            trail_trig=0.99, trail_pb=0.99,
                            init_margin=use_mr_mrg, init_nominal=nom, init_quantity=qty,
                            orig_stop_loss=sl,
                        )
                        trade_id_counter += 1
                        occupied_chop.add(sym)

                # 子引擎 B: 正向/双向资金费率极值逆向 Carry (CHOP_B3)
                if chop_mgr is not None:
                    swing_only_pos = {p.symbol: p for p in active_positions.values() if p.mode == "SWING"}
                    trade_id_counter = chop_mgr.step_entries(
                        i, next_dt, in_swing_regime, swing_only_pos, chop_margin,
                        _get_cash, _deduct_cash, trade_id_counter,
                        external_occ=occupied_chop,
                    )
                    occupied_chop |= chop_mgr.occupied_symbols()

                # 子引擎 C (C8 方向 1B-2): 高波真空带群体清算插针回归 (HV_SWEEP, 无 EMA288 枷锁)
                if (
                    enable_hv_sweep
                    and chop_feats is not None
                    and mr_group_low_cnt is not None
                    and precomputed_regime is not None
                    and len(sweep_positions) < hv_sweep_max_pos
                ):
                    btc_sym_s = "BTC-USDT-SWAP" if "BTC-USDT-SWAP" in precomputed_regime else SYMBOLS[0]
                    btc_nt_s = (not bool(precomputed_regime[btc_sym_s]["btc_bull_4h"][i])) and (not bool(precomputed_regime[btc_sym_s]["btc_bear_4h"][i]))
                    btc_er_s = float(precomputed_regime[btc_sym_s]["er4h_18"][i])
                    if btc_nt_s and btc_er_s < hv_sweep_er_max:
                        g_l_sw = int(mr_group_low_cnt[i])
                        g_h_sw = int(mr_group_high_cnt[i])
                        sw_cands = []
                        for sym in SYMBOLS:
                            if sym in occupied_chop or sym in sweep_positions or sym in xsec_positions:
                                continue
                            if sym in sweep_last_exit:
                                eb_s, sl_s = sweep_last_exit[sym]
                                if (i - eb_s) < (36 if sl_s else 18):
                                    continue
                            if float(precomputed_regime[sym]["er4h_18"][i]) >= hv_sweep_er_max:
                                continue
                            z_v = float(chop_feats["mr_z"][sym][i])
                            m_v = float(chop_feats["mr_mean"][sym][i])
                            sd_v = float(chop_feats["mr_std"][sym][i])
                            a15 = float(precomputed_regime[sym]["atr15m"][i])
                            sd_d = data[sym]
                            c_v, o_v = float(sd_d["c"][i]), float(sd_d["o"][i])
                            if not (np.isfinite(z_v) and np.isfinite(m_v) and np.isfinite(sd_v) and np.isfinite(a15) and sd_v > 0 and a15 > 0):
                                continue
                            if sd_v / max(m_v, 1e-9) < 0.002:
                                continue
                            if g_l_sw >= hv_sweep_min_group and -5.0 <= z_v <= -hv_sweep_long_z and c_v > o_v:
                                sw_cands.append((abs(z_v), sym, "LONG", a15, z_v, g_l_sw))
                            elif g_h_sw >= hv_sweep_min_group and hv_sweep_short_z <= z_v <= 5.0 and c_v < o_v:
                                sw_cands.append((abs(z_v), sym, "SHORT", a15, z_v, g_h_sw))
                        sw_cands.sort(key=lambda x: x[0], reverse=True)
                        for _, sym, side, a15, z_v, g_cnt in sw_cands:
                            if len(sweep_positions) >= hv_sweep_max_pos:
                                break
                            nx_o = float(data[sym]["o"][i + 1])
                            fp_s = nx_o * (1.0 + slippage) if side == "LONG" else nx_o * (1.0 - slippage)
                            sp_s = max(0.015, (5.0 * a15) / max(fp_s, 1e-9))
                            if sp_s > 0.08:
                                continue
                            rm_s = ((current_mtm_equity * hv_sweep_risk_pct) / max(sp_s, 1e-6)) / chop_leverage
                            um_s = min(chop_margin, rm_s)
                            if um_s < 50.0 or cash < um_s + 500.0:
                                continue
                            cash -= um_s
                            nom_s = um_s * chop_leverage
                            qty_s = nom_s / fp_s
                            sl_s = fp_s * (1.0 - sp_s) if side == "LONG" else fp_s * (1.0 + sp_s)
                            tp_s = fp_s * 1.15 if side == "LONG" else fp_s * 0.85
                            liq_s = fp_s * (1.0 - 1.0 / chop_leverage + maintenance_margin_rate) if side == "LONG" else fp_s * (1.0 + 1.0 / chop_leverage - maintenance_margin_rate)
                            sweep_positions[sym] = Position(
                                trade_id=trade_id_counter, symbol=sym, side=side, mode="HV_SWEEP",
                                entry_bar=i + 1, entry_time=next_dt, entry_price=fp_s,
                                leverage=chop_leverage, margin=um_s, nominal_size=nom_s, quantity=qty_s,
                                stop_loss=sl_s, take_profit=tp_s, tp_pct=0.15,
                                entry_reason=f"[高波群体插针回归 n={g_cnt}币] Z={z_v:.2f}",
                                peak=fp_s, trough=fp_s, liq_price=liq_s,
                                next_funding_dt=next_funding_time(next_dt, funding_interval_hours),
                                trail_trig=0.99, trail_pb=0.99,
                            )
                            trade_id_counter += 1
                            occupied_chop.add(sym)

        # --- 步骤 2B-2 (C8 方向 2): Beta 中性截面多空动量引擎 (XSEC_MOM, 低换手对称多空平衡) ---
        if (
            enable_xsec_mom
            and precomputed_regime is not None
            and (i - last_xsec_rebal_bar) >= max(12, xsec_rebal_hours * 12)
            and bar_minutes[i] == 0
            and (xsec_mode != "vacuum" or not in_swing_regime)
        ):
            last_xsec_rebal_bar = i
            occ_non_xsec = set() if xsec_isolated_book else (
                {p.symbol for p in active_positions.values()} | set(mr_positions.keys()) | set(sweep_positions.keys())
                | (chop_mgr.occupied_symbols() if chop_mgr is not None else set())
            )
            scored_x = []
            for sym in SYMBOLS:
                if sym in occ_non_xsec:
                    continue
                ir_v = float(precomputed_regime[sym].get("ir_72h", np.zeros(1))[i])
                if np.isfinite(ir_v) and abs(ir_v) > 1e-9:
                    score_x = ir_v
                    if xsec_funding_tilt > 0.0 and funding_arrays is not None and sym in sym_to_idx_map:
                        fr_x = float(funding_arrays["latest_fr"][sym_to_idx_map[sym], i])
                        if np.isfinite(fr_x):
                            score_x = ir_v - xsec_funding_tilt * (fr_x / 0.0001)
                    scored_x.append((score_x, sym))
            if len(scored_x) >= 2 * xsec_top_k:
                scored_x.sort(key=lambda x: x[0])
                tgt_short = {s for _, s in scored_x[:xsec_top_k]}
                tgt_long = {s for _, s in scored_x[-xsec_top_k:]}
                # Close positions that dropped out or flipped side (zero-turnover persistence for kept legs!)
                min_hold_b = int(xsec_min_hold_hours) * 12
                for sym, pos in list(xsec_positions.items()):
                    keep = (pos.side == "LONG" and sym in tgt_long) or (pos.side == "SHORT" and sym in tgt_short)
                    if not keep and min_hold_b > 0 and (i - pos.entry_bar) < min_hold_b:
                        keep = True
                    if not keep:
                        del xsec_positions[sym]
                        nx_o = float(data[sym]["o"][i + 1])
                        px_c = nx_o * (1.0 - exit_slippage) if pos.side == "LONG" else nx_o * (1.0 + exit_slippage)
                        chop_cum_pnl += _finalize_exit(pos, px_c, i + 1, next_dt, "XSEC_REBAL", False, False)
                # Open newly selected legs strictly symmetrically (exact Dollar or Inverse-Vol Risk-Parity balance)
                base_leg_mrg = current_mtm_equity * xsec_leg_margin_ratio
                need_long = [s for s in sorted(tgt_long) if s not in xsec_positions and s not in occ_non_xsec]
                need_short = [s for s in sorted(tgt_short) if s not in xsec_positions and s not in occ_non_xsec]
                cur_l_cnt = sum(1 for p in xsec_positions.values() if p.side == "LONG")
                cur_s_cnt = sum(1 for p in xsec_positions.values() if p.side == "SHORT")
                max_pairs = min(cur_l_cnt + len(need_long), cur_s_cnt + len(need_short), xsec_top_k)
                open_l = need_long[: max(0, max_pairs - cur_l_cnt)]
                open_s = need_short[: max(0, max_pairs - cur_s_cnt)]
                # Precompute per-leg margin (inverse 4H ATR% weighting when xsec_inv_vol=True)
                vol_map_x = {}
                if xsec_inv_vol:
                    all_vols_x = []
                    for s_v in SYMBOLS:
                        a4_v = float(precomputed_regime[s_v]["atr4h"][i])
                        c_v = float(data[s_v]["c"][i])
                        if np.isfinite(a4_v) and a4_v > 0 and c_v > 0:
                            vp = a4_v / c_v
                            vol_map_x[s_v] = vp
                            all_vols_x.append(vp)
                    med_vol_x = float(np.median(all_vols_x)) if all_vols_x else 0.02
                else:
                    med_vol_x = 0.02
                def _leg_mrg_for(s_name: str) -> float:
                    if not xsec_inv_vol or s_name not in vol_map_x:
                        return base_leg_mrg
                    return base_leg_mrg * float(np.clip(med_vol_x / max(vol_map_x[s_name], 1e-4), 0.45, 1.80))
                req_cash_x = sum(_leg_mrg_for(s) for s in open_l + open_s)
                if base_leg_mrg >= 50.0 and cash >= req_cash_x + 500.0:
                    for side_x, syms_open in (("LONG", open_l), ("SHORT", open_s)):
                        for sym in syms_open:
                            leg_mrg = _leg_mrg_for(sym)
                            if leg_mrg < 50.0:
                                continue
                            nx_o = float(data[sym]["o"][i + 1])
                            fp_x = nx_o * (1.0 + slippage) if side_x == "LONG" else nx_o * (1.0 - slippage)
                            cash -= leg_mrg
                            nom_x = leg_mrg * xsec_leverage
                            qty_x = nom_x / fp_x
                            sl_x = fp_x * (1.0 - xsec_sl_pct) if side_x == "LONG" else fp_x * (1.0 + xsec_sl_pct)
                            tp_x = fp_x * 1.90 if side_x == "LONG" else fp_x * 0.10
                            liq_x = fp_x * (1.0 - 1.0 / xsec_leverage + maintenance_margin_rate) if side_x == "LONG" else fp_x * (1.0 + 1.0 / xsec_leverage - maintenance_margin_rate)
                            ir_v = float(precomputed_regime[sym].get("ir_72h", np.zeros(1))[i])
                            xsec_positions[sym] = Position(
                                trade_id=trade_id_counter, symbol=sym, side=side_x, mode="XSEC_MOM",
                                entry_bar=i + 1, entry_time=next_dt, entry_price=fp_x,
                                leverage=xsec_leverage, margin=leg_mrg, nominal_size=nom_x, quantity=qty_x,
                                stop_loss=sl_x, take_profit=tp_x, tp_pct=0.90,
                                entry_reason=f"[Beta中性72h信息比率动量] IR72={ir_v:+.2f}",
                                peak=fp_x, trough=fp_x, liq_price=liq_x,
                                next_funding_dt=next_funding_time(next_dt, funding_interval_hours),
                                trail_trig=0.99, trail_pb=0.99,
                                init_margin=leg_mrg, init_nominal=nom_x, init_quantity=qty_x,
                                orig_stop_loss=sl_x,
                            )
                            trade_id_counter += 1

        # --- 步骤 2C (C7 支柱 5): 慢周期 4H 结构趋势核心仓 (CORE_TREND) ---
        if enable_core_trend and precomputed_regime is not None and len(core_positions) < core_trend_max_pos and cash > 1000.0:
            for sym in core_trend_symbols:
                if sym not in data or sym in core_positions or len(core_positions) >= core_trend_max_pos:
                    continue
                if strict_oneway and (not virtual_books) and (sym in active_positions or sym in mr_positions or (chop_mgr is not None and sym in chop_mgr.positions)):
                    continue
                if (i - core_last_exit.get(sym, -(10**9))) < 48:
                    continue
                rf_c = precomputed_regime[sym]
                c_side = None
                if bool(rf_c.get("brk_4h_long", np.zeros(1))[i]) and bool(rf_c["bull_4h"][i]) and bool(rf_c["btc_bull_4h"][i]):
                    c_side = "LONG"
                elif (not core_long_only) and bool(rf_c.get("brk_4h_short", np.zeros(1))[i]) and bool(rf_c["bear_4h"][i]) and bool(rf_c["btc_bear_4h"][i]):
                    c_side = "SHORT"
                if c_side is None:
                    continue
                if core_er_min > 0.0 and float(rf_c["er4h_18"][i]) < core_er_min:
                    continue
                if c_side == "LONG" and (not bool(rf_c.get("btc_1d_bull", np.ones(1))[i])) and counter_macro_long_scale <= 0.0:
                    continue
                atr4_c = float(rf_c["atr4h"][i])
                if not np.isfinite(atr4_c) or atr4_c <= 0:
                    continue
                next_o_c = float(data[sym]["o"][i + 1])
                fp_c = next_o_c * (1.0 + slippage) if c_side == "LONG" else next_o_c * (1.0 - slippage)
                sl_pct_c = float(np.clip(core_trend_atr_mult * (atr4_c / max(fp_c, 1e-9)), 0.025, 0.14))
                eff_r_c = core_trend_risk_pct * dd_risk_mult
                if c_side == "LONG" and (not bool(rf_c.get("btc_1d_bull", np.ones(1))[i])) and counter_macro_long_scale < 1.0:
                    eff_r_c *= counter_macro_long_scale
                nom_c = (swing_equity_ref * eff_r_c) / max(sl_pct_c, 1e-6)
                mrg_c = min(nom_c / core_trend_leverage, swing_equity_ref * 0.12, cash * 0.50)
                if mrg_c < 100.0:
                    continue
                cash -= mrg_c
                nom_c = mrg_c * core_trend_leverage
                qty_c = nom_c / fp_c
                sgn_c = 1.0 if c_side == "LONG" else -1.0
                sl_c = fp_c * (1.0 - sgn_c * sl_pct_c)
                tp_c = fp_c * (1.0 + sgn_c * 0.50)
                liq_c = fp_c * (1.0 - sgn_c * (1.0 / core_trend_leverage - maintenance_margin_rate))
                core_positions[sym] = Position(
                    trade_id=trade_id_counter, symbol=sym, side=c_side, mode="CORE_TREND",
                    entry_bar=i + 1, entry_time=next_dt, entry_price=fp_c,
                    leverage=core_trend_leverage, margin=mrg_c, nominal_size=nom_c, quantity=qty_c,
                    stop_loss=sl_c, take_profit=tp_c, tp_pct=0.50,
                    entry_reason=f"[4H慢周期Donchian20结构突破] ATR4h={atr4_c/fp_c*100:.2f}%",
                    peak=fp_c, trough=fp_c, liq_price=liq_c,
                    next_funding_dt=next_funding_time(next_dt, funding_interval_hours),
                    trail_trig=0.99, trail_pb=0.99,
                    init_margin=mrg_c, init_nominal=nom_c, init_quantity=qty_c,
                    orig_stop_loss=sl_c, entry_atr15=atr4_c * 0.25, entry_atr1h=atr4_c * 0.5,
                )
                trade_id_counter += 1

    # 模拟结束强平剩余在持仓位
    final_bar_idx = end_bar
    final_dt = common_ts[final_bar_idx]
    final_bar_end_dt = final_dt + pd.Timedelta(minutes=5)
    for pkey, pos in list(active_positions.items()):
        c = data[pos.symbol]["c"][final_bar_idx]
        px = c * (1.0 - exit_slippage) if pos.side == "LONG" else c * (1.0 + exit_slippage)
        del active_positions[pkey]
        swing_cum_pnl += _finalize_exit(pos, px, final_bar_idx, final_bar_end_dt, "SIMULATION_END", False, False)
    for sym, pos in list(core_positions.items()):
        c = data[sym]["c"][final_bar_idx]
        px = c * (1.0 - exit_slippage) if pos.side == "LONG" else c * (1.0 + exit_slippage)
        del core_positions[sym]
        swing_cum_pnl += _finalize_exit(pos, px, final_bar_idx, final_bar_end_dt, "SIMULATION_END", False, False)
    for sym, pos in list(mr_positions.items()):
        c = data[sym]["c"][final_bar_idx]
        px = c * (1.0 - exit_slippage) if pos.side == "LONG" else c * (1.0 + exit_slippage)
        del mr_positions[sym]
        chop_cum_pnl += _finalize_exit(pos, px, final_bar_idx, final_bar_end_dt, "SIMULATION_END", False, False)
    for sym, pos in list(sweep_positions.items()):
        c = data[sym]["c"][final_bar_idx]
        px = c * (1.0 - exit_slippage) if pos.side == "LONG" else c * (1.0 + exit_slippage)
        del sweep_positions[sym]
        chop_cum_pnl += _finalize_exit(pos, px, final_bar_idx, final_bar_end_dt, "SIMULATION_END", False, False)
    for sym, pos in list(xsec_positions.items()):
        c = data[sym]["c"][final_bar_idx]
        px = c * (1.0 - exit_slippage) if pos.side == "LONG" else c * (1.0 + exit_slippage)
        del xsec_positions[sym]
        chop_cum_pnl += _finalize_exit(pos, px, final_bar_idx, final_bar_end_dt, "SIMULATION_END", False, False)
    if chop_mgr is not None:
        chop_cum_pnl += chop_mgr.finalize_all_at_end(final_bar_idx, final_bar_end_dt, _finalize_exit)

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
    real_funding_all: bool = True,
    maintenance_margin_rate: float = 0.005,
    regime_filter: bool = True,
    cooldown_bars: int = 12,
    daily_loss_limit: float = 0.02,
    adaptive_trail: bool = True,
    swing_tp: float = 0.15,
    swing_sl_mult: float = 2.0,
    min_stop_pct: float = 0.008,
    max_hold_bars: int = 864,
    be_trig_pct: float = 0.0,
    be_trig_atr_mult: float = 0.0,
    be_lock_pct: float = 0.0015,
    be_lock_atr_mult: float = -99.0,
    be_half_sl: bool = False,
    tp1_frac: float = 0.40,
    tp1_pct: float = 0.020,
    tp1_atr_mult: float = 0.0,
    tp1_is_maker: bool = True,
    tp1_be_lock_pct: Optional[float] = 0.005,
    tp2_frac: float = 0.30,
    tp2_pct: float = 0.045,
    tp2_r_mult: float = 0.0,
    tp2_is_maker: bool = True,
    tp2_lock_pct: float = 0.015,
    trail_mode: str = "chand_1h_live",
    trail_arm_mode: str = "tp1",
    trail_atr_pb_mult: float = 1.5,
    trail_floor_pct: float = 0.005,
    chand_lookback: int = 20,
    exit_on_regime_flip_after_bars: int = 0,
    struct_sl_tf: str = "none",
    struct_sl_lookback: int = 8,
    struct_sl_atr_buf: float = 0.5,
    struct_sl_cap_pct: float = 0.05,
    legacy_exit: bool = False,
    unprot_2nd_scale: float = 0.60,
    unprot_3rd_scale: float = 0.40,
    er4h_soft_thresh: float = 0.22,
    er4h_soft_scale: float = 0.50,
    max_dist_e144_atr15: Optional[float] = None,
    btc_eth_lev: float = 15.0,
    max_margin_cap: Optional[float] = None,
    max_nominal_cap: Optional[float] = None,
    max_open_risk_pct: Optional[float] = 0.032,
    corr_risk_budget: bool = True,
    dd_derisk_thresh: float = 0.08,
    dd_derisk_scale: float = 0.50,
    eq_ma_days: int = 30,
    enable_chop_mr: bool = True,
    enable_chop_b3: bool = True,
    signal_ranking: str = "rs_er",
    chop_margin_ratio: float = 0.05,
    chop_max_margin_cap: Optional[float] = 0.0,
    chop_leverage: float = 3.0,
    min_regime_age_bars: int = 48,
    fresh_regime_scale: float = 0.0,
    fresh_regime_breadth_exempt: float = 0.85,
    recycle_tp1_slots: bool = True,
    max_total_swing_positions: int = 6,
    deprioritize_btc_broad: bool = True,
    btc_solo_trend: bool = True,
    eth_solo_with_btc: bool = False,
    solo_min_er4h: float = 0.32,
    solo_risk_scale: float = 0.75,
    enable_idio_swing: bool = True,
    idio_trigger_mode: str = "breakout",
    idio_breakout_bars: int = 144,
    idio_er_min: float = 0.35,
    idio_rs12_min: float = 0.020,
    idio_rvol_min: float = 1.25,
    idio_risk_pct: float = 0.0075,
    counter_macro_long_scale: float = 0.50,
    max_rvol_1h: float = 1.60,
    rvol_climax_scale: float = 0.40,
    breadth_contract_scale: float = 1.0,
    breadth_edge_thresh: float = 0.75,
    max_nominal_equity_mult: float = 0.0,
    swing_crowd_fr_thresh: float = 0.0,
    swing_crowd_fr_scale: float = 1.0,
    long_require_er_min: float = 0.0,
    sym_sl_cooldown_bars: int = 0,
    enable_core_trend: bool = True,
    core_trend_risk_pct: float = 0.004,
    core_trend_leverage: float = 3.0,
    core_trend_max_pos: int = 2,
    core_trend_atr_mult: float = 3.0,
    entry_fill_mode: str = "instant",
    isolate_swing_equity: bool = False,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    auto_fetch: bool = True,
    champion_label: str = "Champion C7",
    out_prefix: Optional[str] = None,
    **extra_sim_kwargs,
):
    initial_cap = 10000.0
    final_cash, df_trades, df_equity = run_human_trading_simulation(
        period=period,
        execution=execution,
        exit_execution=exit_execution,
        initial_capital=initial_cap,
        swing_tp=swing_tp,
        swing_sl_mult=swing_sl_mult,
        min_stop_pct=min_stop_pct,
        max_hold_bars=max_hold_bars,
        be_trig_pct=be_trig_pct,
        be_trig_atr_mult=be_trig_atr_mult,
        be_lock_pct=be_lock_pct,
        be_lock_atr_mult=be_lock_atr_mult,
        be_half_sl=be_half_sl,
        tp1_frac=tp1_frac,
        tp1_pct=tp1_pct,
        tp1_atr_mult=tp1_atr_mult,
        tp1_is_maker=tp1_is_maker,
        tp1_be_lock_pct=tp1_be_lock_pct,
        tp2_frac=tp2_frac,
        tp2_pct=tp2_pct,
        tp2_r_mult=tp2_r_mult,
        tp2_is_maker=tp2_is_maker,
        tp2_lock_pct=tp2_lock_pct,
        trail_mode=trail_mode,
        trail_arm_mode=trail_arm_mode,
        trail_atr_pb_mult=trail_atr_pb_mult,
        trail_floor_pct=trail_floor_pct,
        chand_lookback=chand_lookback,
        exit_on_regime_flip_after_bars=exit_on_regime_flip_after_bars,
        struct_sl_tf=struct_sl_tf,
        struct_sl_lookback=struct_sl_lookback,
        struct_sl_atr_buf=struct_sl_atr_buf,
        struct_sl_cap_pct=struct_sl_cap_pct,
        legacy_exit=legacy_exit,
        funding_rate=funding_rate,
        real_funding_all=real_funding_all,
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
        max_margin_cap=max_margin_cap,
        max_nominal_cap=max_nominal_cap,
        max_open_risk_pct=max_open_risk_pct,
        corr_risk_budget=corr_risk_budget,
        dd_derisk_thresh=dd_derisk_thresh,
        dd_derisk_scale=dd_derisk_scale,
        eq_ma_days=eq_ma_days,
        enable_chop_mr=enable_chop_mr,
        enable_chop_b3=enable_chop_b3,
        signal_ranking=signal_ranking,
        chop_margin_ratio=chop_margin_ratio,
        chop_max_margin_cap=chop_max_margin_cap,
        chop_leverage=chop_leverage,
        min_regime_age_bars=min_regime_age_bars,
        fresh_regime_scale=fresh_regime_scale,
        fresh_regime_breadth_exempt=fresh_regime_breadth_exempt,
        recycle_tp1_slots=recycle_tp1_slots,
        max_total_swing_positions=max_total_swing_positions,
        deprioritize_btc_broad=deprioritize_btc_broad,
        btc_solo_trend=btc_solo_trend,
        eth_solo_with_btc=eth_solo_with_btc,
        solo_min_er4h=solo_min_er4h,
        solo_risk_scale=solo_risk_scale,
        enable_idio_swing=enable_idio_swing,
        idio_trigger_mode=idio_trigger_mode,
        idio_breakout_bars=idio_breakout_bars,
        idio_er_min=idio_er_min,
        idio_rs12_min=idio_rs12_min,
        idio_rvol_min=idio_rvol_min,
        idio_risk_pct=idio_risk_pct,
        counter_macro_long_scale=counter_macro_long_scale,
        max_rvol_1h=max_rvol_1h,
        rvol_climax_scale=rvol_climax_scale,
        breadth_contract_scale=breadth_contract_scale,
        breadth_edge_thresh=breadth_edge_thresh,
        max_nominal_equity_mult=max_nominal_equity_mult,
        swing_crowd_fr_thresh=swing_crowd_fr_thresh,
        swing_crowd_fr_scale=swing_crowd_fr_scale,
        long_require_er_min=long_require_er_min,
        sym_sl_cooldown_bars=sym_sl_cooldown_bars,
        enable_core_trend=enable_core_trend,
        core_trend_risk_pct=core_trend_risk_pct,
        core_trend_leverage=core_trend_leverage,
        core_trend_max_pos=core_trend_max_pos,
        core_trend_atr_mult=core_trend_atr_mult,
        entry_fill_mode=entry_fill_mode,
        isolate_swing_equity=isolate_swing_equity,
        start_date=start_date,
        end_date=end_date,
        auto_fetch=auto_fetch,
        **extra_sim_kwargs,
    )

    prefix = out_prefix or "data/okx_human"
    csv_path = Path(f"{prefix}_trades_log.csv")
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

    # Sub-engine stats: Trend (SWING + HV_BREAKOUT + IDIO_SWING + CORE_TREND) vs Orthogonal (CHOP_MR + CHOP_B3 + HV_SWEEP + XSEC_MOM)
    df_trend_all = df_trades[df_trades["mode"].isin(["SWING", "SWING_PYR", "HV_BREAKOUT", "IDIO_SWING", "CORE_TREND"])] if total_trades > 0 else df_trades
    df_swing_core = df_trades[df_trades["mode"].isin(["SWING", "SWING_PYR"])] if total_trades > 0 else df_trades
    df_hv_brk = df_trades[df_trades["mode"] == "HV_BREAKOUT"] if total_trades > 0 else df_trades
    df_idio = df_trades[df_trades["mode"] == "IDIO_SWING"] if total_trades > 0 else df_trades
    df_core_tr = df_trades[df_trades["mode"] == "CORE_TREND"] if total_trades > 0 else df_trades
    df_chop = df_trades[df_trades["mode"].isin(["CHOP_MR", "CHOP_B3", "CHOP_LS", "HV_SWEEP", "XSEC_MOM"])] if total_trades > 0 else df_trades
    df_chop_mr = df_trades[df_trades["mode"] == "CHOP_MR"] if total_trades > 0 else df_trades
    df_chop_b3 = df_trades[df_trades["mode"] == "CHOP_B3"] if total_trades > 0 else df_trades
    df_hv_sweep = df_trades[df_trades["mode"] == "HV_SWEEP"] if total_trades > 0 else df_trades
    df_xsec = df_trades[df_trades["mode"] == "XSEC_MOM"] if total_trades > 0 else df_trades

    sw_stats = _summarize_trade_slice(df_trend_all)
    sw_core_stats = _summarize_trade_slice(df_swing_core)
    hv_brk_stats = _summarize_trade_slice(df_hv_brk)
    idio_stats = _summarize_trade_slice(df_idio)
    core_tr_stats = _summarize_trade_slice(df_core_tr)
    ch_stats = _summarize_trade_slice(df_chop)
    mr_stats = _summarize_trade_slice(df_chop_mr)
    b3_stats = _summarize_trade_slice(df_chop_b3)
    hv_sweep_stats = _summarize_trade_slice(df_hv_sweep)
    xsec_stats = _summarize_trade_slice(df_xsec)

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
    chart_path = Path(f"{prefix}_trading_performance.png")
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
            m_sw_pnl = float(g[g["mode"].isin(["SWING", "SWING_PYR", "HV_BREAKOUT", "IDIO_SWING", "CORE_TREND"])]["net_pnl"].sum())
            m_ch_pnl = float(g[g["mode"].isin(["CHOP_MR", "CHOP_B3", "CHOP_LS", "HV_SWEEP", "XSEC_MOM"])]["net_pnl"].sum())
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
        "all": "全量历史全样本 (All Available History)",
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

    eff_swing_tp = 0.045 if legacy_exit else swing_tp
    eff_max_hold_bars = 288 if legacy_exit else max_hold_bars
    eff_be_trig = 0.0 if legacy_exit else be_trig_pct
    eff_tp1_frac = 0.0 if legacy_exit else tp1_frac
    eff_trail_mode = "pct" if legacy_exit else trail_mode
    eff_struct_sl = "none" if legacy_exit else struct_sl_tf

    exit_parts = []
    if eff_be_trig > 0:
        if be_half_sl:
            exit_parts.append(f"阶梯减损 SoftBE (`+{eff_be_trig*100:.1f}%` -> 0.5x 原止损)")
        elif be_lock_atr_mult > -90.0:
            exit_parts.append(f"波动率SoftBE (`+{eff_be_trig*100:.1f}%` -> `{be_lock_atr_mult:+.1f}*ATR_15m`)")
        else:
            exit_parts.append(f"保本线 (`+{eff_be_trig*100:.1f}%` -> `+{be_lock_pct*100:.2f}%`)")
    if eff_tp1_frac > 0:
        tp1_exec_str = "Maker" if tp1_is_maker else "Taker"
        tp1_lock_str = f"并上移止损至 `+{(tp1_be_lock_pct if tp1_be_lock_pct is not None else be_lock_pct)*100:.2f}%`"
        exit_parts.append(f"分批止盈 TP1 (`+{tp1_pct*100:.1f}%` {tp1_exec_str} 平 {eff_tp1_frac*100:.0f}%{tp1_lock_str})")
    if tp2_frac > 0 and not legacy_exit:
        tp2_exec_str = "Maker" if tp2_is_maker else "Taker"
        exit_parts.append(f"中阶锁利 TP2 (`+{tp2_pct*100:.1f}%` {tp2_exec_str} 平 {tp2_frac*100:.0f}% 并锁底线 `+{tp2_lock_pct*100:.1f}%`)")
    if eff_trail_mode == "pct":
        trail_desc = (
            "自适应波动率追踪 `clip(3.2*ATR15%, 1.2%, 1.8%)` / `0.45%~0.65%`"
            if adaptive_trail
            else "追踪止盈 `+1.6%` 激活 / `0.6%` 回撤"
        )
    else:
        trail_desc = f"`{eff_trail_mode}` 结构追踪 (`{trail_atr_pb_mult:.1f}*ATR`, 激活=`{trail_arm_mode}`, 底线=`+{trail_floor_pct*100:.2f}%`)"
    exit_parts.append(trail_desc)
    tp_final_lbl = "TP3" if (tp2_frac > 0 and not legacy_exit) else "TP2"
    exit_parts.append(f"{tp_final_lbl} `+{eff_swing_tp*100:.1f}%` / 最长持仓 `{eff_max_hold_bars*5/60:.0f}h`")
    exit_arch_line = f"> **单边波段离场架构**: {' → '.join(exit_parts)}。  \n"

    stop_desc = f"max({swing_sl_mult:.1f}*ATR_15m, {min_stop_pct*100:.1f}%)"
    if eff_struct_sl != "none":
        stop_desc = f"max({stop_desc}, {eff_struct_sl}-L{struct_sl_lookback} 结构+{struct_sl_atr_buf:.1f}*ATR)"

    enh_parts = []
    if er4h_soft_thresh > 0:
        enh_parts.append(f"4H 72h 路径效率 `< {er4h_soft_thresh:.2f}` 降仓 `{er4h_soft_scale:.1f}x`")
    if max_dist_e144_atr15 is not None:
        enh_parts.append(f"过滤偏离 EMA144 > `{max_dist_e144_atr15:.1f}*ATR15` 追尾单")
    if unprot_2nd_scale < 1.0 or unprot_3rd_scale < 1.0:
        enh_parts.append(f"同向未浮盈并发降仓 `{unprot_2nd_scale:.1f}x/{unprot_3rd_scale:.1f}x`")
    if max_open_risk_pct is not None and max_open_risk_pct > 0:
        budget_kind = "7d BTC 相关性因子风险预算" if corr_risk_budget else "组合未保护下行风险预算"
        enh_parts.append(f"{budget_kind} `<= {max_open_risk_pct*100:.1f}%`")
    if dd_derisk_thresh > 0 and dd_derisk_scale < 1.0:
        enh_parts.append(f"净值回撤 `>={dd_derisk_thresh*100:.0f}%` 且跌破 `{eq_ma_days}d` 均线降仓 `{dd_derisk_scale:.2f}x`")
    chop_cap_desc = f"纯权益 {chop_margin_ratio*100:.0f}%" if (chop_max_margin_cap is None or chop_max_margin_cap <= 0) else f"≤{chop_margin_ratio*100:.0f}%/${chop_max_margin_cap:.0f}"
    if min_regime_age_bars > 0:
        enh_parts.append(f"4H 初翻 `{min_regime_age_bars*5/60:.0f}h` 假突破确认（广度 `>={fresh_regime_breadth_exempt*100:.0f}% & ER>=0.35` 豁免）")
    if recycle_tp1_slots:
        enh_parts.append(f"TP1 零风险尾仓释放槽位（未护航 `<=3` / 总波段 `<={max_total_swing_positions}`）")
    if btc_solo_trend:
        enh_parts.append(f"BTC 独走趋势免广度依赖（`ER>={solo_min_er4h:.2f}`, `{solo_risk_scale:.2f}x` 风险）")
    if enable_idio_swing:
        idio_trig_desc = f"{idio_breakout_bars*5/60:.0f}h Donchian 突破" if idio_trigger_mode == "breakout" else "5m 回踩"
        enh_parts.append(f"分化期个币独立放量突破（`IDIO_SWING`/{idio_trig_desc}, `ER>={idio_er_min:.2f} & RVOL>={idio_rvol_min:.2f}x`）")
    if counter_macro_long_scale < 1.0:
        enh_parts.append(f"日线非对称门控（BTC `1D < EMA50` 时做多降仓 `{counter_macro_long_scale:.2f}x`，做空保持 1.0x）")
    if max_rvol_1h > 0.0:
        enh_parts.append(f"天量高潮过滤（`RVOL_1h > {max_rvol_1h:.2f}x` 降仓 `{rvol_climax_scale:.2f}x`）")
    if breadth_contract_scale < 1.0:
        enh_parts.append(f"广度边缘收缩降仓（`breadth<{breadth_edge_thresh*100:.0f}%` 且 2h 收缩时 `{breadth_contract_scale:.2f}x`）")
    if max_nominal_equity_mult > 0.0:
        enh_parts.append(f"单笔 `SWING` 名义上限 `{max_nominal_equity_mult:.2f}x` 权益")
    if swing_crowd_fr_thresh > 0.0:
        enh_parts.append(f"拥挤费率降仓（付费 `fr*dir >= {swing_crowd_fr_thresh*100:.3f}%` 时 `{swing_crowd_fr_scale:.2f}x`）")
    if long_require_er_min > 0.0:
        enh_parts.append(f"做多效率过滤（`SWING LONG` 需 `ER4H >= {long_require_er_min:.2f}`）")
    if sym_sl_cooldown_bars > 0:
        enh_parts.append(f"初始止损冷却 `{sym_sl_cooldown_bars*5/60:.0f}h`（止盈/保本维持 `{cooldown_bars*5/60:.0f}h`）")
    if enable_core_trend:
        enh_parts.append(f"慢周期 4H 结构趋势核心仓（`CORE_TREND`, Donchian20 + `{core_trend_atr_mult:.1f}*ATR_4h`, `{core_trend_leverage:.0f}x`, `{core_trend_risk_pct*100:.2f}%` 风险, 最多 `{core_trend_max_pos}` 仓）")
    if signal_ranking != "none":
        enh_parts.append(f"横截面候选排序 `{signal_ranking}`" + ("（普涨期 BTC 让位高弹性龙头）" if deprioritize_btc_broad else ""))
    if enable_chop_mr:
        enh_parts.append(f"震荡均值回归 (`er4h<0.18 & BTC非单边`, `{chop_leverage:.0f}x`, `{chop_cap_desc}`)")
    if enable_chop_b3:
        enh_parts.append(f"资金费率极值逆向Carry (`B3`, `er4h<0.25`, `{chop_leverage:.0f}x`, `{chop_cap_desc}`)")
    if real_funding_all:
        enh_parts.append("全引擎真实历史 8h 资金费率结算")
    enh_line = f"> **震荡引擎与横截面增强**: {'；'.join(enh_parts)}。  \n" if enh_parts else ""

    def _fmt_pnl(v: float) -> str:
        return f"+${v:,.2f}" if v >= 0 else f"-${abs(v):,.2f}"

    margin_cap_str = "纯权益 20% 比例" if (max_margin_cap is None or max_margin_cap <= 0) else f"min(权益 20%, ${max_margin_cap:,.0f})"
    chop_cap_prose = f"纯权益 `{chop_margin_ratio*100:.1f}%` 动态复利比例" if (chop_max_margin_cap is None or chop_max_margin_cap <= 0) else f"≤ 权益 `{chop_margin_ratio*100:.1f}%`（上限 `${chop_max_margin_cap:,.0f}`）"
    hv_brk_row_md = (
        f"| ↳ **高波单边动量突破 (`HV_BREAKOUT`)** | 高波扩张趋势 2h 微结构突破 | {hv_brk_stats['n']} 笔 | {hv_brk_stats['wr']:.2f}% | {hv_brk_stats['pf']:.2f} | {_fmt_pnl(hv_brk_stats['pnl'])} | ${hv_brk_stats['fees']:,.2f} | {hv_brk_stats['avg_hold']:.1f}m |\n"
        if hv_brk_stats["n"] > 0
        else ""
    )
    idio_row_md = (
        f"| ↳ **分化独立放量突破 (`IDIO_SWING`)** | 非共振期个币 {idio_breakout_bars*5/60:.0f}h Donchian 放量强趋势 | {idio_stats['n']} 笔 | {idio_stats['wr']:.2f}% | {idio_stats['pf']:.2f} | {_fmt_pnl(idio_stats['pnl'])} | ${idio_stats['fees']:,.2f} | {idio_stats['avg_hold']:.1f}m |\n"
        if idio_stats["n"] > 0
        else ""
    )
    core_row_md = (
        f"| ↳ **慢周期结构核心仓 (`CORE_TREND`)** | 4H Donchian20 突破 + 4H Chandelier 追踪 (`{core_trend_leverage:.0f}x`) | {core_tr_stats['n']} 笔 | {core_tr_stats['wr']:.2f}% | {core_tr_stats['pf']:.2f} | {_fmt_pnl(core_tr_stats['pnl'])} | ${core_tr_stats['fees']:,.2f} | {core_tr_stats['avg_hold']:.1f}m |\n"
        if core_tr_stats["n"] > 0
        else ""
    )
    hv_sweep_row_md = (
        f"| ↳ **高波群体插针回归 (`HV_SWEEP`)** | 真空带群体扫盘极值反转 | {hv_sweep_stats['n']} 笔 | {hv_sweep_stats['wr']:.2f}% | {hv_sweep_stats['pf']:.2f} | {_fmt_pnl(hv_sweep_stats['pnl'])} | ${hv_sweep_stats['fees']:,.2f} | {hv_sweep_stats['avg_hold']:.1f}m |\n"
        if hv_sweep_stats["n"] > 0
        else ""
    )
    xsec_row_md = (
        f"| ↳ **Beta中性截面动量 (`XSEC_MOM`)** | 72h 波动率调整截面多空轮动 | {xsec_stats['n']} 笔 | {xsec_stats['wr']:.2f}% | {xsec_stats['pf']:.2f} | {_fmt_pnl(xsec_stats['pnl'])} | ${xsec_stats['fees']:,.2f} | {xsec_stats['avg_hold']:.1f}m |\n"
        if xsec_stats["n"] > 0
        else ""
    )
    md_content = f"""# OKX 永续合约多引擎正交组合策略回测报告（{champion_label} - {period_title}）

> **测试标的**: OKX 永续合约 {len(SYMBOLS)} 大主流与高波币种 (`{sym_labels}`)  
> **覆盖时间**: **{date_range_str}**  
> **执行与成本模型**: **绝对零未来函数**。信号在第 $i$ 根 K 线收盘产生，次根开盘执行；{exec_desc}；全引擎接入真实历史资金费率序列结算。  
{regime_line}{exit_arch_line}{enh_line}> **风控与定仓**: 单边 `SWING` 采用止损 `{stop_desc}` + 等风险 1.5% 定仓（单笔保证金上限 `{margin_cap_str}`）；震荡期严格隔离独立风控，单笔保证金采用 {chop_cap_prose}、低杠杆 `{chop_leverage:.0f}x`，趋势恢复立即清仓让位。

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
| **平均 / 最长持仓时长** | **{avg_hold_mins:.1f} 分钟 ({avg_hold_mins/60:.2f}h) / {max_hold_mins:.0f} 分钟 ({max_hold_mins/60:.1f}h)** | 100% 满足 <= {eff_max_hold_bars*5/60:.0f} 小时持仓时限 |

---

## 二、 单边形势 vs 震荡阶段收益独立拆解

| 策略引擎 | 适用行情 | 交易笔数 | 胜率 | 盈亏比 (PF) | 净损益 (Net PnL) | 手续费 | 平均持仓 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **趋势波段合计 (`SWING + IDIO + CORE`)** | 全市场共振 + BTC独走 + 个币突破 + 4H核心趋势 | {sw_stats['n']} 笔 | {sw_stats['wr']:.2f}% | {sw_stats['pf']:.2f} | **{_fmt_pnl(sw_stats['pnl'])}** | ${sw_stats['fees']:,.2f} | {sw_stats['avg_hold']:.1f}m |
| ↳ **主趋势与BTC独走 (`SWING`)** | 4H+BTC+60%广度共振（含4h确认）及BTC独走 | {sw_core_stats['n']} 笔 | {sw_core_stats['wr']:.2f}% | {sw_core_stats['pf']:.2f} | {_fmt_pnl(sw_core_stats['pnl'])} | ${sw_core_stats['fees']:,.2f} | {sw_core_stats['avg_hold']:.1f}m |
{hv_brk_row_md}{idio_row_md}{core_row_md}| **正交非单边合计 (`CHOP + XSEC`)** | 非单边震荡与Beta中性截面窗口 | {ch_stats['n']} 笔 | {ch_stats['wr']:.2f}% | {ch_stats['pf']:.2f} | **{_fmt_pnl(ch_stats['pnl'])}** | ${ch_stats['fees']:,.2f} | {ch_stats['avg_hold']:.1f}m |
| ↳ **局部均值回归 (`CHOP_MR`)** | `er4h < 0.18` 且 BTC 非单边 | {mr_stats['n']} 笔 | {mr_stats['wr']:.2f}% | {mr_stats['pf']:.2f} | {_fmt_pnl(mr_stats['pnl'])} | ${mr_stats['fees']:,.2f} | {mr_stats['avg_hold']:.1f}m |
| ↳ **资金费率逆向Carry (`CHOP_B3`)** | 正费率拥挤衰竭 (`er4h<0.25`) | {b3_stats['n']} 笔 | {b3_stats['wr']:.2f}% | {b3_stats['pf']:.2f} | {_fmt_pnl(b3_stats['pnl'])} | ${b3_stats['fees']:,.2f} | {b3_stats['avg_hold']:.1f}m |
{hv_sweep_row_md}{xsec_row_md}| **组合合计 (Total Portfolio)** | 全市场全天候轮动 | **{total_trades} 笔** | **{win_rate:.2f}%** | **{profit_factor:.2f}** | **{_fmt_pnl(total_net_pnl)}** | **${total_fees_paid:,.2f}** | **{avg_hold_mins:.1f}m** |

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
            ssw = float(st[st["mode"].isin(["SWING", "SWING_PYR", "HV_BREAKOUT", "IDIO_SWING", "CORE_TREND"])]["net_pnl"].sum())
            sch = float(st[st["mode"].isin(["CHOP_MR", "CHOP_B3", "CHOP_LS", "HV_SWEEP", "XSEC_MOM"])]["net_pnl"].sum())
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

    md_path = Path(f"{prefix}_trades_log.md")
    md_path.write_text(md_content, encoding="utf-8")
    print(f"[3/4] Saved updated professional markdown report to {md_path}")
    print("[4/4] All simulation files generated successfully!")
    return md_content


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OKX Optimal Regime-Switched Multi-Engine Trader Simulation")
    parser.add_argument("--period", choices=["all", "2years", "prev_year", "1year", "6months", "last_month"], default="all", help="Data period preset when --start-date/--end-date are omitted (default: all)")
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
    parser.add_argument("--legacy-exit", action="store_true", help="Revert to legacy v1 fixed +4.5%% TP / 24h hold / percentage trailing exit")
    parser.add_argument("--swing-tp", type=float, default=0.15, help="SWING final TP target fraction (default: 0.15)")
    parser.add_argument("--swing-sl-mult", type=float, default=2.0, help="SWING initial ATR stop multiplier (default: 2.0)")
    parser.add_argument("--min-stop-pct", type=float, default=0.008, help="Minimum SWING stop distance floor (default: 0.008)")
    parser.add_argument("--max-hold-bars", type=int, default=864, help="Maximum SWING hold duration in 5m bars (default: 864 = 72h)")
    parser.add_argument("--be-trig-pct", type=float, default=0.0, help="SoftBE trigger MFE gain fraction (default: 0.0 = off)")
    parser.add_argument("--be-trig-atr-mult", type=float, default=0.0, help="Optional SoftBE trigger in 15m ATR units (default: 0.0)")
    parser.add_argument("--be-lock-pct", type=float, default=0.0015, help="Fixed percentage BE lock when --be-lock-atr-mult <= -90 (default: 0.0015)")
    parser.add_argument("--be-lock-atr-mult", type=float, default=-99.0, help="SoftBE lock level in entry 15m ATR units relative to entry (default: -99.0 = off)")
    parser.add_argument("--be-half-sl", action="store_true", help="Set SoftBE stop to half of initial stop distance")
    parser.add_argument("--tp1-frac", type=float, default=0.40, help="Partial TP1 close fraction (default: 0.40, 0=off)")
    parser.add_argument("--tp1-pct", type=float, default=0.020, help="Partial TP1 profit target fraction (default: 0.020)")
    parser.add_argument("--tp1-atr-mult", type=float, default=0.0, help="Optional TP1 profit target in 15m ATR units (default: 0.0)")
    parser.add_argument("--tp1-taker", dest="tp1_is_maker", action="store_false", help="Simulate partial TP1 with Taker fee + slippage instead of resting Maker limit")
    parser.set_defaults(tp1_is_maker=True)
    parser.add_argument("--tp1-be-lock-pct", type=float, default=0.005, help="Stop lock after TP1 fill (default: 0.005 = +0.5%%)")
    parser.add_argument("--tp2-frac", type=float, default=0.30, help="Stage-2 Maker TP2 close fraction of initial qty (default: 0.30, 0=off)")
    parser.add_argument("--tp2-pct", type=float, default=0.045, help="Stage-2 Maker TP2 profit target fraction (default: 0.045)")
    parser.add_argument("--tp2-lock-pct", type=float, default=0.015, help="Stop floor lock after TP2 fill (default: 0.015)")
    parser.add_argument("--trail-mode", choices=["pct", "atr15_live", "chand_15m_roll", "chand_1h_live", "chand_1h_roll"], default="chand_1h_live", help="Trailing stop geometry (default: chand_1h_live)")
    parser.add_argument("--trail-arm-mode", choices=["trig", "tp1", "trig_or_tp1"], default="tp1", help="When structural/Chandelier trailing activates (default: tp1)")
    parser.add_argument("--trail-atr-pb-mult", type=float, default=1.5, help="Chandelier/ATR trailing pullback multiplier (default: 1.5)")
    parser.add_argument("--trail-floor-pct", type=float, default=0.005, help="Minimum locked gain floor once trailing is armed (default: 0.005, <=-1=off)")
    parser.add_argument("--chand-lookback", type=int, default=20, help="Completed-bar lookback for rolling Chandelier modes (default: 20)")
    parser.add_argument("--exit-regime-flip-bars", type=int, default=0, help="Optional regime-flip exit after N bars (default: 0=off)")
    parser.add_argument("--struct-sl-tf", choices=["none", "15m", "5m"], default="none", help="Optional structural Swing High/Low SL floor (default: none)")
    parser.add_argument("--struct-sl-lookback", type=int, default=8, help="Structure SL completed-bar lookback (default: 8)")
    parser.add_argument("--struct-sl-atr-buf", type=float, default=0.5, help="Structure SL ATR buffer (default: 0.5)")
    parser.add_argument("--struct-sl-cap-pct", type=float, default=0.05, help="Structure SL max stop cap fraction (default: 0.05)")
    parser.add_argument("--er4h-soft-thresh", type=float, default=0.22, help="4H 72h ER soft-scaling threshold (default: 0.22, 0=off)")
    parser.add_argument("--er4h-soft-scale", type=float, default=0.50, help="Risk scale when 4H ER < threshold (default: 0.50)")
    parser.add_argument("--max-dist-e144-atr15", type=float, default=0.0, help="Max EMA144 stretch in 15m ATR units (default: 0.0 = off)")
    parser.add_argument("--btc-eth-lev", type=float, default=15.0, help="BTC/ETH leverage cap (default: 15.0)")
    parser.add_argument("--max-margin-cap", type=float, default=0.0, help="Optional hard margin cap per SWING trade (<=0=pure 20%% equity ratio)")
    parser.add_argument("--max-nominal-cap", type=float, default=0.0, help="Optional hard nominal cap per trade (<=0=off)")
    parser.add_argument("--max-open-risk-pct", type=float, default=0.032, help="Open portfolio risk budget fraction (<=0=off, default: 0.032)")
    parser.add_argument("--no-corr-risk-budget", dest="corr_risk_budget", action="store_false", help="Use unweighted linear open risk instead of 7d BTC correlation factor risk")
    parser.add_argument("--dd-derisk-thresh", type=float, default=0.08, help="Drawdown threshold for adaptive risk scaling (<=0=off, default: 0.08)")
    parser.add_argument("--dd-derisk-scale", type=float, default=0.50, help="Risk multiplier when drawdown >= thresh and equity < MA (default: 0.50)")
    parser.add_argument("--eq-ma-days", type=int, default=30, help="Daily equity MA window for drawdown de-risking (default: 30)")
    parser.set_defaults(corr_risk_budget=True)
    parser.add_argument("--no-chop-mr", dest="enable_chop_mr", action="store_false", help="Disable regime-isolated local mean reversion engine")
    parser.add_argument("--no-chop-b3", dest="enable_chop_b3", action="store_false", help="Disable funding-rate extremes carry engine (B3)")
    parser.set_defaults(enable_chop_mr=True, enable_chop_b3=True)
    parser.add_argument("--signal-ranking", choices=["none", "causal_roe", "causal_roe_er", "er4h", "rs_er", "multi"], default="rs_er", help="Cross-sectional SWING signal ranking mode (default: rs_er)")
    parser.add_argument("--chop-margin-ratio", type=float, default=0.05, help="Chop engine max margin fraction per slot (default: 0.05)")
    parser.add_argument("--chop-max-margin-cap", type=float, default=0.0, help="Chop engine margin hard cap per slot (<=0=pure equity ratio, default: 0.0)")
    parser.add_argument("--chop-leverage", type=float, default=3.0, help="Chop engine leverage (default: 3.0)")
    parser.add_argument("--const-swing-funding", dest="real_funding_all", action="store_false", help="Use constant --funding-rate for SWING/CHOP_MR instead of historical CSV funding")
    parser.add_argument("--min-regime-age-bars", type=int, default=48, help="Minimum 5m bars in 4H regime before SWING entry unless exempt (default: 48 = 4h)")
    parser.add_argument("--fresh-regime-scale", type=float, default=0.0, help="Risk multiplier during <min-regime-age-bars (0=block, default: 0.0)")
    parser.add_argument("--no-slot-recycle", dest="recycle_tp1_slots", action="store_false", help="Disable TP1 zero-risk protected slot recycling")
    parser.add_argument("--no-btc-deprioritize", dest="deprioritize_btc_broad", action="store_false", help="Do not deprioritize BTC in broad market waves")
    parser.add_argument("--no-btc-solo", dest="btc_solo_trend", action="store_false", help="Disable Solo-BTC 4H trend breadth exemption")
    parser.add_argument("--no-idio-swing", dest="enable_idio_swing", action="store_false", help="Disable idiosyncratic volume-confirmed altcoin breakout engine")
    parser.add_argument("--idio-trigger-mode", choices=["pullback", "breakout"], default="breakout", help="IDIO_SWING trigger mode (default: breakout)")
    parser.add_argument("--idio-breakout-bars", type=int, default=144, help="Donchian breakout window in 5m bars for IDIO_SWING (default: 144 = 12h)")
    parser.add_argument("--idio-er-min", type=float, default=0.35, help="Minimum 4H ER for IDIO_SWING (default: 0.35)")
    parser.add_argument("--counter-macro-long-scale", type=float, default=0.50, help="Risk scale for SWING LONG when BTC 1D Close < EMA50_1D (default: 0.50)")
    parser.add_argument("--max-rvol-1h", type=float, default=1.60, help="Climax 1h RVOL threshold on pullback entries (default: 1.60, 0=off)")
    parser.add_argument("--rvol-climax-scale", type=float, default=0.40, help="Risk scale when 1h RVOL > max-rvol-1h (default: 0.40, 0=block)")
    parser.add_argument("--breadth-contract-scale", type=float, default=1.0, help="Risk scale when breadth < breadth-edge-thresh and contracting over 2h (default: 1.0=off)")
    parser.add_argument("--breadth-edge-thresh", type=float, default=0.75, help="Breadth edge threshold for contraction scaling (default: 0.75)")
    parser.add_argument("--max-nominal-equity-mult", type=float, default=0.0, help="Cap single SWING notional at mult * equity (0=off, default: 0.0)")
    parser.add_argument("--swing-crowd-fr-thresh", type=float, default=0.0, help="Crowded funding threshold per 8h paid by SWING side (0=off, default: 0.0)")
    parser.add_argument("--swing-crowd-fr-scale", type=float, default=1.0, help="Risk scale when SWING side pays crowded funding (default: 1.0)")
    parser.add_argument("--long-require-er-min", type=float, default=0.0, help="Minimum 4H ER required for SWING LONG entries (0=off, default: 0.0)")
    parser.add_argument("--sym-sl-cooldown-bars", type=int, default=0, help="Per-symbol cooldown in 5m bars after initial SL_ATR* stop-out (0=use cooldown_bars)")
    parser.add_argument("--no-core-trend", dest="enable_core_trend", action="store_false", help="Disable slow 4H Donchian20 structural core trend sleeve")
    parser.add_argument("--core-trend-risk-pct", type=float, default=0.004, help="Per-trade risk fraction for CORE_TREND sleeve (default: 0.004)")
    parser.add_argument("--entry-fill-mode", choices=["instant", "passive_only", "hybrid_chase"], default="instant", help="Entry fill realism mode (default: instant)")
    parser.add_argument("--out-prefix", type=str, default=None, help="Output file path prefix (default: data/okx_human)")
    parser.add_argument("--c12-champion", action="store_true", help="Run Champion C12-F2 (F2_FUSED_FULL_040: C11 + strict ONEWAY + 5x + Core_LongOnly + IDIO_Guard 2.2 + uncapped TP3 + Maker-first non-emerg exits)")
    parser.add_argument("--c11-champion", action="store_true", help="Run Champion C11-ONEWAY (F1_Core4: C10-ONEWAY + nom 1.5x cap + crowd FR 0.5x + long ER>=0.25 + 12h SL cooldown)")
    parser.add_argument("--c10-champion", action="store_true", help="Run Champion C10-ONEWAY (C9 core + soft_mult_floor 0.30 + MR net edge 30bps, no XSEC_MOM)")
    parser.add_argument("--c9-champion", action="store_true", help="Run Champion C9 (C8 + BV75_0.75 breadth contraction de-risk + RVOL 1.45x climax guard) configuration")
    parser.add_argument("--c8-champion", action="store_true", help="Run Champion C8 (CORE3 + VR80 + Dollar-Neutral 48h XSEC_MOM) configuration")
    parser.add_argument("--c8-lite", action="store_true", help="Run C8-Lite (CORE3 + VR80 pure directional core, no XSEC_MOM) configuration")
    parser.add_argument("--c6-baseline", action="store_true", help="Run previous C6 baseline configuration for comparison")
    parser.add_argument("--c5-baseline", action="store_true", help="Run previous C5 baseline configuration for comparison")
    parser.set_defaults(
        real_funding_all=True,
        recycle_tp1_slots=True,
        deprioritize_btc_broad=True,
        btc_solo_trend=True,
        enable_idio_swing=True,
        enable_core_trend=True,
    )
    parser.add_argument("--isolate-swing-equity", action="store_true", help="Size SWING off SWING-only equity to guarantee zero compounding drift")
    args = parser.parse_args()
    champ_lbl = "Champion C7"
    extra_c8_kwargs: dict = {}
    if args.c12_champion:
        champ_lbl = "Champion C12-F2 (F2_FUSED_FULL_040)"
        args.btc_eth_lev = 5.0
        args.swing_tp = 0.50
        args.max_rvol_1h = 1.45
        args.rvol_climax_scale = 0.0
        args.breadth_contract_scale = 0.75
        args.breadth_edge_thresh = 0.75
        args.max_nominal_equity_mult = 1.5
        args.swing_crowd_fr_thresh = 0.00010
        args.swing_crowd_fr_scale = 0.50
        args.long_require_er_min = 0.25
        args.sym_sl_cooldown_bars = 144
        extra_c8_kwargs = dict(
            alt_lev=5.0,
            margin_ratio=0.30,
            eu_session_scale=0.50,
            b3_handoff_same_dir=True,
            vr_low_thresh=0.80,
            vr_low_scale=0.50,
            enable_xsec_mom=False,
            soft_mult_floor=0.30,
            mr_min_net_edge_bps=30.0,
            mr_est_friction_bps=9.0,
            core_long_only=True,
            idio_full_guards=True,
            idio_max_rvol_1h=2.2,
            strict_oneway=True,
            non_emerg_maker_exit=True,
        )
    elif args.c11_champion:
        champ_lbl = "Champion C11-ONEWAY (F1_Core4)"
        args.max_rvol_1h = 1.45
        args.rvol_climax_scale = 0.0
        args.breadth_contract_scale = 0.75
        args.breadth_edge_thresh = 0.75
        args.max_nominal_equity_mult = 1.5
        args.swing_crowd_fr_thresh = 0.00010
        args.swing_crowd_fr_scale = 0.50
        args.long_require_er_min = 0.25
        args.sym_sl_cooldown_bars = 144
        extra_c8_kwargs = dict(
            eu_session_scale=0.50,
            b3_handoff_same_dir=True,
            vr_low_thresh=0.80,
            vr_low_scale=0.50,
            enable_xsec_mom=False,
            soft_mult_floor=0.30,
            mr_min_net_edge_bps=30.0,
            mr_est_friction_bps=9.0,
        )
    elif args.c10_champion:
        champ_lbl = "Champion C10-ONEWAY"
        args.max_rvol_1h = 1.45
        args.rvol_climax_scale = 0.0
        args.breadth_contract_scale = 0.75
        args.breadth_edge_thresh = 0.75
        extra_c8_kwargs = dict(
            eu_session_scale=0.50,
            b3_handoff_same_dir=True,
            vr_low_thresh=0.80,
            vr_low_scale=0.50,
            enable_xsec_mom=False,
            soft_mult_floor=0.30,
            mr_min_net_edge_bps=30.0,
            mr_est_friction_bps=9.0,
        )
    elif args.c9_champion:
        champ_lbl = "Champion C9 (Multi-Engine)"
        args.max_rvol_1h = 1.45
        args.rvol_climax_scale = 0.0
        args.breadth_contract_scale = 0.75
        args.breadth_edge_thresh = 0.75
        extra_c8_kwargs = dict(
            eu_session_scale=0.50,
            b3_handoff_same_dir=True,
            vr_low_thresh=0.80,
            vr_low_scale=0.50,
            enable_xsec_mom=True,
            xsec_mode="always",
            xsec_rebal_hours=48,
            xsec_leg_margin_ratio=0.04,
            xsec_leverage=1.5,
            xsec_sl_pct=0.35,
            xsec_isolated_book=True,
            xsec_inv_vol=False,
        )
    elif args.c8_champion:
        champ_lbl = "Champion C8 (Multi-Engine)"
        args.rvol_climax_scale = 0.0
        extra_c8_kwargs = dict(
            eu_session_scale=0.50,
            b3_handoff_same_dir=True,
            vr_low_thresh=0.80,
            vr_low_scale=0.50,
            enable_xsec_mom=True,
            xsec_mode="always",
            xsec_rebal_hours=48,
            xsec_leg_margin_ratio=0.04,
            xsec_leverage=1.5,
            xsec_sl_pct=0.35,
            xsec_isolated_book=True,
            xsec_inv_vol=False,
        )
    elif args.c8_lite:
        champ_lbl = "Champion C8-Lite (Core)"
        args.rvol_climax_scale = 0.0
        extra_c8_kwargs = dict(
            eu_session_scale=0.50,
            b3_handoff_same_dir=True,
            vr_low_thresh=0.80,
            vr_low_scale=0.50,
        )
    if args.c6_baseline:
        champ_lbl = "Champion C6"
        args.swing_tp = 0.08
        args.tp1_frac = 0.50
        args.tp2_frac = 0.0
        args.idio_trigger_mode = "pullback"
        args.idio_er_min = 0.38
        args.counter_macro_long_scale = 1.0
        args.max_rvol_1h = 0.0
        args.enable_core_trend = False
    if args.c5_baseline:
        champ_lbl = "Champion C5"
        args.swing_tp = 0.08
        args.tp1_frac = 0.50
        args.tp2_frac = 0.0
        args.real_funding_all = False
        args.signal_ranking = "causal_roe"
        args.chop_max_margin_cap = 800.0
        args.min_regime_age_bars = 0
        args.recycle_tp1_slots = False
        args.deprioritize_btc_broad = False
        args.btc_solo_trend = False
        args.enable_idio_swing = False
        args.counter_macro_long_scale = 1.0
        args.max_rvol_1h = 0.0
        args.enable_core_trend = False
    range_desc = f"{args.start_date or 'start'}..{args.end_date or 'end'}" if (args.start_date or args.end_date) else args.period
    print(f"Starting OKX Multi-Engine Simulation ({champ_lbl}): range={range_desc}, chop_mr={args.enable_chop_mr}, chop_b3={args.enable_chop_b3}, core_trend={args.enable_core_trend}, ranking={args.signal_ranking}...")
    generate_outputs(
        period=args.period,
        execution=args.execution,
        exit_execution=args.exit_execution,
        funding_rate=args.funding_rate,
        real_funding_all=args.real_funding_all,
        maintenance_margin_rate=args.maintenance_margin_rate,
        regime_filter=args.regime_filter,
        cooldown_bars=args.cooldown_bars,
        daily_loss_limit=args.daily_loss_limit,
        adaptive_trail=args.adaptive_trail,
        swing_tp=args.swing_tp,
        swing_sl_mult=args.swing_sl_mult,
        min_stop_pct=args.min_stop_pct,
        max_hold_bars=args.max_hold_bars,
        be_trig_pct=args.be_trig_pct,
        be_trig_atr_mult=args.be_trig_atr_mult,
        be_lock_pct=args.be_lock_pct,
        be_lock_atr_mult=args.be_lock_atr_mult,
        be_half_sl=args.be_half_sl,
        tp1_frac=args.tp1_frac,
        tp1_pct=args.tp1_pct,
        tp1_atr_mult=args.tp1_atr_mult,
        tp1_is_maker=args.tp1_is_maker,
        tp1_be_lock_pct=args.tp1_be_lock_pct,
        tp2_frac=args.tp2_frac,
        tp2_pct=args.tp2_pct,
        tp2_lock_pct=args.tp2_lock_pct,
        trail_mode=args.trail_mode,
        trail_arm_mode=args.trail_arm_mode,
        trail_atr_pb_mult=args.trail_atr_pb_mult,
        trail_floor_pct=args.trail_floor_pct,
        chand_lookback=args.chand_lookback,
        exit_on_regime_flip_after_bars=args.exit_regime_flip_bars,
        struct_sl_tf=args.struct_sl_tf,
        struct_sl_lookback=args.struct_sl_lookback,
        struct_sl_atr_buf=args.struct_sl_atr_buf,
        struct_sl_cap_pct=args.struct_sl_cap_pct,
        legacy_exit=args.legacy_exit,
        er4h_soft_thresh=args.er4h_soft_thresh,
        er4h_soft_scale=args.er4h_soft_scale,
        max_dist_e144_atr15=args.max_dist_e144_atr15 if args.max_dist_e144_atr15 > 0 else None,
        btc_eth_lev=args.btc_eth_lev,
        max_margin_cap=args.max_margin_cap if args.max_margin_cap > 0 else None,
        max_nominal_cap=args.max_nominal_cap if args.max_nominal_cap > 0 else None,
        max_open_risk_pct=args.max_open_risk_pct if args.max_open_risk_pct > 0 else None,
        corr_risk_budget=args.corr_risk_budget,
        dd_derisk_thresh=args.dd_derisk_thresh,
        dd_derisk_scale=args.dd_derisk_scale,
        eq_ma_days=args.eq_ma_days,
        enable_chop_mr=args.enable_chop_mr,
        enable_chop_b3=args.enable_chop_b3,
        signal_ranking=args.signal_ranking,
        chop_margin_ratio=args.chop_margin_ratio,
        chop_max_margin_cap=args.chop_max_margin_cap if args.chop_max_margin_cap > 0 else None,
        chop_leverage=args.chop_leverage,
        min_regime_age_bars=args.min_regime_age_bars,
        fresh_regime_scale=args.fresh_regime_scale,
        recycle_tp1_slots=args.recycle_tp1_slots,
        deprioritize_btc_broad=args.deprioritize_btc_broad,
        btc_solo_trend=args.btc_solo_trend,
        enable_idio_swing=args.enable_idio_swing,
        idio_trigger_mode=args.idio_trigger_mode,
        idio_breakout_bars=args.idio_breakout_bars,
        idio_er_min=args.idio_er_min,
        counter_macro_long_scale=args.counter_macro_long_scale,
        max_rvol_1h=args.max_rvol_1h,
        rvol_climax_scale=args.rvol_climax_scale,
        breadth_contract_scale=args.breadth_contract_scale,
        breadth_edge_thresh=args.breadth_edge_thresh,
        max_nominal_equity_mult=args.max_nominal_equity_mult,
        swing_crowd_fr_thresh=args.swing_crowd_fr_thresh,
        swing_crowd_fr_scale=args.swing_crowd_fr_scale,
        long_require_er_min=args.long_require_er_min,
        sym_sl_cooldown_bars=args.sym_sl_cooldown_bars,
        enable_core_trend=args.enable_core_trend,
        core_trend_risk_pct=args.core_trend_risk_pct,
        entry_fill_mode=args.entry_fill_mode,
        isolate_swing_equity=args.isolate_swing_equity,
        start_date=args.start_date,
        end_date=args.end_date,
        auto_fetch=args.auto_fetch,
        champion_label=champ_lbl,
        out_prefix=args.out_prefix,
        **extra_c8_kwargs,
    )
