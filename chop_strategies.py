"""Strictly causal CHOP_B3 (Funding-Rate Extremes Exhaustion Short Carry) engine.

All historical funding rates, indicators, and regime gates used at bar `i` close
depend exclusively on data <= bar `i` close (`bar_end_dt`).
Entries execute at bar `i+1` open and yield immediately whenever a trend regime resumes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

FUNDING_DIR = Path("data/okx_candles/funding")


@dataclass(frozen=True)
class ChopStrategyConfig:
    """Configuration for the retained optimal CHOP_B3 funding-rate carry engine."""

    enable_b3: bool = True
    enable_b3_long: bool = False
    b3_er_max: float = 0.25
    b3_high_fr: float = 0.00015  # +0.015%/8h crowded longs
    b3_min_abs_fr: float = 0.00008
    b3_z_thresh: float = 1.4
    b3_tp_pct: float = 0.030
    b3_long_high_fr: float = 0.00015
    b3_long_z_thresh: float = 1.6
    b3_long_tp_pct: float = 0.022
    b3_long_max_hold_bars: int = 144  # 12h fast short-squeeze horizon
    b3_sl_atr_mult: float = 4.0
    b3_min_stop_pct: float = 0.015
    b3_max_stop_pct: float = 0.06
    b3_max_hold_bars: int = 288  # 24h
    b3_max_positions: int = 3
    b3_cooldown_bars: int = 36
    max_total_chop_positions: int = 5
    smart_regime_exit: bool = True
    handoff_same_dir_regime: bool = False
    use_real_funding: bool = True
    chop_risk_pct: Optional[float] = None


def load_causal_funding_arrays(
    common_ts: List[pd.Timestamp],
    symbols: List[str],
    funding_dir: Path = FUNDING_DIR,
) -> Dict[str, np.ndarray]:
    """Load and causally align 8h funding rates onto 5m bars (`fundingTime < bar_end_dt`)."""
    n_bars = len(common_ts)
    n_sym = len(symbols)
    latest_fr = np.full((n_sym, n_bars), 0.0001, dtype=np.float64)
    fr_z = np.zeros((n_sym, n_bars), dtype=np.float64)

    bar_end_ms = (pd.DatetimeIndex(common_ts) + pd.Timedelta(minutes=5)).as_unit("ms").asi8
    bar_frame = pd.DataFrame({"bar_end_ms": bar_end_ms})

    for idx, sym in enumerate(symbols):
        fp_all = funding_dir / f"{sym}_funding_all.csv"
        fp = fp_all if fp_all.exists() else (funding_dir / f"{sym}_funding_2years.csv")
        if not fp.exists():
            continue
        fdf = pd.read_csv(fp)
        if len(fdf) == 0:
            continue
        fdf = fdf.sort_values("fundingTime").drop_duplicates("fundingTime").reset_index(drop=True)
        ser = fdf["fundingRate"].astype(np.float64)
        mu = ser.rolling(90, min_periods=21).mean()
        sd = ser.rolling(90, min_periods=21).std(ddof=0)
        fdf["fr_z"] = ((ser - mu) / np.maximum(sd, 1e-8)).fillna(0.0)
        fdf["ftime_eff"] = fdf["fundingTime"].astype(np.int64)

        merged = pd.merge_asof(
            bar_frame,
            fdf[["ftime_eff", "fundingRate", "fr_z"]].sort_values("ftime_eff"),
            left_on="bar_end_ms",
            right_on="ftime_eff",
            direction="backward",
            allow_exact_matches=False,
        )
        latest_fr[idx] = merged["fundingRate"].fillna(0.0001).to_numpy(dtype=np.float64)
        fr_z[idx] = merged["fr_z"].fillna(0.0).to_numpy(dtype=np.float64)

    return {"latest_fr": latest_fr, "fr_z": fr_z}


def precompute_chop_b3_features(
    common_ts: List[pd.Timestamp],
    data: Dict[str, Dict[str, np.ndarray]],
    symbols: List[str],
    precomputed_regime: Dict[str, Dict[str, np.ndarray]],
    cfg: Optional[ChopStrategyConfig] = None,
    need_funding: bool = True,
) -> Dict[str, object]:
    """Precompute strictly causal features required by CHOP_B3."""
    cfg = cfg or ChopStrategyConfig()
    btc_idx = symbols.index("BTC-USDT-SWAP") if "BTC-USDT-SWAP" in symbols else 0
    btc_sym = symbols[btc_idx]

    close_mat = np.vstack([data[s]["c"] for s in symbols])
    open_mat = np.vstack([data[s]["o"] for s in symbols])
    high_mat = np.vstack([data[s]["h"] for s in symbols])
    low_mat = np.vstack([data[s]["l"] for s in symbols])
    ema144_mat = np.vstack([data[s]["ema144"] for s in symbols])
    rsi9_mat = np.vstack([data[s]["rsi9"] for s in symbols])
    atr15_mat = np.vstack([precomputed_regime[s]["atr15m"] for s in symbols])
    atr15_pct = atr15_mat / np.maximum(close_mat, 1e-9)
    er4h_mat = np.vstack([precomputed_regime[s]["er4h_18"] for s in symbols])
    btc_bull_4h = precomputed_regime[btc_sym]["btc_bull_4h"]
    btc_bear_4h = precomputed_regime[btc_sym]["btc_bear_4h"]
    btc_non_trend = (~btc_bull_4h) & (~btc_bear_4h)

    funding_bundle = (
        load_causal_funding_arrays(common_ts, symbols)
        if (need_funding or cfg.enable_b3 or cfg.use_real_funding)
        else None
    )
    return {
        "btc_idx": btc_idx,
        "sym_to_idx": {s: idx for idx, s in enumerate(symbols)},
        "close": close_mat,
        "open": open_mat,
        "high": high_mat,
        "low": low_mat,
        "ema144": ema144_mat,
        "rsi9": rsi9_mat,
        "atr15_pct": atr15_pct,
        "er4h": er4h_mat,
        "btc_bull_4h": btc_bull_4h,
        "btc_bear_4h": btc_bear_4h,
        "btc_non_trend": btc_non_trend,
        "funding": funding_bundle,
    }


class ChopPortfolioManager:
    """Manages open CHOP_B3 positions & causal entries cleanly isolated from SWING."""

    def __init__(
        self,
        symbols: List[str],
        bundle: Dict[str, object],
        regime_masks: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]],
        cfg: ChopStrategyConfig,
        position_cls,
        next_funding_fn: Callable,
        leverage: float,
        maintenance_margin_rate: float,
        slippage: float,
        exit_slippage: float,
        funding_rate: float,
        funding_interval_hours: int,
    ):
        self.symbols = symbols
        self.b = bundle
        self.sym_to_idx: Dict[str, int] = bundle["sym_to_idx"]
        self.cfg = cfg
        self.Position = position_cls
        self.next_funding_time = next_funding_fn
        self.leverage = leverage
        self.mmr = maintenance_margin_rate
        self.slippage = slippage
        self.exit_slippage = exit_slippage
        self.funding_rate = funding_rate
        self.funding_interval_hours = funding_interval_hours

        n_sym = len(symbols)
        n_bars = len(bundle["btc_non_trend"])
        self.sym_swing = np.zeros((n_sym, n_bars), dtype=bool)
        self.sym_swing_long = np.zeros((n_sym, n_bars), dtype=bool)
        self.sym_swing_short = np.zeros((n_sym, n_bars), dtype=bool)
        if regime_masks is not None:
            for s, (lo, sh) in regime_masks.items():
                sidx = self.sym_to_idx[s]
                self.sym_swing[sidx] = lo | sh
                self.sym_swing_long[sidx] = lo
                self.sym_swing_short[sidx] = sh

        self.positions: Dict[str, object] = {}
        self.last_exit: Dict[str, Tuple[int, bool]] = {}

    def all_open_positions(self) -> List[object]:
        return list(self.positions.values())

    def count_positions(self) -> int:
        return len(self.positions)

    def occupied_symbols(self) -> set:
        return set(self.positions.keys())

    def _settle_funding(self, pos, i: int, curr_dt: pd.Timestamp) -> None:
        idx = self.sym_to_idx[pos.symbol]
        funding_bundle = self.b["funding"]
        while pos.next_funding_dt is not None and pos.next_funding_dt <= curr_dt:
            rate = (
                float(funding_bundle["latest_fr"][idx, i])
                if (self.cfg.use_real_funding and funding_bundle is not None)
                else self.funding_rate
            )
            fc = pos.nominal_size * rate
            pos.funding_paid += fc if pos.side == "LONG" else -fc
            pos.next_funding_dt = pos.next_funding_dt + pd.Timedelta(hours=self.funding_interval_hours)

    def _sym_regime_exit(self, sym: str, i: int, in_swing_regime: bool, active_positions: dict) -> bool:
        if sym in active_positions:
            return True
        if not self.cfg.smart_regime_exit:
            return in_swing_regime
        idx = self.sym_to_idx[sym]
        return (not bool(self.b["btc_non_trend"][i])) or bool(self.sym_swing[idx, i])

    def _make_position(
        self,
        trade_id: int,
        sym: str,
        side: str,
        entry_bar: int,
        entry_time: pd.Timestamp,
        entry_price: float,
        margin: float,
        nominal: float,
        sl: float,
        tp: float,
        tp_pct: float,
        reason: str,
    ):
        qty = nominal / entry_price
        if side == "LONG":
            liq = entry_price * (1.0 - 1.0 / self.leverage + self.mmr)
        else:
            liq = entry_price * (1.0 + 1.0 / self.leverage - self.mmr)
        return self.Position(
            trade_id=trade_id,
            symbol=sym,
            side=side,
            mode="CHOP_B3",
            entry_bar=entry_bar,
            entry_time=entry_time,
            entry_price=entry_price,
            leverage=self.leverage,
            margin=margin,
            nominal_size=nominal,
            quantity=qty,
            stop_loss=sl,
            take_profit=tp,
            tp_pct=tp_pct,
            entry_reason=reason,
            peak=entry_price,
            trough=entry_price,
            liq_price=liq,
            next_funding_dt=self.next_funding_time(entry_time, self.funding_interval_hours),
            trail_trig=0.99,
            trail_pb=0.99,
        )

    def step_exits(
        self,
        i: int,
        curr_dt: pd.Timestamp,
        bar_end_dt: pd.Timestamp,
        in_swing_regime: bool,
        active_positions: dict,
        finalize_fn: Callable,
    ) -> float:
        """Manage exits for open CHOP_B3 short positions on bar `i`."""
        chop_pnl_delta = 0.0
        c_mat = self.b["close"]
        h_mat = self.b["high"]
        l_mat = self.b["low"]

        for sym, pos in list(self.positions.items()):
            self._settle_funding(pos, i, curr_dt)
            idx = self.sym_to_idx[sym]
            c, h, l = float(c_mat[idx, i]), float(h_mat[idx, i]), float(l_mat[idx, i])
            hold_bars = i - pos.entry_bar + 1
            reg_ex = self._sym_regime_exit(sym, i, in_swing_regime, active_positions)
            max_hold = self.cfg.b3_long_max_hold_bars if pos.side == "LONG" else self.cfg.b3_max_hold_bars

            exit_px = None
            reason = ""
            liq = False
            is_tp = False
            # Conservative OHLC ordering: liquidation / SL before TP on the same bar
            if pos.side == "LONG":
                if l <= pos.liq_price:
                    liq, exit_px, reason = True, pos.liq_price, "CHOP_B3_LIQ"
                elif l <= pos.stop_loss:
                    exit_px, reason = pos.stop_loss * (1.0 - self.exit_slippage), "CHOP_B3_SL"
                elif h > pos.take_profit and i > pos.entry_bar:
                    is_tp, exit_px, reason = True, pos.take_profit, "CHOP_B3_TP"
                elif reg_ex:
                    exit_px, reason = c * (1.0 - self.exit_slippage), "CHOP_B3_REGIME_EXIT"
                elif hold_bars >= max_hold:
                    exit_px, reason = c * (1.0 - self.exit_slippage), "CHOP_B3_TIME"
            else:
                same_dir_bear = (
                    self.cfg.handoff_same_dir_regime
                    and (sym not in active_positions)
                    and (not bool(self.b.get("btc_bull_4h", np.zeros(1))[i]))
                    and (not bool(self.sym_swing_long[idx, i]))
                    and (bool(self.b.get("btc_bear_4h", np.zeros(1))[i]) or bool(self.sym_swing_short[idx, i]))
                )
                if same_dir_bear and not pos.be_done:
                    # Seamless handoff into bearish trend rider: lift TP to 8% and arm trailing once >= +1.5%
                    pos.take_profit = min(pos.take_profit, pos.entry_price * 0.92)
                    pos.tp_pct = 0.08
                    pos.be_done = True
                if pos.be_done and self.cfg.handoff_same_dir_regime:
                    # Causal trailing stop on trough prior to current bar
                    prior_gain = (pos.entry_price - pos.trough) / pos.entry_price
                    if prior_gain >= 0.015:
                        tr_s = min(pos.entry_price * 0.997, pos.trough * 1.012)
                        pos.stop_loss = min(pos.stop_loss, tr_s)
                    max_hold = max(max_hold, 576)  # 48h rider horizon
                    reg_ex_eff = (sym in active_positions) or bool(self.b.get("btc_bull_4h", np.zeros(1))[i]) or bool(self.sym_swing_long[idx, i])
                else:
                    reg_ex_eff = reg_ex
                if h >= pos.liq_price:
                    liq, exit_px, reason = True, pos.liq_price, "CHOP_B3_LIQ"
                elif h >= pos.stop_loss:
                    exit_px, reason = pos.stop_loss * (1.0 + self.exit_slippage), ("CHOP_B3_HANDOFF_TRAIL" if (pos.be_done and pos.stop_loss < pos.entry_price) else "CHOP_B3_SL")
                elif l < pos.take_profit and i > pos.entry_bar:
                    is_tp, exit_px, reason = True, pos.take_profit, "CHOP_B3_TP"
                elif reg_ex_eff:
                    exit_px, reason = c * (1.0 + self.exit_slippage), "CHOP_B3_REGIME_EXIT"
                elif hold_bars >= max_hold:
                    exit_px, reason = c * (1.0 + self.exit_slippage), "CHOP_B3_TIME"

            if exit_px is not None:
                del self.positions[sym]
                self.last_exit[sym] = (i, reason == "CHOP_B3_SL")
                chop_pnl_delta += finalize_fn(pos, exit_px, i, bar_end_dt, reason, liq, is_tp)
            else:
                pos.peak = max(pos.peak, h)
                pos.trough = min(pos.trough, l)

        return chop_pnl_delta

    def step_entries(
        self,
        i: int,
        next_dt: pd.Timestamp,
        in_swing_regime: bool,
        active_positions: dict,
        chop_margin: float,
        cash_getter: Callable[[], float],
        cash_deduct_fn: Callable[[float], None],
        trade_id_counter: int,
        external_occ: Optional[set] = None,
    ) -> int:
        """Evaluate causal CHOP_B3 short entries at bar `i` close (fill at `i+1` open)."""
        cfg = self.cfg
        if (
            not cfg.enable_b3
            or self.b["funding"] is None
            or in_swing_regime
            or len(active_positions) > 0
            or chop_margin < 50.0
            or not bool(self.b["btc_non_trend"][i])
        ):
            return trade_id_counter

        ext_occ = external_occ or set()
        occ = self.occupied_symbols() | ext_occ
        slots_left = max(0, cfg.max_total_chop_positions - self.count_positions() - len(ext_occ))
        if slots_left <= 0:
            return trade_id_counter

        fr_mat = self.b["funding"]["latest_fr"]
        fz_mat = self.b["funding"]["fr_z"]
        c_mat = self.b["close"]
        o_mat = self.b["open"]
        ema144_mat = self.b["ema144"]
        rsi9_mat = self.b["rsi9"]
        atr15_pct = self.b["atr15_pct"]
        er4h_mat = self.b["er4h"]

        cands = []
        for idx, sym in enumerate(self.symbols):
            if sym in occ or float(er4h_mat[idx, i]) >= cfg.b3_er_max:
                continue
            last = self.last_exit.get(sym)
            if last is not None and (i - last[0]) < (cfg.b3_cooldown_bars * (2 if last[1] else 1)):
                continue
            fr = float(fr_mat[idx, i])
            fz = float(fz_mat[idx, i])
            c_v, o_v, e144, r9 = (
                float(c_mat[idx, i]),
                float(o_mat[idx, i]),
                float(ema144_mat[idx, i]),
                float(rsi9_mat[idx, i]),
            )
            a_pct = float(atr15_pct[idx, i])
            if not np.isfinite(a_pct) or a_pct <= 0:
                continue
            if (fr >= cfg.b3_high_fr or (fr >= cfg.b3_min_abs_fr and fz >= cfg.b3_z_thresh)) and c_v > e144 and r9 >= 58.0 and c_v < o_v:
                cands.append((abs(fr) * 1e4 + abs(fz), idx, sym, "SHORT", fr, fz, a_pct))
            elif cfg.enable_b3_long and (fr <= -cfg.b3_long_high_fr or (fr <= -cfg.b3_min_abs_fr and fz <= -cfg.b3_long_z_thresh)) and c_v < e144 and r9 <= 42.0 and c_v > o_v:
                cands.append((abs(fr) * 1e4 + abs(fz), idx, sym, "LONG", fr, fz, a_pct))

        cands.sort(key=lambda x: x[0], reverse=True)
        for _, idx, sym, side, fr, fz, a_pct in cands:
            if len(self.positions) >= min(cfg.b3_max_positions, cfg.max_total_chop_positions - len(ext_occ)):
                break
            stop_pct = float(np.clip(cfg.b3_sl_atr_mult * a_pct, cfg.b3_min_stop_pct, cfg.b3_max_stop_pct))
            use_margin = chop_margin
            if cfg.chop_risk_pct is not None and cfg.chop_risk_pct > 0.0:
                # chop_margin passed in is max allowed margin (equity * chop_margin_ratio)
                # Equal-risk nominal bounded by chop_margin * leverage
                eq_est = chop_margin / 0.05
                risk_mrg = (eq_est * cfg.chop_risk_pct / max(stop_pct, 1e-6)) / self.leverage
                use_margin = min(chop_margin, risk_mrg)
            if use_margin < 50.0 or cash_getter() < use_margin + 500.0:
                continue
            if side == "LONG":
                fp = float(o_mat[idx, i + 1]) * (1.0 + self.slippage)
                sl = fp * (1.0 - stop_pct)
                tp_p = cfg.b3_long_tp_pct
                tp = fp * (1.0 + tp_p)
                tag = f"[B3 负费率轧空Carry] fr={fr * 100:.4f}%, fz={fz:.2f}"
            else:
                fp = float(o_mat[idx, i + 1]) * (1.0 - self.slippage)
                sl = fp * (1.0 + stop_pct)
                tp_p = cfg.b3_tp_pct
                tp = fp * (1.0 - tp_p)
                tag = f"[B3 资金费率逆向Carry] fr={fr * 100:.4f}%, fz={fz:.2f}"
            cash_deduct_fn(use_margin)
            self.positions[sym] = self._make_position(
                trade_id_counter,
                sym,
                side,
                i + 1,
                next_dt,
                fp,
                use_margin,
                use_margin * self.leverage,
                sl,
                tp,
                tp_p,
                tag,
            )
            trade_id_counter += 1

        return trade_id_counter

    def finalize_all_at_end(self, final_bar_idx: int, final_bar_end_dt: pd.Timestamp, finalize_fn: Callable) -> float:
        """Close all open CHOP_B3 positions cleanly at simulation end."""
        c_mat = self.b["close"]
        pnl_sum = 0.0
        for sym, pos in list(self.positions.items()):
            del self.positions[sym]
            idx = self.sym_to_idx[sym]
            c = float(c_mat[idx, final_bar_idx])
            px = c * (1.0 - self.exit_slippage) if pos.side == "LONG" else c * (1.0 + self.exit_slippage)
            pnl_sum += finalize_fn(pos, px, final_bar_idx, final_bar_end_dt, "SIMULATION_END", False, False)
        return pnl_sum
