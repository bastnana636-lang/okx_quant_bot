"""Pure mean-reversion calculations; no exchange access or order side effects."""

from dataclasses import dataclass
from decimal import Decimal
from typing import Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

INTERVAL_SECONDS = {"1m": 60, "3m": 180, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600}


class MeanReversionSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True, allow_inf_nan=False)

    candles_interval: Literal["1m", "3m", "5m", "15m", "30m", "1h"] = "5m"
    mean_window: int = Field(default=48, ge=10, le=500)
    entry_z_score: Decimal = Field(default=Decimal("2.0"), gt=0)
    max_entry_z_score: Decimal = Field(default=Decimal("3.5"), gt=0)
    exit_z_score: Decimal = Field(default=Decimal("0.15"), ge=0)
    min_std_pct: Decimal = Field(default=Decimal("0.001"), gt=0, lt=1)
    atr_length: int = Field(default=14, ge=2, le=100)
    atr_stop_multiplier: Decimal = Field(default=Decimal("1.5"), gt=0)
    min_stop_loss: Decimal = Field(default=Decimal("0.006"), gt=0, lt=1)
    max_stop_loss: Decimal = Field(default=Decimal("0.02"), gt=0, lt=1)
    round_trip_cost_pct: Decimal = Field(default=Decimal("0.0012"), ge=0, lt=1)
    min_net_edge_pct: Decimal = Field(default=Decimal("0.0018"), gt=0, lt=1)
    min_reward_risk: Decimal = Field(default=Decimal("1.0"), gt=0)
    quote_offset_pct: Decimal = Field(default=Decimal("0.0002"), ge=0, lt=1)
    max_bid_ask_spread_pct: Decimal = Field(default=Decimal("0.002"), gt=0, lt=1)
    executor_refresh_time: int = Field(default=60, ge=1)
    cooldown_time: int = Field(default=300, ge=1)
    stop_loss_cooldown_time: int = Field(default=900, ge=1)
    time_limit: int = Field(default=3600, ge=60)
    require_closed_candle_confirmation: bool = Field(default=True)
    signal_mode: Literal["reversion", "momentum", "human_swing"] = "reversion"
    momentum_lookback: int = Field(default=16, ge=2, le=500)
    momentum_threshold: Decimal = Field(default=Decimal("0.008"), ge=0, lt=1)
    risk_frac: Decimal = Field(default=Decimal("0.02"), gt=0, lt=1)
    long_only: bool = True

    # Human trend-regime swing parameters (aligned with okx_human_trader.py & regime_engine.py)
    require_btc_4h: bool = True
    min_breadth_frac: Decimal = Field(default=Decimal("0.60"), ge=0, le=1)
    er4h_soft_thresh: Decimal = Field(default=Decimal("0.22"), ge=0, le=1)
    er4h_soft_scale: Decimal = Field(default=Decimal("0.50"), gt=0, le=1)
    max_dist_e144_atr15: Decimal = Field(default=Decimal("0"), ge=0)
    swing_tp_pct: Decimal = Field(default=Decimal("0.045"), gt=0, lt=1)
    soft_be_trig_pct: Decimal = Field(default=Decimal("0"), ge=0, lt=1)
    soft_be_lock_atr15_mult: Decimal = Field(default=Decimal("-99"))
    soft_be_lock_pct: Decimal = Field(default=Decimal("0.0015"), gt=-1, lt=1)
    tp1_frac: Decimal = Field(default=Decimal("0"), ge=0, le=1)
    tp1_pct: Decimal = Field(default=Decimal("0"), ge=0, lt=1)
    tp1_be_lock_pct: Decimal = Field(default=Decimal("0.005"), gt=-1, lt=1)
    # Champion C7 Pillar 3: optional 3-stage Maker TP2 partial exit + lock
    tp2_frac: Decimal = Field(default=Decimal("0"), ge=0, le=1)
    tp2_pct: Decimal = Field(default=Decimal("0"), ge=0, lt=1)
    tp2_lock_pct: Decimal = Field(default=Decimal("0.015"), gt=-1, lt=1)
    swing_trail_mode: Literal["pct", "chand_1h_live"] = "pct"
    trail_arm_mode: Literal["trig", "tp1", "trig_or_tp1"] = "trig"
    trail_atr_pb_mult: Decimal = Field(default=Decimal("1.5"), gt=0)
    trail_floor_pct: Optional[Decimal] = Field(default=None, gt=-1, lt=1)
    adaptive_trail: bool = True
    trail_atr_mult: Decimal = Field(default=Decimal("3.2"), gt=0)
    trail_trig_min: Decimal = Field(default=Decimal("0.012"), gt=0, lt=1)
    trail_trig_max: Decimal = Field(default=Decimal("0.018"), gt=0, lt=1)
    trail_pb_ratio: Decimal = Field(default=Decimal("0.375"), gt=0, lt=1)
    trail_pb_min: Decimal = Field(default=Decimal("0.0045"), gt=0, lt=1)
    trail_pb_max: Decimal = Field(default=Decimal("0.0065"), gt=0, lt=1)
    max_positions: int = Field(default=3, ge=1, le=20)
    margin_ratio: Decimal = Field(default=Decimal("0.20"), gt=0, le=1)
    max_margin_cap: Optional[Decimal] = Field(default=None, gt=0)
    max_open_risk_pct: Optional[Decimal] = Field(default=Decimal("0.032"), gt=0, lt=1)
    corr_risk_budget: bool = True
    dd_derisk_thresh: Decimal = Field(default=Decimal("0.08"), ge=0, lt=1)
    dd_derisk_scale: Decimal = Field(default=Decimal("0.50"), gt=0, le=1)
    eq_ma_days: int = Field(default=30, ge=0, le=365)
    eq_ma_min_days: int = Field(default=10, ge=1, le=365)
    equity_state_file: Optional[str] = None
    unprot_2nd_scale: Decimal = Field(default=Decimal("0.60"), gt=0, le=1)
    unprot_3rd_scale: Decimal = Field(default=Decimal("0.40"), gt=0, le=1)
    daily_loss_limit: Decimal = Field(default=Decimal("0.02"), ge=0, lt=1)

    @field_validator("max_margin_cap", "max_open_risk_pct", "trail_floor_pct", mode="before")
    @classmethod
    def _validate_optional_positive_decimal(cls, value):
        if value is None or value == "" or value == "null" or value == "None":
            return None
        return value

    # Regime-isolated local mean reversion (strictly gated to er4h < chop_mr_er_max & BTC 4H non-trending)
    chop_mr_enabled: bool = False
    chop_mr_er_max: Decimal = Field(default=Decimal("0.18"), gt=0, le=1)
    chop_mr_window: int = Field(default=96, ge=20, le=500)
    chop_mr_long_z: Decimal = Field(default=Decimal("1.8"), gt=0, le=10)
    chop_mr_short_z: Decimal = Field(default=Decimal("2.5"), gt=0, le=10)
    chop_mr_allow_short: bool = True
    chop_mr_sl_mult: Decimal = Field(default=Decimal("5.0"), gt=0)
    chop_mr_min_stop_pct: Decimal = Field(default=Decimal("0.015"), gt=0, lt=1)
    chop_mr_max_stop_pct: Decimal = Field(default=Decimal("0.08"), gt=0, lt=1)
    chop_mr_margin_ratio: Decimal = Field(default=Decimal("0.05"), gt=0, le=1)
    chop_mr_max_margin_cap: Optional[Decimal] = Field(default=Decimal("800"), gt=0)
    chop_mr_leverage: int = Field(default=3, ge=1, le=20)
    chop_mr_time_limit: int = Field(default=28800, ge=300)

    # Champion C6 extensions (defaults preserve backward compatibility; enabled in conf/controllers/*.yml)
    min_regime_age_hours: Decimal = Field(default=Decimal("0"), ge=0)
    fresh_regime_breadth_exempt: Decimal = Field(default=Decimal("0.85"), ge=0, le=1)
    recycle_tp1_slots: bool = False
    max_total_swing_positions: int = Field(default=6, ge=1, le=20)
    deprioritize_btc_broad: bool = False
    btc_solo_trend: bool = False
    solo_min_er4h: Decimal = Field(default=Decimal("0.32"), ge=0, le=1)
    solo_risk_scale: Decimal = Field(default=Decimal("0.75"), gt=0, le=1)
    enable_idio_swing: bool = False
    idio_er_min: Decimal = Field(default=Decimal("0.38"), ge=0, le=1)
    idio_rs12_min: Decimal = Field(default=Decimal("0.020"), ge=0, lt=1)
    idio_rvol_min: Decimal = Field(default=Decimal("1.25"), gt=0)
    idio_risk_frac: Decimal = Field(default=Decimal("0.0075"), gt=0, lt=1)
    # Champion C7 extensions (default-OFF for backward compatibility; enabled in conf/controllers/*.yml)
    counter_macro_long_scale: Decimal = Field(default=Decimal("1.0"), ge=0, le=1)
    counter_macro_short_scale: Decimal = Field(default=Decimal("1.0"), ge=0, le=1)
    max_rvol_1h: Decimal = Field(default=Decimal("0"), ge=0)
    rvol_climax_scale: Decimal = Field(default=Decimal("0"), ge=0, le=1)
    idio_trigger_mode: Literal["pullback", "breakout"] = "pullback"
    idio_breakout_bars: int = Field(default=144, ge=12, le=1000)
    idio_max_positions: int = Field(default=2, ge=1, le=20)
    enable_core_trend: bool = False
    core_trend_risk_pct: Decimal = Field(default=Decimal("0.004"), gt=0, lt=1)
    core_trend_leverage: int = Field(default=3, ge=1, le=20)
    core_trend_max_pos: int = Field(default=2, ge=1, le=20)
    core_trend_atr_mult: Decimal = Field(default=Decimal("3.0"), gt=0)
    core_trend_time_limit: int = Field(default=1209600, ge=3600)

    # Champion C8 extensions (default-OFF for backward compatibility; enabled in conf/controllers/*.yml)
    eu_session_scale: Decimal = Field(default=Decimal("1.0"), ge=0, le=1)
    vr_low_thresh: Decimal = Field(default=Decimal("0"), ge=0, le=2)
    vr_low_scale: Decimal = Field(default=Decimal("1.0"), gt=0, le=1)
    b3_handoff_same_dir: bool = False
    enable_xsec_mom: bool = False
    xsec_top_k: int = Field(default=2, ge=1, le=5)
    xsec_rebal_hours: int = Field(default=48, ge=4, le=168)
    xsec_leg_margin_ratio: Decimal = Field(default=Decimal("0.04"), gt=0, le=Decimal("0.25"))
    xsec_leverage: Decimal = Field(default=Decimal("1.5"), gt=0, le=Decimal("5.0"))
    xsec_sl_pct: Decimal = Field(default=Decimal("0.35"), gt=Decimal("0.05"), le=Decimal("0.80"))
    # Champion C9 extensions (default-OFF for backward compatibility; enabled in conf/controllers/*.yml)
    breadth_contract_scale: Decimal = Field(default=Decimal("1.0"), ge=0, le=1)
    breadth_edge_thresh: Decimal = Field(default=Decimal("0.75"), ge=0, le=1)

    # Champion C10 extensions (default-OFF for backward compatibility; C10-ONEWAY enabled in conf/controllers/*.yml)
    soft_mult_floor: Decimal = Field(default=Decimal("0"), ge=0, le=1)
    mr_min_net_edge_bps: Decimal = Field(default=Decimal("0"), ge=0, le=500)
    mr_est_friction_bps: Decimal = Field(default=Decimal("9"), ge=0, le=200)
    xsec_min_hold_hours: int = Field(default=0, ge=0, le=168)
    xsec_funding_tilt: Decimal = Field(default=Decimal("0"), ge=0, le=2)

    # Champion C11 extensions (F1_Core4; default-OFF for backward compatibility, enabled in conf/controllers/*.yml)
    max_nominal_equity_mult: Decimal = Field(default=Decimal("0"), ge=0, le=20)
    swing_crowd_fr_thresh: Decimal = Field(default=Decimal("0"), ge=0, lt=1)
    swing_crowd_fr_scale: Decimal = Field(default=Decimal("1.0"), ge=0, le=1)
    long_require_er_min: Decimal = Field(default=Decimal("0"), ge=0, le=1)

    # Champion C12-F2 extensions (default-OFF for backward compatibility; enabled in conf/controllers/*.yml)
    core_long_only: bool = False
    idio_full_guards: bool = False
    idio_max_rvol_1h: Decimal = Field(default=Decimal("0"), ge=0)
    core_yield_to_swing: bool = False
    non_emerg_maker_exit_timeout_s: int = Field(default=0, ge=0, le=60)

    # Champion V4 extensions (default-OFF for backward compatibility; enabled in conf/controllers/*.yml)
    chop_mr_same_dir_handoff: bool = False
    chop_mr_confirmed_regime_exit: bool = False
    chop_b3_confirmed_regime_exit: bool = False

    @field_validator("chop_mr_max_margin_cap", mode="before")
    @classmethod
    def _validate_chop_max_margin_cap(cls, value):
        if value is None or value == "" or value == "null" or value == "None":
            return None
        return value

    # Funding-rate extremes carry / exhaustion engine (B3: orthogonal single-leg chop short)
    chop_funding_enabled: bool = False
    chop_funding_er_max: Decimal = Field(default=Decimal("0.25"), gt=0, le=1)
    chop_funding_high_fr: Decimal = Field(default=Decimal("0.00015"), ge=0, lt=1)
    chop_funding_min_abs_fr: Decimal = Field(default=Decimal("0.00008"), ge=0, lt=1)
    chop_funding_z_thresh: Decimal = Field(default=Decimal("1.4"), gt=0, le=10)
    chop_funding_tp_pct: Decimal = Field(default=Decimal("0.030"), gt=0, lt=1)
    chop_funding_sl_mult: Decimal = Field(default=Decimal("4.0"), gt=0)
    chop_funding_min_stop_pct: Decimal = Field(default=Decimal("0.015"), gt=0, lt=1)
    chop_funding_max_stop_pct: Decimal = Field(default=Decimal("0.06"), gt=0, lt=1)
    chop_funding_time_limit: int = Field(default=86400, ge=300)

    @model_validator(mode="after")
    def validate_relationships(self):
        if not self.exit_z_score < self.entry_z_score < self.max_entry_z_score:
            raise ValueError("Require exit_z_score < entry_z_score < max_entry_z_score")
        if self.min_stop_loss > self.max_stop_loss:
            raise ValueError("min_stop_loss must not exceed max_stop_loss")
        if self.chop_mr_min_stop_pct > self.chop_mr_max_stop_pct:
            raise ValueError("chop_mr_min_stop_pct must not exceed chop_mr_max_stop_pct")
        if self.chop_funding_min_stop_pct > self.chop_funding_max_stop_pct:
            raise ValueError("chop_funding_min_stop_pct must not exceed chop_funding_max_stop_pct")
        if self.stop_loss_cooldown_time < self.cooldown_time:
            raise ValueError("Stop-loss cooldown must be at least the normal cooldown")
        if self.executor_refresh_time >= self.time_limit:
            raise ValueError("Order refresh must be shorter than the position time limit")
        if self.tp1_frac > 0 and self.tp1_pct > 0 and self.tp1_pct >= self.swing_tp_pct:
            raise ValueError("tp1_pct must be strictly smaller than swing_tp_pct")
        if self.tp2_frac > 0 and self.tp2_pct > 0:
            if self.tp2_pct >= self.swing_tp_pct:
                raise ValueError("tp2_pct must be strictly smaller than swing_tp_pct")
            if self.tp1_frac > 0 and self.tp1_pct > 0 and self.tp2_pct <= self.tp1_pct:
                raise ValueError("tp2_pct must be strictly greater than tp1_pct")
            if self.tp1_frac + self.tp2_frac >= Decimal("1"):
                raise ValueError("tp1_frac + tp2_frac must be strictly less than 1")
        return self

    @property
    def interval_seconds(self):
        return INTERVAL_SECONDS[self.candles_interval]

    @property
    def candle_records(self):
        return max(self.mean_window, self.atr_length + 1, self.momentum_lookback + 1) + 2


@dataclass(frozen=True)
class ReversionSnapshot:
    candle_timestamp: float
    mean: Decimal
    std: Decimal
    atr: Decimal
    closed_z_score: Decimal
    z_score: Decimal
    signal: int  # +1 buys below the mean; -1 sells above the mean.

    @property
    def closed_z(self) -> Decimal:
        return self.closed_z_score

    @property
    def live_z(self) -> Decimal:
        return self.z_score


def calculate_snapshot(candles: pd.DataFrame, now: float, mid: Decimal,
                       settings: MeanReversionSettings) -> ReversionSnapshot:
    """Use completed, contiguous candles only; stale or invalid data never enables entry."""
    if not mid.is_finite() or mid <= 0:
        raise ValueError("Invalid mid price")
    required = max(settings.mean_window, settings.atr_length + 1)
    if candles is None or len(candles) < required:
        raise ValueError("Warming up candles")
    frame = candles.loc[:, ["timestamp", "open", "high", "low", "close"]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame["timestamp"].to_numpy(dtype=float)).all():
        raise ValueError("Invalid candle timestamp")
    frame = frame.sort_values("timestamp")
    frame = frame[frame["timestamp"] + settings.interval_seconds <= now].tail(required)
    if len(frame) < required:
        raise ValueError("Warming up completed candles")
    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (frame[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("Invalid candle prices")
    if not (frame["timestamp"].diff().dropna() == settings.interval_seconds).all():
        raise ValueError("Missing or duplicate candles")
    if ((frame["high"] < frame[["open", "close", "low"]].max(axis=1)) |
            (frame["low"] > frame[["open", "close", "high"]].min(axis=1))).any():
        raise ValueError("Invalid candle range")
    last_timestamp = float(frame["timestamp"].iloc[-1])
    if now - (last_timestamp + settings.interval_seconds) > settings.interval_seconds + 30:
        raise ValueError("Stale candles")
    closes = frame["close"].tail(settings.mean_window)
    mean = Decimal(str(closes.mean()))
    std = Decimal(str(closes.std(ddof=0)))
    if std <= 0 or std / mean < settings.min_std_pct:
        raise ValueError("Insufficient price dispersion")
    previous = frame["close"].shift(1)
    true_range = pd.concat([
        frame["high"] - frame["low"], (frame["high"] - previous).abs(),
        (frame["low"] - previous).abs(),
    ], axis=1).max(axis=1)
    atr = Decimal(str(true_range.tail(settings.atr_length).mean()))
    closed_z = (Decimal(str(closes.iloc[-1])) - mean) / std
    live_z = (mid - mean) / std
    if settings.require_closed_candle_confirmation:
        signal = reversion_side(closed_z, settings)
        if reversion_side(live_z, settings) != signal:
            signal = 0
    else:
        signal = reversion_side(live_z, settings)
    return ReversionSnapshot(last_timestamp, mean, std, atr, closed_z, live_z, signal)


def reversion_side(z_score: Decimal, settings: MeanReversionSettings) -> int:
    if settings.entry_z_score <= abs(z_score) <= settings.max_entry_z_score:
        return 1 if z_score < 0 else -1
    return 0


@dataclass(frozen=True)
class ReversionBarriers:
    take_profit: Decimal
    stop_loss: Decimal
    target_price: Decimal


def calculate_barriers(snapshot: ReversionSnapshot, entry_price: Decimal,
                       settings: MeanReversionSettings) -> ReversionBarriers:
    if not entry_price.is_finite() or entry_price <= 0 or snapshot.signal == 0:
        raise ValueError("No valid entry")
    if reversion_side((entry_price - snapshot.mean) / snapshot.std, settings) != snapshot.signal:
        raise ValueError("Entry price outside the reversion band")
    # Freeze the mean at entry so the profit target cannot drift away with a trend.
    target = snapshot.mean - snapshot.signal * settings.exit_z_score * snapshot.std
    reward = snapshot.signal * (target - entry_price) / entry_price
    stop = max(settings.min_stop_loss, settings.atr_stop_multiplier * snapshot.atr / entry_price)
    if stop > settings.max_stop_loss:
        raise ValueError("Required volatility stop exceeds the risk cap")
    net_reward = reward - settings.round_trip_cost_pct
    if net_reward < settings.min_net_edge_pct:
        raise ValueError("Mean reversion does not cover costs and minimum edge")
    if net_reward / (stop + settings.round_trip_cost_pct) < settings.min_reward_risk:
        raise ValueError("Insufficient reward/risk after costs")
    return ReversionBarriers(reward, stop, target)
