"""StrategyCoordinator: plugs untouched human_swing / regime_engine / chop_strategies into OKXPositionManager.

Replaces Hummingbot's StrategyV2Base + ControllerBase + pmm_simple.py glue without modifying
any mathematical or causal signal logic.
"""

from __future__ import annotations

import logging
import types
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from nabot.config.settings import PairConfig
from nabot.execution.models import ManagedPosition, PositionSpec, TrailingStop, TripleBarrierConfig
from nabot.execution.position_manager import OKXPositionManager
from nabot.market.store import MarketDataStore
from nabot.okx.client import OKXPerpClient
from nabot.types import CandlesConfig, CloseType, OrderType, PositionStatus, PriceType, TradeType
from controllers.market_making.human_swing import (
    cap_swing_risk_fraction,
    chop_funding_snapshot,
    chop_mr_notional,
    chop_mr_snapshot,
    compute_btc_1d_bull,
    compute_btc_4h_state,
    compute_corr_btc_7d,
    compute_live_dd_risk_mult,
    compute_market_breadth,
    compute_market_breadth_with_prev,
    compute_vr_30d,
    compute_xsec_ir72_targets,
    core_trend_notional,
    core_trend_snapshot,
    human_swing_notional,
    human_swing_snapshot,
    xsec_mom_notional,
)
from controllers.market_making.mean_reversion import calculate_barriers, calculate_snapshot
from controllers.market_making.momentum import momentum_notional, momentum_snapshot

logger = logging.getLogger(__name__)

s_decimal_0 = Decimal("0")


def required_candles_configs(pairs: Sequence[PairConfig]) -> List[CandlesConfig]:
    """Build the deduplicated list of (pair, interval, max_records) needed across all configured pairs."""
    by_key: Dict[Tuple[str, str], CandlesConfig] = {}

    def _add(connector: str, pair: str, interval: str, max_records: int) -> None:
        key = (pair, interval)
        prev = by_key.get(key)
        if prev is None or max_records > prev.max_records:
            by_key[key] = CandlesConfig(
                connector=connector,
                trading_pair=pair,
                interval=interval,
                max_records=max_records,
            )

    for cfg in pairs:
        if cfg.signal_mode == "human_swing":
            min_5m = max(310, int(cfg.chop_mr_window) + 2) if cfg.chop_mr_enabled else 310
            max_4h = 210 if float(cfg.vr_low_thresh) > 0.0 else 72
            _add(cfg.connector_name, cfg.trading_pair, "5m", min_5m)
            _add(cfg.connector_name, cfg.trading_pair, "15m", max(cfg.atr_length + 10, 32))
            _add(cfg.connector_name, cfg.trading_pair, "1h", 180)
            _add(cfg.connector_name, cfg.trading_pair, "4h", max_4h)
            if (
                cfg.require_btc_4h
                or cfg.chop_mr_enabled
                or cfg.chop_funding_enabled
                or cfg.enable_core_trend
            ) and cfg.trading_pair != "BTC-USDT":
                _add(cfg.connector_name, "BTC-USDT", "1h", 180)
                _add(cfg.connector_name, "BTC-USDT", "4h", max_4h)
            if cfg.counter_macro_long_scale < Decimal("1") or cfg.counter_macro_short_scale < Decimal("1"):
                _add(cfg.connector_name, "BTC-USDT", "1d_utc", 80)
        else:
            _add(cfg.connector_name, cfg.trading_pair, cfg.candles_interval, cfg.candle_records)

    return list(by_key.values())


class PairController:
    """Lightweight per-pair state container driving signal evaluation & entry/stop decisions."""

    def __init__(self, config: PairConfig):
        self.config = config
        self.snapshot: Any = None
        self.chop_snapshot: Any = None
        self.chop_funding_snapshot: Any = None
        self.core_snapshot: Any = None
        self.xsec_signal: int = 0
        self.xsec_ir: float = 0.0
        self.xsec_bucket: int = 0
        self.last_entry_candle: Optional[float] = None
        self.cooldown_until: float = 0.0
        self.halted: bool = False
        self.max_pnl_quote: Decimal = s_decimal_0
        self.processed_data: Dict[str, Any] = {
            "strategy": config.signal_mode,
            "signal": 0,
            "chop_mr_signal": 0,
            "chop_funding_signal": 0,
            "core_trend_signal": 0,
            "xsec_mom_signal": 0,
            "reason": "waiting_for_data",
        }

    def on_position_closed(self, pos: ManagedPosition) -> None:
        if pos.closed_at is None:
            return
        is_filled_or_pos = (
            pos.open_filled_amount > s_decimal_0
            or pos.close_type in (CloseType.STOP_LOSS, CloseType.TAKE_PROFIT, CloseType.TIME_LIMIT, CloseType.TRAILING_STOP)
        )
        if is_filled_or_pos:
            was_tp1_or_be = bool(
                pos.tp1_done
                or pos.tp2_partial_done
                or (pos.effective_sl_floor_pct is not None and pos.effective_sl_floor_pct >= s_decimal_0)
            )
            is_profit_stop = (pos.realized_pnl_quote() - pos.total_fees_quote) > s_decimal_0
            if pos.spec.mode == "CORE_TREND":
                cd = max(int(self.config.cooldown_time), 14400)
            elif pos.spec.mode == "XSEC_MOM":
                cd = min(int(self.config.stop_loss_cooldown_time), 3600) if pos.close_type == CloseType.STOP_LOSS else 10
            elif pos.spec.mode == "CHOP_MR":
                cd = 7200 if pos.close_type == CloseType.STOP_LOSS else int(self.config.cooldown_time)
            elif pos.spec.mode == "CHOP_B3":
                cd = 21600 if pos.close_type == CloseType.STOP_LOSS else 10800
            elif pos.close_type == CloseType.STOP_LOSS and not was_tp1_or_be and not is_profit_stop:
                cd = int(self.config.stop_loss_cooldown_time)
            else:
                cd = int(self.config.cooldown_time)
            self.cooldown_until = max(self.cooldown_until, pos.closed_at + float(cd))

    def format_status_line(self) -> str:
        pd = self.processed_data
        if self.config.signal_mode == "human_swing":
            if self.config.chop_mr_enabled:
                return (
                    f"Human swing+ChopMR | rsi9={pd.get('rsi9', 'n/a')} | "
                    f"er4h={pd.get('er4h', 'n/a')} | z={pd.get('chop_mr_z', 'n/a')} | "
                    f"{pd.get('chop_mr_reason', pd.get('reason', 'waiting_for_data'))}"
                )
            return (
                f"Human swing | rsi9={pd.get('rsi9', 'n/a')} | "
                f"er4h={pd.get('er4h', 'n/a')} | {pd.get('reason', 'waiting_for_data')}"
            )
        if self.config.signal_mode == "momentum":
            return f"Momentum | move={pd.get('momentum', 'n/a')} | {pd.get('reason', 'waiting_for_data')}"
        return f"Mean reversion | z={pd.get('z_score', 'n/a')} | {pd.get('reason', 'waiting_for_data')}"


class StrategyCoordinator:
    """Evaluates all configured pairs on each tick and drives OKXPositionManager."""

    def __init__(
        self,
        pair_configs: Sequence[PairConfig],
        okx_client: OKXPerpClient,
        market_data: MarketDataStore,
        position_manager: OKXPositionManager,
        virtual_pm: Optional[Any] = None,
        onchain_feed: Optional[Any] = None,
        onchain_cex_veto_enabled: bool = False,
    ):
        self.okx = okx_client
        self.market_data = market_data
        self.pm = position_manager
        self.virtual_pm = virtual_pm
        self.onchain_feed = onchain_feed
        self.onchain_cex_veto_enabled = bool(onchain_cex_veto_enabled)
        self.controllers: Dict[str, PairController] = {cfg.trading_pair: PairController(cfg) for cfg in pair_configs}
        self._by_id: Dict[str, PairController] = {cfg.id: self.controllers[cfg.trading_pair] for cfg in pair_configs}
        self._last_equity_refresh_ts: float = 0.0
        self._daily_utc_day: Optional[str] = None
        self._daily_start_equity: Optional[Decimal] = None
        self._any_swing_regime: bool = False
        self._has_macro_swing_open: bool = False

    def export_cooldowns(self) -> Dict[str, float]:
        """Export active per-pair cooldown timestamps for SQLite persistence."""
        return {
            pair: float(ctrl.cooldown_until)
            for pair, ctrl in self.controllers.items()
            if ctrl.cooldown_until > 0.0
        }

    def import_cooldowns(self, data: Dict[str, Any]) -> int:
        """Restore persisted per-pair cooldown timestamps across restarts."""
        restored = 0
        for pair, val in (data or {}).items():
            ctrl = self.controllers.get(pair)
            if ctrl is None:
                continue
            try:
                ts = float(val)
            except (TypeError, ValueError):
                continue
            if ts > ctrl.cooldown_until:
                ctrl.cooldown_until = ts
                restored += 1
        return restored

    def _collect_peer_funding_rates(self, pairs: Sequence[str]) -> Dict[str, float]:
        rates: Dict[str, float] = {}
        for pair in pairs:
            try:
                finfo = self.market_data.get_funding_info(self.okx.name, pair)
                if finfo is not None and finfo.rate is not None:
                    val = float(finfo.rate)
                    if np.isfinite(val):
                        rates[pair] = val
            except Exception:
                continue
        return rates

    def notify_position_closed(self, pos: ManagedPosition) -> None:
        ctrl = self.controllers.get(pos.trading_pair)
        if ctrl is not None:
            ctrl.on_position_closed(pos)

    # --- Shared Cross-Pair Regime & Risk Calculations ---

    def _compute_shared_regime(self, now: float, require_btc_4h: bool) -> Tuple[Optional[Tuple[int, float]], Optional[dict]]:
        by_pair: Dict[str, Dict[str, np.ndarray]] = {}
        sig_parts = []
        for (pair, interval), ser in sorted(self.market_data.candles.series.items()):
            if interval not in ("1h", "4h", "1d_utc", "1d"):
                continue
            arr = ser.as_array(cols=5)
            last_ts = float(arr[-1, 0]) if len(arr) > 0 else 0.0
            sig_parts.append((pair, interval, len(arr), last_ts))
            if len(arr) > 0:
                by_pair.setdefault(pair, {})[interval] = arr

        cache_key = (int(now // 60), bool(require_btc_4h), tuple(sig_parts))
        cache = self.market_data.regime_cache
        if isinstance(cache, dict) and cache.get("key") == cache_key:
            return cache["btc_4h"], cache["breadth"]

        peer_arrays = {
            p: (m["1h"], m["4h"]) for p, m in by_pair.items() if "1h" in m and "4h" in m
        }
        btc_state = None
        if "BTC-USDT" in by_pair and "4h" in by_pair["BTC-USDT"]:
            try:
                btc_state = compute_btc_4h_state(by_pair["BTC-USDT"]["4h"], now)
            except ValueError:
                btc_state = None
        btc_4h = (btc_state[0], btc_state[1]) if (require_btc_4h and btc_state is not None) else None
        btc_1d_bull = True
        btc_1d_arr = by_pair.get("BTC-USDT", {}).get("1d_utc")
        if btc_1d_arr is None:
            btc_1d_arr = by_pair.get("BTC-USDT", {}).get("1d")
        if btc_1d_arr is not None:
            try:
                btc_1d_bull = compute_btc_1d_bull(btc_1d_arr, now)
            except ValueError:
                btc_1d_bull = True
        breadth, prev_breadth = compute_market_breadth_with_prev(peer_arrays, now, offset_1h=2)

        btc_1h = by_pair.get("BTC-USDT", {}).get("1h")
        pair_corrs: Dict[str, float] = {}
        for p, m in by_pair.items():
            if p == "BTC-USDT":
                pair_corrs[p] = 1.0
            elif "1h" in m and btc_1h is not None:
                pair_corrs[p] = compute_corr_btc_7d(m["1h"], btc_1h, now)

        pair_vr_30d: Dict[str, float] = {}
        if any(float(c.config.vr_low_thresh) > 0.0 for c in self.controllers.values()):
            for p, m in by_pair.items():
                if "4h" in m:
                    pair_vr_30d[p] = compute_vr_30d(m["4h"], now)

        # Batch 0: Strictly causal 24h return relative to BTC (for live cross-sectional rs_er ordering)
        pair_ret24: Dict[str, float] = {}
        for p, m in by_pair.items():
            c1_arr = m.get("1h")
            if c1_arr is not None and len(c1_arr) >= 25:
                done = c1_arr[c1_arr[:, 0] + 3600.0 <= now]
                if len(done) >= 25 and float(done[-25, 4]) > 0.0:
                    val = float(done[-1, 4]) / float(done[-25, 4]) - 1.0
                    if np.isfinite(val):
                        pair_ret24[p] = val
        btc_ret24 = pair_ret24.get("BTC-USDT", 0.0)
        pair_rs24: Dict[str, float] = {p: (v - btc_ret24) for p, v in pair_ret24.items()}

        xsec_targets: Dict[str, int] = {}
        xsec_ir: Dict[str, float] = {}
        xsec_cfgs = [c.config for c in self.controllers.values() if c.config.enable_xsec_mom]
        if xsec_cfgs:
            peer_4h_only = {p: m["4h"] for p, m in by_pair.items() if "4h" in m}
            xsec_ft = float(xsec_cfgs[0].xsec_funding_tilt)
            xsec_frs = self._collect_peer_funding_rates(list(peer_4h_only.keys())) if xsec_ft > 0.0 else None
            xsec_targets, xsec_ir = compute_xsec_ir72_targets(
                peer_4h_only,
                now,
                top_k=max(1, int(xsec_cfgs[0].xsec_top_k)),
                funding_rates=xsec_frs,
                funding_tilt=xsec_ft,
            )

        self.market_data.regime_cache = {
            "key": cache_key,
            "btc_4h": btc_4h,
            "btc_state": btc_state,
            "btc_1d_bull": btc_1d_bull,
            "breadth": breadth,
            "prev_breadth": prev_breadth,
            "pair_corrs": pair_corrs,
            "pair_vr_30d": pair_vr_30d,
            "pair_rs24": pair_rs24,
            "xsec_targets": xsec_targets,
            "xsec_ir": xsec_ir,
        }
        return btc_4h, breadth

    def _update_open_risk_meta(self, pair: str, mid: Decimal, pending_meta: Optional[dict] = None) -> None:
        meta_map = self.market_data.open_risk_meta
        if pending_meta is not None:
            meta_map[pair] = pending_meta
            return
        if self.virtual_pm is not None:
            vlist = self.virtual_pm.get_active_for_pair(pair)
            # Prefer SWING/IDIO_SWING virtual book for swing open-risk metadata
            pos = next((v for v in vlist if v.spec.mode in ("SWING", "IDIO_SWING")), vlist[0] if vlist else None)
            if pos is None or pos.status == PositionStatus.CLOSED:
                meta_map.pop(pair, None)
                return
        else:
            pos = self.pm.get_active(pair)
            if pos is None or pos.is_done:
                meta_map.pop(pair, None)
                return
        entry_px = float(pos.entry_price)
        tb = pos.spec.exit_plan
        sl_pct = float(tb.stop_loss or 0)
        side_int = 1 if pos.spec.side == TradeType.BUY else -1
        sl_px = entry_px * (1.0 - sl_pct) if side_int > 0 else entry_px * (1.0 + sl_pct)
        if pos.effective_sl_floor_pct is not None and entry_px > 0:
            eff_floor = float(pos.effective_sl_floor_pct)
            raised_px = entry_px * (1.0 + eff_floor) if side_int > 0 else entry_px * (1.0 - eff_floor)
            sl_px = max(sl_px, raised_px) if side_int > 0 else min(sl_px, raised_px)
        prev = meta_map.get(pair) or {}
        mid_f = float(mid)
        peak = max(entry_px, mid_f, float(prev.get("peak") or entry_px)) if entry_px > 0 else mid_f
        trough = min(entry_px, mid_f, float(prev.get("trough") or entry_px)) if entry_px > 0 else mid_f
        ts_cfg = tb.trailing_stop
        meta_map[pair] = {
            "mode": pos.spec.mode,
            "side": side_int,
            "entry_price": entry_px,
            "stop_loss": sl_px,
            "trail_trig": float(ts_cfg.activation_price) if ts_cfg else 0.016,
            "trail_pb": float(ts_cfg.trailing_delta) if ts_cfg else 0.006,
            "peak": peak,
            "trough": trough,
            "amount": float(pos.remaining_amount or pos.spec.amount),
        }

    def _total_account_equity(self) -> Optional[Decimal]:
        total = self.okx.get_balance("USDT")
        if total <= s_decimal_0:
            return None
        unreal = s_decimal_0
        for pos in self.okx.account_positions.values():
            if pos.unrealized_pnl.is_finite():
                unreal += pos.unrealized_pnl
        eq = total + unreal
        return eq if eq > s_decimal_0 else total

    def _resolve_equity_and_margin_cap(self, leverage: int) -> Tuple[Optional[Decimal], Optional[Decimal]]:
        total = self.okx.get_balance("USDT")
        avail = self.okx.get_available_balance("USDT")
        total_eq = self._total_account_equity() or total
        if avail > s_decimal_0:
            # Batch 0 parity fix: size off total account equity (not reduced by open margin),
            # while still strictly capping order notional by available margin.
            usable = total_eq if total_eq > s_decimal_0 else avail
            max_avail_notional = avail * Decimal("0.90") * Decimal(leverage)
            return usable, max_avail_notional
        if total_eq > s_decimal_0:
            return total_eq, None
        raise ValueError("Insufficient available USDT margin")

    def _update_daily_loss_anchor(self, now: float) -> None:
        if not self.market_data.ready:
            return
        total_eq = self._total_account_equity()
        if total_eq is None or total_eq <= s_decimal_0:
            return
        utc_day = datetime.fromtimestamp(float(now), tz=timezone.utc).strftime("%Y-%m-%d")
        if self._daily_utc_day != utc_day or self._daily_start_equity is None or self._daily_start_equity <= s_decimal_0:
            self._daily_utc_day = utc_day
            self._daily_start_equity = total_eq

    def _entry_sort_key(self, ctrl: PairController) -> Tuple[int, float, int, str]:
        """Batch 0 parity: rank entry candidates cross-sectionally (rs_er) instead of alphabetically."""
        cfg = ctrl.config
        snap = ctrl.snapshot
        cache = self.market_data.regime_cache
        pair_rs24 = cache.get("pair_rs24", {}) if isinstance(cache, dict) else {}
        if snap is not None and snap.signal != 0:
            sgn = 1.0 if snap.signal == 1 else -1.0
            er_v = float(snap.er4h)
            if getattr(snap, "mode", "SWING") == "SWING":
                rs_v = float(pair_rs24.get(cfg.trading_pair, 0.0)) * sgn
                score = 4.0 * rs_v + 1.5 * er_v
                if cfg.deprioritize_btc_broad and cfg.trading_pair == "BTC-USDT" and not getattr(snap, "is_solo", False):
                    score -= 10.0
                return (0, -score, 1 if cfg.trading_pair == "BTC-USDT" else 0, cfg.trading_pair)
            return (1, -er_v, 1 if cfg.trading_pair == "BTC-USDT" else 0, cfg.trading_pair)
        if ctrl.chop_snapshot is not None and ctrl.chop_snapshot.signal:
            return (2, -abs(float(ctrl.chop_snapshot.z_score)), 0, cfg.trading_pair)
        if ctrl.chop_funding_snapshot is not None and ctrl.chop_funding_snapshot.signal:
            fr_sc = abs(float(ctrl.chop_funding_snapshot.funding_rate)) * 1e4 + abs(float(ctrl.chop_funding_snapshot.funding_z))
            return (2, -fr_sc, 0, cfg.trading_pair)
        return (3, 0.0, 1 if cfg.trading_pair == "BTC-USDT" else 0, cfg.trading_pair)

    def _dd_risk_mult(self, cfg: PairConfig, now: float) -> Decimal:
        total_eq = self._total_account_equity()
        if total_eq is None:
            return Decimal("1")
        new_state, mult = compute_live_dd_risk_mult(self.market_data.equity_state, now, float(total_eq), cfg)
        self.market_data.equity_state = new_state
        return Decimal(f"{mult:.4f}")

    # --- Per-Tick Evaluation ---

    async def on_tick(self, now: float) -> None:
        # Phase A: update snapshots for all pairs first so xsec_scores, breadth & rs24 are fresh for slot arbitration
        for ctrl in self.controllers.values():
            await self._update_pair_data(ctrl, now)

        self._update_daily_loss_anchor(now)
        self._any_swing_regime = any(
            int(c.processed_data.get("regime_dir", 0) or 0) != 0
            for c in self.controllers.values()
        )
        if self.virtual_pm is not None:
            self._has_macro_swing_open = any(
                vp.spec.mode in ("SWING", "HV_BREAKOUT")
                for vp in self.virtual_pm.active_positions
            )
        else:
            self._has_macro_swing_open = any(
                p.spec.mode in ("SWING", "HV_BREAKOUT")
                for p in self.pm.active_positions.values()
            )

        # Phase B1: evaluate stops & kill switches first across all pairs so freed slots are available immediately
        stopped_pairs = set()
        for ctrl in self.controllers.values():
            if ctrl.halted or ctrl.config.manual_kill_switch:
                stopped_pairs.add(ctrl.config.trading_pair)
                if self.virtual_pm is not None:
                    for vp in list(self.virtual_pm.get_active_for_pair(ctrl.config.trading_pair)):
                        self.virtual_pm.stop_position(ctrl.config.trading_pair, vp.book_key, close_type=CloseType.EARLY_STOP, now=now)
                else:
                    active = self.pm.get_active(ctrl.config.trading_pair)
                    if active is not None:
                        await self.pm.stop_position(ctrl.config.trading_pair, close_type=CloseType.EARLY_STOP)
                continue
            if await self._evaluate_stops(ctrl, now):
                stopped_pairs.add(ctrl.config.trading_pair)

        # Phase B2: evaluate entries in cross-sectional priority order (Batch 0: fixes alphabetical slot stealing)
        ordered = sorted(self.controllers.values(), key=self._entry_sort_key)
        for ctrl in ordered:
            if ctrl.config.trading_pair in stopped_pairs:
                continue
            await self._evaluate_entry(ctrl, now)

        # Phase C: refresh equity curve state periodically (every 60s) even when flat
        if self.market_data.ready and (now - self._last_equity_refresh_ts) >= 60.0:
            hs_ctrl = next((c for c in ordered if c.config.signal_mode == "human_swing"), None)
            if hs_ctrl is not None:
                try:
                    self._dd_risk_mult(hs_ctrl.config, now)
                    self._last_equity_refresh_ts = float(now)
                except Exception:
                    pass

    def _readiness_reason(self) -> str:
        pending = []
        if not self.okx.ready:
            missing = ",".join(k for k, v in self.okx.status_dict.items() if not v)
            pending.append(f"okx_perpetual[{missing or 'not_ready'}]")
        for (pair, interval), ser in self.market_data.candles.series.items():
            if not ser.ready:
                pending.append(f"{pair}_{interval}[candles={len(ser)}/{ser.max_records}]")
        return "waiting_for_data" + (": " + "; ".join(pending[:5]) if pending else "")

    async def _update_pair_data(self, ctrl: PairController, now: float) -> None:
        cfg = ctrl.config
        ctrl.snapshot = None
        ctrl.chop_snapshot = None
        ctrl.chop_funding_snapshot = None
        ctrl.core_snapshot = None
        ctrl.processed_data = {
            "strategy": cfg.signal_mode,
            "signal": 0,
            "chop_mr_signal": 0,
            "chop_funding_signal": 0,
            "core_trend_signal": 0,
            "reason": "waiting_for_data",
        }
        try:
            if not self.market_data.ready:
                ctrl.processed_data["reason"] = self._readiness_reason()
                return
            mid = self.market_data.get_price_by_type(cfg.connector_name, cfg.trading_pair, PriceType.MidPrice)
            if not mid.is_finite() or mid <= s_decimal_0:
                ctrl.processed_data["reason"] = "waiting_for_data: invalid_mid_price"
                return

            if cfg.signal_mode == "human_swing":
                c5 = self.market_data.get_candles_array(cfg.trading_pair, "5m", cols=5)
                c15 = self.market_data.get_candles_array(cfg.trading_pair, "15m", cols=5)
                c1h = self.market_data.get_candles_array(cfg.trading_pair, "1h", cols=5)
                c4h = self.market_data.get_candles_array(cfg.trading_pair, "4h", cols=5)
                shared_btc_4h, shared_breadth = self._compute_shared_regime(now, cfg.require_btc_4h)
                self._update_open_risk_meta(cfg.trading_pair, mid)

                btc4h = None
                if (
                    (shared_btc_4h is None and cfg.require_btc_4h)
                    or cfg.chop_mr_enabled
                    or cfg.chop_funding_enabled
                    or cfg.enable_core_trend
                ):
                    btc4h = c4h if cfg.trading_pair == "BTC-USDT" else self.market_data.get_candles_array("BTC-USDT", "4h", cols=5)

                rvol_1h = None
                c5_vol = self.market_data.get_candles_array(cfg.trading_pair, "5m", cols=6)
                if c5_vol is not None and c5_vol.ndim == 2 and c5_vol.shape[1] >= 6 and len(c5_vol) >= 48:
                    vols = c5_vol[c5_vol[:, 0] + 300 <= now, 5]
                    if len(vols) >= 48:
                        v1 = float(np.mean(vols[-12:]))
                        v24 = float(np.mean(vols[-288:]))
                        if v24 > 0:
                            rvol_1h = v1 / v24

                cache = self.market_data.regime_cache
                shared_btc_1d_bull = cache.get("btc_1d_bull") if isinstance(cache, dict) else None
                shared_prev_breadth = cache.get("prev_breadth") if isinstance(cache, dict) else None
                shared_vr_30d = (
                    cache.get("pair_vr_30d", {}).get(cfg.trading_pair)
                    if isinstance(cache, dict)
                    else None
                )

                live_fr = None
                if float(cfg.swing_crowd_fr_thresh) > 0.0:
                    try:
                        finfo = self.market_data.get_funding_info(cfg.connector_name, cfg.trading_pair)
                        if finfo is not None and finfo.rate is not None:
                            fr_v = float(finfo.rate)
                            if np.isfinite(fr_v):
                                live_fr = fr_v
                    except Exception:
                        live_fr = None

                snap = human_swing_snapshot(
                    c5,
                    c15,
                    c1h,
                    c4h,
                    now,
                    mid,
                    cfg,
                    btc_candles_4h=btc4h if (cfg.require_btc_4h or cfg.min_regime_age_hours > 0) else None,
                    peer_feeds=None,
                    precomputed_btc_4h=shared_btc_4h,
                    precomputed_btc_1d_bull=shared_btc_1d_bull,
                    precomputed_breadth=shared_breadth,
                    precomputed_prev_breadth=shared_prev_breadth,
                    precomputed_vr_30d=shared_vr_30d,
                    is_btc=(cfg.trading_pair == "BTC-USDT"),
                    rvol_1h=rvol_1h,
                    funding_rate=live_fr,
                )
                ctrl.snapshot = snap

                # Cross-sectional score for BTC deprioritization
                if snap.signal != 0 and snap.mode == "SWING":
                    self.market_data.xsec_scores[cfg.trading_pair] = (float(snap.candle_timestamp), float(snap.er4h))
                elif cfg.trading_pair in self.market_data.xsec_scores and self.market_data.xsec_scores[cfg.trading_pair][0] < float(snap.candle_timestamp):
                    self.market_data.xsec_scores.pop(cfg.trading_pair, None)

                # Feed live 1h and 4h ATR into position managers for Chandelier trailing
                if snap.atr1h > s_decimal_0:
                    self.pm.live_atr1h[cfg.trading_pair] = snap.atr1h
                    if self.virtual_pm is not None:
                        self.virtual_pm.live_atr1h[cfg.trading_pair] = snap.atr1h
                if snap.atr4h > s_decimal_0:
                    self.pm.live_atr4h[cfg.trading_pair] = snap.atr4h
                    if self.virtual_pm is not None:
                        self.virtual_pm.live_atr4h[cfg.trading_pair] = snap.atr4h

                ctrl.processed_data.update(
                    {
                        "signal": snap.signal,
                        "reference_price": mid,
                        "rsi9": snap.rsi9,
                        "atr": snap.atr15,
                        "atr1h": snap.atr1h,
                        "atr4h": snap.atr4h,
                        "stop_pct": snap.stop_pct,
                        "er4h": snap.er4h,
                        "regime_dir": snap.regime_dir,
                        "regime_confirmed": bool(getattr(snap, "regime_confirmed", False)),
                        "btc_1d_bull": shared_btc_1d_bull,
                        "candle_timestamp": snap.candle_timestamp,
                        "reason": snap.reason,
                    }
                )

                shared_btc_state = cache.get("btc_state") if isinstance(cache, dict) else None
                if cfg.enable_core_trend and snap.signal == 0:
                    try:
                        core_snap = core_trend_snapshot(
                            c4h,
                            now,
                            mid,
                            cfg,
                            btc_candles_4h=btc4h,
                            precomputed_btc_4h=shared_btc_4h,
                            precomputed_btc_1d_bull=shared_btc_1d_bull,
                        )
                        ctrl.core_snapshot = core_snap
                        if core_snap.atr4h > s_decimal_0:
                            self.pm.live_atr4h[cfg.trading_pair] = core_snap.atr4h
                            if self.virtual_pm is not None:
                                self.virtual_pm.live_atr4h[cfg.trading_pair] = core_snap.atr4h
                        ctrl.processed_data.update(
                            {
                                "core_trend_signal": core_snap.signal,
                                "core_trend_reason": core_snap.reason,
                                "reason": core_snap.reason if core_snap.signal else ctrl.processed_data["reason"],
                            }
                        )
                    except ValueError as core_err:
                        ctrl.processed_data["core_trend_reason"] = str(core_err)
                if cfg.chop_mr_enabled and snap.signal == 0 and snap.regime_dir == 0:
                    try:
                        mr_snap = chop_mr_snapshot(
                            c5,
                            c15,
                            c4h,
                            now,
                            mid,
                            cfg,
                            regime_dir=snap.regime_dir,
                            btc_candles_4h=btc4h,
                            precomputed_btc_state=shared_btc_state,
                        )
                        ctrl.chop_snapshot = mr_snap
                        ctrl.processed_data.update(
                            {
                                "chop_mr_signal": mr_snap.signal,
                                "chop_mr_z": mr_snap.z_score,
                                "chop_mr_reason": mr_snap.reason,
                                "reason": mr_snap.reason if mr_snap.signal else snap.reason,
                            }
                        )
                    except ValueError as mr_err:
                        ctrl.processed_data["chop_mr_reason"] = str(mr_err)

                if (
                    cfg.chop_funding_enabled
                    and snap.signal == 0
                    and snap.regime_dir == 0
                    and (ctrl.chop_snapshot is None or not ctrl.chop_snapshot.signal)
                ):
                    try:
                        fr_val, fz_val = await self.market_data.get_funding_rate_and_z(cfg.trading_pair, now=now)
                        b3_snap = chop_funding_snapshot(
                            c5,
                            c15,
                            c4h,
                            now,
                            fr_val,
                            fz_val,
                            cfg,
                            regime_dir=snap.regime_dir,
                            btc_candles_4h=btc4h,
                            precomputed_btc_state=shared_btc_state,
                        )
                        ctrl.chop_funding_snapshot = b3_snap
                        ctrl.processed_data.update(
                            {
                                "chop_funding_signal": b3_snap.signal,
                                "chop_funding_rate": b3_snap.funding_rate,
                                "chop_funding_z": b3_snap.funding_z,
                                "chop_funding_reason": b3_snap.reason,
                                "reason": b3_snap.reason if b3_snap.signal else ctrl.processed_data["reason"],
                            }
                        )
                    except ValueError as b3_err:
                        ctrl.processed_data["chop_funding_reason"] = str(b3_err)
                if cfg.enable_xsec_mom:
                    xsec_targets = cache.get("xsec_targets") if isinstance(cache, dict) else None
                    xsec_ir = cache.get("xsec_ir") if isinstance(cache, dict) else None
                    rebal_s = max(14400, int(cfg.xsec_rebal_hours) * 3600)
                    ctrl.xsec_bucket = int(now // rebal_s)
                    ctrl.xsec_signal = int((xsec_targets or {}).get(cfg.trading_pair, 0))
                    ctrl.xsec_ir = float((xsec_ir or {}).get(cfg.trading_pair, 0.0))
                    ctrl.processed_data.update(
                        {
                            "xsec_mom_signal": ctrl.xsec_signal,
                            "xsec_ir72": round(ctrl.xsec_ir, 3),
                            "xsec_bucket": ctrl.xsec_bucket,
                        }
                    )
                return

            candles_df = self.market_data.get_candles_df(
                cfg.connector_name, cfg.trading_pair, cfg.candles_interval, cfg.candle_records
            )
            if cfg.signal_mode == "momentum":
                snap = momentum_snapshot(candles_df, now, mid, cfg)
                ctrl.snapshot = snap
                ctrl.processed_data.update(
                    {
                        "signal": snap.signal,
                        "reference_price": mid,
                        "momentum": snap.momentum,
                        "atr": snap.atr,
                        "stop_pct": snap.stop_pct,
                        "candle_timestamp": snap.candle_timestamp,
                        "reason": "entry_candidate" if snap.signal else "momentum_below_threshold",
                    }
                )
                return

            snap = calculate_snapshot(candles_df, now, mid, cfg)
            ctrl.snapshot = snap
            ctrl.processed_data.update(
                {
                    "signal": snap.signal,
                    "reference_price": mid,
                    "mean": snap.mean,
                    "std": snap.std,
                    "atr": snap.atr,
                    "z_score": snap.z_score,
                    "closed_z_score": snap.closed_z_score,
                    "candle_timestamp": snap.candle_timestamp,
                    "reason": "entry_candidate" if snap.signal else "outside_entry_band",
                }
            )
        except (ValueError, KeyError, TypeError, ArithmeticError, InvalidOperation) as err:
            ctrl.processed_data["reason"] = str(err)
        except Exception:
            ctrl.processed_data["reason"] = "market_data_error"
            logger.warning("[%s] Data update error; new entries paused", cfg.trading_pair, exc_info=True)

    def _can_swing_preempt_xsec(self, ctrl: PairController, now: float, signal: int) -> bool:
        """Return True only when a SWING/IDIO_SWING signal can actually enter, preventing XSEC_MOM churn."""
        cfg = ctrl.config
        if cfg.manual_kill_switch or ctrl.halted or not signal:
            return False
        is_buy = signal == 1
        if not is_buy and cfg.long_only:
            return False
        if now < ctrl.cooldown_until:
            return False
        if ctrl.snapshot is not None and ctrl.snapshot.candle_timestamp == ctrl.last_entry_candle:
            return False
        if self.okx.get_leverage(cfg.trading_pair) != cfg.leverage:
            return False
        core_open_pairs = {
            p.trading_pair
            for p in self.pm.active_positions.values()
            if p.spec.mode == "CORE_TREND" and p.trading_pair != cfg.trading_pair
        }
        xsec_open_pairs = {
            p.trading_pair
            for p in self.pm.active_positions.values()
            if p.spec.mode == "XSEC_MOM" and p.trading_pair != cfg.trading_pair
        }
        mr_open_pairs = {
            p.trading_pair
            for p in self.pm.active_positions.values()
            if p.spec.mode == "CHOP_MR" and p.trading_pair != cfg.trading_pair
        }
        b3_open_pairs = {
            p.trading_pair
            for p in self.pm.active_positions.values()
            if p.spec.mode == "CHOP_B3" and p.trading_pair != cfg.trading_pair
        }
        open_pairs = {p.trading_pair for p in self.okx.account_positions.values() if p.amount != s_decimal_0}
        open_pairs |= {o.trading_pair for o in self.okx.in_flight_orders.values() if not o.is_done}
        open_pairs |= set(self.pm.active_positions.keys())
        other_open = (open_pairs - {cfg.trading_pair}) - core_open_pairs - xsec_open_pairs - mr_open_pairs - b3_open_pairs

        if ctrl.snapshot is not None and getattr(ctrl.snapshot, "mode", "SWING") == "IDIO_SWING":
            idio_open = sum(
                1
                for p in self.pm.active_positions.values()
                if p.spec.mode == "IDIO_SWING" and p.trading_pair != cfg.trading_pair
            )
            if idio_open >= cfg.idio_max_positions:
                return False
        if cfg.recycle_tp1_slots:
            if len(other_open) >= cfg.max_total_swing_positions:
                return False
            unprot_other = {
                op_pair
                for op_pair in other_open
                if not ((managed := self.pm.get_active(op_pair)) is not None and managed.is_tp1_protected)
            }
            if len(unprot_other) >= cfg.max_positions:
                return False
        elif len(other_open) >= cfg.max_positions:
            return False
        try:
            usable_equity, _ = self._resolve_equity_and_margin_cap(cfg.leverage)
            effective_equity = usable_equity if usable_equity is not None else cfg.total_amount_quote
            total_eq_ref = self._total_account_equity() or effective_equity
            dd_mult = self._dd_risk_mult(cfg, now)
            base_risk = ctrl.snapshot.eff_risk_frac if ctrl.snapshot is not None else cfg.risk_frac
            cache = self.market_data.regime_cache
            pair_corrs = cache.get("pair_corrs", {}) if isinstance(cache, dict) else {}
            capped_risk = cap_swing_risk_fraction(
                base_eff_risk=base_risk * dd_mult,
                candidate_sign=1.0 if is_buy else -1.0,
                candidate_corr=float(pair_corrs.get(cfg.trading_pair, 1.0 if cfg.trading_pair == "BTC-USDT" else 0.75)),
                account_positions=self.okx.account_positions,
                in_flight_orders=self.okx.in_flight_orders,
                open_risk_meta=self.market_data.open_risk_meta,
                pair_corrs=pair_corrs,
                equity=float(total_eq_ref),
                settings=cfg,
                exclude_pair=cfg.trading_pair,
            )
            if capped_risk is None:
                return False
        except (ValueError, ArithmeticError):
            return False
        return True

    async def _evaluate_stops(self, ctrl: PairController, now: float) -> bool:
        cfg = ctrl.config
        if self.virtual_pm is not None:
            stopped_any = False
            regime_dir = ctrl.processed_data.get("regime_dir", 0)
            regime_confirmed = bool(ctrl.processed_data.get("regime_confirmed", False))
            for vp in list(self.virtual_pm.get_active_for_pair(cfg.trading_pair)):
                if vp.spec.mode == "CHOP_MR" and regime_dir != 0:
                    side_int = 1 if vp.spec.side == TradeType.BUY else -1
                    same_dir_active = regime_dir == side_int
                    if cfg.chop_mr_same_dir_handoff and same_dir_active:
                        if vp.is_trading and not vp.soft_be_triggered:
                            mid = self.market_data.get_price_by_type(cfg.connector_name, cfg.trading_pair, PriceType.MidPrice)
                            if mid.is_finite() and mid > Decimal("0") and vp.gross_pnl_pct(mid) >= Decimal("0.004"):
                                vp.soft_be_triggered = True
                                vp.effective_sl_floor_pct = max(
                                    vp.effective_sl_floor_pct if vp.effective_sl_floor_pct is not None else Decimal("-1"),
                                    Decimal("0.002"),
                                )
                                self.virtual_pm._dirty = True
                        continue
                    if cfg.chop_mr_confirmed_regime_exit and not regime_confirmed:
                        continue
                    self.virtual_pm.stop_position(cfg.trading_pair, vp.book_key, close_type=CloseType.EARLY_STOP, now=now)
                    stopped_any = True
                elif vp.spec.mode == "CHOP_B3" and regime_dir != 0:
                    if (
                        cfg.b3_handoff_same_dir
                        and regime_dir == -1
                        and vp.is_trading
                    ):
                        ctrl.processed_data["b3_handed_off"] = True
                        if not vp.b3_handed_off:
                            self.virtual_pm.update_barriers(
                                cfg.trading_pair,
                                vp.book_key,
                                take_profit=Decimal("0.08"),
                                time_limit=max(int(cfg.chop_funding_time_limit), 172800),
                                trailing_stop=TrailingStop(
                                    activation_price=Decimal("0.015"),
                                    trailing_delta=Decimal("0.012"),
                                ),
                                use_gross_pnl_triggers=True,
                            )
                        continue
                    if regime_dir == 1 and cfg.chop_b3_confirmed_regime_exit and not regime_confirmed:
                        continue
                    self.virtual_pm.stop_position(cfg.trading_pair, vp.book_key, close_type=CloseType.EARLY_STOP, now=now)
                    stopped_any = True
                elif not vp.is_trading and vp.open_filled_amount == s_decimal_0:
                    side_int = 1 if vp.spec.side == TradeType.BUY else -1
                    expected = (
                        ctrl.processed_data.get("chop_funding_signal", 0)
                        if vp.spec.mode == "CHOP_B3"
                        else (
                            ctrl.processed_data.get("chop_mr_signal", 0)
                            if vp.spec.mode == "CHOP_MR"
                            else (
                                ctrl.processed_data.get("core_trend_signal", 0)
                                if vp.spec.mode == "CORE_TREND"
                                else ctrl.processed_data.get("signal", 0)
                            )
                        )
                    )
                    if expected != side_int:
                        self.virtual_pm.stop_position(cfg.trading_pair, vp.book_key, close_type=CloseType.EXPIRED, now=now)
                        stopped_any = True
            return stopped_any

        pos = self.pm.get_active(cfg.trading_pair)
        if pos is None or not pos.is_active:
            return False

        # Reversion fixed unrealized quote TP
        if cfg.signal_mode == "reversion" and cfg.fixed_unrealized_tp_quote is not None and pos.is_trading:
            mid = self.market_data.get_price_by_type(cfg.connector_name, cfg.trading_pair, PriceType.MidPrice)
            if mid.is_finite() and mid > s_decimal_0 and pos.net_pnl_quote(mid) > cfg.fixed_unrealized_tp_quote:
                ctrl.processed_data["reason"] = f"fixed_unrealized_tp({pos.net_pnl_quote(mid):.2f})"
                ctrl.cooldown_until = max(ctrl.cooldown_until, now + float(cfg.cooldown_time))
                await self.pm.stop_position(cfg.trading_pair, close_type=CloseType.TAKE_PROFIT)
                return True

        # CHOP_MR / CHOP_B3: close when trend regime resumes, honoring V4 handoff & confirmed-regime exits
        regime_dir = ctrl.processed_data.get("regime_dir", 0)
        regime_confirmed = bool(ctrl.processed_data.get("regime_confirmed", False))
        if pos.spec.mode == "CHOP_MR" and regime_dir != 0:
            side_int = 1 if pos.spec.side == TradeType.BUY else -1
            same_dir_active = regime_dir == side_int
            if cfg.chop_mr_same_dir_handoff and same_dir_active:
                if (pos.is_trading or pos.open_filled_amount > s_decimal_0) and not pos.soft_be_triggered:
                    mid = self.market_data.get_price_by_type(cfg.connector_name, cfg.trading_pair, PriceType.MidPrice)
                    if mid.is_finite() and mid > Decimal("0") and pos.gross_pnl_pct(mid) >= Decimal("0.004"):
                        pos.soft_be_triggered = True
                        pos.effective_sl_floor_pct = max(
                            pos.effective_sl_floor_pct if pos.effective_sl_floor_pct is not None else Decimal("-1"),
                            Decimal("0.002"),
                        )
                return False
            if cfg.chop_mr_confirmed_regime_exit and not regime_confirmed:
                return False
            logger.info("[%s] Regime resumed (%s); closing CHOP_MR position", cfg.trading_pair, regime_dir)
            await self.pm.stop_position(cfg.trading_pair, close_type=CloseType.EARLY_STOP)
            return True
        if pos.spec.mode == "CHOP_B3" and regime_dir != 0:
            if (
                cfg.b3_handoff_same_dir
                and regime_dir == -1
                and (pos.is_trading or pos.open_filled_amount > s_decimal_0)
            ):
                ctrl.processed_data["b3_handed_off"] = True
                if not pos.b3_handed_off:
                    await self.pm.update_barriers(
                        cfg.trading_pair,
                        take_profit=Decimal("0.08"),
                        time_limit=max(int(cfg.chop_funding_time_limit), 172800),
                        trailing_stop=TrailingStop(
                            activation_price=Decimal("0.015"),
                            trailing_delta=Decimal("0.012"),
                        ),
                        use_gross_pnl_triggers=True,
                    )
                return False
            if regime_dir == 1 and cfg.chop_b3_confirmed_regime_exit and not regime_confirmed:
                return False
            logger.info("[%s] Regime resumed (%s); closing %s position", cfg.trading_pair, regime_dir, pos.spec.mode)
            await self.pm.stop_position(cfg.trading_pair, close_type=CloseType.EARLY_STOP)
            return True

        # C12-F2 (A1 strict ONEWAY): yield CORE_TREND cleanly so SWING is never blocked on core leaders
        if (
            pos.spec.mode == "CORE_TREND"
            and cfg.core_yield_to_swing
            and (pos.is_trading or pos.open_filled_amount > s_decimal_0)
        ):
            swing_sig = ctrl.processed_data.get("signal", 0)
            if swing_sig != 0 and self._can_swing_preempt_xsec(ctrl, now, swing_sig):
                logger.info("[%s] SWING signal active; yielding CORE_TREND position", cfg.trading_pair)
                await self.pm.stop_position(cfg.trading_pair, close_type=CloseType.EARLY_STOP)
                return True

        # XSEC_MOM lifecycle: yield on SWING only if SWING can enter; honor min_hold; zero-turnover 48h rebalance
        if pos.spec.mode == "XSEC_MOM" and (pos.is_trading or pos.open_filled_amount > s_decimal_0):
            swing_sig = ctrl.processed_data.get("signal", 0)
            if swing_sig != 0 and self._can_swing_preempt_xsec(ctrl, now, swing_sig):
                logger.info("[%s] SWING signal active; stopping XSEC_MOM position", cfg.trading_pair)
                await self.pm.stop_position(cfg.trading_pair, close_type=CloseType.EARLY_STOP)
                return True
            rebal_s = max(14400, int(cfg.xsec_rebal_hours) * 3600)
            cur_bucket = int(now // rebal_s)
            entry_bucket = int(pos.created_at // rebal_s)
            min_hold_s = int(cfg.xsec_min_hold_hours) * 3600
            if min_hold_s > 0 and (now - float(pos.created_at)) < min_hold_s:
                return False
            side_int = 1 if pos.spec.side == TradeType.BUY else -1
            if cur_bucket != entry_bucket and ctrl.processed_data.get("xsec_mom_signal", 0) != side_int:
                logger.info("[%s] XSEC_MOM rebalance rotated out; closing position", cfg.trading_pair)
                await self.pm.stop_position(cfg.trading_pair, close_type=CloseType.EARLY_STOP)
                return True
            return False

        # Unfilled entry order: cancel if signal flipped away
        if not pos.is_trading and pos.open_filled_amount == s_decimal_0:
            side_int = 1 if pos.spec.side == TradeType.BUY else -1
            expected = (
                ctrl.processed_data.get("xsec_mom_signal", 0)
                if pos.spec.mode == "XSEC_MOM"
                else (
                    ctrl.processed_data.get("chop_funding_signal", 0)
                    if pos.spec.mode == "CHOP_B3"
                    else (
                        ctrl.processed_data.get("chop_mr_signal", 0)
                        if pos.spec.mode == "CHOP_MR"
                        else (
                            ctrl.processed_data.get("core_trend_signal", 0)
                            if pos.spec.mode == "CORE_TREND"
                            else ctrl.processed_data.get("signal", 0)
                        )
                    )
                )
            )
            if expected != side_int:
                await self.pm.stop_position(cfg.trading_pair, close_type=CloseType.EXPIRED)
                return True
        return False

    def _active_candle_ts(self, ctrl: PairController) -> Optional[float]:
        if ctrl.snapshot is not None and getattr(ctrl.snapshot, "signal", 0):
            return ctrl.snapshot.candle_timestamp
        if ctrl.chop_snapshot is not None and ctrl.chop_snapshot.signal:
            return ctrl.chop_snapshot.candle_timestamp
        if ctrl.chop_funding_snapshot is not None and ctrl.chop_funding_snapshot.signal:
            return ctrl.chop_funding_snapshot.candle_timestamp
        if ctrl.core_snapshot is not None and ctrl.core_snapshot.signal:
            return ctrl.core_snapshot.candle_timestamp
        if getattr(ctrl, "xsec_signal", 0):
            rebal_s = max(14400, int(ctrl.config.xsec_rebal_hours) * 3600)
            return float(ctrl.xsec_bucket * rebal_s)
        if ctrl.snapshot is not None:
            return ctrl.snapshot.candle_timestamp
        return None

    def _can_enter(self, ctrl: PairController, now: float) -> bool:
        cfg = ctrl.config
        if self.virtual_pm is None and self.pm.get_active(cfg.trading_pair) is not None:
            ctrl.processed_data["reason"] = "position_or_order_in_progress"
            return False

        active_candle_ts = self._active_candle_ts(ctrl)
        # Allow re-attempt on same candle if previous attempt was unfilled & closed >= 5s ago
        closed_list = (
            self.virtual_pm.get_closed_for_pair(cfg.trading_pair)
            if self.virtual_pm is not None
            else self.pm.get_closed_for_pair(cfg.trading_pair)
        )
        if closed_list:
            last_closed = closed_list[-1]
            if (
                last_closed.open_filled_amount == s_decimal_0
                and last_closed.closed_at is not None
                and active_candle_ts is not None
                and active_candle_ts == ctrl.last_entry_candle
                and now >= last_closed.closed_at + 5.0
            ):
                ctrl.last_entry_candle = None

        if self.okx.get_leverage(cfg.trading_pair) != cfg.leverage:
            ctrl.processed_data["reason"] = "leverage_not_ready"
            return False
        if self.virtual_pm is None:
            ex_pos = self.okx.get_position(cfg.trading_pair)
            if ex_pos is not None and ex_pos.amount != s_decimal_0:
                ctrl.processed_data["reason"] = "exchange_position_present"
                return False
        if now < ctrl.cooldown_until:
            ctrl.processed_data["reason"] = "cooldown"
            return False
        if active_candle_ts is not None and active_candle_ts == ctrl.last_entry_candle:
            ctrl.processed_data["reason"] = "already_attempted_this_candle"
            return False
        return True

    async def _evaluate_entry(self, ctrl: PairController, now: float) -> None:
        cfg = ctrl.config
        if cfg.signal_mode == "human_swing":
            await self._human_swing_entry(ctrl, now)
        elif cfg.signal_mode == "momentum":
            await self._momentum_entry(ctrl, now)
        else:
            await self._reversion_entry(ctrl, now)

    async def _human_swing_entry(self, ctrl: PairController, now: float) -> None:
        cfg = ctrl.config
        swing_sig = ctrl.snapshot.signal if ctrl.snapshot is not None else 0
        chop_global_blocked = bool(self._any_swing_regime or self._has_macro_swing_open)
        use_chop_mr = (
            swing_sig == 0
            and not chop_global_blocked
            and cfg.chop_mr_enabled
            and ctrl.chop_snapshot is not None
            and bool(ctrl.chop_snapshot.signal)
        )
        use_chop_b3 = (
            swing_sig == 0
            and not chop_global_blocked
            and not use_chop_mr
            and cfg.chop_funding_enabled
            and ctrl.chop_funding_snapshot is not None
            and bool(ctrl.chop_funding_snapshot.signal)
        )
        use_core_trend = (
            swing_sig == 0
            and not use_chop_mr
            and not use_chop_b3
            and cfg.enable_core_trend
            and ctrl.core_snapshot is not None
            and bool(ctrl.core_snapshot.signal)
        )
        use_xsec_mom = (
            swing_sig == 0
            and not use_chop_mr
            and not use_chop_b3
            and not use_core_trend
            and cfg.enable_xsec_mom
            and bool(ctrl.xsec_signal)
        )
        if not swing_sig and not use_chop_mr and not use_chop_b3 and not use_core_trend and not use_xsec_mom:
            return
        if not self._can_enter(ctrl, now):
            return

        is_buy = (
            (swing_sig == 1)
            if swing_sig
            else (
                (ctrl.chop_snapshot.signal == 1)
                if use_chop_mr
                else (
                    (ctrl.chop_funding_snapshot.signal == 1)
                    if use_chop_b3
                    else (
                        (ctrl.core_snapshot.signal == 1)
                        if use_core_trend
                        else (ctrl.xsec_signal == 1)
                    )
                )
            )
        )
        if not is_buy and cfg.long_only:
            return

        # Batch 0: Enforce UTC daily_loss_limit on SWING / IDIO_SWING entries
        if swing_sig != 0 and cfg.daily_loss_limit > s_decimal_0 and self._daily_start_equity is not None:
            cur_eq_chk = self._total_account_equity()
            if cur_eq_chk is not None and cur_eq_chk <= self._daily_start_equity * (Decimal("1") - cfg.daily_loss_limit):
                ctrl.processed_data["reason"] = "daily_loss_limit_reached"
                return

        # Global concurrent position limits (CORE_TREND, XSEC_MOM, CHOP_MR, CHOP_B3 run in isolated slot pools)
        if self.virtual_pm is not None:
            all_v = self.virtual_pm.active_positions
            target_bk = "SWING" if swing_sig else ("CHOP_MR" if use_chop_mr else ("CHOP_B3" if use_chop_b3 else "CORE_TREND"))
            if self.virtual_pm.get_active(cfg.trading_pair, target_bk) is not None:
                ctrl.processed_data["reason"] = f"vbook_{target_bk}_active"
                return
            core_open_pairs = {p.trading_pair for p in all_v if p.spec.mode == "CORE_TREND" and p.trading_pair != cfg.trading_pair}
            xsec_open_pairs = set()
            mr_open_pairs = {p.trading_pair for p in all_v if p.spec.mode == "CHOP_MR" and p.trading_pair != cfg.trading_pair}
            b3_open_pairs = {p.trading_pair for p in all_v if p.spec.mode == "CHOP_B3" and p.trading_pair != cfg.trading_pair}
            other_open = {p.trading_pair for p in all_v if p.spec.mode in ("SWING", "IDIO_SWING") and p.trading_pair != cfg.trading_pair}
            open_pairs = other_open | ({cfg.trading_pair} if self.virtual_pm.get_active(cfg.trading_pair, "SWING") is not None else set())
        else:
            core_open_pairs = {
                p.trading_pair
                for p in self.pm.active_positions.values()
                if p.spec.mode == "CORE_TREND" and p.trading_pair != cfg.trading_pair
            }
            xsec_open_pairs = {
                p.trading_pair
                for p in self.pm.active_positions.values()
                if p.spec.mode == "XSEC_MOM" and p.trading_pair != cfg.trading_pair
            }
            mr_open_pairs = {
                p.trading_pair
                for p in self.pm.active_positions.values()
                if p.spec.mode == "CHOP_MR" and p.trading_pair != cfg.trading_pair
            }
            b3_open_pairs = {
                p.trading_pair
                for p in self.pm.active_positions.values()
                if p.spec.mode == "CHOP_B3" and p.trading_pair != cfg.trading_pair
            }
            open_pairs = {p.trading_pair for p in self.okx.account_positions.values() if p.amount != s_decimal_0}
            open_pairs |= {o.trading_pair for o in self.okx.in_flight_orders.values() if not o.is_done}
            open_pairs |= set(self.pm.active_positions.keys())
            other_open = (open_pairs - {cfg.trading_pair}) - core_open_pairs - xsec_open_pairs - mr_open_pairs - b3_open_pairs

        if use_core_trend:
            if len(core_open_pairs) >= cfg.core_trend_max_pos:
                ctrl.processed_data["reason"] = "max_core_trend_positions"
                return
        elif use_chop_mr:
            if len(mr_open_pairs) >= cfg.max_positions:
                ctrl.processed_data["reason"] = "max_chop_mr_positions"
                return
        elif use_chop_b3:
            if len(b3_open_pairs) >= cfg.max_positions:
                ctrl.processed_data["reason"] = "max_chop_b3_positions"
                return
        elif use_xsec_mom:
            top_k = max(1, int(cfg.xsec_top_k))
            if len(xsec_open_pairs) >= 2 * top_k:
                ctrl.processed_data["reason"] = "max_xsec_mom_positions"
                return
            cand_side = TradeType.BUY if is_buy else TradeType.SELL
            same_side_xsec = sum(
                1
                for p in self.pm.active_positions.values()
                if p.spec.mode == "XSEC_MOM"
                and p.trading_pair != cfg.trading_pair
                and p.spec.side == cand_side
            )
            if same_side_xsec >= top_k:
                ctrl.processed_data["reason"] = "max_xsec_mom_side_positions"
                return
        else:
            if swing_sig and getattr(ctrl.snapshot, "mode", "SWING") == "IDIO_SWING":
                src_pos = self.virtual_pm.active_positions if self.virtual_pm is not None else self.pm.active_positions.values()
                idio_open = sum(
                    1
                    for p in src_pos
                    if p.spec.mode == "IDIO_SWING" and p.trading_pair != cfg.trading_pair
                )
                if idio_open >= cfg.idio_max_positions:
                    ctrl.processed_data["reason"] = "max_idio_positions"
                    return
            if cfg.recycle_tp1_slots:
                if len(other_open) >= cfg.max_total_swing_positions:
                    ctrl.processed_data["reason"] = "max_total_swing_positions"
                    return
                unprot_other = set()
                for op_pair in other_open:
                    managed = (
                        self.virtual_pm.get_active(op_pair, "SWING")
                        if self.virtual_pm is not None
                        else self.pm.get_active(op_pair)
                    )
                    if managed is not None and managed.is_tp1_protected:
                        continue
                    unprot_other.add(op_pair)
                if len(unprot_other) >= cfg.max_positions:
                    ctrl.processed_data["reason"] = "max_concurrent_positions"
                    return
            elif len(other_open) >= cfg.max_positions:
                ctrl.processed_data["reason"] = "max_concurrent_positions"
                return

        # P1c: Deprioritize BTC in broad market resonance when altcoin candidates compete
        if (
            swing_sig
            and cfg.deprioritize_btc_broad
            and cfg.trading_pair == "BTC-USDT"
            and not getattr(ctrl.snapshot, "is_solo", False)
            and len(other_open) >= max(0, cfg.max_positions - 1)
        ):
            cur_ts = float(ctrl.snapshot.candle_timestamp)
            has_alt = any(
                p != "BTC-USDT" and p not in open_pairs and vals[0] == cur_ts
                for p, vals in self.market_data.xsec_scores.items()
            )
            if has_alt:
                ctrl.processed_data["reason"] = "btc_deprioritized_for_alt_leader"
                return

        try:
            usable_equity, max_avail_notional = self._resolve_equity_and_margin_cap(cfg.leverage)
            bid = self.market_data.get_price_by_type(cfg.connector_name, cfg.trading_pair, PriceType.BestBid)
            ask = self.market_data.get_price_by_type(cfg.connector_name, cfg.trading_pair, PriceType.BestAsk)
            if not bid.is_finite() or not ask.is_finite() or not (s_decimal_0 < bid < ask):
                raise ValueError("Invalid order book")
            mid = (bid + ask) / Decimal("2")
            if (ask - bid) / mid > cfg.max_bid_ask_spread_pct:
                raise ValueError("Bid/ask spread too wide")
            raw_price = min(bid, mid * (Decimal("1") - cfg.quote_offset_pct)) if is_buy else max(ask, mid * (Decimal("1") + cfg.quote_offset_pct))
            price = self.okx.quantize_order_price(cfg.trading_pair, raw_price)
            if price <= s_decimal_0 or (is_buy and price >= ask) or (not is_buy and price <= bid):
                raise ValueError("Quantized price would cross the book")

            effective_equity = usable_equity if usable_equity is not None else cfg.total_amount_quote
            if use_chop_mr:
                stop_pct = ctrl.chop_snapshot.stop_pct
                tp_pct = ctrl.chop_snapshot.take_profit_pct
                notional = chop_mr_notional(
                    cap=cfg.total_amount_quote,
                    equity=effective_equity,
                    chop_leverage=cfg.chop_mr_leverage,
                    margin_ratio=cfg.chop_mr_margin_ratio,
                    max_margin_cap=cfg.chop_mr_max_margin_cap,
                )
                mode = "CHOP_MR"
                level_id = "chop_mr_buy" if is_buy else "chop_mr_sell"
                candle_ts = ctrl.chop_snapshot.candle_timestamp
                exit_plan = TripleBarrierConfig(
                    take_profit=tp_pct,
                    stop_loss=stop_pct,
                    time_limit=cfg.chop_mr_time_limit,
                    open_order_type=OrderType.LIMIT_MAKER,
                    take_profit_order_type=OrderType.LIMIT,
                    stop_loss_order_type=OrderType.MARKET,
                    time_limit_order_type=OrderType.MARKET,
                    non_emerg_maker_exit_timeout_s=cfg.non_emerg_maker_exit_timeout_s,
                )
                reason_tag = "chop_mr_entry_submitted"
                extra = {"chop_mr_z": ctrl.chop_snapshot.z_score}
            elif use_chop_b3:
                stop_pct = ctrl.chop_funding_snapshot.stop_pct
                tp_pct = ctrl.chop_funding_snapshot.take_profit_pct
                notional = chop_mr_notional(
                    cap=cfg.total_amount_quote,
                    equity=effective_equity,
                    chop_leverage=cfg.chop_mr_leverage,
                    margin_ratio=cfg.chop_mr_margin_ratio,
                    max_margin_cap=cfg.chop_mr_max_margin_cap,
                )
                mode = "CHOP_B3"
                level_id = "chop_b3_sell"
                candle_ts = ctrl.chop_funding_snapshot.candle_timestamp
                exit_plan = TripleBarrierConfig(
                    take_profit=tp_pct,
                    stop_loss=stop_pct,
                    time_limit=cfg.chop_funding_time_limit,
                    open_order_type=OrderType.LIMIT_MAKER,
                    take_profit_order_type=OrderType.LIMIT,
                    stop_loss_order_type=OrderType.MARKET,
                    time_limit_order_type=OrderType.MARKET,
                    non_emerg_maker_exit_timeout_s=cfg.non_emerg_maker_exit_timeout_s,
                )
                reason_tag = "chop_funding_entry_submitted"
                extra = {
                    "chop_funding_rate": ctrl.chop_funding_snapshot.funding_rate,
                    "chop_funding_z": ctrl.chop_funding_snapshot.funding_z,
                    "b3_handoff_same_dir": cfg.b3_handoff_same_dir,
                }
            elif use_core_trend:
                csnap = ctrl.core_snapshot
                stop_pct = csnap.stop_pct
                dd_mult = self._dd_risk_mult(cfg, now)
                eff_core_risk = csnap.eff_risk_frac * dd_mult
                notional = core_trend_notional(
                    cap=cfg.total_amount_quote,
                    equity=effective_equity,
                    core_leverage=cfg.core_trend_leverage,
                    eff_risk_frac=eff_core_risk,
                    stop_pct=stop_pct,
                )
                chand4_delta = Decimal(f"{((cfg.core_trend_atr_mult * csnap.atr4h) / price):.6f}")
                mode = "CORE_TREND"
                level_id = "core_trend_buy" if is_buy else "core_trend_sell"
                candle_ts = csnap.candle_timestamp
                exit_plan = TripleBarrierConfig(
                    take_profit=csnap.take_profit_pct,
                    stop_loss=stop_pct,
                    time_limit=cfg.core_trend_time_limit,
                    trailing_stop=TrailingStop(activation_price=Decimal("-1"), trailing_delta=chand4_delta),
                    chandelier_atr4h_mult=cfg.core_trend_atr_mult,
                    use_gross_pnl_triggers=True,
                    open_order_type=OrderType.LIMIT_MAKER,
                    take_profit_order_type=OrderType.LIMIT,
                    stop_loss_order_type=OrderType.MARKET,
                    time_limit_order_type=OrderType.MARKET,
                    non_emerg_maker_exit_timeout_s=cfg.non_emerg_maker_exit_timeout_s,
                )
                reason_tag = "core_trend_entry_submitted"
                extra = {
                    "core_trend_atr4h": csnap.atr4h,
                    "dd_risk_mult": dd_mult,
                    "eff_risk_frac": eff_core_risk,
                }
            elif use_xsec_mom:
                stop_pct = cfg.xsec_sl_pct
                notional = xsec_mom_notional(
                    cap=cfg.total_amount_quote,
                    equity=effective_equity,
                    xsec_leverage=cfg.xsec_leverage,
                    leg_margin_ratio=cfg.xsec_leg_margin_ratio,
                )
                rebal_s = max(14400, int(cfg.xsec_rebal_hours) * 3600)
                mode = "XSEC_MOM"
                level_id = "xsec_mom_buy" if is_buy else "xsec_mom_sell"
                candle_ts = float(ctrl.xsec_bucket * rebal_s)
                exit_plan = TripleBarrierConfig(
                    take_profit=None,
                    stop_loss=stop_pct,
                    time_limit=None,
                    open_order_type=OrderType.LIMIT_MAKER,
                    take_profit_order_type=OrderType.LIMIT,
                    stop_loss_order_type=OrderType.MARKET,
                    time_limit_order_type=OrderType.MARKET,
                )
                reason_tag = "xsec_mom_entry_submitted"
                extra = {
                    "xsec_ir72": round(ctrl.xsec_ir, 3),
                    "xsec_bucket": ctrl.xsec_bucket,
                }
            else:
                snap = ctrl.snapshot
                stop_pct = snap.stop_pct
                dd_mult = self._dd_risk_mult(cfg, now)
                oc_mult = Decimal("1")
                if self.onchain_cex_veto_enabled and self.onchain_feed is not None:
                    try:
                        oc_mult = self.onchain_feed.cex_veto_multiplier(snap.mode, is_buy, now)
                    except Exception:
                        oc_mult = Decimal("1")
                ctrl.processed_data["onchain_cex_mult"] = float(oc_mult)
                cache = self.market_data.regime_cache
                pair_corrs = cache.get("pair_corrs", {}) if isinstance(cache, dict) else {}
                total_eq_ref = self._total_account_equity() or effective_equity
                if self.virtual_pm is not None:
                    # Under virtual_books=True, self.okx.account_positions includes 34-coin XSEC overlay legs.
                    # Build synthetic SWING-only positions from virtual_pm so XSEC never consumes SWING risk budget.
                    swing_acc_positions: Dict[str, Any] = {}
                    for vp in self.virtual_pm.active_positions:
                        if vp.spec.mode not in ("SWING", "IDIO_SWING"):
                            continue
                        qty = vp.remaining_amount if vp.remaining_amount > s_decimal_0 else vp.spec.amount
                        if qty <= s_decimal_0:
                            continue
                        signed_qty = qty if vp.spec.side == TradeType.BUY else -qty
                        vp_mid = self.market_data.get_price_by_type(self.okx.name, vp.trading_pair, PriceType.MidPrice)
                        ep_f = vp.entry_price
                        upnl = (
                            (vp_mid - ep_f) * signed_qty
                            if (vp_mid.is_finite() and vp_mid > s_decimal_0 and ep_f > s_decimal_0)
                            else s_decimal_0
                        )
                        swing_acc_positions[f"{vp.trading_pair}:{vp.book_key}"] = types.SimpleNamespace(
                            trading_pair=vp.trading_pair,
                            amount=signed_qty,
                            entry_price=ep_f,
                            unrealized_pnl=upnl,
                        )
                    risk_positions = swing_acc_positions
                    risk_inflight: Dict[str, Any] = {}
                else:
                    risk_positions = self.okx.account_positions
                    risk_inflight = self.okx.in_flight_orders
                capped_risk = cap_swing_risk_fraction(
                    base_eff_risk=snap.eff_risk_frac * dd_mult * oc_mult,
                    candidate_sign=1.0 if is_buy else -1.0,
                    candidate_corr=float(pair_corrs.get(cfg.trading_pair, 1.0 if cfg.trading_pair == "BTC-USDT" else 0.75)),
                    account_positions=risk_positions,
                    in_flight_orders=risk_inflight,
                    open_risk_meta=self.market_data.open_risk_meta,
                    pair_corrs=pair_corrs,
                    equity=float(total_eq_ref),
                    settings=cfg,
                    exclude_pair=cfg.trading_pair,
                )
                if capped_risk is None:
                    ctrl.processed_data["reason"] = "corr_risk_budget_exhausted"
                    return
                eff_margin_ratio = min(cfg.margin_ratio, Decimal("0.12")) if snap.mode == "IDIO_SWING" else cfg.margin_ratio
                notional = human_swing_notional(
                    cap=cfg.total_amount_quote,
                    equity=effective_equity,
                    leverage=cfg.leverage,
                    eff_risk_frac=capped_risk,
                    stop_pct=stop_pct,
                    margin_ratio=eff_margin_ratio,
                    max_margin_cap=cfg.max_margin_cap,
                    max_nominal_equity_mult=(
                        cfg.max_nominal_equity_mult
                        if (
                            (snap.mode == "SWING" or (snap.mode == "IDIO_SWING" and cfg.idio_full_guards))
                            and cfg.max_nominal_equity_mult > s_decimal_0
                        )
                        else None
                    ),
                )
                soft_be_trig = cfg.soft_be_trig_pct if cfg.soft_be_trig_pct > s_decimal_0 else None
                soft_be_lock = None
                if soft_be_trig is not None:
                    if cfg.soft_be_lock_atr15_mult > Decimal("-90"):
                        soft_be_lock = Decimal(f"{(cfg.soft_be_lock_atr15_mult * snap.atr15 / price):.6f}")
                    else:
                        soft_be_lock = cfg.soft_be_lock_pct
                tp1_tp = cfg.tp1_pct if (cfg.tp1_frac > s_decimal_0 and cfg.tp1_pct > s_decimal_0) else None
                tp1_close = cfg.tp1_frac if tp1_tp is not None else None
                tp1_be_lock = cfg.tp1_be_lock_pct if tp1_tp is not None else None
                tp2_tp = cfg.tp2_pct if (cfg.tp2_frac > s_decimal_0 and cfg.tp2_pct > s_decimal_0) else None
                tp2_close = cfg.tp2_frac if tp2_tp is not None else None
                tp2_be_lock = cfg.tp2_lock_pct if tp2_tp is not None else None

                if cfg.swing_trail_mode == "chand_1h_live":
                    atr1h_entry = snap.atr1h if snap.atr1h > s_decimal_0 else (snap.atr15 * Decimal("2"))
                    chand_delta = Decimal(f"{((cfg.trail_atr_pb_mult * atr1h_entry) / price):.6f}")
                    act_px = cfg.tp1_pct if (cfg.trail_arm_mode == "tp1" and tp1_tp is not None) else s_decimal_0
                    trailing = TrailingStop(activation_price=act_px, trailing_delta=chand_delta)
                    chand_mult = cfg.trail_atr_pb_mult
                    arm_on_tp1 = cfg.trail_arm_mode == "tp1" and tp1_tp is not None
                    use_gross = True
                else:
                    trailing = TrailingStop(activation_price=snap.trail_trig, trailing_delta=snap.trail_pb)
                    chand_mult = None
                    arm_on_tp1 = False
                    use_gross = bool(soft_be_trig is not None or tp1_tp is not None or tp2_tp is not None)

                mode = snap.mode
                level_id = "buy_0" if is_buy else "sell_0"
                candle_ts = snap.candle_timestamp
                exit_plan = TripleBarrierConfig(
                    take_profit=cfg.swing_tp_pct,
                    stop_loss=stop_pct,
                    time_limit=cfg.time_limit,
                    trailing_stop=trailing,
                    open_order_type=OrderType.LIMIT_MAKER,
                    take_profit_order_type=OrderType.LIMIT,
                    stop_loss_order_type=OrderType.MARKET,
                    time_limit_order_type=OrderType.MARKET,
                    soft_be_trigger_pct=soft_be_trig,
                    soft_be_stop_loss_pct=soft_be_lock,
                    tp1_take_profit=tp1_tp,
                    tp1_close_pct=tp1_close,
                    tp1_order_type=OrderType.LIMIT,
                    tp1_be_stop_loss_pct=tp1_be_lock,
                    tp2_take_profit=tp2_tp,
                    tp2_close_pct=tp2_close,
                    tp2_order_type=OrderType.LIMIT,
                    tp2_be_stop_loss_pct=tp2_be_lock,
                    trailing_arm_on_tp1=arm_on_tp1,
                    trailing_floor_pct=cfg.trail_floor_pct,
                    chandelier_atr1h_mult=chand_mult,
                    use_gross_pnl_triggers=use_gross,
                    non_emerg_maker_exit_timeout_s=cfg.non_emerg_maker_exit_timeout_s,
                )
                reason_tag = "entry_submitted"
                extra = {
                    "tp1_pct": tp1_tp,
                    "tp1_frac": tp1_close,
                    "tp2_pct": tp2_tp,
                    "tp2_frac": tp2_close,
                    "dd_risk_mult": dd_mult,
                    "eff_risk_frac": capped_risk,
                }

            if max_avail_notional is not None:
                notional = min(notional, max_avail_notional)
            amount = self.okx.quantize_order_amount(cfg.trading_pair, notional / price)
            rules = self.okx.get_trading_rule(cfg.trading_pair)
            min_notional = max(rules.min_notional_size, rules.min_order_value)
            if amount <= s_decimal_0 or amount < rules.min_order_size or amount * price < min_notional:
                raise ValueError("Budget below exchange minimum order size")
            if amount * price > notional:
                raise ValueError("Quantized order exceeds notional budget")
        except (ValueError, ArithmeticError, KeyError) as err:
            ctrl.processed_data["reason"] = str(err)
            return

        spec = PositionSpec(
            controller_id=cfg.id,
            trading_pair=cfg.trading_pair,
            side=TradeType.BUY if is_buy else TradeType.SELL,
            amount=amount,
            entry_price=price,
            leverage=cfg.leverage,
            exit_plan=exit_plan,
            level_id=level_id,
            mode=mode,
            refresh_time_s=cfg.executor_refresh_time,
            created_at=now,
        )
        if self.virtual_pm is not None:
            self.virtual_pm.open_position(spec)
        else:
            await self.pm.open_position(spec)
        if mode not in ("CHOP_MR", "CHOP_B3"):
            sl_f = float(stop_pct)
            px_f = float(price)
            self._update_open_risk_meta(
                cfg.trading_pair,
                mid,
                pending_meta={
                    "mode": mode,
                    "side": 1 if is_buy else -1,
                    "entry_price": px_f,
                    "stop_loss": px_f * (1.0 - sl_f) if is_buy else px_f * (1.0 + sl_f),
                    "trail_trig": float(exit_plan.trailing_stop.activation_price) if exit_plan.trailing_stop else 0.016,
                    "trail_pb": float(exit_plan.trailing_stop.trailing_delta) if exit_plan.trailing_stop else 0.006,
                    "peak": px_f,
                    "trough": px_f,
                    "amount": float(amount),
                },
            )
        ctrl.last_entry_candle = candle_ts
        ctrl.processed_data.update({"reason": reason_tag, "stop_loss": stop_pct, "notional": notional, **extra})

    async def _momentum_entry(self, ctrl: PairController, now: float) -> None:
        cfg = ctrl.config
        if ctrl.snapshot is None or ctrl.snapshot.signal != 1 or not self._can_enter(ctrl, now):
            return
        try:
            _, max_avail_notional = self._resolve_equity_and_margin_cap(cfg.leverage)
            bid = self.market_data.get_price_by_type(cfg.connector_name, cfg.trading_pair, PriceType.BestBid)
            ask = self.market_data.get_price_by_type(cfg.connector_name, cfg.trading_pair, PriceType.BestAsk)
            if not bid.is_finite() or not ask.is_finite() or not (s_decimal_0 < bid < ask):
                raise ValueError("Invalid order book")
            mid = (bid + ask) / Decimal("2")
            if (ask - bid) / mid > cfg.max_bid_ask_spread_pct:
                raise ValueError("Bid/ask spread too wide")
            stop_pct = ctrl.snapshot.stop_pct
            notional = momentum_notional(cfg.total_amount_quote, cfg.risk_frac, stop_pct)
            if max_avail_notional is not None:
                notional = min(notional, max_avail_notional)
            amount = self.okx.quantize_order_amount(cfg.trading_pair, notional / ask)
            rules = self.okx.get_trading_rule(cfg.trading_pair)
            min_notional = max(rules.min_notional_size, rules.min_order_value)
            if amount <= s_decimal_0 or amount < rules.min_order_size or amount * ask < min_notional:
                raise ValueError("Budget below exchange minimum order size")
        except (ValueError, ArithmeticError, KeyError) as err:
            ctrl.processed_data["reason"] = str(err)
            return

        spec = PositionSpec(
            controller_id=cfg.id,
            trading_pair=cfg.trading_pair,
            side=TradeType.BUY,
            amount=amount,
            entry_price=ask,
            leverage=cfg.leverage,
            mode="MOMENTUM",
            level_id="buy_0",
            refresh_time_s=cfg.executor_refresh_time,
            created_at=now,
            exit_plan=TripleBarrierConfig(
                stop_loss=stop_pct,
                time_limit=cfg.time_limit,
                trailing_stop=TrailingStop(activation_price=Decimal("0.001"), trailing_delta=stop_pct),
                open_order_type=OrderType.MARKET,
                take_profit_order_type=OrderType.MARKET,
                stop_loss_order_type=OrderType.MARKET,
                time_limit_order_type=OrderType.MARKET,
            ),
        )
        if self.virtual_pm is not None:
            self.virtual_pm.open_position(spec)
        else:
            await self.pm.open_position(spec)
        ctrl.last_entry_candle = ctrl.snapshot.candle_timestamp
        ctrl.processed_data.update({"reason": "entry_submitted", "stop_loss": stop_pct, "notional": notional})

    async def _reversion_entry(self, ctrl: PairController, now: float) -> None:
        cfg = ctrl.config
        if ctrl.snapshot is None or not ctrl.snapshot.signal or not self._can_enter(ctrl, now):
            return
        try:
            _, max_avail_notional = self._resolve_equity_and_margin_cap(cfg.leverage)
            bid = self.market_data.get_price_by_type(cfg.connector_name, cfg.trading_pair, PriceType.BestBid)
            ask = self.market_data.get_price_by_type(cfg.connector_name, cfg.trading_pair, PriceType.BestAsk)
            if not bid.is_finite() or not ask.is_finite() or not (s_decimal_0 < bid < ask):
                raise ValueError("Invalid order book")
            mid = (bid + ask) / Decimal("2")
            if (ask - bid) / mid > cfg.max_bid_ask_spread_pct:
                raise ValueError("Bid/ask spread too wide")
            is_buy = ctrl.snapshot.signal == 1
            raw_price = min(bid, mid * (Decimal("1") - cfg.quote_offset_pct)) if is_buy else max(ask, mid * (Decimal("1") + cfg.quote_offset_pct))
            price = self.okx.quantize_order_price(cfg.trading_pair, raw_price)
            if price <= s_decimal_0 or (is_buy and price >= ask) or (not is_buy and price <= bid):
                raise ValueError("Quantized price would cross the book")
            barriers = calculate_barriers(ctrl.snapshot, price, cfg)
            risk_budget = cfg.take_profit_quote / (cfg.min_reward_risk * (barriers.stop_loss + cfg.round_trip_cost_pct))
            notional = min(cfg.total_amount_quote, risk_budget)
            if max_avail_notional is not None:
                notional = min(notional, max_avail_notional)
            amount = self.okx.quantize_order_amount(cfg.trading_pair, notional / price)
            rules = self.okx.get_trading_rule(cfg.trading_pair)
            min_notional = max(rules.min_notional_size, rules.min_order_value)
            if amount <= s_decimal_0 or amount < rules.min_order_size or amount * price < min_notional:
                raise ValueError("Budget below exchange minimum order size")
            if amount * price > notional:
                raise ValueError("Quantized order exceeds notional budget")
        except (ValueError, ArithmeticError, KeyError) as err:
            ctrl.processed_data["reason"] = str(err)
            return

        spec = PositionSpec(
            controller_id=cfg.id,
            trading_pair=cfg.trading_pair,
            side=TradeType.BUY if is_buy else TradeType.SELL,
            amount=amount,
            entry_price=price,
            leverage=cfg.leverage,
            mode="REVERSION",
            level_id="buy_0" if is_buy else "sell_0",
            refresh_time_s=cfg.executor_refresh_time,
            created_at=now,
            exit_plan=TripleBarrierConfig(
                take_profit=barriers.take_profit,
                stop_loss=barriers.stop_loss,
                take_profit_quote=cfg.take_profit_quote,
                time_limit=cfg.time_limit,
                open_order_type=OrderType.LIMIT_MAKER,
                take_profit_order_type=OrderType.LIMIT,
                stop_loss_order_type=OrderType.MARKET,
                time_limit_order_type=OrderType.MARKET,
            ),
        )
        if self.virtual_pm is not None:
            self.virtual_pm.open_position(spec)
        else:
            await self.pm.open_position(spec)
        ctrl.last_entry_candle = ctrl.snapshot.candle_timestamp
        ctrl.processed_data.update({"reason": "entry_submitted", "target_price": barriers.target_price, "stop_loss": barriers.stop_loss})

    # --- Reporting & Status ---

    def format_status(self) -> str:
        if not self.okx.ready:
            return "Market connectors are not ready."
        lines = []
        for ctrl in self.controllers.values():
            lines.append(f"Controller: {ctrl.config.id} ({ctrl.config.trading_pair})")
            lines.append(f"  {ctrl.format_status_line()}")
            active = self.pm.get_active(ctrl.config.trading_pair)
            if active is not None:
                mid = self.market_data.get_price_by_type(ctrl.config.connector_name, ctrl.config.trading_pair, PriceType.MidPrice)
                upnl = active.unrealized_pnl_quote(mid) if mid.is_finite() and mid > s_decimal_0 else s_decimal_0
                lines.append(
                    f"  Position[{active.spec.mode}] {active.spec.side.name} {active.status.value} "
                    f"qty={active.remaining_amount} entry={active.entry_price:.4f} "
                    f"tp1={active.tp1_done} tp2={active.tp2_partial_done} sl_floor={active.effective_sl_floor_pct} upnl={upnl:.2f} USDT"
                )
        return "\n".join(lines)

    def get_structured_status(self) -> Dict[str, Any]:
        controllers_out: Dict[str, Any] = {}
        for ctrl in self.controllers.values():
            pair = ctrl.config.trading_pair
            mid = self.market_data.get_price_by_type(ctrl.config.connector_name, pair, PriceType.MidPrice)
            valid_mid = mid if (mid.is_finite() and mid > s_decimal_0) else s_decimal_0

            if self.virtual_pm is not None:
                active_list = self.virtual_pm.get_active_for_pair(pair)
                closed = self.virtual_pm.get_closed_for_pair(pair)
                realized = sum((p.realized_pnl_quote() - p.total_fees_quote for p in closed), s_decimal_0)
                realized += sum((p.realized_pnl_quote() - p.total_fees_quote for p in active_list), s_decimal_0)
                unrealized = (
                    sum((p.unrealized_pnl_quote(valid_mid) for p in active_list), s_decimal_0)
                    if valid_mid > s_decimal_0
                    else s_decimal_0
                )
                active_dict = active_list[0].to_recovery_dict() if active_list else None
                active_books = [p.to_recovery_dict() for p in active_list]
            else:
                active = self.pm.get_active(pair)
                closed = self.pm.get_closed_for_pair(pair)
                realized = sum((p.realized_pnl_quote() - p.total_fees_quote for p in closed), s_decimal_0)
                unrealized = active.unrealized_pnl_quote(valid_mid) if (active and valid_mid > s_decimal_0) else s_decimal_0
                if active is not None:
                    realized += active.realized_pnl_quote() - active.total_fees_quote
                active_dict = active.to_recovery_dict() if active else None
                active_books = [active_dict] if active_dict is not None else []

            controllers_out[ctrl.config.id] = {
                "trading_pair": pair,
                "signal_mode": ctrl.config.signal_mode,
                "status": "HALTED" if ctrl.halted else "RUNNING",
                "custom_info": {k: str(v) if isinstance(v, Decimal) else v for k, v in ctrl.processed_data.items()},
                "performance": {
                    "realized_pnl_quote": float(realized),
                    "unrealized_pnl_quote": float(unrealized),
                    "global_pnl_quote": float(realized + unrealized),
                    "closed_trades": len(closed),
                    "active": active_dict,
                    "active_books": active_books,
                },
            }

        cache = self.market_data.regime_cache if isinstance(self.market_data.regime_cache, dict) else {}
        btc_state = cache.get("btc_state")
        btc_4h_dir = None
        if isinstance(btc_state, tuple) and len(btc_state) >= 2:
            btc_4h_dir = 1 if btc_state[0] else (-1 if btc_state[1] else 0)
        breadth = cache.get("breadth")
        breadth_bull = float(breadth[0]) if isinstance(breadth, tuple) and len(breadth) >= 1 else None
        breadth_bear = float(breadth[1]) if isinstance(breadth, tuple) and len(breadth) >= 2 else None
        market_regime = {
            "btc_4h_dir": btc_4h_dir,
            "btc_1d_bull": cache.get("btc_1d_bull"),
            "breadth_bull": breadth_bull,
            "breadth_bear": breadth_bear,
            "any_swing_regime": bool(self._any_swing_regime),
            "has_macro_swing_open": bool(self._has_macro_swing_open),
        }
        return {"controllers": controllers_out, "market_regime": market_regime}
