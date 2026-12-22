"""Single-position mean reversion, retaining the existing pmm_simple entry point."""

from decimal import Decimal, InvalidOperation
from typing import Literal, Optional, Tuple

from pydantic import Field, field_validator

from controllers.market_making.mean_reversion import MeanReversionSettings, calculate_barriers, calculate_snapshot
from hummingbot.core.data_type.common import MarketDict, OrderType, PositionAction, PositionMode, PriceType, TradeType
from hummingbot.data_feed.candles_feed.data_types import CandlesConfig
from hummingbot.strategy_v2.controllers.controller_base import ControllerBase, ControllerConfigBase
from hummingbot.strategy_v2.executors.data_types import ConnectorPair
from hummingbot.strategy_v2.executors.position_executor.data_types import (
    PositionExecutorConfig,
    TrailingStop,
    TripleBarrierConfig,
)
from hummingbot.strategy_v2.models.executor_actions import (
    CreateExecutorAction,
    StopExecutorAction,
    UpdateExecutorBarriersAction,
)
from hummingbot.strategy_v2.models.executors import CloseType
from hummingbot.strategy_v2.utils.common import parse_enum_value


class PMMSimpleConfig(ControllerConfigBase, MeanReversionSettings):
    controller_name: Literal["pmm_simple"] = "pmm_simple"
    controller_type: Literal["market_making"] = "market_making"
    connector_name: Literal["okx_perpetual"] = "okx_perpetual"
    trading_pair: str = Field(default="BTC-USDT", pattern=r"^[A-Z0-9]+-USDT$")
    total_amount_quote: Decimal = Field(default=Decimal("50"), gt=0)
    leverage: int = Field(default=3, ge=1, le=20)
    position_mode: PositionMode = PositionMode.ONEWAY
    take_profit_quote: Decimal = Field(default=Decimal("0.3"), gt=0)
    fixed_unrealized_tp_quote: Optional[Decimal] = Field(default=None, gt=1)

    @field_validator("fixed_unrealized_tp_quote", mode="before")
    @classmethod
    def validate_fixed_unrealized_tp(cls, value):
        if value is None or value == "" or value == "null" or value == "None":
            return None
        val = Decimal(str(value))
        if val <= 1:
            raise ValueError("fixed_unrealized_tp_quote must be greater than 1")
        return val

    @field_validator("position_mode", mode="before")
    @classmethod
    def validate_position_mode(cls, value):
        return parse_enum_value(PositionMode, value, "position_mode")

    def update_markets(self, markets: MarketDict) -> MarketDict:
        return markets.add_or_update(self.connector_name, self.trading_pair)


class PMMSimpleController(ControllerBase):
    def __init__(self, config: PMMSimpleConfig, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        self._snapshot = None
        self._chop_snapshot = None
        self._chop_funding_snapshot = None
        self._core_snapshot = None
        self._xsec_signal = 0
        self._xsec_ir = 0.0
        self._xsec_bucket = 0
        self._funding_hist_cache = None
        self._last_entry_candle = None
        self._cooldown_until = 0.0
        self._b3_handed_off_ids = set()
        self.market_data_provider.initialize_rate_sources([
            ConnectorPair(connector_name=config.connector_name, trading_pair=config.trading_pair)
        ])

    def get_candles_config(self):
        if self.config.signal_mode == "human_swing":
            min_5m = max(310, int(self.config.chop_mr_window) + 2) if self.config.chop_mr_enabled else 310
            max_4h = 210 if float(getattr(self.config, "vr_low_thresh", Decimal("0"))) > 0.0 else 72
            configs = [
                CandlesConfig(connector=self.config.connector_name, trading_pair=self.config.trading_pair,
                              interval="5m", max_records=min_5m),
                CandlesConfig(connector=self.config.connector_name, trading_pair=self.config.trading_pair,
                              interval="15m", max_records=max(self.config.atr_length + 10, 32)),
                CandlesConfig(connector=self.config.connector_name, trading_pair=self.config.trading_pair,
                              interval="1h", max_records=180),
                CandlesConfig(connector=self.config.connector_name, trading_pair=self.config.trading_pair,
                              interval="4h", max_records=max_4h),
            ]
            if (self.config.require_btc_4h or self.config.chop_mr_enabled or self.config.chop_funding_enabled) and self.config.trading_pair != "BTC-USDT":
                configs.extend([
                    CandlesConfig(connector=self.config.connector_name, trading_pair="BTC-USDT",
                                  interval="1h", max_records=180),
                    CandlesConfig(connector=self.config.connector_name, trading_pair="BTC-USDT",
                                  interval="4h", max_records=max_4h),
                ])
            if (
                self.config.counter_macro_long_scale < Decimal("1")
                or self.config.counter_macro_short_scale < Decimal("1")
            ):
                configs.append(
                    CandlesConfig(connector=self.config.connector_name, trading_pair="BTC-USDT",
                                  interval="1d", max_records=80)
                )
            return configs
        return [CandlesConfig(
            connector=self.config.connector_name, trading_pair=self.config.trading_pair,
            interval=self.config.candles_interval, max_records=self.config.candle_records,
        )]

    async def control_task(self):
        # A cash target would flatten a trend early. Momentum / human_swing exit via barriers/trail.
        fixed_tp_actions = (
            None if self.config.signal_mode in ("momentum", "human_swing")
            else self.fixed_unrealized_tp_actions()
        )
        if fixed_tp_actions is not None:
            if fixed_tp_actions:
                await self.send_actions(fixed_tp_actions)
            return

        # Cancel stale entry orders even when the candle feed is unavailable.
        # Filled positions have independent executor-level profit/loss checks.
        if self.executors_update_event.is_set():
            await self.update_processed_data()
            actions = self.determine_executor_actions()
            if actions:
                await self.send_actions(actions)

    def get_current_unrealized_pnl(self) -> Decimal:
        """Get current unrealized PnL matching the UNREALIZED (USDT) column in PERFORMANCE MATRIX."""
        if hasattr(self, "performance_report") and self.performance_report:
            val = getattr(self.performance_report, "unrealized_pnl_quote", None)
            if val is not None:
                return Decimal(str(val))
        total = Decimal("0")
        for ex in getattr(self, "executors_info", []):
            if not ex.is_done and hasattr(ex, "net_pnl_quote"):
                total += Decimal(str(ex.net_pnl_quote))
        for pos in getattr(self, "positions_held", []):
            if hasattr(pos, "unrealized_pnl_quote"):
                total += Decimal(str(pos.unrealized_pnl_quote))
        if total == Decimal("0") and hasattr(self, "market_data_provider"):
            try:
                connector = self.market_data_provider.get_connector(self.config.connector_name)
                for pos in getattr(connector, "account_positions", {}).values():
                    if pos.trading_pair == self.config.trading_pair and getattr(pos, "unrealized_pnl", None) is not None:
                        total += Decimal(str(pos.unrealized_pnl))
            except Exception:
                pass
        return total

    def fixed_unrealized_tp_actions(self):
        """If UNREALIZED (USDT) in PERFORMANCE MATRIX > fixed_unrealized_tp_quote (> 1),
        close position immediately without needing any other conditions."""
        target = getattr(self.config, "fixed_unrealized_tp_quote", None)
        if target is None:
            return None
        try:
            target = Decimal(str(target))
        except (ValueError, TypeError, ArithmeticError):
            return None
        if target <= 1:
            return None

        current_unrealized = self.get_current_unrealized_pnl()
        if current_unrealized <= target:
            return None

        has_active_executor = any(
            ex.is_active and (ex.is_trading or ex.filled_amount_quote > 0)
            for ex in getattr(self, "executors_info", [])
        )
        has_position = any(p.amount != 0 for p in getattr(self, "positions_held", []))
        connector = self.market_data_provider.get_connector(self.config.connector_name)
        has_exchange_pos = any(
            pos.trading_pair == self.config.trading_pair and pos.amount != 0
            for pos in getattr(connector, "account_positions", {}).values()
        )
        if not (has_active_executor or has_position or has_exchange_pos):
            return None

        self.logger().info(
            f"[{self.config.trading_pair}] Fixed unrealized TP triggered: "
            f"unrealized {current_unrealized:.4f} > target {target:.4f} USDT. "
            f"Immediately placing limit close order to lock in target profit."
        )
        self.processed_data["reason"] = f"fixed_unrealized_tp({current_unrealized:.2f}>{target:.2f})"
        now = self.market_data_provider.time()
        self._cooldown_until = max(self._cooldown_until, now + float(self.config.cooldown_time))

        # Collect client_order_ids of active close orders from executors so we don't cancel them
        active_close_order_ids = set()
        for executor in self.executors_info:
            if not executor.is_done:
                close_order = getattr(executor, "_close_order", None)
                if close_order and getattr(close_order, "order_id", None):
                    active_close_order_ids.add(close_order.order_id)
                tp_order = getattr(executor, "_take_profit_limit_order", None)
                if tp_order and getattr(tp_order, "order_id", None):
                    active_close_order_ids.add(tp_order.order_id)

        # Cancel hanging entry orders for this trading pair on the connector, preserving close orders
        if hasattr(connector, "in_flight_orders"):
            current_position = None
            if hasattr(connector, "account_positions") and connector.account_positions:
                for pos in connector.account_positions.values():
                    if getattr(pos, "trading_pair", None) == self.config.trading_pair:
                        current_position = pos
                        break
            pos_amount = getattr(current_position, "amount", Decimal("0"))
            for order in list(connector.in_flight_orders.values()):
                if getattr(order, "trading_pair", None) == self.config.trading_pair and not getattr(order, "is_done", True):
                    order_id = getattr(order, "client_order_id", None)
                    if order_id in active_close_order_ids:
                        continue
                    is_closing = False
                    if getattr(order, "position_action", None) == PositionAction.CLOSE:
                        is_closing = True
                    elif pos_amount > 0 and getattr(order, "trade_type", None) == TradeType.SELL:
                        is_closing = True
                    elif pos_amount < 0 and getattr(order, "trade_type", None) == TradeType.BUY:
                        is_closing = True
                    if not is_closing:
                        try:
                            connector.cancel(self.config.trading_pair, order.client_order_id)
                        except Exception:
                            pass

        actions = []
        owns_position = False
        for executor in self.executors_info:
            if not executor.is_done:
                owns_position = True
            if executor.is_active:
                actions.append(StopExecutorAction(
                    controller_id=self.config.id,
                    executor_id=executor.id,
                    keep_position=False,
                ))
        if not owns_position:
            self._limit_close_exchange_position(target)
        return actions

    def _limit_close_exchange_position(self, target_quote: Decimal):
        from decimal import Decimal

        from hummingbot.core.data_type.common import OrderType, PositionAction, PriceType

        connector = self.market_data_provider.get_connector(self.config.connector_name)
        rules = self.market_data_provider.get_trading_rules(self.config.connector_name, self.config.trading_pair)
        min_notional = max(rules.min_notional_size, getattr(rules, "min_order_value", Decimal("0")))
        for position in connector.account_positions.values():
            if position.trading_pair != self.config.trading_pair or position.amount == 0:
                continue
            pos_amount = Decimal(str(position.amount))
            amount = self.market_data_provider.quantize_order_amount(
                self.config.connector_name, self.config.trading_pair, abs(pos_amount))
            entry_price = getattr(position, "entry_price", None)
            if entry_price is None or entry_price <= 0:
                unrealized = getattr(position, "unrealized_pnl", Decimal("0"))
                mid = Decimal(str(self.market_data_provider.get_price_by_type(
                    self.config.connector_name, self.config.trading_pair, PriceType.MidPrice)))
                if pos_amount > 0:
                    entry_price = mid - (Decimal(str(unrealized)) / abs(pos_amount))
                else:
                    entry_price = mid + (Decimal(str(unrealized)) / abs(pos_amount))
            else:
                entry_price = Decimal(str(entry_price))

            if pos_amount > 0:
                raw_close_price = entry_price + (target_quote / amount)
            else:
                raw_close_price = entry_price - (target_quote / amount)

            close_price = self.market_data_provider.quantize_order_price(
                self.config.connector_name, self.config.trading_pair, raw_close_price)

            if amount <= 0 or amount < rules.min_order_size or amount * close_price < min_notional:
                self.processed_data["reason"] = "manual_close_below_minimum"
                continue

            order = dict(
                trading_pair=self.config.trading_pair, amount=amount,
                order_type=OrderType.LIMIT, price=close_price,
                position_action=PositionAction.OPEN,
            )
            if pos_amount > 0:
                connector.sell(**order)
            else:
                connector.buy(**order)
            self.logger().info(f"Limit close {self.config.trading_pair} amount={amount} price={close_price} target={target_quote}")

    def _get_live_funding_rate_and_z(self, now: float):
        """Fetch current funding rate from MarketDataProvider and causal 30d z-score from OKX REST cache."""
        import numpy as np

        fr_val = None
        try:
            finfo = self.market_data_provider.get_funding_info(self.config.connector_name, self.config.trading_pair)
            if finfo is not None and getattr(finfo, "rate", None) is not None:
                fr_val = float(finfo.rate)
        except Exception:
            fr_val = None

        fz_val = 0.0
        cache = getattr(self, "_funding_hist_cache", None)
        if cache is None or (now - cache[0]) >= 14400.0:
            rates = None
            try:
                import requests

                inst_id = f"{self.config.trading_pair}-SWAP"
                resp = requests.get(
                    "https://www.okx.com/api/v5/public/funding-rate-history",
                    params={"instId": inst_id, "limit": "90"},
                    timeout=2.5,
                )
                payload = resp.json() if resp.status_code == 200 else {}
                rows = payload.get("data", []) if payload.get("code") == "0" else []
                if len(rows) >= 21:
                    rates = [float(r["fundingRate"]) for r in rows]
            except Exception:
                rates = None
            if rates is not None:
                self._funding_hist_cache = (now, rates)
                cache = self._funding_hist_cache
            elif cache is None:
                self._funding_hist_cache = (now - 14100.0, [])
                cache = self._funding_hist_cache

        if fr_val is not None and cache and len(cache[1]) >= 21:
            arr = np.asarray(cache[1], dtype=np.float64)
            mu = float(np.mean(arr))
            sd = float(np.std(arr, ddof=0))
            fz_val = (fr_val - mu) / max(sd, 1e-8)
        return fr_val, fz_val

    async def update_processed_data(self):
        self._snapshot = None
        self._chop_snapshot = None
        self._chop_funding_snapshot = None
        self._core_snapshot = None
        self._xsec_signal = 0
        self._xsec_ir = 0.0
        self._xsec_bucket = 0
        self.processed_data = {
            "strategy": self.config.signal_mode,
            "signal": 0,
            "chop_mr_signal": 0,
            "chop_funding_signal": 0,
            "core_trend_signal": 0,
            "xsec_mom_signal": 0,
            "reason": "waiting_for_data",
        }
        try:
            if not self.market_data_provider.ready:
                self.processed_data["reason"] = self._data_readiness_reason()
                return
            mid = Decimal(str(self.market_data_provider.get_price_by_type(
                self.config.connector_name, self.config.trading_pair, PriceType.MidPrice)))
            if self.config.signal_mode == "human_swing":
                import numpy as np
                from controllers.market_making.human_swing import (
                    chop_funding_snapshot,
                    chop_mr_snapshot,
                    compute_market_breadth_with_prev,
                    core_trend_snapshot,
                    human_swing_snapshot,
                )

                now = self.market_data_provider.time()
                min_5m = max(310, int(self.config.chop_mr_window) + 2) if self.config.chop_mr_enabled else 310
                max_4h = 210 if float(getattr(self.config, "vr_low_thresh", Decimal("0"))) > 0.0 else 72
                c5 = self._get_candle_source(self.config.trading_pair, "5m", min_5m)
                c15 = self._get_candle_source(self.config.trading_pair, "15m", max(self.config.atr_length + 10, 32))
                c1h = self._get_candle_source(self.config.trading_pair, "1h", 40)
                c4h = self._get_candle_source(self.config.trading_pair, "4h", max_4h)
                shared_btc_4h, shared_breadth = self._get_shared_human_swing_regime(now)
                self._update_shared_open_risk_meta(mid)
                btc4h = None
                if (shared_btc_4h is None and self.config.require_btc_4h) or self.config.chop_mr_enabled or self.config.chop_funding_enabled or self.config.enable_core_trend:
                    btc4h = (c4h if self.config.trading_pair == "BTC-USDT"
                             else self._get_candle_source("BTC-USDT", "4h", max_4h))
                peer_feeds = None if shared_breadth is not None else self._collect_peer_regime_feeds()
                # Compute causal 5m 1h-vs-24h relative volume ratio when available
                rvol_1h = None
                try:
                    c5_vol_src = self._get_candle_source(self.config.trading_pair, "5m", 300, cols=6)
                    if isinstance(c5_vol_src, np.ndarray) and c5_vol_src.ndim == 2 and c5_vol_src.shape[1] >= 6 and len(c5_vol_src) >= 48:
                        vols = c5_vol_src[c5_vol_src[:, 0] + 300 <= now, 5]
                        if len(vols) >= 48:
                            v1 = float(np.mean(vols[-12:]))
                            v24 = float(np.mean(vols[-288:]))
                            if v24 > 0:
                                rvol_1h = v1 / v24
                except Exception:
                    rvol_1h = None

                cache = getattr(self.market_data_provider, "_human_swing_regime_cache", None)
                shared_btc_1d_bull = cache.get("btc_1d_bull") if isinstance(cache, dict) else None
                shared_prev_breadth = cache.get("prev_breadth") if isinstance(cache, dict) else None
                shared_vr_30d = (
                    cache.get("pair_vr_30d", {}).get(self.config.trading_pair)
                    if isinstance(cache, dict) else None
                )
                btc1d = None
                if shared_btc_1d_bull is None and (
                    self.config.counter_macro_long_scale < Decimal("1")
                    or self.config.counter_macro_short_scale < Decimal("1")
                ):
                    try:
                        btc1d = self._get_candle_source("BTC-USDT", "1d", 80)
                    except Exception:
                        btc1d = None

                live_fr = None
                if float(getattr(self.config, "swing_crowd_fr_thresh", Decimal("0"))) > 0.0:
                    try:
                        finfo = self.market_data_provider.get_funding_info(self.config.connector_name, self.config.trading_pair)
                        if finfo is not None and getattr(finfo, "rate", None) is not None:
                            fr_v = float(finfo.rate)
                            if np.isfinite(fr_v):
                                live_fr = fr_v
                    except Exception:
                        live_fr = None

                self._snapshot = human_swing_snapshot(
                    c5, c15, c1h, c4h, now, mid, self.config,
                    btc_candles_4h=btc4h if (self.config.require_btc_4h or self.config.min_regime_age_hours > 0) else None,
                    btc_candles_1d=btc1d,
                    peer_feeds=peer_feeds,
                    precomputed_btc_4h=shared_btc_4h,
                    precomputed_btc_1d_bull=shared_btc_1d_bull,
                    precomputed_breadth=shared_breadth,
                    precomputed_prev_breadth=shared_prev_breadth,
                    precomputed_vr_30d=shared_vr_30d,
                    is_btc=(self.config.trading_pair == "BTC-USDT"),
                    rvol_1h=rvol_1h,
                    funding_rate=live_fr,
                )
                snap = self._snapshot
                # Record causal cross-sectional candidate strength for slot arbitration
                try:
                    xsec = getattr(self.market_data_provider, "_human_swing_xsec_scores", None)
                    if not isinstance(xsec, dict):
                        xsec = {}
                        self.market_data_provider._human_swing_xsec_scores = xsec
                    if snap.signal != 0 and snap.mode == "SWING":
                        xsec[self.config.trading_pair] = (float(snap.candle_timestamp), float(snap.er4h), bool(snap.is_solo))
                    elif self.config.trading_pair in xsec and xsec[self.config.trading_pair][0] < float(snap.candle_timestamp):
                        xsec.pop(self.config.trading_pair, None)
                except Exception:
                    pass
                try:
                    atr1h_map = getattr(self.market_data_provider, "_human_swing_atr1h", None)
                    if not isinstance(atr1h_map, dict):
                        atr1h_map = {}
                        self.market_data_provider._human_swing_atr1h = atr1h_map
                    atr1h_map[self.config.trading_pair] = float(snap.atr1h)
                except Exception:
                    pass
                try:
                    atr4h_map = getattr(self.market_data_provider, "_human_swing_atr4h", None)
                    if not isinstance(atr4h_map, dict):
                        atr4h_map = {}
                        self.market_data_provider._human_swing_atr4h = atr4h_map
                    if getattr(snap, "atr4h", Decimal("0")) > 0:
                        atr4h_map[self.config.trading_pair] = float(snap.atr4h)
                except Exception:
                    pass
                self.processed_data.update({
                    "signal": snap.signal, "reference_price": mid, "rsi9": snap.rsi9,
                    "atr": snap.atr15, "atr1h": snap.atr1h, "atr4h": getattr(snap, "atr4h", Decimal("0")),
                    "stop_pct": snap.stop_pct, "er4h": snap.er4h,
                    "regime_dir": snap.regime_dir, "btc_1d_bull": shared_btc_1d_bull,
                    "candle_timestamp": snap.candle_timestamp, "reason": snap.reason,
                })
                shared_btc_state = cache.get("btc_state") if isinstance(cache, dict) else None
                if self.config.enable_core_trend and snap.signal == 0:
                    try:
                        core_snap = core_trend_snapshot(
                            c4h,
                            now,
                            mid,
                            self.config,
                            btc_candles_4h=btc4h,
                            btc_candles_1d=btc1d,
                            precomputed_btc_4h=shared_btc_4h,
                            precomputed_btc_1d_bull=shared_btc_1d_bull,
                        )
                        self._core_snapshot = core_snap
                        try:
                            atr4h_map = getattr(self.market_data_provider, "_human_swing_atr4h", None)
                            if not isinstance(atr4h_map, dict):
                                atr4h_map = {}
                                self.market_data_provider._human_swing_atr4h = atr4h_map
                            if core_snap.atr4h > 0:
                                atr4h_map[self.config.trading_pair] = float(core_snap.atr4h)
                        except Exception:
                            pass
                        self.processed_data.update({
                            "core_trend_signal": core_snap.signal,
                            "core_trend_reason": core_snap.reason,
                            "reason": core_snap.reason if core_snap.signal else self.processed_data["reason"],
                        })
                    except ValueError as core_err:
                        self.processed_data["core_trend_reason"] = str(core_err)
                if self.config.chop_mr_enabled and snap.signal == 0 and snap.regime_dir == 0:
                    try:
                        mr_snap = chop_mr_snapshot(
                            c5, c15, c4h, now, mid, self.config,
                            regime_dir=snap.regime_dir,
                            btc_candles_4h=btc4h,
                            precomputed_btc_state=shared_btc_state,
                        )
                        self._chop_snapshot = mr_snap
                        self.processed_data.update({
                            "chop_mr_signal": mr_snap.signal,
                            "chop_mr_z": mr_snap.z_score,
                            "chop_mr_reason": mr_snap.reason,
                            "reason": mr_snap.reason if mr_snap.signal else snap.reason,
                        })
                    except ValueError as mr_err:
                        self.processed_data["chop_mr_reason"] = str(mr_err)
                if (
                    self.config.chop_funding_enabled
                    and snap.signal == 0
                    and snap.regime_dir == 0
                    and (self._chop_snapshot is None or not self._chop_snapshot.signal)
                ):
                    try:
                        fr_val, fz_val = self._get_live_funding_rate_and_z(now)
                        b3_snap = chop_funding_snapshot(
                            c5, c15, c4h, now, fr_val, fz_val, self.config,
                            regime_dir=snap.regime_dir,
                            btc_candles_4h=btc4h,
                            precomputed_btc_state=shared_btc_state,
                        )
                        self._chop_funding_snapshot = b3_snap
                        self.processed_data.update({
                            "chop_funding_signal": b3_snap.signal,
                            "chop_funding_rate": b3_snap.funding_rate,
                            "chop_funding_z": b3_snap.funding_z,
                            "chop_funding_reason": b3_snap.reason,
                            "reason": b3_snap.reason if b3_snap.signal else self.processed_data["reason"],
                        })
                    except ValueError as b3_err:
                        self.processed_data["chop_funding_reason"] = str(b3_err)
                if bool(getattr(self.config, "enable_xsec_mom", False)):
                    from controllers.market_making.human_swing import compute_xsec_ir72_targets

                    xsec_targets = cache.get("xsec_targets") if isinstance(cache, dict) else None
                    xsec_ir = cache.get("xsec_ir") if isinstance(cache, dict) else None
                    if not isinstance(xsec_targets, dict):
                        p_feeds = peer_feeds if peer_feeds is not None else self._collect_peer_regime_feeds()
                        peer_4h_only = {p: tup[1] for p, tup in (p_feeds or {}).items()}
                        xsec_ft = float(getattr(self.config, "xsec_funding_tilt", Decimal("0")))
                        xsec_frs = self._collect_peer_funding_rates(peer_4h_only.keys()) if xsec_ft > 0.0 else None
                        xsec_targets, xsec_ir = compute_xsec_ir72_targets(
                            peer_4h_only,
                            now,
                            top_k=int(getattr(self.config, "xsec_top_k", 2)),
                            funding_rates=xsec_frs,
                            funding_tilt=xsec_ft,
                        )
                    rebal_s = max(14400, int(getattr(self.config, "xsec_rebal_hours", 48)) * 3600)
                    self._xsec_bucket = int(now // rebal_s)
                    self._xsec_signal = int((xsec_targets or {}).get(self.config.trading_pair, 0))
                    self._xsec_ir = float((xsec_ir or {}).get(self.config.trading_pair, 0.0))
                    self.processed_data.update({
                        "xsec_mom_signal": self._xsec_signal,
                        "xsec_ir72": round(self._xsec_ir, 3),
                        "xsec_bucket": self._xsec_bucket,
                    })
                try:
                    last_eq_ts = getattr(self.market_data_provider, "_human_swing_equity_refresh_ts", None)
                    if not isinstance(last_eq_ts, (int, float)) or (now - last_eq_ts) >= 60.0:
                        connector = self.market_data_provider.get_connector(self.config.connector_name)
                        if connector is not None:
                            self._get_live_dd_risk_mult(connector, now)
                            self.market_data_provider._human_swing_equity_refresh_ts = float(now)
                except Exception:
                    pass
                return
            candles = self.market_data_provider.get_candles_df(
                connector_name=self.config.connector_name, trading_pair=self.config.trading_pair,
                interval=self.config.candles_interval, max_records=self.config.candle_records,
            )
            if self.config.signal_mode == "momentum":
                from controllers.market_making.momentum import momentum_snapshot
                self._snapshot = momentum_snapshot(candles, self.market_data_provider.time(), mid, self.config)
                snapshot = self._snapshot
                self.processed_data.update({
                    "signal": snapshot.signal, "reference_price": mid, "momentum": snapshot.momentum,
                    "atr": snapshot.atr, "stop_pct": snapshot.stop_pct,
                    "candle_timestamp": snapshot.candle_timestamp,
                    "reason": "entry_candidate" if snapshot.signal else "momentum_below_threshold",
                })
                return
            self._snapshot = calculate_snapshot(candles, self.market_data_provider.time(), mid, self.config)
            snapshot = self._snapshot
            self.processed_data.update({
                "signal": snapshot.signal, "reference_price": mid, "mean": snapshot.mean,
                "std": snapshot.std, "atr": snapshot.atr, "z_score": snapshot.z_score,
                "closed_z_score": snapshot.closed_z_score, "candle_timestamp": snapshot.candle_timestamp,
                "reason": "entry_candidate" if snapshot.signal else "outside_entry_band",
            })
        except (ValueError, KeyError, TypeError, ArithmeticError) as error:
            self.processed_data["reason"] = str(error)
        except Exception:
            self.processed_data["reason"] = "market_data_error"
            self.logger().warning("Mean-reversion data unavailable; new entries suspended.", exc_info=True)

    def _data_readiness_reason(self):
        # Keep the shared readiness gate, but expose exactly which dependency blocks it.
        pending = []
        for name, connector in self.market_data_provider.connectors.items():
            if not connector.ready:
                missing = ",".join(key for key, ready in connector.status_dict.items() if not ready)
                pending.append(f"{name}[{missing or 'not_ready'}]")
        for name, feed in self.market_data_provider.candles_feeds.items():
            if not feed.ready:
                pending.append(f"{name}[candles={len(feed.candles_df)}/{feed.max_records}]")
        return "waiting_for_data" + (": " + "; ".join(pending) if pending else "")

    def determine_executor_actions(self):
        stops = self.stop_actions_proposal()
        return stops if stops else self.create_actions_proposal()

    def stop_actions_proposal(self):
        now = self.market_data_provider.time()
        signal = self.processed_data.get("signal", 0)
        chop_signal = self.processed_data.get("chop_mr_signal", 0)
        chop_funding_signal = self.processed_data.get("chop_funding_signal", 0)
        core_trend_signal = self.processed_data.get("core_trend_signal", 0)
        xsec_mom_signal = self.processed_data.get("xsec_mom_signal", 0)
        regime_dir = self.processed_data.get("regime_dir", 0)
        rebal_s = max(14400, int(getattr(self.config, "xsec_rebal_hours", 48)) * 3600)
        cur_xsec_bucket = int(now // rebal_s)
        stops = []
        for executor in self.executors_info:
            if not executor.is_active:
                continue
            level_id = getattr(getattr(executor, "config", None), "level_id", "") or ""
            is_chop_mr = level_id in ("chop_mr_buy", "chop_mr_sell")
            is_chop_b3 = level_id == "chop_b3_sell"
            is_core_trend = level_id in ("core_trend_buy", "core_trend_sell")
            is_xsec_mom = level_id in ("xsec_mom_buy", "xsec_mom_sell")
            if (is_chop_mr or is_chop_b3) and regime_dir != 0:
                if (
                    is_chop_b3
                    and bool(getattr(self.config, "b3_handoff_same_dir", False))
                    and regime_dir == -1
                    and (executor.is_trading or executor.filled_amount_quote > 0)
                ):
                    self.processed_data["b3_handed_off"] = True
                    already_handed = (
                        executor.id in self._b3_handed_off_ids
                        or bool((getattr(executor, "custom_info", None) or {}).get("b3_handed_off"))
                    )
                    if not already_handed:
                        self._b3_handed_off_ids.add(executor.id)
                        stops.append(UpdateExecutorBarriersAction(
                            controller_id=self.config.id,
                            executor_id=executor.id,
                            take_profit=Decimal("0.08"),
                            time_limit=max(int(self.config.chop_funding_time_limit), 172800),
                            trailing_stop=TrailingStop(
                                activation_price=Decimal("0.015"),
                                trailing_delta=Decimal("0.012"),
                            ),
                            use_gross_pnl_triggers=True,
                        ))
                    continue
                stops.append(StopExecutorAction(
                    controller_id=self.config.id,
                    executor_id=executor.id,
                    keep_position=False,
                ))
                continue
            side = 1 if executor.config.side == TradeType.BUY else -1
            if is_xsec_mom and (executor.is_trading or executor.filled_amount_quote > 0):
                # Yield cleanly to primary SWING/IDIO_SWING on ONEWAY accounts only if SWING can actually enter
                if signal != 0 and self._can_swing_preempt_xsec(now, signal):
                    stops.append(StopExecutorAction(
                        controller_id=self.config.id,
                        executor_id=executor.id,
                        keep_position=False,
                    ))
                    continue
                # 48h cross-sectional rebalance with zero-turnover retention for continuing Top/Bottom-k pairs
                entry_bucket = int(float(executor.timestamp) // rebal_s)
                min_hold_s = int(getattr(self.config, "xsec_min_hold_hours", 0)) * 3600
                if min_hold_s > 0 and (now - float(executor.timestamp)) < min_hold_s:
                    continue
                if cur_xsec_bucket != entry_bucket and xsec_mom_signal != side:
                    stops.append(StopExecutorAction(
                        controller_id=self.config.id,
                        executor_id=executor.id,
                        keep_position=False,
                    ))
                continue
            # Do not cancel partially filled exposure as if it were an empty order.
            if executor.is_trading or executor.filled_amount_quote > 0:
                continue
            expected_sig = (
                xsec_mom_signal
                if is_xsec_mom
                else (
                    chop_funding_signal
                    if is_chop_b3
                    else (chop_signal if is_chop_mr else (core_trend_signal if is_core_trend else signal))
                )
            )
            if expected_sig != side or now - executor.timestamp >= self.config.executor_refresh_time:
                stops.append(StopExecutorAction(controller_id=self.config.id, executor_id=executor.id))
        return stops

    def _active_entry_candle_timestamp(self):
        if self._snapshot is not None and getattr(self._snapshot, "signal", 0):
            return self._snapshot.candle_timestamp
        if self._chop_snapshot is not None and self._chop_snapshot.signal:
            return self._chop_snapshot.candle_timestamp
        if self._chop_funding_snapshot is not None and self._chop_funding_snapshot.signal:
            return self._chop_funding_snapshot.candle_timestamp
        if self._core_snapshot is not None and self._core_snapshot.signal:
            return self._core_snapshot.candle_timestamp
        if getattr(self, "_xsec_signal", 0):
            rebal_s = max(14400, int(getattr(self.config, "xsec_rebal_hours", 48)) * 3600)
            return float(self._xsec_bucket * rebal_s)
        if self._snapshot is not None:
            return self._snapshot.candle_timestamp
        return None

    def _can_enter(self):
        now = self.market_data_provider.time()
        active_candle_ts = self._active_entry_candle_timestamp()
        for executor in self.executors_info:
            # A shutting-down executor can still hold exposure. Wait until it is terminated.
            if not executor.is_done:
                self.processed_data["reason"] = "position_or_order_in_progress"
                return False
            if executor.close_timestamp is not None:
                is_filled_or_position = (
                    executor.filled_amount_quote > 0
                    or executor.close_type in (
                        CloseType.STOP_LOSS,
                        CloseType.TAKE_PROFIT,
                        CloseType.TIME_LIMIT,
                        CloseType.TRAILING_STOP,
                    )
                )
                if is_filled_or_position:
                    ex_level_id = getattr(getattr(executor, "config", None), "level_id", "") or ""
                    ex_custom = getattr(executor, "custom_info", None)
                    was_tp1_or_be = (
                        isinstance(ex_custom, dict)
                        and (
                            bool(ex_custom.get("tp1_done"))
                            or bool(ex_custom.get("tp2_done"))
                            or (
                                ex_custom.get("effective_sl_floor_pct") is not None
                                and float(ex_custom["effective_sl_floor_pct"]) >= 0.0
                            )
                        )
                    )
                    raw_net_pnl = getattr(executor, "net_pnl_quote", None)
                    is_profit_stop = False
                    if raw_net_pnl is not None and not isinstance(raw_net_pnl, bool):
                        try:
                            is_profit_stop = Decimal(str(raw_net_pnl)) > Decimal("0")
                        except (InvalidOperation, ValueError):
                            is_profit_stop = False
                    if ex_level_id.startswith("core_trend"):
                        cooldown = max(int(self.config.cooldown_time), 14400)
                    elif ex_level_id.startswith("xsec_mom"):
                        cooldown = min(int(self.config.stop_loss_cooldown_time), 3600) if executor.close_type == CloseType.STOP_LOSS else 10
                    elif ex_level_id.startswith("chop_mr"):
                        cooldown = 7200 if executor.close_type == CloseType.STOP_LOSS else int(self.config.cooldown_time)
                    elif ex_level_id.startswith("chop_funding"):
                        cooldown = 21600 if executor.close_type == CloseType.STOP_LOSS else 10800
                    elif executor.close_type == CloseType.STOP_LOSS and not was_tp1_or_be and not is_profit_stop:
                        cooldown = int(self.config.stop_loss_cooldown_time)
                    else:
                        cooldown = int(self.config.cooldown_time)
                    self._cooldown_until = max(self._cooldown_until, executor.close_timestamp + cooldown)
                else:
                    # An unfilled order was stopped/cancelled without filling any volume.
                    # Reset _last_entry_candle after 5s grace period so we don't lock out the candle
                    # if the signal is still valid.
                    if active_candle_ts is not None and active_candle_ts == self._last_entry_candle:
                        if now >= executor.close_timestamp + 5:
                            self._last_entry_candle = None
        if any(position.amount != 0 for position in self.positions_held):
            self.processed_data["reason"] = "held_position_present"
            return False
        # Block untracked/manual exchange exposure after a process restart, too.
        connector = self.market_data_provider.get_connector(self.config.connector_name)
        if connector.get_leverage(self.config.trading_pair) != self.config.leverage:
            self.processed_data["reason"] = "leverage_not_ready"
            return False
        if any(position.trading_pair == self.config.trading_pair and position.amount != 0
               for position in connector.account_positions.values()):
            self.processed_data["reason"] = "exchange_position_present"
            return False
        if now < self._cooldown_until:
            self.processed_data["reason"] = "cooldown"
            return False
        if active_candle_ts == self._last_entry_candle:
            self.processed_data["reason"] = "already_attempted_this_candle"
            return False
        return True

    def _get_candle_source(self, trading_pair: str, interval: str, max_records: int, cols: int = 5):
        """Read raw deque array directly when backed by a real CandlesBase feed, else fallback to get_candles_df."""
        from collections import deque
        import numpy as np

        feeds = getattr(self.market_data_provider, "candles_feeds", None)
        if isinstance(feeds, dict):
            key = f"{self.config.connector_name}_{trading_pair}_{interval}"
            feed = feeds.get(key)
            raw_candles = getattr(feed, "_candles", None)
            if isinstance(raw_candles, deque):
                rows = list(raw_candles)[-max_records:]
                if not rows:
                    return np.empty((0, cols), dtype=np.float64)
                arr = np.asarray(rows, dtype=np.float64)
                return arr[:, :min(cols, arr.shape[1])]
        return self.market_data_provider.get_candles_df(
            connector_name=self.config.connector_name,
            trading_pair=trading_pair,
            interval=interval,
            max_records=max_records,
        )

    def _get_shared_human_swing_regime(self, now: float):
        """Cache BTC 4H and 11-coin market breadth across controllers on the same MarketDataProvider."""
        from collections import deque
        import numpy as np
        from controllers.market_making.human_swing import (
            compute_btc_1d_bull,
            compute_btc_4h_state,
            compute_corr_btc_7d,
            compute_market_breadth_with_prev,
            compute_vr_30d,
            compute_xsec_ir72_targets,
        )

        feeds = getattr(self.market_data_provider, "candles_feeds", None)
        if not isinstance(feeds, dict) or not feeds:
            return None, None
        prefix = f"{self.config.connector_name}_"
        by_pair = {}
        sig_parts = []
        for key, feed in sorted(feeds.items()):
            if not key.startswith(prefix):
                continue
            raw_candles = getattr(feed, "_candles", None)
            if not isinstance(raw_candles, deque):
                return None, None
            rest = key[len(prefix):]
            if rest.endswith("_1h"):
                pair = rest[:-3]
                rows = list(raw_candles)
                last_ts = float(rows[-1][0]) if rows else 0.0
                sig_parts.append((key, len(rows), last_ts))
                if rows:
                    by_pair.setdefault(pair, {})["1h"] = np.asarray(rows, dtype=np.float64)[:, :5]
            elif rest.endswith("_4h"):
                pair = rest[:-3]
                rows = list(raw_candles)
                last_ts = float(rows[-1][0]) if rows else 0.0
                sig_parts.append((key, len(rows), last_ts))
                if rows:
                    by_pair.setdefault(pair, {})["4h"] = np.asarray(rows, dtype=np.float64)[:, :5]
            elif rest.endswith("_1d"):
                pair = rest[:-3]
                rows = list(raw_candles)
                last_ts = float(rows[-1][0]) if rows else 0.0
                sig_parts.append((key, len(rows), last_ts))
                if rows:
                    by_pair.setdefault(pair, {})["1d"] = np.asarray(rows, dtype=np.float64)[:, :5]

        peer_arrays = {
            pair: (pair_map["1h"], pair_map["4h"])
            for pair, pair_map in by_pair.items()
            if "1h" in pair_map and "4h" in pair_map
        }
        cache_key = (int(now // 60), bool(self.config.require_btc_4h), tuple(sig_parts))
        cache = getattr(self.market_data_provider, "_human_swing_regime_cache", None)
        if isinstance(cache, dict) and cache.get("key") == cache_key:
            return cache["btc_4h"], cache["breadth"]

        btc_state = None
        if "BTC-USDT" in by_pair and "4h" in by_pair["BTC-USDT"]:
            try:
                btc_state = compute_btc_4h_state(by_pair["BTC-USDT"]["4h"], now)
            except ValueError:
                btc_state = None
        btc_4h = (btc_state[0], btc_state[1]) if (self.config.require_btc_4h and btc_state is not None) else None
        btc_1d_bull = True
        btc_1d_arr = by_pair.get("BTC-USDT", {}).get("1d")
        if btc_1d_arr is not None:
            try:
                btc_1d_bull = compute_btc_1d_bull(btc_1d_arr, now)
            except ValueError:
                btc_1d_bull = True
        breadth, prev_breadth = compute_market_breadth_with_prev(peer_arrays, now, offset_1h=2)
        btc_1h = by_pair.get("BTC-USDT", {}).get("1h")
        pair_corrs = {}
        for pair, pair_map in by_pair.items():
            if pair == "BTC-USDT":
                pair_corrs[pair] = 1.0
            elif "1h" in pair_map and btc_1h is not None:
                pair_corrs[pair] = compute_corr_btc_7d(pair_map["1h"], btc_1h, now)
        pair_vr_30d = {}
        if float(getattr(self.config, "vr_low_thresh", Decimal("0"))) > 0.0:
            for pair, pair_map in by_pair.items():
                if "4h" in pair_map:
                    pair_vr_30d[pair] = compute_vr_30d(pair_map["4h"], now)
        xsec_targets, xsec_ir = {}, {}
        if bool(getattr(self.config, "enable_xsec_mom", False)):
            peer_4h_only = {p: pm["4h"] for p, pm in by_pair.items() if "4h" in pm}
            xsec_ft = float(getattr(self.config, "xsec_funding_tilt", Decimal("0")))
            xsec_frs = self._collect_peer_funding_rates(peer_4h_only.keys()) if xsec_ft > 0.0 else None
            xsec_targets, xsec_ir = compute_xsec_ir72_targets(
                peer_4h_only,
                now,
                top_k=int(getattr(self.config, "xsec_top_k", 2)),
                funding_rates=xsec_frs,
                funding_tilt=xsec_ft,
            )
        try:
            self.market_data_provider._human_swing_regime_cache = {
                "key": cache_key,
                "btc_4h": btc_4h,
                "btc_state": btc_state,
                "btc_1d_bull": btc_1d_bull,
                "breadth": breadth,
                "prev_breadth": prev_breadth,
                "pair_corrs": pair_corrs,
                "pair_vr_30d": pair_vr_30d,
                "xsec_targets": xsec_targets,
                "xsec_ir": xsec_ir,
            }
        except Exception:
            pass
        return btc_4h, breadth

    def _update_shared_open_risk_meta(self, mid: Decimal, pending_meta: Optional[dict] = None) -> None:
        """Maintain shared per-pair open risk metadata across controllers on MarketDataProvider."""
        meta_map = getattr(self.market_data_provider, "_human_swing_open_risk_meta", None)
        if not isinstance(meta_map, dict):
            meta_map = {}
            try:
                self.market_data_provider._human_swing_open_risk_meta = meta_map
            except Exception:
                return
        if pending_meta is not None:
            meta_map[self.config.trading_pair] = pending_meta
            return

        active_exec = next((ex for ex in getattr(self, "executors_info", []) if not getattr(ex, "is_done", True)), None)
        if active_exec is None:
            meta_map.pop(self.config.trading_pair, None)
            return
        prev = meta_map.get(self.config.trading_pair) or {}
        ex_cfg = getattr(active_exec, "config", None)
        level_id = getattr(ex_cfg, "level_id", "") or ""
        if level_id.startswith("chop_mr"):
            mode = "CHOP_MR"
        elif level_id.startswith("chop_b3"):
            mode = "CHOP_B3"
        elif level_id.startswith("core_trend"):
            mode = "CORE_TREND"
        elif level_id.startswith("xsec_mom"):
            mode = "XSEC_MOM"
        else:
            prev_mode = prev.get("mode") if isinstance(prev, dict) else None
            mode = prev_mode if prev_mode in ("SWING", "IDIO_SWING") else "SWING"
        entry_px = float(getattr(ex_cfg, "entry_price", 0) or 0)
        tb = getattr(ex_cfg, "triple_barrier_config", None)
        sl_pct = float(getattr(tb, "stop_loss", 0) or 0)
        ts_cfg = getattr(tb, "trailing_stop", None)
        side_int = 1 if getattr(ex_cfg, "side", None) == TradeType.BUY else -1
        sl_px = entry_px * (1.0 - sl_pct) if side_int > 0 else entry_px * (1.0 + sl_pct)
        ex_custom = getattr(active_exec, "custom_info", None)
        if isinstance(ex_custom, dict) and ex_custom.get("effective_sl_floor_pct") is not None:
            try:
                eff_floor = float(ex_custom["effective_sl_floor_pct"])
                raised_px = entry_px * (1.0 + eff_floor) if side_int > 0 else entry_px * (1.0 - eff_floor)
                sl_px = max(sl_px, raised_px) if side_int > 0 else min(sl_px, raised_px)
            except (TypeError, ValueError):
                pass
        prev = meta_map.get(self.config.trading_pair) or {}
        mid_f = float(mid)
        peak = max(entry_px, mid_f, float(prev.get("peak") or entry_px)) if entry_px > 0 else mid_f
        trough = min(entry_px, mid_f, float(prev.get("trough") or entry_px)) if entry_px > 0 else mid_f
        meta_map[self.config.trading_pair] = {
            "mode": mode,
            "side": side_int,
            "entry_price": entry_px,
            "stop_loss": sl_px,
            "trail_trig": float(getattr(ts_cfg, "activation_price", 0.016) or 0.016),
            "trail_pb": float(getattr(ts_cfg, "trailing_delta", 0.006) or 0.006),
            "peak": peak,
            "trough": trough,
            "amount": float(getattr(ex_cfg, "amount", 0) or 0),
        }

    def _resolve_total_account_equity(self, connector) -> Optional[Decimal]:
        """Return total USDT account equity (wallet balance + unrealized PnL) for drawdown tracking."""
        total = self._read_decimal_balance(connector, "get_balance")
        if total is None or total <= 0:
            return None
        unreal = Decimal("0")
        for pos in (getattr(connector, "account_positions", None) or {}).values():
            raw_upnl = getattr(pos, "unrealized_pnl", None)
            if isinstance(raw_upnl, (int, float, Decimal, str)) and not isinstance(raw_upnl, bool):
                try:
                    val = Decimal(str(raw_upnl))
                    if val.is_finite():
                        unreal += val
                except (InvalidOperation, ValueError):
                    pass
        eq = total + unreal
        return eq if eq > 0 else total

    def _get_live_dd_risk_mult(self, connector, now: float) -> Decimal:
        """Compute shared drawdown + 30d equity MA risk scaling factor."""
        from controllers.market_making.human_swing import compute_live_dd_risk_mult

        total_eq = self._resolve_total_account_equity(connector)
        if total_eq is None:
            return Decimal("1")
        state = getattr(self.market_data_provider, "_human_swing_equity_state", None)
        if not isinstance(state, dict):
            state = None
        new_state, mult = compute_live_dd_risk_mult(state, now, float(total_eq), self.config)
        try:
            self.market_data_provider._human_swing_equity_state = new_state
        except Exception:
            pass
        return Decimal(f"{mult:.4f}")

    def _collect_peer_funding_rates(self, pairs):
        """Collect latest live funding rates per pair from MarketDataProvider for XSEC funding tilt."""
        rates = {}
        for pair in pairs:
            try:
                finfo = self.market_data_provider.get_funding_info(self.config.connector_name, pair)
                if finfo is not None and getattr(finfo, "rate", None) is not None:
                    rates[pair] = float(finfo.rate)
            except Exception:
                continue
        return rates

    def _collect_peer_regime_feeds(self):
        """Collect 1h/4h candle frames across all initialized feeds for cross-sectional breadth."""
        feeds = getattr(self.market_data_provider, "candles_feeds", {}) or {}
        prefix = f"{self.config.connector_name}_"
        by_pair = {}
        for key, feed in feeds.items():
            if not key.startswith(prefix):
                continue
            rest = key[len(prefix):]
            if rest.endswith("_1h"):
                pair = rest[:-3]
                df = getattr(feed, "candles_df", None)
                if df is not None and len(df) > 0:
                    by_pair.setdefault(pair, {})["1h"] = df
            elif rest.endswith("_4h"):
                pair = rest[:-3]
                df = getattr(feed, "candles_df", None)
                if df is not None and len(df) > 0:
                    by_pair.setdefault(pair, {})["4h"] = df
        return {
            pair: (pair_map["1h"], pair_map["4h"])
            for pair, pair_map in by_pair.items()
            if "1h" in pair_map and "4h" in pair_map
        }

    @staticmethod
    def _read_decimal_balance(connector, method_name: str, asset: str = "USDT") -> Optional[Decimal]:
        getter = getattr(connector, method_name, None)
        if not callable(getter):
            return None
        try:
            raw = getter(asset)
        except Exception:
            return None
        if isinstance(raw, (int, float, Decimal, str)) and not isinstance(raw, bool):
            try:
                val = Decimal(str(raw))
                if val.is_finite():
                    return val
            except (InvalidOperation, ValueError):
                return None
        return None

    def _classify_open_pairs(self, connector):
        """Partition live exchange positions & in-flight orders into SWING/CHOP vs isolated CORE_TREND / XSEC_MOM pools."""
        open_pairs = {
            getattr(p, "trading_pair", "")
            for p in getattr(connector, "account_positions", {}).values()
            if getattr(p, "amount", Decimal("0")) != 0
        }
        for order in getattr(connector, "in_flight_orders", {}).values():
            if not getattr(order, "is_done", True):
                open_pairs.add(getattr(order, "trading_pair", ""))
        raw_meta = getattr(self.market_data_provider, "_human_swing_open_risk_meta", None)
        meta_map = raw_meta if isinstance(raw_meta, dict) else {}
        core_open_pairs = {
            p
            for p in open_pairs
            if p != self.config.trading_pair
            and isinstance(meta_map.get(p), dict)
            and meta_map[p].get("mode") == "CORE_TREND"
        }
        xsec_open_pairs = {
            p
            for p in open_pairs
            if p != self.config.trading_pair
            and isinstance(meta_map.get(p), dict)
            and meta_map[p].get("mode") == "XSEC_MOM"
        }
        # Also honor pending CORE_TREND / XSEC_MOM entries registered in shared meta before order ack
        for p, m in meta_map.items():
            if p != self.config.trading_pair and isinstance(m, dict):
                if m.get("mode") == "CORE_TREND":
                    core_open_pairs.add(p)
                elif m.get("mode") == "XSEC_MOM":
                    xsec_open_pairs.add(p)
        other_open = (open_pairs - {self.config.trading_pair}) - core_open_pairs - xsec_open_pairs
        return open_pairs, other_open, core_open_pairs, xsec_open_pairs, meta_map

    def _swing_slot_block_reason(
        self,
        open_pairs,
        other_open,
        meta_map,
        is_swing_signal: bool,
    ) -> Optional[str]:
        """Return blocking reason string if SWING/CHOP concurrent slot or BTC-deprioritization gate rejects entry."""
        config = self.config
        if is_swing_signal and self._snapshot is not None and getattr(self._snapshot, "mode", "SWING") == "IDIO_SWING":
            idio_open = sum(
                1
                for p in other_open
                if isinstance(meta_map.get(p), dict) and meta_map[p].get("mode") == "IDIO_SWING"
            )
            if idio_open >= int(getattr(config, "idio_max_positions", 2)):
                return "max_idio_positions"
        if bool(getattr(config, "recycle_tp1_slots", False)):
            max_tot = int(getattr(config, "max_total_swing_positions", 6))
            if len(other_open) >= max_tot:
                return "max_total_swing_positions"
            unprot_other = set()
            for op_pair in other_open:
                m = meta_map.get(op_pair)
                is_tp1_prot = False
                if isinstance(m, dict) and m.get("mode", "SWING") in ("SWING", "IDIO_SWING"):
                    ep = float(m.get("entry_price") or 0)
                    slp = float(m.get("stop_loss") or 0)
                    sd_i = int(m.get("side") or 0)
                    if ep > 0 and slp > 0 and ((sd_i > 0 and slp > ep) or (sd_i < 0 and slp < ep)):
                        is_tp1_prot = True
                if not is_tp1_prot:
                    unprot_other.add(op_pair)
            if len(unprot_other) >= config.max_positions:
                return "max_concurrent_positions"
        else:
            if len(other_open) >= config.max_positions:
                return "max_concurrent_positions"

        # P1c: In broad market resonance, deprioritize BTC when altcoin candidates compete for final slots
        if (
            is_swing_signal
            and self._snapshot is not None
            and bool(getattr(config, "deprioritize_btc_broad", False))
            and config.trading_pair == "BTC-USDT"
            and not getattr(self._snapshot, "is_solo", False)
            and len(other_open) >= max(0, config.max_positions - 1)
        ):
            raw_xsec = getattr(self.market_data_provider, "_human_swing_xsec_scores", None)
            xsec = raw_xsec if isinstance(raw_xsec, dict) else {}
            cur_ts = float(self._snapshot.candle_timestamp)
            has_alt_cand = any(
                p != "BTC-USDT" and p not in open_pairs and vals[0] == cur_ts
                for p, vals in xsec.items()
            )
            if has_alt_cand:
                return "btc_deprioritized_for_alt_leader"
        return None

    def _can_swing_preempt_xsec(self, now: float, signal: int) -> bool:
        """Return True only when a SWING/IDIO_SWING signal can pass entry gates so XSEC_MOM does not churn."""
        if self.config.manual_kill_switch or not signal:
            return False
        is_buy = signal == 1
        if not is_buy and self.config.long_only:
            return False
        if any(position.amount != 0 for position in self.positions_held):
            return False
        if now < self._cooldown_until:
            return False
        if self._snapshot is not None and self._snapshot.candle_timestamp == self._last_entry_candle:
            return False
        connector = self.market_data_provider.get_connector(self.config.connector_name)
        if connector is None:
            return False
        if connector.get_leverage(self.config.trading_pair) != self.config.leverage:
            return False
        open_pairs, other_open, _, _, meta_map = self._classify_open_pairs(connector)
        if self._swing_slot_block_reason(open_pairs, other_open, meta_map, is_swing_signal=True) is not None:
            return False
        try:
            from controllers.market_making.human_swing import cap_swing_risk_fraction

            usable_equity, _ = self._resolve_equity_and_margin_cap(connector, self.config.leverage)
            effective_equity = usable_equity if usable_equity is not None else self.config.total_amount_quote
            total_eq_ref = self._resolve_total_account_equity(connector) or effective_equity
            dd_mult = self._get_live_dd_risk_mult(connector, now)
            base_risk = self._snapshot.eff_risk_frac if self._snapshot is not None else self.config.risk_frac
            regime_cache = getattr(self.market_data_provider, "_human_swing_regime_cache", None)
            pair_corrs = regime_cache.get("pair_corrs", {}) if isinstance(regime_cache, dict) else {}
            capped_risk = cap_swing_risk_fraction(
                base_eff_risk=base_risk * dd_mult,
                candidate_sign=1.0 if is_buy else -1.0,
                candidate_corr=float(
                    pair_corrs.get(
                        self.config.trading_pair,
                        1.0 if self.config.trading_pair == "BTC-USDT" else 0.75,
                    )
                ),
                account_positions=getattr(connector, "account_positions", {}) or {},
                in_flight_orders=getattr(connector, "in_flight_orders", {}) or {},
                open_risk_meta=meta_map,
                pair_corrs=pair_corrs,
                equity=float(total_eq_ref),
                settings=self.config,
                exclude_pair=self.config.trading_pair,
            )
            if capped_risk is None:
                return False
        except (ValueError, ArithmeticError):
            return False
        return True

    def _resolve_equity_and_margin_cap(self, connector, leverage: int) -> Tuple[Optional[Decimal], Optional[Decimal]]:
        """Return (usable_equity, max_available_notional) accounting for occupied margin."""
        total = self._read_decimal_balance(connector, "get_balance")
        avail = self._read_decimal_balance(connector, "get_available_balance")
        if avail is not None:
            if avail <= 0:
                raise ValueError("Insufficient available USDT margin")
            usable = min(total, avail) if (total is not None and total > 0) else avail
            max_avail_notional = avail * Decimal("0.90") * Decimal(leverage)
            return usable, max_avail_notional
        if total is not None:
            if total <= 0:
                raise ValueError("Insufficient USDT balance")
            return total, None
        return None, None

    def create_actions_proposal(self):
        if self.config.signal_mode == "human_swing":
            return self._human_swing_entry()
        if self.config.signal_mode == "momentum":
            return self._momentum_entry()
        if self.config.manual_kill_switch or self._snapshot is None or not self._snapshot.signal:
            return []
        if not self._can_enter():
            return []
        config = self.config
        provider = self.market_data_provider
        try:
            connector = provider.get_connector(config.connector_name)
            _, max_avail_notional = self._resolve_equity_and_margin_cap(connector, config.leverage)
            bid = Decimal(str(provider.get_price_by_type(config.connector_name, config.trading_pair, PriceType.BestBid)))
            ask = Decimal(str(provider.get_price_by_type(config.connector_name, config.trading_pair, PriceType.BestAsk)))
            if not bid.is_finite() or not ask.is_finite() or not 0 < bid < ask:
                raise ValueError("Invalid order book")
            mid = (bid + ask) / 2
            if (ask - bid) / mid > config.max_bid_ask_spread_pct:
                raise ValueError("Bid/ask spread too wide")
            is_buy = self._snapshot.signal == 1
            raw_price = (min(bid, mid * (1 - config.quote_offset_pct)) if is_buy
                         else max(ask, mid * (1 + config.quote_offset_pct)))
            price = provider.quantize_order_price(config.connector_name, config.trading_pair, raw_price)
            if price <= 0 or (is_buy and price >= ask) or (not is_buy and price <= bid):
                raise ValueError("Quantized price would cross the book")
            barriers = calculate_barriers(self._snapshot, price, config)
            # The cash profit cap must not silently make the trade's reward/risk worse.
            # Budget is total NOTIONAL, never multiplied by leverage or split across grids.
            risk_budget = config.take_profit_quote / (
                config.min_reward_risk * (barriers.stop_loss + config.round_trip_cost_pct)
            )
            notional = min(config.total_amount_quote, risk_budget)
            if max_avail_notional is not None:
                notional = min(notional, max_avail_notional)
            amount = provider.quantize_order_amount(config.connector_name, config.trading_pair,
                                                    notional / price)
            rules = provider.get_trading_rules(config.connector_name, config.trading_pair)
            min_notional = max(rules.min_notional_size, rules.min_order_value)
            if amount <= 0 or amount < rules.min_order_size or amount * price < min_notional:
                raise ValueError("Budget below exchange minimum order size")
            if amount * price > notional:
                raise ValueError("Quantized order exceeds notional budget")
        except (ValueError, ArithmeticError) as error:
            self.processed_data["reason"] = str(error)
            return []
        executor_config = PositionExecutorConfig(
            timestamp=provider.time(), level_id="buy_0" if is_buy else "sell_0",
            connector_name=config.connector_name, trading_pair=config.trading_pair,
            entry_price=price, amount=amount, leverage=config.leverage,
            side=TradeType.BUY if is_buy else TradeType.SELL,
            triple_barrier_config=TripleBarrierConfig(
                take_profit=barriers.take_profit, stop_loss=barriers.stop_loss,
                take_profit_quote=config.take_profit_quote,
                time_limit=config.time_limit, trailing_stop=None,
                open_order_type=OrderType.LIMIT_MAKER, take_profit_order_type=OrderType.LIMIT,
                stop_loss_order_type=OrderType.MARKET, time_limit_order_type=OrderType.MARKET,
            ),
        )
        self._last_entry_candle = self._snapshot.candle_timestamp
        self.processed_data.update({"reason": "entry_submitted", "target_price": barriers.target_price,
                                    "stop_loss": barriers.stop_loss})
        return [CreateExecutorAction(controller_id=config.id, executor_config=executor_config)]

    def _momentum_entry(self):
        if self.config.manual_kill_switch or self._snapshot is None or self._snapshot.signal != 1:
            return []
        if not self._can_enter():
            return []
        from controllers.market_making.momentum import momentum_notional

        config = self.config
        provider = self.market_data_provider
        try:
            connector = provider.get_connector(config.connector_name)
            _, max_avail_notional = self._resolve_equity_and_margin_cap(connector, config.leverage)
            bid = Decimal(str(provider.get_price_by_type(config.connector_name, config.trading_pair, PriceType.BestBid)))
            ask = Decimal(str(provider.get_price_by_type(config.connector_name, config.trading_pair, PriceType.BestAsk)))
            if not bid.is_finite() or not ask.is_finite() or not 0 < bid < ask:
                raise ValueError("Invalid order book")
            mid = (bid + ask) / 2
            if (ask - bid) / mid > config.max_bid_ask_spread_pct:
                raise ValueError("Bid/ask spread too wide")
            stop_pct = self._snapshot.stop_pct
            notional = momentum_notional(config.total_amount_quote, config.risk_frac, stop_pct)
            if max_avail_notional is not None:
                notional = min(notional, max_avail_notional)
            amount = provider.quantize_order_amount(config.connector_name, config.trading_pair, notional / ask)
            rules = provider.get_trading_rules(config.connector_name, config.trading_pair)
            min_notional = max(rules.min_notional_size, rules.min_order_value)
            if amount <= 0 or amount < rules.min_order_size or amount * ask < min_notional:
                raise ValueError("Budget below exchange minimum order size")
            if amount * ask > notional:
                raise ValueError("Quantized order exceeds notional budget")
        except (ValueError, ArithmeticError) as error:
            self.processed_data["reason"] = str(error)
            return []
        executor_config = PositionExecutorConfig(
            timestamp=provider.time(), level_id="buy_0",
            connector_name=config.connector_name, trading_pair=config.trading_pair,
            entry_price=ask, amount=amount, leverage=config.leverage,
            side=TradeType.BUY,
            triple_barrier_config=TripleBarrierConfig(
                take_profit=None, stop_loss=stop_pct, take_profit_quote=None,
                time_limit=config.time_limit,
                trailing_stop=TrailingStop(activation_price=Decimal("0.001"), trailing_delta=stop_pct),
                open_order_type=OrderType.MARKET, take_profit_order_type=OrderType.MARKET,
                stop_loss_order_type=OrderType.MARKET, time_limit_order_type=OrderType.MARKET,
            ),
        )
        self._last_entry_candle = self._snapshot.candle_timestamp
        self.processed_data.update({"reason": "entry_submitted", "stop_loss": stop_pct, "notional": notional})
        return [CreateExecutorAction(controller_id=config.id, executor_config=executor_config)]

    def _human_swing_entry(self):
        if self.config.manual_kill_switch:
            return []
        swing_sig = self._snapshot.signal if self._snapshot is not None else 0
        use_chop_mr = (
            swing_sig == 0
            and bool(self.config.chop_mr_enabled)
            and self._chop_snapshot is not None
            and bool(self._chop_snapshot.signal)
        )
        use_chop_b3 = (
            swing_sig == 0
            and not use_chop_mr
            and bool(self.config.chop_funding_enabled)
            and self._chop_funding_snapshot is not None
            and bool(self._chop_funding_snapshot.signal)
        )
        use_core_trend = (
            swing_sig == 0
            and not use_chop_mr
            and not use_chop_b3
            and bool(getattr(self.config, "enable_core_trend", False))
            and self._core_snapshot is not None
            and bool(self._core_snapshot.signal)
        )
        use_xsec_mom = (
            swing_sig == 0
            and not use_chop_mr
            and not use_chop_b3
            and not use_core_trend
            and bool(getattr(self.config, "enable_xsec_mom", False))
            and bool(getattr(self, "_xsec_signal", 0))
        )
        if not swing_sig and not use_chop_mr and not use_chop_b3 and not use_core_trend and not use_xsec_mom:
            return []
        if not self._can_enter():
            return []
        from controllers.market_making.human_swing import (
            cap_swing_risk_fraction,
            chop_mr_notional,
            core_trend_notional,
            human_swing_notional,
            xsec_mom_notional,
        )

        config = self.config
        provider = self.market_data_provider
        connector = provider.get_connector(config.connector_name)
        is_buy = (
            (swing_sig == 1)
            if swing_sig
            else (
                (self._chop_snapshot.signal == 1)
                if use_chop_mr
                else (
                    (self._chop_funding_snapshot.signal == 1)
                    if use_chop_b3
                    else (
                        (self._core_snapshot.signal == 1)
                        if use_core_trend
                        else (self._xsec_signal == 1)
                    )
                )
            )
        )
        if is_buy is False and config.long_only:
            return []

        # Enforce global concurrent position limits (CORE_TREND & XSEC_MOM run in isolated slot pools)
        open_pairs, other_open, core_open_pairs, xsec_open_pairs, meta_map = self._classify_open_pairs(connector)

        if use_core_trend:
            if len(core_open_pairs) >= int(getattr(config, "core_trend_max_pos", 2)):
                self.processed_data["reason"] = "max_core_trend_positions"
                return []
        elif use_xsec_mom:
            top_k = max(1, int(getattr(config, "xsec_top_k", 2)))
            max_xsec_legs = 2 * top_k
            if len(xsec_open_pairs) >= max_xsec_legs:
                self.processed_data["reason"] = "max_xsec_mom_positions"
                return []
            cand_side_i = 1 if is_buy else -1
            same_side_xsec = sum(
                1
                for p in xsec_open_pairs
                if isinstance(meta_map.get(p), dict) and int(meta_map[p].get("side") or 0) == cand_side_i
            )
            if same_side_xsec >= top_k:
                self.processed_data["reason"] = "max_xsec_mom_side_positions"
                return []
        else:
            block_reason = self._swing_slot_block_reason(
                open_pairs=open_pairs,
                other_open=other_open,
                meta_map=meta_map,
                is_swing_signal=bool(swing_sig),
            )
            if block_reason is not None:
                self.processed_data["reason"] = block_reason
                return []

        try:
            usable_equity, max_avail_notional = self._resolve_equity_and_margin_cap(connector, config.leverage)
            bid = Decimal(str(provider.get_price_by_type(config.connector_name, config.trading_pair, PriceType.BestBid)))
            ask = Decimal(str(provider.get_price_by_type(config.connector_name, config.trading_pair, PriceType.BestAsk)))
            if not bid.is_finite() or not ask.is_finite() or not 0 < bid < ask:
                raise ValueError("Invalid order book")
            mid = (bid + ask) / 2
            if (ask - bid) / mid > config.max_bid_ask_spread_pct:
                raise ValueError("Bid/ask spread too wide")
            raw_price = (min(bid, mid * (1 - config.quote_offset_pct)) if is_buy
                         else max(ask, mid * (1 + config.quote_offset_pct)))
            price = provider.quantize_order_price(config.connector_name, config.trading_pair, raw_price)
            if price <= 0 or (is_buy and price >= ask) or (not is_buy and price <= bid):
                raise ValueError("Quantized price would cross the book")

            effective_equity = usable_equity if usable_equity is not None else config.total_amount_quote
            if use_chop_mr:
                stop_pct = self._chop_snapshot.stop_pct
                tp_pct = self._chop_snapshot.take_profit_pct
                notional = chop_mr_notional(
                    cap=config.total_amount_quote,
                    equity=effective_equity,
                    chop_leverage=config.chop_mr_leverage,
                    margin_ratio=config.chop_mr_margin_ratio,
                    max_margin_cap=config.chop_mr_max_margin_cap,
                )
                trailing = None
                time_limit = config.chop_mr_time_limit
                level_id = "chop_mr_buy" if is_buy else "chop_mr_sell"
                candle_ts = self._chop_snapshot.candle_timestamp
                reason_tag = "chop_mr_entry_submitted"
                extra_info = {"chop_mr_z": self._chop_snapshot.z_score}
                swing_tb_kwargs = {}
            elif use_chop_b3:
                stop_pct = self._chop_funding_snapshot.stop_pct
                b3_handoff = bool(getattr(config, "b3_handoff_same_dir", False))
                # Enter with standard 3% / 24h chop-carry barriers; dynamic handoff promotes to 8% / 48h + trail only on regime_dir == -1
                tp_pct = self._chop_funding_snapshot.take_profit_pct
                notional = chop_mr_notional(
                    cap=config.total_amount_quote,
                    equity=effective_equity,
                    chop_leverage=config.chop_mr_leverage,
                    margin_ratio=config.chop_mr_margin_ratio,
                    max_margin_cap=config.chop_mr_max_margin_cap,
                )
                trailing = None
                time_limit = config.chop_funding_time_limit
                level_id = "chop_b3_sell"
                candle_ts = self._chop_funding_snapshot.candle_timestamp
                reason_tag = "chop_funding_entry_submitted"
                extra_info = {
                    "chop_funding_rate": self._chop_funding_snapshot.funding_rate,
                    "chop_funding_z": self._chop_funding_snapshot.funding_z,
                    "b3_handoff_same_dir": b3_handoff,
                }
                swing_tb_kwargs = {}
            elif use_core_trend:
                csnap = self._core_snapshot
                stop_pct = csnap.stop_pct
                tp_pct = csnap.take_profit_pct
                now = float(provider.time())
                dd_mult = self._get_live_dd_risk_mult(connector, now)
                eff_core_risk = csnap.eff_risk_frac * dd_mult
                notional = core_trend_notional(
                    cap=config.total_amount_quote,
                    equity=effective_equity,
                    core_leverage=config.core_trend_leverage,
                    eff_risk_frac=eff_core_risk,
                    stop_pct=stop_pct,
                )
                chand4_delta = Decimal(f"{((config.core_trend_atr_mult * csnap.atr4h) / price):.6f}")
                trailing = TrailingStop(activation_price=Decimal("-1"), trailing_delta=chand4_delta)
                swing_tb_kwargs = {
                    "chandelier_atr4h_mult": config.core_trend_atr_mult,
                    "use_gross_pnl_triggers": True,
                }
                time_limit = config.core_trend_time_limit
                level_id = "core_trend_buy" if is_buy else "core_trend_sell"
                candle_ts = csnap.candle_timestamp
                reason_tag = "core_trend_entry_submitted"
                extra_info = {
                    "core_trend_atr4h": csnap.atr4h,
                    "dd_risk_mult": dd_mult,
                    "eff_risk_frac": eff_core_risk,
                }
            elif use_xsec_mom:
                stop_pct = config.xsec_sl_pct
                tp_pct = None
                notional = xsec_mom_notional(
                    cap=config.total_amount_quote,
                    equity=effective_equity,
                    xsec_leverage=config.xsec_leverage,
                    leg_margin_ratio=config.xsec_leg_margin_ratio,
                )
                trailing = None
                time_limit = None
                rebal_s = max(14400, int(getattr(config, "xsec_rebal_hours", 48)) * 3600)
                level_id = "xsec_mom_buy" if is_buy else "xsec_mom_sell"
                candle_ts = float(self._xsec_bucket * rebal_s)
                reason_tag = "xsec_mom_entry_submitted"
                extra_info = {
                    "xsec_ir72": round(self._xsec_ir, 3),
                    "xsec_bucket": self._xsec_bucket,
                }
                swing_tb_kwargs = {}
            else:
                stop_pct = self._snapshot.stop_pct
                tp_pct = config.swing_tp_pct
                now = float(provider.time())
                dd_mult = self._get_live_dd_risk_mult(connector, now)
                regime_cache = getattr(provider, "_human_swing_regime_cache", None)
                pair_corrs = regime_cache.get("pair_corrs", {}) if isinstance(regime_cache, dict) else {}
                meta_map = getattr(provider, "_human_swing_open_risk_meta", None)
                total_eq_ref = self._resolve_total_account_equity(connector) or effective_equity
                capped_risk = cap_swing_risk_fraction(
                    base_eff_risk=self._snapshot.eff_risk_frac * dd_mult,
                    candidate_sign=1.0 if is_buy else -1.0,
                    candidate_corr=float(pair_corrs.get(config.trading_pair, 1.0 if config.trading_pair == "BTC-USDT" else 0.75)),
                    account_positions=getattr(connector, "account_positions", {}) or {},
                    in_flight_orders=getattr(connector, "in_flight_orders", {}) or {},
                    open_risk_meta=meta_map if isinstance(meta_map, dict) else {},
                    pair_corrs=pair_corrs,
                    equity=float(total_eq_ref),
                    settings=config,
                    exclude_pair=config.trading_pair,
                )
                if capped_risk is None:
                    self.processed_data["reason"] = "corr_risk_budget_exhausted"
                    return []
                eff_margin_ratio = (
                    min(config.margin_ratio, Decimal("0.12"))
                    if getattr(self._snapshot, "mode", "SWING") == "IDIO_SWING"
                    else config.margin_ratio
                )
                notional = human_swing_notional(
                    cap=config.total_amount_quote,
                    equity=effective_equity,
                    leverage=config.leverage,
                    eff_risk_frac=capped_risk,
                    stop_pct=stop_pct,
                    margin_ratio=eff_margin_ratio,
                    max_margin_cap=config.max_margin_cap,
                    max_nominal_equity_mult=(
                        config.max_nominal_equity_mult
                        if (
                            getattr(self._snapshot, "mode", "SWING") == "SWING"
                            and config.max_nominal_equity_mult > 0
                        )
                        else None
                    ),
                )
                soft_be_trig = config.soft_be_trig_pct if config.soft_be_trig_pct > 0 else None
                soft_be_lock = None
                if soft_be_trig is not None:
                    if config.soft_be_lock_atr15_mult > Decimal("-90"):
                        soft_be_lock = Decimal(f"{(config.soft_be_lock_atr15_mult * self._snapshot.atr15 / price):.6f}")
                    else:
                        soft_be_lock = config.soft_be_lock_pct
                tp1_tp = config.tp1_pct if (config.tp1_frac > 0 and config.tp1_pct > 0) else None
                tp1_close = config.tp1_frac if tp1_tp is not None else None
                tp1_be_lock = config.tp1_be_lock_pct if tp1_tp is not None else None
                tp2_tp = config.tp2_pct if (config.tp2_frac > 0 and config.tp2_pct > 0) else None
                tp2_close = config.tp2_frac if tp2_tp is not None else None
                tp2_be_lock = config.tp2_lock_pct if tp2_tp is not None else None
                if config.swing_trail_mode == "chand_1h_live":
                    atr1h_entry = (
                        self._snapshot.atr1h
                        if getattr(self._snapshot, "atr1h", Decimal("0")) > 0
                        else (self._snapshot.atr15 * Decimal("2"))
                    )
                    chand_delta = Decimal(f"{((config.trail_atr_pb_mult * atr1h_entry) / price):.6f}")
                    act_px = (
                        config.tp1_pct
                        if (config.trail_arm_mode == "tp1" and tp1_tp is not None)
                        else Decimal("0")
                    )
                    trailing = TrailingStop(activation_price=act_px, trailing_delta=chand_delta)
                    chand_mult = config.trail_atr_pb_mult
                    arm_on_tp1 = config.trail_arm_mode == "tp1" and tp1_tp is not None
                    use_gross = True
                else:
                    trailing = TrailingStop(
                        activation_price=self._snapshot.trail_trig,
                        trailing_delta=self._snapshot.trail_pb,
                    )
                    chand_mult = None
                    arm_on_tp1 = False
                    use_gross = bool(soft_be_trig is not None or tp1_tp is not None or tp2_tp is not None)
                swing_tb_kwargs = {
                    "soft_be_trigger_pct": soft_be_trig,
                    "soft_be_stop_loss_pct": soft_be_lock,
                    "tp1_take_profit": tp1_tp,
                    "tp1_close_pct": tp1_close,
                    "tp1_order_type": OrderType.LIMIT,
                    "tp1_be_stop_loss_pct": tp1_be_lock,
                    "tp2_take_profit": tp2_tp,
                    "tp2_close_pct": tp2_close,
                    "tp2_order_type": OrderType.LIMIT,
                    "tp2_be_stop_loss_pct": tp2_be_lock,
                    "trailing_arm_on_tp1": arm_on_tp1,
                    "trailing_floor_pct": config.trail_floor_pct,
                    "chandelier_atr1h_mult": chand_mult,
                    "use_gross_pnl_triggers": use_gross,
                }
                time_limit = config.time_limit
                level_id = "buy_0" if is_buy else "sell_0"
                candle_ts = self._snapshot.candle_timestamp
                reason_tag = "entry_submitted"
                extra_info = {
                    "trail_trig": trailing.activation_price,
                    "trail_pb": trailing.trailing_delta,
                    "tp1_pct": tp1_tp,
                    "tp1_frac": tp1_close,
                    "tp2_pct": tp2_tp,
                    "tp2_frac": tp2_close,
                    "soft_be_lock": soft_be_lock,
                    "dd_risk_mult": dd_mult,
                    "eff_risk_frac": capped_risk,
                }
            if max_avail_notional is not None:
                notional = min(notional, max_avail_notional)
            amount = provider.quantize_order_amount(config.connector_name, config.trading_pair, notional / price)
            rules = provider.get_trading_rules(config.connector_name, config.trading_pair)
            min_notional = max(rules.min_notional_size, rules.min_order_value)
            if amount <= 0 or amount < rules.min_order_size or amount * price < min_notional:
                raise ValueError("Budget below exchange minimum order size")
            if amount * price > notional:
                raise ValueError("Quantized order exceeds notional budget")
        except (ValueError, ArithmeticError) as error:
            self.processed_data["reason"] = str(error)
            return []

        executor_config = PositionExecutorConfig(
            timestamp=provider.time(),
            level_id=level_id,
            connector_name=config.connector_name,
            trading_pair=config.trading_pair,
            entry_price=price,
            amount=amount,
            leverage=config.leverage,
            side=TradeType.BUY if is_buy else TradeType.SELL,
            triple_barrier_config=TripleBarrierConfig(
                take_profit=tp_pct,
                stop_loss=stop_pct,
                take_profit_quote=None,
                time_limit=time_limit,
                trailing_stop=trailing,
                open_order_type=OrderType.LIMIT_MAKER,
                take_profit_order_type=OrderType.LIMIT,
                stop_loss_order_type=OrderType.MARKET,
                time_limit_order_type=OrderType.MARKET,
                **swing_tb_kwargs,
            ),
        )
        if not (use_chop_mr or use_chop_b3):
            sl_f = float(stop_pct)
            px_f = float(price)
            pending_mode = (
                "XSEC_MOM"
                if use_xsec_mom
                else ("CORE_TREND" if use_core_trend else getattr(self._snapshot, "mode", "SWING"))
            )
            self._update_shared_open_risk_meta(
                mid,
                pending_meta={
                    "mode": pending_mode,
                    "side": 1 if is_buy else -1,
                    "entry_price": px_f,
                    "stop_loss": px_f * (1.0 - sl_f) if is_buy else px_f * (1.0 + sl_f),
                    "trail_trig": float(trailing.activation_price) if trailing is not None else 0.016,
                    "trail_pb": float(trailing.trailing_delta) if trailing is not None else 0.006,
                    "peak": px_f,
                    "trough": px_f,
                    "amount": float(amount),
                },
            )
        self._last_entry_candle = candle_ts
        self.processed_data.update({
            "reason": reason_tag,
            "stop_loss": stop_pct,
            "notional": notional,
            **extra_info,
        })
        return [CreateExecutorAction(controller_id=config.id, executor_config=executor_config)]

    def get_custom_info(self):
        return {key: str(value) if isinstance(value, Decimal) else value
                for key, value in self.processed_data.items()}

    def to_format_status(self):
        if self.config.signal_mode == "human_swing":
            if self.config.chop_mr_enabled:
                return [
                    f"Human swing+ChopMR | rsi9={self.processed_data.get('rsi9', 'n/a')} | "
                    f"er4h={self.processed_data.get('er4h', 'n/a')} | "
                    f"z={self.processed_data.get('chop_mr_z', 'n/a')} | "
                    f"{self.processed_data.get('chop_mr_reason', self.processed_data.get('reason', 'waiting_for_data'))}"
                ]
            return [f"Human swing | rsi9={self.processed_data.get('rsi9', 'n/a')} | "
                    f"er4h={self.processed_data.get('er4h', 'n/a')} | "
                    f"{self.processed_data.get('reason', 'waiting_for_data')}"]
        if self.config.signal_mode == "momentum":
            return [f"Momentum | move={self.processed_data.get('momentum', 'n/a')} | "
                    f"{self.processed_data.get('reason', 'waiting_for_data')}"]
        return [f"Mean reversion | z={self.processed_data.get('z_score', 'n/a')} | "
                f"{self.processed_data.get('reason', 'waiting_for_data')}"]
