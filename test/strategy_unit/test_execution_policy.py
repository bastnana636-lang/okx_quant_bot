"""Portable policy unit tests running production class/method bodies.

Only Hummingbot's compiled framework boundaries are doubled. These tests do not
claim to validate connectors, fills, or the full Hummingbot runtime.
"""
import __future__
import ast
import asyncio
import logging
from decimal import Decimal, ROUND_DOWN
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import List, Literal, Optional
from unittest.mock import MagicMock

import pytest
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from controllers.market_making.mean_reversion import MeanReversionSettings, ReversionSnapshot, calculate_barriers, calculate_snapshot
from hummingbot.core.data_type.common import MarketDict, OrderType, PositionMode, PriceType, TradeType

ROOT = Path(__file__).resolve().parents[2]
D = Decimal


def load_definitions(relative_path, names, scope):
    tree = ast.parse((ROOT / relative_path).read_text())
    definitions = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names]
    assert {node.name for node in definitions} == set(names)
    for node in definitions:
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(ROOT / relative_path), 'exec',
                     flags=__future__.annotations.compiler_flag), scope)
        if issubclass(scope[node.name], BaseModel):
            scope[node.name].model_rebuild(_types_namespace=scope)


class ControllerConfigDouble(BaseModel):
    model_config = ConfigDict(validate_assignment=True, extra='forbid')
    id: str
    manual_kill_switch: bool = False


class ControllerDouble:
    def __init__(self, config, market_data_provider, **kwargs):
        self.config = config
        self.market_data_provider = market_data_provider
        self.executors_info = []
        self.positions_held = []
        self.processed_data = {}
        self.executors_update_event = asyncio.Event()

    def logger(self):
        return logging.getLogger(__name__)


class ExecutorConfigDouble(BaseModel):
    timestamp: float = 0
    model_config = ConfigDict(arbitrary_types_allowed=True)


@pytest.fixture
def policy():
    scope = dict(globals(), ControllerBase=ControllerDouble, ControllerConfigBase=ControllerConfigDouble,
                 ExecutorConfigBase=ExecutorConfigDouble, ConnectorPair=SimpleNamespace, CandlesConfig=SimpleNamespace,
                 CreateExecutorAction=SimpleNamespace, StopExecutorAction=SimpleNamespace,
                 UpdateExecutorBarriersAction=SimpleNamespace,
                 parse_enum_value=lambda enum, value, field: enum[value] if isinstance(value, str) else value)
    load_definitions('hummingbot/strategy_v2/models/executors.py', ['CloseType'], scope)
    load_definitions('hummingbot/strategy_v2/models/base.py', ['RunnableStatus'], scope)
    load_definitions('hummingbot/strategy_v2/executors/position_executor/data_types.py',
                     ['TrailingStop', 'TripleBarrierConfig', 'PositionExecutorConfig'], scope)
    load_definitions('controllers/market_making/pmm_simple.py', ['PMMSimpleConfig', 'PMMSimpleController'], scope)
    # Execute the real barrier method without importing the compiled exchange stack.
    tree = ast.parse((ROOT / 'hummingbot/strategy_v2/executors/position_executor/position_executor.py').read_text())
    executor = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'PositionExecutor')
    for mname in ('control_barriers', 'control_tp2', 'control_trailing_stop', 'control_stop_loss', '_apply_sl_floor_lock', '_apply_tp2_be_lock', 'update_barriers'):
        method = next(node for node in executor.body if isinstance(node, ast.FunctionDef) and node.name == mname)
        exec(compile(ast.Module(body=[method], type_ignores=[]), f'<production {mname}>', 'exec'), scope)
    return SimpleNamespace(**scope)


@pytest.fixture
def controller(policy):
    provider = MagicMock()
    provider.time.return_value = 1800000000
    provider.ready = True
    provider.get_connector.return_value.account_positions = {}
    provider.get_connector.return_value.get_leverage.return_value = 3
    provider.get_price_by_type.side_effect = lambda connector, pair, kind: {
        PriceType.BestBid: D('97.49'), PriceType.BestAsk: D('97.51'), PriceType.MidPrice: D('97.5'),
    }[kind]
    provider.quantize_order_price.side_effect = lambda connector, pair, value: value.quantize(D('.01'), rounding=ROUND_DOWN)
    provider.quantize_order_amount.side_effect = lambda connector, pair, value: value.quantize(D('.001'), rounding=ROUND_DOWN)
    provider.get_trading_rules.return_value = SimpleNamespace(min_order_size=D('.001'), min_notional_size=D('1'), min_order_value=D('0'))
    result = policy.PMMSimpleController(policy.PMMSimpleConfig(id='test', total_amount_quote='24'), provider)
    result._snapshot = ReversionSnapshot(1799999700, D('100'), D('1'), D('.4'), D('-2.5'), D('-2.5'), 1)
    result.processed_data = {'signal': 1}
    return result


def position(**kwargs):
    defaults = dict(id='position', is_active=True, is_done=False, is_trading=False, filled_amount_quote=D('0'),
                    timestamp=1800000000, config=SimpleNamespace(side=TradeType.BUY), close_timestamp=None, close_type=None)
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


@pytest.mark.parametrize('pnl,filled,enabled,hit', [
    ('0.299999', '1', True, False), ('0.3', '1', True, True), ('0.300001', '1', True, True),
    ('-0.3', '1', True, False), ('0.4', '0', True, False), ('0.4', '1', False, False),
])
def test_cash_profit_threshold_is_inclusive_and_independent_of_mean(policy, pnl, filled, enabled, hit):
    executor = MagicMock()
    executor.config.triple_barrier_config = policy.TripleBarrierConfig(take_profit_quote=D('.3') if enabled else None)
    executor.open_filled_amount = D(filled)
    executor.trade_pnl_quote = D(pnl)
    executor.net_pnl_quote = D(pnl) - D('.05')
    executor._open_order = None  # Also exercises partial fills before entry completes.
    policy.control_barriers(executor)
    if hit:
        executor.place_close_order_and_cancel_open_orders.assert_called_once()
        assert executor.place_close_order_and_cancel_open_orders.call_args.kwargs['close_type'] == policy.CloseType.TAKE_PROFIT
        executor.control_time_limit.assert_not_called()
    else:
        executor.control_time_limit.assert_called_once()


def test_profit_is_per_position_not_summed(policy):
    for _ in range(2):
        executor = MagicMock()
        executor.config.triple_barrier_config = policy.TripleBarrierConfig(take_profit_quote=D('.3'))
        executor.open_filled_amount = D('1')
        executor.trade_pnl_quote = D('.2')
        executor.net_pnl_quote = D('.4')
        executor._open_order = None
        policy.control_barriers(executor)
        executor.place_close_order_and_cancel_open_orders.assert_not_called()


def test_cash_threshold_is_not_scaled_by_volatility(policy):
    original = policy.TripleBarrierConfig(take_profit_quote='.3', take_profit='.01')
    adjusted = original.new_instance_with_adjusted_volatility(2)
    assert adjusted.take_profit_quote == D('.3')
    assert adjusted.take_profit == D('.02')


@pytest.mark.parametrize('invalid', ['0', '-0.3', 'NaN', 'Infinity'])
def test_invalid_quote_threshold_rejected(policy, invalid):
    with pytest.raises(ValidationError):
        policy.TripleBarrierConfig(take_profit_quote=invalid)
    with pytest.raises(ValidationError):
        policy.PMMSimpleConfig(id='test', take_profit_quote=invalid)


def test_entry_has_post_only_open_cash_tp_no_trailing_or_grids(controller):
    actions = controller.create_actions_proposal()
    assert len(actions) == 1
    config = actions[0].executor_config
    assert config.side == TradeType.BUY
    assert config.amount * config.entry_price <= D('24')
    assert config.triple_barrier_config.open_order_type == OrderType.LIMIT_MAKER
    assert config.triple_barrier_config.take_profit_quote == D('.3')
    assert config.triple_barrier_config.trailing_stop is None
    assert controller.create_actions_proposal() == []  # No duplicate before executor report arrives.


def test_large_budget_is_capped_to_respect_cash_tp_risk(controller, policy):
    controller.config = policy.PMMSimpleConfig(id='test', total_amount_quote='200')
    config = controller.create_actions_proposal()[0].executor_config
    estimated_loss = config.amount * config.entry_price * (config.triple_barrier_config.stop_loss + controller.config.round_trip_cost_pct)
    assert estimated_loss * controller.config.min_reward_risk <= D('.3')


@pytest.mark.parametrize('state', ['open', 'partial', 'closing', 'held', 'exchange'])
def test_never_stack_or_reverse_over_existing_exposure(controller, state):
    if state == 'held':
        controller.positions_held = [SimpleNamespace(amount=D('1'))]
    elif state == 'exchange':
        controller.market_data_provider.get_connector.return_value.account_positions = {
            'btc': SimpleNamespace(trading_pair='BTC-USDT', amount=D('-1')),
        }
    else:
        controller.executors_info = [position(is_active=state != 'closing', is_trading=state == 'partial')]
    assert controller.create_actions_proposal() == []


@pytest.mark.parametrize('stop_loss,seconds', [(False, 300), (True, 900)])
def test_cooldown_after_exit_and_after_archival(controller, policy, stop_loss, seconds):
    now = controller.market_data_provider.time()
    controller.executors_info = [position(is_done=True, is_active=False, close_timestamp=now,
                                         close_type=policy.CloseType.STOP_LOSS if stop_loss else policy.CloseType.TAKE_PROFIT)]
    assert controller.create_actions_proposal() == []
    controller.executors_info = []
    controller.market_data_provider.time.return_value = now + seconds - 1
    assert controller.create_actions_proposal() == []
    controller.market_data_provider.time.return_value = now + seconds
    assert len(controller.create_actions_proposal()) == 1


def test_invalid_signal_cancels_only_unfilled_order(controller):
    controller.processed_data['signal'] = 0
    controller.executors_info = [position(id='unfilled'), position(id='partial', filled_amount_quote=D('1')),
                                 position(id='filled', is_trading=True, filled_amount_quote=D('24'))]
    assert [action.executor_id for action in controller.stop_actions_proposal()] == ['unfilled']


@pytest.mark.parametrize('case', ['minimum_size', 'wide_book', 'crossed_book', 'kill_switch'])
def test_untradeable_orders_are_not_submitted(controller, case):
    if case == 'minimum_size':
        controller.market_data_provider.get_trading_rules.return_value.min_order_size = D('10')
    elif case in ('wide_book', 'crossed_book'):
        controller.market_data_provider.get_price_by_type.side_effect = lambda connector, pair, kind: D('97') if kind == PriceType.BestBid else D('99' if case == 'wide_book' else '96')
    else:
        controller.config.manual_kill_switch = True
    assert controller.create_actions_proposal() == []


def test_failed_data_cannot_reuse_old_signal(controller):
    controller.market_data_provider.get_candles_df.side_effect = RuntimeError('disconnected')
    asyncio.run(controller.update_processed_data())
    assert controller._snapshot is None
    assert controller.create_actions_proposal() == []


def test_unconfirmed_leverage_blocks_entry(controller):
    controller.market_data_provider.get_connector.return_value.get_leverage.return_value = 1
    assert controller.create_actions_proposal() == []
    assert controller.processed_data['reason'] == 'leverage_not_ready'


def test_unready_account_stream_is_visible_and_blocks_entry(controller):
    provider = controller.market_data_provider
    provider.ready = False
    provider.connectors = {'okx_perpetual': SimpleNamespace(
        ready=False, status_dict={'account_balance': True, 'user_stream_initialized': False})}
    provider.candles_feeds = {}
    asyncio.run(controller.update_processed_data())
    assert controller.processed_data['reason'] == 'waiting_for_data: okx_perpetual[user_stream_initialized]'
    assert controller._snapshot is None
    assert controller.create_actions_proposal() == []


def test_unready_shared_candle_feed_shows_warmup_progress(controller):
    provider = controller.market_data_provider
    provider.ready = False
    provider.connectors = {'okx_perpetual': SimpleNamespace(ready=True)}
    provider.candles_feeds = {'okx_perpetual_AAPL-USDT_5m': SimpleNamespace(
        ready=False, candles_df=[None] * 12, max_records=50)}
    asyncio.run(controller.update_processed_data())
    assert 'okx_perpetual_AAPL-USDT_5m[candles=12/50]' in controller.to_format_status()[0]
    assert controller.create_actions_proposal() == []


def test_active_configs_use_scaled_notional_and_cash_take_profit(policy):
    script = yaml.safe_load((ROOT / 'conf/scripts/conf_okx_multi.yml').read_text())
    expected = {
        'conf_okx_pmm_btc.yml': (15, D('300000')),
        'conf_okx_pmm_eth.yml': (15, D('300000')),
        'conf_okx_pmm_sol.yml': (10, D('200000')),
        'conf_okx_pmm_doge.yml': (10, D('200000')),
        'conf_okx_pmm_xrp.yml': (10, D('200000')),
        'conf_okx_pmm_ada.yml': (10, D('200000')),
        'conf_okx_pmm_sui.yml': (10, D('200000')),
        'conf_okx_pmm_link.yml': (10, D('200000')),
        'conf_okx_pmm_ltc.yml': (10, D('200000')),
        'conf_okx_pmm_avax.yml': (10, D('200000')),
        'conf_okx_pmm_zec.yml': (10, D('200000')),
    }
    assert set(script['controllers_config']) == set(expected)
    for name, (lev, cap) in expected.items():
        runtime = policy.PMMSimpleConfig(**yaml.safe_load((ROOT / 'conf/controllers' / name).read_text()))
        assert runtime.leverage == lev
        assert runtime.total_amount_quote == cap
        assert runtime.signal_mode == 'human_swing'
        assert runtime.long_only is False
        assert runtime.candles_interval == '5m'
        assert runtime.atr_stop_multiplier == D('2.0')
        assert runtime.min_stop_loss == D('0.008')
        assert runtime.risk_frac == D('0.015')
        assert runtime.max_margin_cap is None
        assert runtime.max_open_risk_pct == D('0.032')
        assert runtime.corr_risk_budget is True
        assert runtime.er4h_soft_thresh == D('0.22')
        assert runtime.er4h_soft_scale == D('0.50')
        assert runtime.max_dist_e144_atr15 == D('0')
        assert runtime.dd_derisk_thresh == D('0.08')
        assert runtime.dd_derisk_scale == D('0.50')
        assert runtime.eq_ma_days == 30
        assert runtime.swing_tp_pct == D('0.15')
        assert runtime.soft_be_trig_pct == D('0')
        assert runtime.soft_be_lock_atr15_mult == D('-99.0')
        assert runtime.tp1_frac == D('0.40')
        assert runtime.tp1_pct == D('0.020')
        assert runtime.tp1_be_lock_pct == D('0.005')
        assert runtime.tp2_frac == D('0.30')
        assert runtime.tp2_pct == D('0.045')
        assert runtime.tp2_lock_pct == D('0.015')
        assert runtime.swing_trail_mode == 'chand_1h_live'
        assert runtime.trail_arm_mode == 'tp1'
        assert runtime.trail_atr_pb_mult == D('1.5')
        assert runtime.trail_floor_pct == D('0.005')
        assert runtime.adaptive_trail is True
        assert runtime.require_btc_4h is True
        assert runtime.min_breadth_frac == D('0.60')
        assert runtime.cooldown_time == 3600
        assert runtime.stop_loss_cooldown_time == 43200
        assert runtime.time_limit == 259200
        assert runtime.fixed_unrealized_tp_quote is None
        assert runtime.chop_mr_enabled is True
        assert runtime.chop_mr_max_margin_cap is None
        assert runtime.min_regime_age_hours == D('4.0')
        assert runtime.fresh_regime_breadth_exempt == D('0.85')
        assert runtime.recycle_tp1_slots is True
        assert runtime.max_total_swing_positions == 6
        assert runtime.deprioritize_btc_broad is True
        assert runtime.btc_solo_trend is True
        assert runtime.solo_min_er4h == D('0.32')
        assert runtime.solo_risk_scale == D('0.75')
        assert runtime.enable_idio_swing is True
        assert runtime.idio_er_min == D('0.35')
        assert runtime.idio_rs12_min == D('0.020')
        assert runtime.idio_rvol_min == D('1.25')
        assert runtime.idio_risk_frac == D('0.0075')
        assert runtime.counter_macro_long_scale == D('0.50')
        assert runtime.counter_macro_short_scale == D('1.0')
        assert runtime.max_rvol_1h == D('1.45')
        assert runtime.rvol_climax_scale == D('0.0')
        assert runtime.breadth_contract_scale == D('0.75')
        assert runtime.breadth_edge_thresh == D('0.75')
        assert runtime.eu_session_scale == D('0.50')
        assert runtime.vr_low_thresh == D('0.80')
        assert runtime.vr_low_scale == D('0.50')
        assert runtime.b3_handoff_same_dir is True
        assert runtime.enable_xsec_mom is False
        assert runtime.soft_mult_floor == D('0.30')
        assert runtime.mr_min_net_edge_bps == D('30.0')
        assert runtime.mr_est_friction_bps == D('9.0')
        assert runtime.xsec_min_hold_hours == 48
        assert runtime.xsec_funding_tilt == D('0.15')
        assert runtime.max_nominal_equity_mult == D('1.5')
        assert runtime.swing_crowd_fr_thresh == D('0.0001')
        assert runtime.swing_crowd_fr_scale == D('0.5')
        assert runtime.long_require_er_min == D('0.25')
        assert runtime.xsec_top_k == 2
        assert runtime.xsec_rebal_hours == 48
        assert runtime.xsec_leg_margin_ratio == D('0.04')
        assert runtime.xsec_leverage == D('1.5')
        assert runtime.xsec_sl_pct == D('0.35')
        assert runtime.idio_trigger_mode == 'breakout'
        assert runtime.idio_breakout_bars == 144
        assert runtime.idio_max_positions == 2
        assert runtime.enable_core_trend is (
            runtime.trading_pair in {'BTC-USDT', 'ETH-USDT', 'SOL-USDT', 'XRP-USDT', 'SUI-USDT'}
        )
        assert runtime.core_trend_risk_pct == D('0.004')
        assert runtime.core_trend_leverage == 3
        assert runtime.core_trend_max_pos == 2
        assert runtime.core_trend_atr_mult == D('3.0')
        assert runtime.core_trend_time_limit == 1209600


def test_human_swing_bidirectional_entry_and_sizing(policy):
    from controllers.market_making.human_swing import HumanSwingSnapshot, human_swing_notional

    # Equal-risk sizing checks: on 10,000 equity, 1.5% risk at 1.5% stop = 10,000 notional
    assert human_swing_notional(
        cap=D('37500'), equity=D('10000'), leverage=15, eff_risk_frac=D('0.015'),
        stop_pct=D('0.015'), margin_ratio=D('0.20'), max_margin_cap=D('2500'),
    ) == D('10000')
    # On small 336 equity at 10x, capped by 20% margin = 67.2 * 10 = 672, risk-sized at 0.015/0.015 = 336
    assert human_swing_notional(
        cap=D('25000'), equity=D('336'), leverage=10, eff_risk_frac=D('0.015'),
        stop_pct=D('0.015'), margin_ratio=D('0.20'), max_margin_cap=D('2500'),
    ) == D('336')

    provider = MagicMock()
    provider.time.return_value = 1800000000
    provider.ready = True
    connector = provider.get_connector.return_value
    connector.account_positions = {}
    connector.in_flight_orders = {}
    connector.get_leverage.return_value = 10
    connector.get_balance.return_value = D('1000')
    provider.get_price_by_type.side_effect = lambda c, p, kind: {
        PriceType.BestBid: D('99.95'), PriceType.BestAsk: D('100.05'), PriceType.MidPrice: D('100.00'),
    }[kind]
    provider.quantize_order_price.side_effect = lambda c, p, v: v.quantize(D('.01'))
    provider.quantize_order_amount.side_effect = lambda c, p, v: v.quantize(D('.01'), rounding=ROUND_DOWN)
    provider.get_trading_rules.return_value = SimpleNamespace(
        min_order_size=D('.01'), min_notional_size=D('1'), min_order_value=D('0'))

    config = policy.PMMSimpleConfig(
        id='test_human', trading_pair='ZEC-USDT', total_amount_quote='25000', leverage=10,
        signal_mode='human_swing', long_only=False, risk_frac='0.015', swing_tp_pct='0.045',
        cooldown_time=3600, stop_loss_cooldown_time=3600, time_limit=86400, executor_refresh_time=300,
    )
    controller = policy.PMMSimpleController(config, provider)
    controller._snapshot = HumanSwingSnapshot(
        candle_timestamp=1799999700, signal=-1, stop_pct=D('0.015'),
        trail_trig=D('0.015'), trail_pb=D('0.0056'), atr15=D('0.75'),
        rsi9=D('58.5'), er4h=D('0.35'), eff_risk_frac=D('0.015'),
        regime_dir=-1, reason='human_swing_short',
    )
    actions = controller.create_actions_proposal()
    assert len(actions) == 1
    ex = actions[0].executor_config
    assert ex.side == TradeType.SELL
    assert ex.triple_barrier_config.open_order_type == OrderType.LIMIT_MAKER
    assert ex.triple_barrier_config.take_profit == D('0.045')
    assert ex.triple_barrier_config.stop_loss == D('0.015')
    assert ex.triple_barrier_config.trailing_stop.activation_price == D('0.015')
    assert ex.triple_barrier_config.trailing_stop.trailing_delta == D('0.0056')


def test_momentum_entry_is_a_market_buy_without_a_cash_target(policy):
    from controllers.market_making.momentum import MomentumSnapshot

    provider = MagicMock()
    provider.time.return_value = 1800000000
    provider.ready = True
    provider.get_connector.return_value.account_positions = {}
    provider.get_connector.return_value.get_leverage.return_value = 5
    provider.get_price_by_type.side_effect = lambda connector, pair, kind: {
        PriceType.BestBid: D('97.49'), PriceType.BestAsk: D('97.51'), PriceType.MidPrice: D('97.5'),
    }[kind]
    provider.quantize_order_amount.side_effect = lambda connector, pair, value: value.quantize(D('.001'), rounding=ROUND_DOWN)
    provider.get_trading_rules.return_value = SimpleNamespace(
        min_order_size=D('.001'), min_notional_size=D('1'), min_order_value=D('0'))
    config = policy.PMMSimpleConfig(
        id='test', total_amount_quote='80', leverage=5, signal_mode='momentum', risk_frac='0.02')
    controller = policy.PMMSimpleController(config, provider)
    controller._snapshot = MomentumSnapshot(1799996400, D('0.02'), D('1'), D('0.02'), 1)
    controller._cooldown_until = 0
    controller._last_entry_candle = None
    actions = controller._momentum_entry()
    assert len(actions) == 1
    barrier = actions[0].executor_config.triple_barrier_config
    assert barrier.open_order_type == OrderType.MARKET
    assert barrier.take_profit_quote is None
    assert barrier.stop_loss == D('0.02')
    assert barrier.trailing_stop.trailing_delta == D('0.02')
    assert actions[0].executor_config.side == TradeType.BUY
    assert actions[0].executor_config.amount == D('0.820')


def test_unfilled_order_timeout_allows_requote_without_full_cooldown(controller, policy):
    now = controller.market_data_provider.time()
    actions = controller.create_actions_proposal()
    assert len(actions) == 1
    closed_executor = position(
        id='unfilled_order', is_active=False, is_done=True, is_trading=False,
        filled_amount_quote=D('0'), timestamp=now, close_timestamp=now + 60,
        close_type=policy.CloseType.EARLY_STOP,
    )
    controller.executors_info = [closed_executor]
    controller.market_data_provider.time.return_value = now + 62
    assert controller.create_actions_proposal() == []
    controller.market_data_provider.time.return_value = now + 65
    new_actions = controller.create_actions_proposal()
    assert len(new_actions) == 1


def test_fixed_unrealized_tp_quote_must_be_greater_than_one(policy):
    valid_data = yaml.safe_load((ROOT / 'conf/controllers/conf_okx_pmm_btc.yml').read_text())
    valid_data["fixed_unrealized_tp_quote"] = D("1.01")
    cfg = policy.PMMSimpleConfig(**valid_data)
    assert cfg.fixed_unrealized_tp_quote == D("1.01")

    # Boundary 1.0 must fail
    with pytest.raises(ValidationError):
        valid_data["fixed_unrealized_tp_quote"] = D("1.0")
        policy.PMMSimpleConfig(**valid_data)

    # Values < 1 must fail
    with pytest.raises(ValidationError):
        valid_data["fixed_unrealized_tp_quote"] = D("0.5")
        policy.PMMSimpleConfig(**valid_data)


def test_fixed_unrealized_tp_actions_triggers_when_threshold_exceeded(controller, policy):
    controller.config.fixed_unrealized_tp_quote = D("2.5")
    # Case 1: no active position, unrealized = 0 -> returns None
    assert controller.fixed_unrealized_tp_actions() is None

    # Case 2: active executor with net_pnl_quote = 2.0 (<= 2.5) -> returns None
    active_exec = position(
        id="pos1", is_active=True, is_done=False, is_trading=True,
        filled_amount_quote=D("100"), net_pnl_quote=D("2.0")
    )
    controller.executors_info = [active_exec]
    assert controller.get_current_unrealized_pnl() == D("2.0")
    assert controller.fixed_unrealized_tp_actions() is None

    # Case 3: active executor with net_pnl_quote = 2.51 (> 2.5) -> immediate StopExecutorAction
    active_exec.net_pnl_quote = D("2.51")
    assert controller.get_current_unrealized_pnl() == D("2.51")
    actions = controller.fixed_unrealized_tp_actions()
    assert len(actions) == 1
    assert actions[0].executor_id == "pos1"
    assert actions[0].keep_position is False

    # Case 4: position tracked directly on exchange connector without executor
    controller.executors_info = []
    connector = controller.market_data_provider.get_connector.return_value
    connector.account_positions = {
        "btc": SimpleNamespace(trading_pair="BTC-USDT", amount=D("0.5"), unrealized_pnl=D("3.0"))
    }
    assert controller.get_current_unrealized_pnl() == D("3.0")
    actions = controller.fixed_unrealized_tp_actions()
    assert actions == []
    connector.sell.assert_called_once()
    assert connector.sell.call_args.kwargs["amount"] == D("0.500")


def test_fixed_unrealized_tp_quote_does_not_affect_entry_proposal(controller, policy):
    # Ensure entry proposal actions and order sizing are identical regardless of fixed_unrealized_tp_quote
    controller.config.fixed_unrealized_tp_quote = None
    actions_none = controller.create_actions_proposal()
    assert len(actions_none) == 1
    amount_none = actions_none[0].executor_config.amount

    # Reset entry candle marker so controller can evaluate proposal again
    controller._last_entry_candle = None
    controller.config.fixed_unrealized_tp_quote = D("10.0")
    actions_with_tp = controller.create_actions_proposal()
    assert len(actions_with_tp) == 1
    assert actions_with_tp[0].executor_config.amount == amount_none
    assert actions_with_tp[0].executor_config.side == actions_none[0].executor_config.side


def test_human_swing_respects_occupied_margin_available_balance(policy):
    from controllers.market_making.human_swing import HumanSwingSnapshot

    provider = MagicMock()
    provider.time.return_value = 1800000000
    provider.ready = True
    connector = provider.get_connector.return_value
    connector.account_positions = {}
    connector.in_flight_orders = {}
    connector.get_leverage.return_value = 10
    connector.get_balance.return_value = D("372.36")
    connector.get_available_balance.return_value = D("30.00")
    provider.get_price_by_type.side_effect = lambda c, p, kind: {
        PriceType.BestBid: D("99.95"), PriceType.BestAsk: D("100.05"), PriceType.MidPrice: D("100.00"),
    }[kind]
    provider.quantize_order_price.side_effect = lambda c, p, v: v.quantize(D(".01"))
    provider.quantize_order_amount.side_effect = lambda c, p, v: v.quantize(D(".01"), rounding=ROUND_DOWN)
    provider.get_trading_rules.return_value = SimpleNamespace(
        min_order_size=D(".01"), min_notional_size=D("1"), min_order_value=D("0"))

    config = policy.PMMSimpleConfig(
        id="test_occ", trading_pair="ZEC-USDT", total_amount_quote="25000", leverage=10,
        signal_mode="human_swing", long_only=False, risk_frac="0.015", swing_tp_pct="0.045",
        cooldown_time=3600, stop_loss_cooldown_time=3600, time_limit=86400, executor_refresh_time=300,
    )
    controller = policy.PMMSimpleController(config, provider)
    controller._snapshot = HumanSwingSnapshot(
        candle_timestamp=1799999700, signal=-1, stop_pct=D("0.015"),
        trail_trig=D("0.015"), trail_pb=D("0.0056"), atr15=D("0.75"),
        rsi9=D("58.5"), er4h=D("0.35"), eff_risk_frac=D("0.015"),
        regime_dir=-1, reason="human_swing_short",
    )
    actions = controller.create_actions_proposal()
    assert len(actions) == 1
    notional = actions[0].executor_config.amount * actions[0].executor_config.entry_price
    assert D("25") <= notional <= D("30.5")

    # Zero free balance must block entry rather than falling back to total_amount_quote (25000)
    controller._last_entry_candle = None
    connector.get_available_balance.return_value = D("0")
    assert controller.create_actions_proposal() == []
    assert controller.processed_data["reason"] == "Insufficient available USDT margin"


def test_reversion_caps_notional_by_available_margin(controller):
    connector = controller.market_data_provider.get_connector.return_value
    connector.get_balance.return_value = D("372.36")
    connector.get_available_balance.return_value = D("3.0")
    connector.get_leverage.return_value = 3
    actions = controller.create_actions_proposal()
    assert len(actions) == 1
    notional = actions[0].executor_config.amount * actions[0].executor_config.entry_price
    # Must stay within 90% of available balance * leverage = 8.1 USDT (below uncapped 24 USDT)
    assert D("1") <= notional <= D("8.1")


def test_human_swing_chop_mr_entry_and_regime_exit_flatten(policy):
    from controllers.market_making.human_swing import ChopMRSnapshot, HumanSwingSnapshot

    provider = MagicMock()
    provider.time.return_value = 1800000000
    provider.ready = True
    connector = provider.get_connector.return_value
    connector.account_positions = {}
    connector.in_flight_orders = {}
    connector.get_leverage.return_value = 10
    connector.get_balance.return_value = D("10000")
    connector.get_available_balance.return_value = D("9000")
    provider.get_price_by_type.side_effect = lambda c, p, kind: {
        PriceType.BestBid: D("99.95"), PriceType.BestAsk: D("100.05"), PriceType.MidPrice: D("100.00"),
    }[kind]
    provider.quantize_order_price.side_effect = lambda c, p, v: v.quantize(D(".01"))
    provider.quantize_order_amount.side_effect = lambda c, p, v: v.quantize(D(".01"), rounding=ROUND_DOWN)
    provider.get_trading_rules.return_value = SimpleNamespace(
        min_order_size=D(".01"), min_notional_size=D("1"), min_order_value=D("0"))

    config = policy.PMMSimpleConfig(
        id="test_chop_mr", trading_pair="SOL-USDT", total_amount_quote="25000", leverage=10,
        signal_mode="human_swing", long_only=False, risk_frac="0.015", swing_tp_pct="0.045",
        cooldown_time=3600, stop_loss_cooldown_time=3600, time_limit=86400, executor_refresh_time=300,
        chop_mr_enabled=True, chop_mr_leverage=3, chop_mr_margin_ratio="0.05",
        chop_mr_max_margin_cap="800", chop_mr_time_limit=28800,
    )
    controller = policy.PMMSimpleController(config, provider)

    # 1. Active trending SWING entry stays prioritized and untouched (`buy_0`, trailing enabled)
    controller._snapshot = HumanSwingSnapshot(
        candle_timestamp=1799999700, signal=1, stop_pct=D("0.015"),
        trail_trig=D("0.015"), trail_pb=D("0.0056"), atr15=D("0.75"),
        rsi9=D("48.0"), er4h=D("0.35"), eff_risk_frac=D("0.015"),
        regime_dir=1, reason="human_swing_long",
    )
    controller._chop_snapshot = ChopMRSnapshot(
        candle_timestamp=1799999700, signal=1, stop_pct=D("0.03"), take_profit_pct=D("0.15"),
        z_score=D("-2.2"), ema288=D("98.0"), atr15=D("0.75"), er4h=D("0.10"),
        btc_er4h=D("0.10"), regime_dir=1, reason="chop_mr_blocked_swing_regime",
    )
    swing_actions = controller.create_actions_proposal()
    assert len(swing_actions) == 1
    assert swing_actions[0].executor_config.level_id == "buy_0"
    assert swing_actions[0].executor_config.triple_barrier_config.trailing_stop is not None

    # 2. Neutral regime + flat SWING -> chop MR entry (`chop_mr_buy`, bounded by 3x * 5% = $1500)
    controller._last_entry_candle = None
    controller.processed_data.update({"rsi9": D("35.0"), "er4h": D("0.12"), "chop_mr_z": D("-2.1"), "chop_mr_reason": "chop_mr_long_dip"})
    assert "Human swing+ChopMR" in controller.to_format_status()[0]
    assert "z=-2.1" in controller.to_format_status()[0]
    controller._snapshot = HumanSwingSnapshot(
        candle_timestamp=1800000000, signal=0, stop_pct=D("0.015"),
        trail_trig=D("0.015"), trail_pb=D("0.0056"), atr15=D("0.75"),
        rsi9=D("35.0"), er4h=D("0.12"), eff_risk_frac=D("0.015"),
        regime_dir=0, reason="regime_neutral",
    )
    controller._chop_snapshot = ChopMRSnapshot(
        candle_timestamp=1800000000, signal=1, stop_pct=D("0.03"), take_profit_pct=D("0.15"),
        z_score=D("-2.1"), ema288=D("98.0"), atr15=D("0.75"), er4h=D("0.12"),
        btc_er4h=D("0.11"), regime_dir=0, reason="chop_mr_long_dip",
    )
    chop_actions = controller.create_actions_proposal()
    assert len(chop_actions) == 1
    chop_cfg = chop_actions[0].executor_config
    assert chop_cfg.level_id == "chop_mr_buy"
    assert chop_cfg.triple_barrier_config.trailing_stop is None
    assert chop_cfg.triple_barrier_config.time_limit == 28800
    # usable_equity = min(10000, 9000) = 9000 -> 9000 * 0.05 * 3 = 1350 USDT cap
    assert D("1300") <= chop_cfg.amount * chop_cfg.entry_price <= D("1350")

    # 3. When trending regime resumes, filled chop_mr position is flattened immediately, while buy_0 stays intact
    controller.processed_data = {"signal": 1, "chop_mr_signal": 0, "regime_dir": 1}
    filled_chop = SimpleNamespace(
        id="ex_chop", is_active=True, is_trading=True, filled_amount_quote=D("1400"),
        timestamp=1800000000, config=SimpleNamespace(level_id="chop_mr_buy", side=TradeType.BUY),
    )
    filled_swing = SimpleNamespace(
        id="ex_swing", is_active=True, is_trading=True, filled_amount_quote=D("2000"),
        timestamp=1800000000, config=SimpleNamespace(level_id="buy_0", side=TradeType.BUY),
    )
    controller.executors_info = [filled_chop, filled_swing]
    stops = controller.stop_actions_proposal()
    assert len(stops) == 1
    assert stops[0].executor_id == "ex_chop"
    assert stops[0].keep_position is False


def test_human_swing_corr_budget_and_dd_derisking(policy):
    from controllers.market_making.human_swing import HumanSwingSnapshot

    provider = MagicMock()
    provider.time.return_value = 1800000000  # 2027-01-15 UTC
    provider.ready = True
    provider._human_swing_regime_cache = {
        "pair_corrs": {"BTC-USDT": 1.0, "ETH-USDT": 0.90, "SOL-USDT": 0.90, "ZEC-USDT": 0.40}
    }
    # BTC: 12,000 notional * 1.5% stop = $180 (1.80%); ETH: 6,000 notional * 1.5% = $90 (0.90%)
    # cur_factor_risk = ~2.61% (< 2.90%) -> ZEC (corr=0.40) gets larger budget than SOL (corr=0.90)
    provider._human_swing_open_risk_meta = {
        "BTC-USDT": {
            "mode": "SWING", "side": 1, "entry_price": 100.0, "stop_loss": 98.5,
            "trail_trig": 0.016, "trail_pb": 0.006, "peak": 100.0, "trough": 100.0, "amount": 120.0,
        },
        "ETH-USDT": {
            "mode": "SWING", "side": 1, "entry_price": 100.0, "stop_loss": 98.5,
            "trail_trig": 0.016, "trail_pb": 0.006, "peak": 100.0, "trough": 100.0, "amount": 60.0,
        },
    }
    prior_hist = {f"2027-01-{d:02d}": 9800.0 for d in range(3, 15)}
    provider._human_swing_equity_state = {"peak_equity": 10000.0, "daily_close": prior_hist}

    connector = provider.get_connector.return_value
    connector.in_flight_orders = {}
    connector.get_leverage.return_value = 10
    connector.get_balance.return_value = D("10000")
    connector.get_available_balance.return_value = D("9000")
    connector.account_positions = {
        "btc": SimpleNamespace(trading_pair="BTC-USDT", amount=D("120"), entry_price=D("100"), unrealized_pnl=D("0")),
        "eth": SimpleNamespace(trading_pair="ETH-USDT", amount=D("60"), entry_price=D("100"), unrealized_pnl=D("0")),
    }
    provider.get_price_by_type.side_effect = lambda c, p, kind: {
        PriceType.BestBid: D("99.95"), PriceType.BestAsk: D("100.05"), PriceType.MidPrice: D("100.00"),
    }[kind]
    provider.quantize_order_price.side_effect = lambda c, p, v: v.quantize(D(".01"))
    provider.quantize_order_amount.side_effect = lambda c, p, v: v.quantize(D(".01"), rounding=ROUND_DOWN)
    provider.get_trading_rules.return_value = SimpleNamespace(
        min_order_size=D(".01"), min_notional_size=D("1"), min_order_value=D("0")
    )

    snap = HumanSwingSnapshot(
        candle_timestamp=1799999700, signal=1, stop_pct=D("0.015"),
        trail_trig=D("0.015"), trail_pb=D("0.0056"), atr15=D("0.75"),
        rsi9=D("42.0"), er4h=D("0.35"), eff_risk_frac=D("0.015"),
        regime_dir=1, reason="human_swing_long",
    )

    sol_cfg = policy.PMMSimpleConfig(
        id="test_sol", trading_pair="SOL-USDT", total_amount_quote="200000", leverage=10,
        signal_mode="human_swing", long_only=False, risk_frac="0.015", swing_tp_pct="0.045",
        cooldown_time=3600, stop_loss_cooldown_time=3600, time_limit=86400, executor_refresh_time=300,
        max_margin_cap=None, max_open_risk_pct="0.032", corr_risk_budget=True,
        dd_derisk_thresh="0.08", dd_derisk_scale="0.50", eq_ma_days=30,
    )
    sol_ctrl = policy.PMMSimpleController(sol_cfg, provider)
    sol_ctrl._snapshot = snap
    sol_actions = sol_ctrl.create_actions_proposal()
    assert len(sol_actions) == 1

    zec_cfg = policy.PMMSimpleConfig(
        id="test_zec", trading_pair="ZEC-USDT", total_amount_quote="200000", leverage=10,
        signal_mode="human_swing", long_only=False, risk_frac="0.015", swing_tp_pct="0.045",
        cooldown_time=3600, stop_loss_cooldown_time=3600, time_limit=86400, executor_refresh_time=300,
        max_margin_cap=None, max_open_risk_pct="0.032", corr_risk_budget=True,
        dd_derisk_thresh="0.08", dd_derisk_scale="0.50", eq_ma_days=30,
    )
    controller = policy.PMMSimpleController(zec_cfg, provider)
    controller._snapshot = snap
    zec_actions = controller.create_actions_proposal()
    assert len(zec_actions) == 1
    assert controller.processed_data["dd_risk_mult"] == D("1.0000")
    # Low-correlation ZEC (0.40) receives strictly higher risk budget & notional than high-corr SOL (0.90)
    assert controller.processed_data["eff_risk_frac"] > sol_ctrl.processed_data["eff_risk_frac"]
    assert zec_actions[0].executor_config.amount > sol_actions[0].executor_config.amount

    # When open factor risk exceeds max_open_risk_pct - 0.003 (e.g. ~3.10% >= 2.90%), entry is blocked
    sol_ctrl._last_entry_candle = None
    provider._human_swing_open_risk_meta["BTC-USDT"]["amount"] = 150.0
    connector.account_positions["btc"].amount = D("150")
    assert sol_ctrl.create_actions_proposal() == []
    assert sol_ctrl.processed_data["reason"] == "corr_risk_budget_exhausted"

    # Simulate 10%+ drawdown below peak & 30d MA -> dd_risk_mult drops to 0.5000
    controller._last_entry_candle = None
    connector.account_positions = {}
    provider._human_swing_open_risk_meta = {}
    connector.get_balance.return_value = D("8900")
    connector.get_available_balance.return_value = D("8900")
    actions_dd = controller.create_actions_proposal()
    assert len(actions_dd) == 1
    assert controller.processed_data["dd_risk_mult"] == D("0.5000")
    assert controller.processed_data["eff_risk_frac"] == D("0.007500")
    assert D("4400") <= actions_dd[0].executor_config.amount * actions_dd[0].executor_config.entry_price <= D("4455")

    # When equity recovers above its 30d MA (even while still < peak), risk restores to 1.0000
    controller._last_entry_candle = None
    provider._human_swing_equity_state = {
        "peak_equity": 10000.0,
        "daily_close": {f"2027-01-{d:02d}": 8500.0 for d in range(3, 15)},
    }
    actions_rec = controller.create_actions_proposal()
    assert len(actions_rec) == 1
    assert controller.processed_data["dd_risk_mult"] == D("1.0000")
    assert controller.processed_data["eff_risk_frac"] == D("0.015000")


def test_human_swing_champion_exit_barriers_configured_from_yaml(policy):
    from controllers.market_making.human_swing import HumanSwingSnapshot

    provider = MagicMock()
    provider.time.return_value = 1800000000
    provider.ready = True
    connector = provider.get_connector.return_value
    connector.account_positions = {}
    connector.in_flight_orders = {}
    connector.get_leverage.return_value = 15
    connector.get_balance.return_value = D("10000")
    connector.get_available_balance.return_value = D("10000")
    provider.get_price_by_type.side_effect = lambda c, p, kind: {
        PriceType.BestBid: D("99.98"), PriceType.BestAsk: D("100.02"), PriceType.MidPrice: D("100.00"),
    }[kind]
    provider.quantize_order_price.side_effect = lambda c, p, v: v.quantize(D(".01"))
    provider.quantize_order_amount.side_effect = lambda c, p, v: v.quantize(D(".01"), rounding=ROUND_DOWN)
    provider.get_trading_rules.return_value = SimpleNamespace(
        min_order_size=D(".01"), min_notional_size=D("1"), min_order_value=D("0")
    )

    cfg_data = yaml.safe_load((ROOT / "conf/controllers/conf_okx_pmm_btc.yml").read_text())
    cfg_data["id"] = "test_champ_btc"
    controller = policy.PMMSimpleController(policy.PMMSimpleConfig(**cfg_data), provider)
    controller._snapshot = HumanSwingSnapshot(
        candle_timestamp=1799999700, signal=1, stop_pct=D("0.015"),
        trail_trig=D("0.015"), trail_pb=D("0.0056"), atr15=D("0.75"),
        rsi9=D("42.0"), er4h=D("0.35"), eff_risk_frac=D("0.015"),
        regime_dir=1, reason="human_swing_long", atr1h=D("1.20"),
    )
    actions = controller.create_actions_proposal()
    assert len(actions) == 1
    tb = actions[0].executor_config.triple_barrier_config
    assert tb.take_profit == D("0.15")
    assert tb.time_limit == 259200
    assert tb.soft_be_trigger_pct is None
    assert tb.soft_be_stop_loss_pct is None
    assert tb.tp1_take_profit == D("0.020")
    assert tb.tp1_close_pct == D("0.40")
    assert tb.tp1_be_stop_loss_pct == D("0.005")
    assert tb.tp2_take_profit == D("0.045")
    assert tb.tp2_close_pct == D("0.30")
    assert tb.tp2_be_stop_loss_pct == D("0.015")
    assert tb.trailing_arm_on_tp1 is True
    assert tb.trailing_floor_pct == D("0.005")
    assert tb.chandelier_atr1h_mult == D("1.5")
    assert tb.use_gross_pnl_triggers is True
    assert tb.trailing_stop.activation_price == D("0.020")
    # 1.5 * 1.20 / 99.98 = 0.018004
    assert abs(tb.trailing_stop.trailing_delta - D("0.018004")) <= D("0.00001")

    # Verify optional SoftBE override still arms volatility-scaled SoftBE stop when explicitly configured
    cfg_softbe = dict(cfg_data, id="test_softbe_opt", soft_be_trig_pct=0.008, soft_be_lock_atr15_mult=-0.8)
    ctrl_opt = policy.PMMSimpleController(policy.PMMSimpleConfig(**cfg_softbe), provider)
    ctrl_opt._snapshot = controller._snapshot
    tb_opt = ctrl_opt.create_actions_proposal()[0].executor_config.triple_barrier_config
    assert tb_opt.soft_be_trigger_pct == D("0.008")
    # -0.8 * 0.75 / 99.98 = -0.006001
    assert tb_opt.soft_be_stop_loss_pct < Decimal("0")
    assert abs(tb_opt.soft_be_stop_loss_pct - D("-0.006001")) <= D("0.00001")


def test_c7_core_trend_entry_isolated_slots_and_idio_cap(policy):
    from controllers.market_making.human_swing import CoreTrendSnapshot, HumanSwingSnapshot

    provider = MagicMock()
    provider.time.return_value = 1800000000
    provider.ready = True
    provider._human_swing_open_risk_meta = {
        "ETH-USDT": {"mode": "SWING", "side": 1, "entry_price": 2000.0, "stop_loss": 1950.0},
        "SOL-USDT": {"mode": "SWING", "side": 1, "entry_price": 100.0, "stop_loss": 97.0},
        "XRP-USDT": {"mode": "SWING", "side": 1, "entry_price": 1.0, "stop_loss": 0.97},
    }
    connector = provider.get_connector.return_value
    connector.account_positions = {
        "ETH-USDT": SimpleNamespace(trading_pair="ETH-USDT", amount=D("1"), unrealized_pnl=D("0")),
        "SOL-USDT": SimpleNamespace(trading_pair="SOL-USDT", amount=D("1"), unrealized_pnl=D("0")),
        "XRP-USDT": SimpleNamespace(trading_pair="XRP-USDT", amount=D("1"), unrealized_pnl=D("0")),
    }
    connector.in_flight_orders = {}
    connector.get_leverage.return_value = 15
    connector.get_balance.return_value = D("10000")
    connector.get_available_balance.return_value = D("10000")
    provider.get_price_by_type.side_effect = lambda c, p, kind: {
        PriceType.BestBid: D("99.98"), PriceType.BestAsk: D("100.02"), PriceType.MidPrice: D("100.00"),
    }[kind]
    provider.quantize_order_price.side_effect = lambda c, p, v: v.quantize(D(".01"))
    provider.quantize_order_amount.side_effect = lambda c, p, v: v.quantize(D(".01"), rounding=ROUND_DOWN)
    provider.get_trading_rules.return_value = SimpleNamespace(
        min_order_size=D(".01"), min_notional_size=D("1"), min_order_value=D("0")
    )

    cfg_data = yaml.safe_load((ROOT / "conf/controllers/conf_okx_pmm_btc.yml").read_text())
    cfg_data["id"] = "test_core_btc"
    controller = policy.PMMSimpleController(policy.PMMSimpleConfig(**cfg_data), provider)
    controller._snapshot = HumanSwingSnapshot(
        candle_timestamp=1799999700, signal=0, stop_pct=D("0.015"),
        trail_trig=D("0.015"), trail_pb=D("0.0056"), atr15=D("0.75"),
        rsi9=D("55.0"), er4h=D("0.35"), eff_risk_frac=D("0.015"),
        regime_dir=1, reason="outside_swing_setup", atr1h=D("1.20"), atr4h=D("2.50"),
    )
    controller._core_snapshot = CoreTrendSnapshot(
        candle_timestamp=1799995200, signal=1, stop_pct=D("0.075"),
        take_profit_pct=D("0.50"), atr4h=D("2.50"), eff_risk_frac=D("0.004"),
        reason="core_trend_4h_donchian_long",
    )
    # 3 SWING slots full, yet CORE_TREND uses its own isolated pool (core_trend_max_pos=2)
    actions = controller.create_actions_proposal()
    assert len(actions) == 1
    ex_cfg = actions[0].executor_config
    assert ex_cfg.level_id == "core_trend_buy"
    assert ex_cfg.triple_barrier_config.chandelier_atr4h_mult == D("3.0")
    assert ex_cfg.triple_barrier_config.time_limit == 1209600
    assert ex_cfg.triple_barrier_config.take_profit == D("0.50")
    assert provider._human_swing_open_risk_meta["BTC-USDT"]["mode"] == "CORE_TREND"

    # When 2 OTHER CORE_TREND positions are already open, a 3rd CORE_TREND is blocked
    provider._human_swing_open_risk_meta["SUI-USDT"] = {"mode": "CORE_TREND", "side": 1, "entry_price": 2.0, "stop_loss": 1.8}
    provider._human_swing_open_risk_meta["ETH-USDT"] = {"mode": "CORE_TREND", "side": 1, "entry_price": 2000.0, "stop_loss": 1850.0}
    controller._last_entry_candle = None
    assert controller.create_actions_proposal() == []
    assert controller.processed_data["reason"] == "max_core_trend_positions"

    # IDIO_SWING respects idio_max_positions=2
    cfg_ada = yaml.safe_load((ROOT / "conf/controllers/conf_okx_pmm_ada.yml").read_text())
    cfg_ada["id"] = "test_idio_ada"
    ctrl_ada = policy.PMMSimpleController(policy.PMMSimpleConfig(**cfg_ada), provider)
    connector.get_leverage.return_value = 10
    provider._human_swing_open_risk_meta = {
        "DOGE-USDT": {"mode": "IDIO_SWING", "side": 1, "entry_price": 0.1, "stop_loss": 0.095},
        "XRP-USDT": {"mode": "IDIO_SWING", "side": 1, "entry_price": 1.0, "stop_loss": 0.95},
    }
    connector.account_positions = {
        "DOGE-USDT": SimpleNamespace(trading_pair="DOGE-USDT", amount=D("10"), unrealized_pnl=D("0")),
        "XRP-USDT": SimpleNamespace(trading_pair="XRP-USDT", amount=D("10"), unrealized_pnl=D("0")),
    }
    ctrl_ada._snapshot = HumanSwingSnapshot(
        candle_timestamp=1799999700, signal=1, stop_pct=D("0.015"),
        trail_trig=D("0.015"), trail_pb=D("0.0056"), atr15=D("0.75"),
        rsi9=D("42.0"), er4h=D("0.40"), eff_risk_frac=D("0.0075"),
        regime_dir=0, reason="idio_breakout_long", mode="IDIO_SWING",
    )
    assert ctrl_ada.create_actions_proposal() == []
    assert ctrl_ada.processed_data["reason"] == "max_idio_positions"


def test_triple_barrier_c7_tp2_and_chand4h_fields(policy):
    tb = policy.TripleBarrierConfig(
        take_profit=D("0.15"),
        stop_loss=D("0.015"),
        tp1_take_profit=D("0.020"),
        tp1_close_pct=D("0.40"),
        tp1_be_stop_loss_pct=D("0.005"),
        tp2_take_profit=D("0.045"),
        tp2_close_pct=D("0.30"),
        tp2_order_type=OrderType.LIMIT,
        tp2_be_stop_loss_pct=D("0.015"),
        trailing_stop=policy.TrailingStop(activation_price=D("0.020"), trailing_delta=D("0.015")),
        chandelier_atr4h_mult=D("3.0"),
        use_gross_pnl_triggers=True,
    )
    scaled = tb.new_instance_with_adjusted_volatility(2.0)
    assert scaled.tp2_take_profit == D("0.090")
    assert scaled.tp2_close_pct == D("0.30")
    assert scaled.tp2_be_stop_loss_pct == D("0.030")
    assert scaled.chandelier_atr4h_mult == D("3.0")

    # Verify control_tp2 splits 30% of original entry amount even after 40% TP1 filled, and raises SL floor to +1.5%
    tb_swing = policy.TripleBarrierConfig(
        take_profit=D("0.15"),
        stop_loss=D("0.015"),
        tp1_take_profit=D("0.020"),
        tp1_close_pct=D("0.40"),
        tp1_be_stop_loss_pct=D("0.005"),
        tp2_take_profit=D("0.045"),
        tp2_close_pct=D("0.30"),
        tp2_order_type=OrderType.LIMIT,
        tp2_be_stop_loss_pct=D("0.015"),
        trailing_stop=policy.TrailingStop(activation_price=D("0.020"), trailing_delta=D("0.015")),
        trailing_arm_on_tp1=True,
        trailing_floor_pct=D("0.005"),
        use_gross_pnl_triggers=True,
    )
    ex = MagicMock()
    ex.config = SimpleNamespace(
        id="ex1", connector_name="okx_perpetual", trading_pair="BTC-USDT",
        side=TradeType.BUY, triple_barrier_config=tb_swing,
    )
    ex.entry_price = D("100")
    ex.open_filled_amount = D("10")
    ex.amount_to_close = D("6")  # 40% TP1 already filled
    ex._open_order = None
    ex._tp1_limit_order = None
    ex._tp1_done = True
    ex._tp2_limit_order = None
    ex._tp2_done = False
    ex._tp2_skipped_small = False
    ex._tp2_orders = []
    ex._cum_close_filled_amount = D("4")
    ex._effective_sl_floor_pct = D("0.005")
    ex.tp2_price = D("104.5")
    ex.close_position_action = "CLOSE"
    ex.close_order_side = TradeType.SELL
    ex.trading_rules = SimpleNamespace(min_order_size=D("0.01"), min_notional_size=D("1"))
    ex.connectors = {"okx_perpetual": SimpleNamespace(quantize_order_amount=lambda trading_pair, amount: amount.quantize(D("0.01")))}
    ex.place_order.return_value = "tp2_ord_1"

    policy.control_tp2.__globals__["TrackedOrder"] = lambda order_id: SimpleNamespace(
        order_id=order_id, is_filled=True, is_done=True, executed_amount_base=D("3")
    )
    policy.control_tp2(ex)
    ex.place_order.assert_called_once()
    assert ex.place_order.call_args.kwargs["amount"] == D("3.00")
    assert ex.place_order.call_args.kwargs["price"] == D("104.5")

    # Simulate TP2 fill -> SL floor promoted to +1.5% and Chandelier trailing honors +1.5% floor
    ex._apply_sl_floor_lock = lambda lock: policy._apply_sl_floor_lock(ex, lock)
    ex._apply_tp2_be_lock = lambda: policy._apply_tp2_be_lock(ex)
    ex.control_stop_loss = lambda: policy.control_stop_loss(ex)
    ex.current_gross_pnl_pct = D("0.046")
    ex._peak_gross_pnl_pct = D("0.046")
    ex._trailing_stop_trigger_pct = None
    ex.status = policy.RunnableStatus.RUNNING
    policy.control_tp2(ex)
    assert ex._tp2_done is True
    assert ex._effective_sl_floor_pct == D("0.015")

    # Even if Chandelier delta is wide (4%), candidate is floored at +1.5%
    ex.config.triple_barrier_config.trailing_stop.trailing_delta = D("0.040")
    policy.control_trailing_stop(ex)
    assert ex._trailing_stop_trigger_pct == D("0.015")


def test_c8_all_11_controller_yamls_valid_and_aligned(policy):
    import yaml
    from pathlib import Path

    ymls = sorted(Path("conf/controllers").glob("conf_okx_pmm_*.yml"))
    assert len(ymls) == 11
    for p in ymls:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        cfg = policy.PMMSimpleConfig(**raw)
        assert cfg.max_rvol_1h == D("1.45")
        assert cfg.rvol_climax_scale == D("0")
        assert cfg.breadth_contract_scale == D("0.75")
        assert cfg.breadth_edge_thresh == D("0.75")
        assert cfg.eu_session_scale == D("0.50")
        assert cfg.vr_low_thresh == D("0.80")
        assert cfg.vr_low_scale == D("0.50")
        assert cfg.b3_handoff_same_dir is True
        assert cfg.enable_xsec_mom is False
        assert cfg.soft_mult_floor == D("0.30")
        assert cfg.mr_min_net_edge_bps == D("30.0")
        assert cfg.mr_est_friction_bps == D("9.0")
        assert cfg.xsec_min_hold_hours == 48
        assert cfg.xsec_funding_tilt == D("0.15")
        assert cfg.xsec_top_k == 2
        assert cfg.xsec_rebal_hours == 48
        assert cfg.xsec_leg_margin_ratio == D("0.04")
        assert cfg.xsec_leverage == D("1.5")
        assert cfg.xsec_sl_pct == D("0.35")


def test_c8_vr30d_and_xsec_ir72_causal_helpers():
    import numpy as np
    from controllers.market_making.human_swing import (
        compute_vr_30d,
        compute_xsec_ir72_targets,
        xsec_mom_notional,
    )

    now = 1800000000.0
    n = 210
    ts = now - np.arange(n, 0, -1, dtype=np.float64) * 14400.0

    # Mean-reverting alternating 4H returns -> VR_30d strictly < 0.80
    alt_ret = np.where(np.arange(n) % 2 == 0, 0.02, -0.0195)
    c_mr = 100.0 * np.cumprod(1.0 + alt_ret)
    arr_mr = np.column_stack([ts, c_mr, c_mr * 1.005, c_mr * 0.995, c_mr])
    vr_mr = compute_vr_30d(arr_mr, now)
    assert 0.0 < vr_mr < 0.5

    # Trending 4H returns -> VR_30d > 1.0
    c_tr = 100.0 * np.exp(np.cumsum(np.full(n, 0.005) + np.sin(np.arange(n) * 0.2) * 0.001))
    arr_tr = np.column_stack([ts, c_tr, c_tr * 1.005, c_tr * 0.995, c_tr])
    vr_tr = compute_vr_30d(arr_tr, now)
    assert vr_tr > 1.0

    # XSEC IR72 ranking across 6 pairs: Top-2 -> +1, Bottom-2 -> -1, middle -> 0
    slopes = {
        "SUI-USDT": 0.012,
        "XRP-USDT": 0.009,
        "SOL-USDT": 0.002,
        "ETH-USDT": -0.001,
        "ADA-USDT": -0.008,
        "LINK-USDT": -0.013,
    }
    peer_4h = {}
    rng = np.random.default_rng(7)
    for pair, slp in slopes.items():
        noise = rng.normal(0.0, 0.0015, size=30)
        ts30 = now - np.arange(30, 0, -1, dtype=np.float64) * 14400.0
        c30 = 100.0 * np.cumprod(1.0 + slp + noise)
        peer_4h[pair] = np.column_stack([ts30, c30, c30 * 1.002, c30 * 0.998, c30])
    targets, scores = compute_xsec_ir72_targets(peer_4h, now, top_k=2)
    assert targets["SUI-USDT"] == 1
    assert targets["XRP-USDT"] == 1
    assert targets["SOL-USDT"] == 0
    assert targets["ETH-USDT"] == 0
    assert targets["ADA-USDT"] == -1
    assert targets["LINK-USDT"] == -1
    assert scores["SUI-USDT"] > scores["XRP-USDT"] > scores["ADA-USDT"] > scores["LINK-USDT"]
    assert xsec_mom_notional(D("300000"), D("10000"), D("1.5"), D("0.04")) == D("600.000")


def test_c8_b3_same_dir_handoff_and_xsec_mom_lifecycle(policy):
    from controllers.market_making.human_swing import HumanSwingSnapshot

    provider = MagicMock()
    rebal_s = 48 * 3600
    t0 = float(1000 * rebal_s + 600)
    provider.time.return_value = t0
    provider.ready = True
    connector = provider.get_connector.return_value
    connector.account_positions = {}
    connector.in_flight_orders = {}
    connector.get_leverage.return_value = 10
    connector.get_balance.return_value = D("10000")
    connector.get_available_balance.return_value = D("9000")
    provider.get_price_by_type.side_effect = lambda c, p, kind: {
        PriceType.BestBid: D("99.95"), PriceType.BestAsk: D("100.05"), PriceType.MidPrice: D("100.00"),
    }[kind]
    provider.quantize_order_price.side_effect = lambda c, p, v: v.quantize(D(".01"))
    provider.quantize_order_amount.side_effect = lambda c, p, v: v.quantize(D(".01"), rounding=ROUND_DOWN)
    provider.get_trading_rules.return_value = SimpleNamespace(
        min_order_size=D(".01"), min_notional_size=D("1"), min_order_value=D("0"))

    config = policy.PMMSimpleConfig(
        id="test_c8", trading_pair="XRP-USDT", total_amount_quote="300000", leverage=10,
        signal_mode="human_swing", long_only=False, risk_frac="0.015", swing_tp_pct="0.15",
        cooldown_time=3600, stop_loss_cooldown_time=3600, time_limit=259200, executor_refresh_time=300,
        b3_handoff_same_dir=True, enable_xsec_mom=True, xsec_top_k=2, xsec_rebal_hours=48,
        xsec_leg_margin_ratio="0.04", xsec_leverage="1.5", xsec_sl_pct="0.35",
    )
    controller = policy.PMMSimpleController(config, provider)

    # 1. B3 same-dir handoff: filled chop_b3_sell enters at 3%/24h, dynamically promotes to 8%/48h/trailing on regime_dir == -1, flattens on regime_dir == +1
    b3_exec = SimpleNamespace(
        id="ex_b3", is_active=True, is_trading=True, filled_amount_quote=D("1200"),
        timestamp=t0 - 1200, config=SimpleNamespace(level_id="chop_b3_sell", side=TradeType.SELL),
        custom_info={},
    )
    controller.executors_info = [b3_exec]
    controller.processed_data = {"signal": 0, "chop_mr_signal": 0, "chop_funding_signal": 0, "core_trend_signal": 0, "xsec_mom_signal": 0, "regime_dir": -1}
    first_handoff = controller.stop_actions_proposal()
    assert len(first_handoff) == 1
    assert first_handoff[0].executor_id == "ex_b3"
    assert first_handoff[0].take_profit == D("0.08")
    assert first_handoff[0].time_limit == 172800
    assert first_handoff[0].trailing_stop == policy.TrailingStop(activation_price=D("0.015"), trailing_delta=D("0.012"))
    assert first_handoff[0].use_gross_pnl_triggers is True
    assert controller.processed_data.get("b3_handed_off") is True
    # Subsequent tick does not re-emit barrier upgrade once handed off
    assert controller.stop_actions_proposal() == []

    controller.processed_data["regime_dir"] = 1
    stops_bull = controller.stop_actions_proposal()
    assert len(stops_bull) == 1 and stops_bull[0].executor_id == "ex_b3"

    # 2. XSEC_MOM entry: equal-dollar 4% * 1.5x = $540 on usable $9000, SL = 35%
    controller.executors_info = []
    controller._snapshot = HumanSwingSnapshot(
        candle_timestamp=t0 - 300, signal=0, stop_pct=D("0.015"),
        trail_trig=D("0.015"), trail_pb=D("0.0056"), atr15=D("0.75"),
        rsi9=D("50.0"), er4h=D("0.20"), eff_risk_frac=D("0.015"),
        regime_dir=0, reason="regime_neutral",
    )
    controller._xsec_signal = 1
    controller._xsec_ir = 2.4
    controller._xsec_bucket = 1000
    actions = controller.create_actions_proposal()
    assert len(actions) == 1
    xcfg = actions[0].executor_config
    assert xcfg.level_id == "xsec_mom_buy"
    assert xcfg.side == TradeType.BUY
    assert xcfg.triple_barrier_config.stop_loss == D("0.35")
    assert xcfg.triple_barrier_config.take_profit is None
    assert D("520") <= xcfg.amount * xcfg.entry_price <= D("545")

    # 3. XSEC_MOM 48h rebalance: zero-turnover retention when still +1; rotate out when 0/-1; yield to SWING
    xsec_exec = SimpleNamespace(
        id="ex_xsec", is_active=True, is_trading=True, filled_amount_quote=D("540"),
        timestamp=t0, config=SimpleNamespace(level_id="xsec_mom_buy", side=TradeType.BUY),
    )
    controller.executors_info = [xsec_exec]
    provider.time.return_value = t0 + rebal_s  # Next 48h bucket
    controller.processed_data = {"signal": 0, "chop_mr_signal": 0, "chop_funding_signal": 0, "core_trend_signal": 0, "xsec_mom_signal": 1, "regime_dir": 0}
    assert controller.stop_actions_proposal() == []  # Retained with zero turnover!

    controller.processed_data["xsec_mom_signal"] = 0
    stops_rebal = controller.stop_actions_proposal()
    assert len(stops_rebal) == 1 and stops_rebal[0].executor_id == "ex_xsec"

    # Same bucket, but primary SWING signal fires -> XSEC yields immediately
    provider.time.return_value = t0 + 1800
    controller.processed_data = {"signal": -1, "chop_mr_signal": 0, "chop_funding_signal": 0, "core_trend_signal": 0, "xsec_mom_signal": 1, "regime_dir": -1}
    stops_yield = controller.stop_actions_proposal()
    assert len(stops_yield) == 1 and stops_yield[0].executor_id == "ex_xsec"


def test_c9_b3_entry_starts_at_3pct_24h_and_breadth_velocity_scales_swing(policy):
    import numpy as np
    from unittest.mock import MagicMock
    from controllers.market_making.human_swing import (
        HumanSwingSnapshot,
        compute_market_breadth_with_prev,
        human_swing_snapshot,
    )
    from controllers.market_making.mean_reversion import MeanReversionSettings
    from hummingbot.core.data_type.common import TradeType

    # 1. Initial B3 entry stays at 3% TP / 24h time_limit / trailing_stop=None until handoff occurs
    t0 = 1710000000
    provider = MagicMock()
    provider.time.return_value = t0
    provider.ready = True
    connector = provider.get_connector.return_value
    connector.account_positions = {}
    connector.in_flight_orders = {}
    connector.get_leverage.return_value = 10
    connector.get_balance.return_value = D("10000")
    connector.get_available_balance.return_value = D("9000")
    provider.get_price_by_type.side_effect = lambda c, p, kind: {
        PriceType.BestBid: D("99.95"), PriceType.BestAsk: D("100.05"), PriceType.MidPrice: D("100.00"),
    }[kind]
    provider.quantize_order_price.side_effect = lambda c, p, v: v.quantize(D(".01"))
    provider.quantize_order_amount.side_effect = lambda c, p, v: v.quantize(D(".01"), rounding=ROUND_DOWN)
    provider.get_trading_rules.return_value = SimpleNamespace(
        min_order_size=D(".01"), min_notional_size=D("1"), min_order_value=D("0")
    )
    provider._human_swing_open_risk_meta = {}
    cfg = policy.PMMSimpleConfig(
        id="test_c9", trading_pair="XRP-USDT", total_amount_quote="300000", leverage=10,
        signal_mode="human_swing", long_only=False, risk_frac="0.015", swing_tp_pct="0.15",
        cooldown_time=3600, stop_loss_cooldown_time=3600, time_limit=259200, executor_refresh_time=300,
        chop_funding_enabled=True, b3_handoff_same_dir=True, breadth_contract_scale="0.75", breadth_edge_thresh="0.75",
    )
    ctrl = policy.PMMSimpleController(cfg, provider)
    ctrl._snapshot = HumanSwingSnapshot(
        candle_timestamp=t0 - 300, signal=0, stop_pct=D("0.015"),
        trail_trig=D("0.015"), trail_pb=D("0.0056"), atr15=D("0.75"),
        rsi9=D("50.0"), er4h=D("0.20"), eff_risk_frac=D("0.015"),
        regime_dir=0, reason="regime_neutral",
    )
    ctrl._chop_funding_snapshot = SimpleNamespace(
        candle_timestamp=t0 - 300, signal=-1, stop_pct=D("0.030"),
        take_profit_pct=D("0.030"), funding_rate=0.0005, funding_z=2.0,
        risk_frac=D("0.0040"), reason="chop_b3_short",
    )
    ctrl._chop_mr_snapshot = None
    ctrl._core_trend_snapshot = None
    actions = ctrl.create_actions_proposal()
    assert len(actions) == 1
    b3_cfg = actions[0].executor_config
    assert b3_cfg.level_id == "chop_b3_sell"
    assert b3_cfg.triple_barrier_config.take_profit == D("0.030")
    assert b3_cfg.triple_barrier_config.time_limit == 86400
    assert b3_cfg.triple_barrier_config.trailing_stop is None

    # 2. C9 breadth velocity scaling: contracts 0.75x when breadth < 0.75 and falling over 2h; 1.0x when rising or >= 0.75
    base_now = 1_710_000_000.0
    n_5m = 320
    ts_5m = base_now - np.arange(n_5m, 0, -1, dtype=np.float64) * 300.0
    rng_5m = np.random.default_rng(534)
    c_5m = 100.0 + np.cumsum(0.06 + rng_5m.normal(0.0, 0.45, n_5m))
    o_5m = np.concatenate(([c_5m[0] - 0.1], c_5m[:-1]))
    h_5m = np.maximum(o_5m, c_5m) + 0.2
    l_5m = np.minimum(o_5m, c_5m) - 0.2
    l_5m[-1] = min(l_5m[-1], c_5m[-1] - 1.5)  # ensure tested_sup (low <= ema12 * 1.002)
    arr_5m = np.column_stack((ts_5m, o_5m, h_5m, l_5m, c_5m))

    n_15m = 60
    ts_15m = base_now - np.arange(n_15m, 0, -1, dtype=np.float64) * 900.0
    c_15m = np.linspace(100.0, 126.0, n_15m)
    arr_15m = np.column_stack((ts_15m, c_15m - 0.1, c_15m + 0.5, c_15m - 0.5, c_15m))

    n_1h = 120
    ts_1h = base_now - np.arange(n_1h, 0, -1, dtype=np.float64) * 3600.0
    c_1h = np.linspace(95.0, 126.0, n_1h)
    arr_1h = np.column_stack((ts_1h, c_1h - 0.2, c_1h + 0.4, c_1h - 0.4, c_1h))

    n_4h = 120
    ts_4h = base_now - np.arange(n_4h, 0, -1, dtype=np.float64) * 14400.0
    c_4h = np.linspace(90.0, 126.0, n_4h)
    arr_4h = np.column_stack((ts_4h, c_4h - 0.5, c_4h + 1.0, c_4h - 1.0, c_4h))

    peer_feeds = {"BTC-USDT": (arr_1h, arr_4h)}
    cur_b, prev_b = compute_market_breadth_with_prev(peer_feeds, base_now, offset_1h=2)
    assert abs(cur_b[0] - 1.0) < 1e-9 and prev_b is not None

    settings_c9 = MeanReversionSettings(
        signal_mode="human_swing",
        long_only=False,
        risk_frac=D("0.015"),
        max_open_risk_pct=D("0.032"),
        er4h_soft_thresh=D("0.22"),
        er4h_soft_scale=D("0.50"),
        breadth_contract_scale=D("0.75"),
        breadth_edge_thresh=D("0.75"),
    )
    snap_contract = human_swing_snapshot(
        arr_5m, arr_15m, arr_1h, arr_4h, base_now, D("126.8"), settings_c9,
        precomputed_btc_4h=(True, False),
        precomputed_btc_1d_bull=True,
        precomputed_breadth=(0.68, 0.20, 0.01),
        precomputed_prev_breadth=(0.78, 0.10, 0.01),
        precomputed_vr_30d=1.0,
    )
    snap_expand = human_swing_snapshot(
        arr_5m, arr_15m, arr_1h, arr_4h, base_now, D("126.8"), settings_c9,
        precomputed_btc_4h=(True, False),
        precomputed_btc_1d_bull=True,
        precomputed_breadth=(0.68, 0.20, 0.01),
        precomputed_prev_breadth=(0.60, 0.20, 0.01),
        precomputed_vr_30d=1.0,
    )
    assert snap_expand.signal == 1 and snap_contract.signal == 1, (snap_expand.reason, snap_contract.reason)
    assert abs(float(snap_contract.eff_risk_frac) / float(snap_expand.eff_risk_frac) - 0.75) < 1e-6


def test_position_executor_update_barriers_cancels_tp_and_extends_limit(policy):
    cancels = []
    pe = SimpleNamespace(
        config=SimpleNamespace(
            triple_barrier_config=policy.TripleBarrierConfig(
                take_profit=D("0.03"),
                stop_loss=D("0.03"),
                time_limit=86400,
                trailing_stop=None,
            )
        ),
        _take_profit_limit_order=SimpleNamespace(
            order_id="tp_old", is_open=True, is_filled=False,
            order=SimpleNamespace(is_pending_cancel_confirmation=False),
        ),
        cancel_take_profit=lambda: cancels.append("tp_old"),
        _trailing_stop_trigger_pct=None,
        _b3_handed_off=False,
        _time_limit=86400,
    )
    policy.update_barriers(
        pe,
        take_profit=D("0.08"),
        time_limit=172800,
        trailing_stop=policy.TrailingStop(activation_price=D("0.015"), trailing_delta=D("0.012")),
        use_gross_pnl_triggers=True,
    )
    assert cancels == ["tp_old"]
    assert pe.config.triple_barrier_config.take_profit == D("0.08")
    assert pe.config.triple_barrier_config.time_limit == 172800
    assert pe.config.triple_barrier_config.trailing_stop == policy.TrailingStop(
        activation_price=D("0.015"), trailing_delta=D("0.012")
    )
    assert pe.config.triple_barrier_config.use_gross_pnl_triggers is True
    assert pe._b3_handed_off is True


def test_xsec_mom_does_not_yield_when_swing_blocked_by_slots(policy):
    from controllers.market_making.human_swing import HumanSwingSnapshot

    provider = MagicMock()
    rebal_s = 48 * 3600
    t0 = float(1000 * rebal_s + 600)
    provider.time.return_value = t0 + 1800
    provider.ready = True
    connector = provider.get_connector.return_value
    connector.in_flight_orders = {}
    connector.get_leverage.return_value = 10
    connector.get_balance.return_value = D("10000")
    connector.get_available_balance.return_value = D("9000")
    # 3 unprotected positions on other pairs saturate max_positions=3
    connector.account_positions = {
        "DOGE-USDT": SimpleNamespace(trading_pair="DOGE-USDT", amount=D("100"), unrealized_pnl=D("0")),
        "AVAX-USDT": SimpleNamespace(trading_pair="AVAX-USDT", amount=D("-10"), unrealized_pnl=D("0")),
        "ZEC-USDT": SimpleNamespace(trading_pair="ZEC-USDT", amount=D("1"), unrealized_pnl=D("0")),
    }
    provider._human_swing_open_risk_meta = {}
    provider._human_swing_regime_cache = {}

    config = policy.PMMSimpleConfig(
        id="test_xsec_guard", trading_pair="SUI-USDT", total_amount_quote="300000", leverage=10,
        signal_mode="human_swing", long_only=False, risk_frac="0.015", swing_tp_pct="0.15",
        max_positions=3, recycle_tp1_slots=True, max_total_swing_positions=6,
        enable_xsec_mom=True, xsec_top_k=2, xsec_rebal_hours=48,
    )
    controller = policy.PMMSimpleController(config, provider)
    controller._snapshot = HumanSwingSnapshot(
        candle_timestamp=t0 + 1500, signal=1, stop_pct=D("0.015"),
        trail_trig=D("0.015"), trail_pb=D("0.0056"), atr15=D("0.01"),
        rsi9=D("45.0"), er4h=D("0.30"), eff_risk_frac=D("0.015"),
        regime_dir=1, reason="entry_candidate",
    )
    xsec_exec = SimpleNamespace(
        id="ex_xsec_sui", is_active=True, is_trading=True, filled_amount_quote=D("400"),
        timestamp=t0, config=SimpleNamespace(level_id="xsec_mom_buy", side=TradeType.BUY),
    )
    controller.executors_info = [xsec_exec]
    controller.processed_data = {
        "signal": 1, "chop_mr_signal": 0, "chop_funding_signal": 0,
        "core_trend_signal": 0, "xsec_mom_signal": 1, "regime_dir": 1,
    }

    # Blocked by 3 open unprotected positions -> must NOT churn XSEC_MOM
    assert controller.stop_actions_proposal() == []

    # Free one slot (only 2 open positions < max_positions=3) -> now SWING can enter and XSEC yields
    del connector.account_positions["ZEC-USDT"]
    stops = controller.stop_actions_proposal()
    assert len(stops) == 1 and stops[0].executor_id == "ex_xsec_sui"


def test_equity_curve_state_refreshes_periodically_in_update_processed_data(policy, tmp_path):
    import json
    import numpy as np
    from unittest.mock import patch
    from controllers.market_making import human_swing as hs_mod
    from controllers.market_making.human_swing import HumanSwingSnapshot

    eq_file = tmp_path / "equity_curve_state.json"
    t0 = 1797785400.0
    provider = MagicMock()
    provider.ready = True
    provider.time.return_value = t0
    provider.get_price_by_type.return_value = D("100.0")
    provider._human_swing_equity_refresh_ts = None
    provider._human_swing_equity_state = None
    connector = provider.get_connector.return_value
    connector.get_balance.return_value = D("450.25")
    connector.account_positions = {
        "BTC-USDT": SimpleNamespace(trading_pair="BTC-USDT", amount=D("0.01"), unrealized_pnl=D("-2.25")),
    }

    config = policy.PMMSimpleConfig(
        id="test_eq_refresh", trading_pair="BTC-USDT", total_amount_quote="300000", leverage=10,
        signal_mode="human_swing", equity_state_file=str(eq_file),
        chop_mr_enabled=False, chop_funding_enabled=False,
        enable_core_trend=False, enable_xsec_mom=False,
    )
    controller = policy.PMMSimpleController(config, provider)
    dummy_candles = np.zeros((2, 5), dtype=np.float64)
    neutral_snap = HumanSwingSnapshot(
        candle_timestamp=t0 - 300, signal=0, stop_pct=D("0.015"),
        trail_trig=D("0.015"), trail_pb=D("0.0056"), atr15=D("1.0"),
        rsi9=D("50.0"), er4h=D("0.15"), eff_risk_frac=D("0.015"),
        regime_dir=0, reason="regime_neutral",
    )

    with patch.object(controller, "_get_candle_source", return_value=dummy_candles), \
         patch.object(controller, "_get_shared_human_swing_regime", return_value=(None, None)), \
         patch.object(hs_mod, "human_swing_snapshot", return_value=neutral_snap):
        import asyncio
        asyncio.run(controller.update_processed_data())

    assert eq_file.exists()
    saved = json.loads(eq_file.read_text(encoding="utf-8"))
    assert saved["peak_equity"] == 448.0
    assert saved["last_day"] in saved["daily_close"]
    assert saved["daily_close"][saved["last_day"]] == 448.0


def test_c10_soft_mult_floor_and_mr_net_edge_and_xsec_guards(policy):
    import numpy as np
    from controllers.market_making.human_swing import (
        ChopMRSnapshot,
        chop_mr_snapshot,
        compute_xsec_ir72_targets,
        human_swing_snapshot,
    )

    # 1. Verify all 11 live YAML configs load C11-ONEWAY (F1_Core4) parameters cleanly
    for yml_path in sorted((ROOT / "conf/controllers").glob("conf_okx_pmm_*.yml")):
        data = yaml.safe_load(yml_path.read_text())
        cfg = policy.PMMSimpleConfig(**data)
        assert cfg.enable_xsec_mom is False
        assert cfg.soft_mult_floor == D("0.30")
        assert cfg.mr_min_net_edge_bps == D("30.0")
        assert cfg.mr_est_friction_bps == D("9.0")
        assert cfg.xsec_min_hold_hours == 48
        assert cfg.xsec_funding_tilt == D("0.15")
        assert cfg.stop_loss_cooldown_time == 43200
        assert cfg.max_nominal_equity_mult == D("1.5")
        assert cfg.swing_crowd_fr_thresh == D("0.0001")
        assert cfg.swing_crowd_fr_scale == D("0.5")
        assert cfg.long_require_er_min == D("0.25")

    # 2. Verify XSEC per-side leg cap blocks 3L/0S imbalance
    provider = MagicMock()
    provider.ready = True
    t0 = 1800000000.0
    provider.time.return_value = t0
    provider._human_swing_open_risk_meta = {
        "LINK-USDT": {"mode": "XSEC_MOM", "side": 1, "entry_price": 8.0, "stop_loss": 5.2},
        "SUI-USDT": {"mode": "XSEC_MOM", "side": 1, "entry_price": 0.6, "stop_loss": 0.39},
    }
    connector = provider.get_connector.return_value
    connector.account_positions = {
        "LINK-USDT": SimpleNamespace(trading_pair="LINK-USDT", amount=D("1"), unrealized_pnl=D("0")),
        "SUI-USDT": SimpleNamespace(trading_pair="SUI-USDT", amount=D("10"), unrealized_pnl=D("0")),
    }
    connector.in_flight_orders = {}
    connector.get_leverage.return_value = 10
    cfg_xsec = policy.PMMSimpleConfig(
        id="test_xsec_side_cap", trading_pair="ETH-USDT", total_amount_quote="300000", leverage=10,
        signal_mode="human_swing", long_only=False, enable_xsec_mom=True, xsec_top_k=2,
        xsec_rebal_hours=48, xsec_min_hold_hours=48,
    )
    ctrl_x = policy.PMMSimpleController(cfg_xsec, provider)
    ctrl_x._xsec_signal = 1  # wants a 3rd LONG while only 2 total legs exist (0 SHORT)
    ctrl_x._xsec_bucket = int(t0 // (48 * 3600))
    assert ctrl_x.create_actions_proposal() == []
    assert ctrl_x.processed_data["reason"] == "max_xsec_mom_side_positions"

    # 3. Verify xsec_min_hold_hours prevents premature rebalance exit before 48h
    ex_young = SimpleNamespace(
        id="ex_xsec_young", is_active=True, is_trading=True, filled_amount_quote=D("100"),
        timestamp=t0 - 12 * 3600, config=SimpleNamespace(level_id="xsec_mom_buy", side=TradeType.BUY),
    )
    ctrl_x.executors_info = [ex_young]
    ctrl_x.processed_data = {
        "signal": 0, "chop_mr_signal": 0, "chop_funding_signal": 0,
        "core_trend_signal": 0, "xsec_mom_signal": 0, "regime_dir": 0,
    }
    assert ctrl_x.stop_actions_proposal() == []

    # After 49h, rebalance exit is allowed
    ex_old = SimpleNamespace(
        id="ex_xsec_old", is_active=True, is_trading=True, filled_amount_quote=D("100"),
        timestamp=t0 - 49 * 3600, config=SimpleNamespace(level_id="xsec_mom_buy", side=TradeType.BUY),
    )
    ctrl_x.executors_info = [ex_old]
    stops = ctrl_x.stop_actions_proposal()
    assert len(stops) == 1 and stops[0].executor_id == "ex_xsec_old"

    # 4. Verify xsec_funding_tilt biases IR72 scores away from high positive funding longs
    n4 = 25
    now4 = 1800000000.0
    ts4 = np.array([now4 - (n4 - idx) * 14400.0 for idx in range(n4)], dtype=np.float64)

    def _mk4(drift):
        c = 100.0 * (1.0 + drift * np.arange(n4) + 0.002 * np.sin(np.arange(n4)))
        return np.column_stack([ts4, c, c * 1.005, c * 0.995, c])

    peers = {
        "A-USDT": _mk4(0.010),
        "B-USDT": _mk4(0.009),
        "C-USDT": _mk4(-0.009),
        "D-USDT": _mk4(-0.010),
    }
    _, s_raw = compute_xsec_ir72_targets(peers, now4, top_k=1)
    _, s_tilted = compute_xsec_ir72_targets(
        peers, now4, top_k=1,
        funding_rates={"A-USDT": 0.0005, "B-USDT": -0.0001, "C-USDT": 0.0, "D-USDT": 0.0},
        funding_tilt=0.15,
    )
    assert s_tilted["A-USDT"] < s_raw["A-USDT"]
    assert s_tilted["B-USDT"] > s_raw["B-USDT"]

    # 5. Verify soft_mult_floor clamps stacked soft multipliers (EU * VR * BV * ER * macro)
    n5 = 320
    now_sw = 1797843600.0  # 2026-12-21 09:00 UTC (inside EU dead-zone 08-13 UTC)
    ts5 = np.array([now_sw - (n5 - idx) * 300.0 for idx in range(n5)], dtype=np.float64)
    # Mild uptrend then slight pullback so raw_long triggers with low ER
    closes5 = np.full(n5, 100.0, dtype=np.float64)
    for k in range(n5):
        closes5[k] = 95.0 + 0.02 * k + 0.15 * np.sin(k * 0.4)
    c5_arr = np.column_stack([ts5, closes5 - 0.05, closes5 + 0.25, closes5 - 0.25, closes5])
    # Just test floor helper directly via MeanReversionSettings + chop_mr_snapshot low-edge filter
    cfg_mr = policy.PMMSimpleConfig(
        id="test_mr_edge", trading_pair="BTC-USDT", total_amount_quote="300000", leverage=10,
        signal_mode="human_swing", long_only=False,
        chop_mr_enabled=True, chop_mr_long_z=D("1.8"),
        mr_min_net_edge_bps=D("30.0"), mr_est_friction_bps=D("9.0"),
        soft_mult_floor=D("0.30"),
    )
    # Construct flat chop candles with std/mean >= 0.001, c_last > ema288, z <= -1.8, yet dist to mean (~25 bps) < 39 bps
    c_mr = np.full(n5, 98.80, dtype=np.float64)
    c_mr[-96:] = 100.00 + 0.14 * np.sin(np.arange(96) * 0.5)
    c_mr[-1] = 99.72  # ~28 bps below mean (~100.00), z < -2.5, net_edge ~19 bps < 30 bps, > ema288 (~99.38)
    arr5_mr = np.column_stack([ts5, c_mr + 0.02, c_mr + 0.08, c_mr - 0.08, c_mr])
    ts15_mr = np.array([now_sw - (40 - idx) * 900.0 for idx in range(40)], dtype=np.float64)
    arr15_mr = np.column_stack([ts15_mr, np.full(40, 100.0), np.full(40, 100.3), np.full(40, 99.7), np.full(40, 100.0)])
    ts4_mr = np.array([now_sw - (60 - idx) * 14400.0 for idx in range(60)], dtype=np.float64)
    arr4_mr = np.column_stack([ts4_mr, np.full(60, 100.0), np.full(60, 100.5), np.full(60, 99.5), np.full(60, 100.0)])
    snap_mr = chop_mr_snapshot(arr5_mr, arr15_mr, arr4_mr, now_sw, D("99.72"), cfg_mr, regime_dir=0, precomputed_btc_state=(False, False, 0.05))
    assert snap_mr.signal == 0
    assert snap_mr.reason == "chop_mr_low_net_edge"


def test_c11_f1_core4_anti_luck_rules(policy):
    import numpy as np
    from unittest.mock import patch
    from controllers.market_making import human_swing as hs_mod
    from controllers.market_making.human_swing import human_swing_notional, human_swing_snapshot

    # 1. human_swing_notional caps SWING notional at max_nominal_equity_mult * equity
    # On 10,000 equity, 1.5% risk at 0.8% stop = 18,750 raw notional -> capped to 15,000 (1.5x)
    assert human_swing_notional(
        cap=D("300000"), equity=D("10000"), leverage=10, eff_risk_frac=D("0.015"),
        stop_pct=D("0.008"), margin_ratio=D("0.20"), max_margin_cap=None,
        max_nominal_equity_mult=D("1.5"),
    ) == D("15000")
    # Smaller risk-sized order (1.5% at 1.5% stop = 10,000) is untouched
    assert human_swing_notional(
        cap=D("300000"), equity=D("10000"), leverage=10, eff_risk_frac=D("0.015"),
        stop_pct=D("0.015"), margin_ratio=D("0.20"), max_margin_cap=None,
        max_nominal_equity_mult=D("1.5"),
    ) == D("10000")
    # Disabled (None) leaves raw 18,750 untouched
    assert human_swing_notional(
        cap=D("300000"), equity=D("10000"), leverage=10, eff_risk_frac=D("0.015"),
        stop_pct=D("0.008"), margin_ratio=D("0.20"), max_margin_cap=None,
        max_nominal_equity_mult=None,
    ) == D("18750")

    # Helper synthetic candle arrays for human_swing_snapshot rule tests
    now = 1797843600.0  # 2026-12-21 09:00 UTC (inside EU dead-zone 08-13 UTC)
    def _mk_ohlcv(n, step, closes, spread=0.002):
        ts = np.array([now - (n - idx) * step for idx in range(n)], dtype=np.float64)
        o = closes.copy()
        h = closes * (1.0 + spread)
        l = closes * (1.0 - spread)
        return np.column_stack([ts, o, h, l, closes])

    n5 = 300
    c5_arr = _mk_ohlcv(n5, 300.0, np.linspace(95.0, 105.0, n5), spread=0.003)
    c15_arr = _mk_ohlcv(30, 900.0, np.linspace(98.0, 105.0, 30), spread=0.004)
    c1h_arr = _mk_ohlcv(30, 3600.0, np.linspace(98.0, 105.0, 30), spread=0.005)
    c4h_arr = _mk_ohlcv(60, 14400.0, np.linspace(90.0, 105.0, 60), spread=0.005)

    # 2. Crowded funding penalty halves eff_risk_frac OUTSIDE soft_mult_floor
    cfg_c11 = policy.PMMSimpleConfig(
        id="test_c11_fr", trading_pair="SOL-USDT", total_amount_quote="300000", leverage=10,
        signal_mode="human_swing", long_only=False, risk_frac=D("0.015"),
        soft_mult_floor=D("0.30"), eu_session_scale=D("0.50"), vr_low_thresh=D("0.80"), vr_low_scale=D("0.50"),
        counter_macro_long_scale=D("0.50"), er4h_soft_thresh=D("0.22"), er4h_soft_scale=D("0.50"),
        swing_crowd_fr_thresh=D("0.0001"), swing_crowd_fr_scale=D("0.5"),
        long_require_er_min=D("0.25"), min_regime_age_hours=D("0"),
        max_nominal_equity_mult=D("1.5"), stop_loss_cooldown_time=43200,
    )
    # Patch raw_long setup check by mocking _wilder_rsi_last_arr -> 40.0 and checking c5 last bar pullback
    c5_pull = c5_arr.copy()
    c5_pull[-1, 1] = 104.7  # open
    c5_pull[-1, 3] = 103.5  # low dips below ema12/ema36
    c5_pull[-1, 4] = 105.2  # close > open and > ema12
    c5_pull[-1, 2] = 105.4  # high
    with patch.object(hs_mod, "_wilder_rsi_last_arr", return_value=40.0), \
         patch.object(hs_mod, "_four_hour_structure_arr", return_value=(True, False, 1.0, 0.30)):
        snap_none = human_swing_snapshot(
            c5_pull, c15_arr, c1h_arr, c4h_arr, now, D("105.2"), cfg_c11,
            precomputed_btc_4h=(True, False), precomputed_btc_1d_bull=False,
            precomputed_breadth=(0.80, 0.10, 0.02), precomputed_vr_30d=0.50,
            funding_rate=None,
        )
        snap_recv = human_swing_snapshot(
            c5_pull, c15_arr, c1h_arr, c4h_arr, now, D("105.2"), cfg_c11,
            precomputed_btc_4h=(True, False), precomputed_btc_1d_bull=False,
            precomputed_breadth=(0.80, 0.10, 0.02), precomputed_vr_30d=0.50,
            funding_rate=-0.0002,
        )
        snap_crowd = human_swing_snapshot(
            c5_pull, c15_arr, c1h_arr, c4h_arr, now, D("105.2"), cfg_c11,
            precomputed_btc_4h=(True, False), precomputed_btc_1d_bull=False,
            precomputed_breadth=(0.80, 0.10, 0.02), precomputed_vr_30d=0.50,
            funding_rate=0.00015,
        )
    assert snap_none.signal == 1 and snap_none.mode == "SWING"
    # macro(0.5)*eu(0.5)*vr(0.5)=0.125 clamped by soft_mult_floor(0.30) -> 0.015*0.30 = 0.0045
    assert snap_none.eff_risk_frac == D("0.004500")
    # Receiving funding (-0.0002) is NOT penalized
    assert snap_recv.eff_risk_frac == D("0.004500")
    # Paying crowded funding (+0.00015 >= 0.0001) halves OUTSIDE soft_mult_floor -> 0.0045 * 0.5 = 0.00225
    assert snap_crowd.eff_risk_frac == D("0.002250")

    # 3. long_require_er_min blocks SWING LONG when er4h < 0.25, does NOT block SWING SHORT
    with patch.object(hs_mod, "_wilder_rsi_last_arr", return_value=40.0), \
         patch.object(hs_mod, "_four_hour_structure_arr", return_value=(True, False, 1.0, 0.20)):
        snap_low_er_long = human_swing_snapshot(
            c5_pull, c15_arr, c1h_arr, c4h_arr, now, D("105.2"), cfg_c11,
            precomputed_btc_4h=(True, False), precomputed_btc_1d_bull=True,
            precomputed_breadth=(0.80, 0.10, 0.02), precomputed_vr_30d=1.0,
        )
    assert snap_low_er_long.signal == 0
    assert snap_low_er_long.reason == "long_low_er4h_blocked"

    c5_dn = _mk_ohlcv(n5, 300.0, np.linspace(105.0, 95.0, n5), spread=0.003)
    c5_dn[-1, 1] = 95.3  # open
    c5_dn[-1, 2] = 96.5  # high pokes above ema12/ema36
    c5_dn[-1, 4] = 94.8  # close < open and < ema12
    c5_dn[-1, 3] = 94.6  # low
    with patch.object(hs_mod, "_wilder_rsi_last_arr", return_value=60.0), \
         patch.object(hs_mod, "_four_hour_structure_arr", return_value=(False, True, -1.0, 0.20)):
        snap_low_er_short = human_swing_snapshot(
            c5_dn, c15_arr, c1h_arr, c4h_arr, now, D("94.8"), cfg_c11,
            precomputed_btc_4h=(False, True), precomputed_btc_1d_bull=False,
            precomputed_breadth=(0.10, 0.80, -0.02), precomputed_vr_30d=1.0,
        )
    assert snap_low_er_short.signal == -1
    assert snap_low_er_short.mode == "SWING"

    # 4. _can_enter() applies 43200s cooldown ONLY to true initial SWING stop-losses
    def _check_cooldown(level_id, close_type, custom_info=None, net_pnl_quote="0", elapsed=10000):
        prov = MagicMock()
        prov.ready = True
        prov.time.return_value = now
        conn = prov.get_connector.return_value
        conn.account_positions = {}
        conn.get_leverage.return_value = 10
        cfg = policy.PMMSimpleConfig(
            id="test_cd", trading_pair="SOL-USDT", total_amount_quote="300000", leverage=10,
            signal_mode="human_swing", long_only=False, cooldown_time=3600, stop_loss_cooldown_time=43200,
            time_limit=259200, executor_refresh_time=300,
        )
        ctrl = policy.PMMSimpleController(cfg, prov)
        ctrl._last_entry_candle = -1.0
        ex = SimpleNamespace(
            is_done=True,
            close_timestamp=now - elapsed,
            filled_amount_quote=D("1000"),
            close_type=close_type,
            net_pnl_quote=D(net_pnl_quote),
            custom_info=custom_info or {},
            config=SimpleNamespace(level_id=level_id),
        )
        ctrl.executors_info = [ex]
        allowed = ctrl._can_enter()
        return allowed, ctrl._cooldown_until - ex.close_timestamp

    # True initial SWING stop-loss -> 43200s cooldown
    allowed, cd = _check_cooldown("human_swing_buy", policy.CloseType.STOP_LOSS, {"tp1_done": False, "effective_sl_floor_pct": D("-0.015")}, "-15")
    assert (allowed, cd) == (False, 43200)
    # TP1-protected BE stop -> 3600s cooldown
    allowed, cd = _check_cooldown("human_swing_buy", policy.CloseType.STOP_LOSS, {"tp1_done": True, "effective_sl_floor_pct": D("0.005")}, "8")
    assert (allowed, cd) == (True, 3600)
    # Positive net PnL stop (even without custom_info flags) -> 3600s cooldown
    allowed, cd = _check_cooldown("human_swing_buy", policy.CloseType.STOP_LOSS, {}, "5")
    assert (allowed, cd) == (True, 3600)
    # Non-negative SL floor (BE stop) -> 3600s cooldown
    allowed, cd = _check_cooldown("human_swing_buy", policy.CloseType.STOP_LOSS, {"tp1_done": False, "effective_sl_floor_pct": D("0.001")}, "-0.5")
    assert (allowed, cd) == (True, 3600)
    # CHOP_MR SL=7200s, normal=3600s
    _, cd = _check_cooldown("chop_mr_buy", policy.CloseType.STOP_LOSS, {}, "-10", elapsed=100)
    assert cd == 7200
    _, cd = _check_cooldown("chop_mr_buy", policy.CloseType.TAKE_PROFIT, {}, "10", elapsed=100)
    assert cd == 3600
    # CHOP_B3 (chop_funding) SL=21600s, normal=10800s
    _, cd = _check_cooldown("chop_funding_sell", policy.CloseType.STOP_LOSS, {}, "-10", elapsed=100)
    assert cd == 21600
    _, cd = _check_cooldown("chop_funding_sell", policy.CloseType.TAKE_PROFIT, {}, "10", elapsed=100)
    assert cd == 10800
    # CORE_TREND = 14400s
    _, cd = _check_cooldown("core_trend_buy", policy.CloseType.STOP_LOSS, {}, "-10", elapsed=100)
    assert cd == 14400
    # XSEC_MOM SL=3600s, normal=10s
    _, cd = _check_cooldown("xsec_mom_buy", policy.CloseType.STOP_LOSS, {}, "-10", elapsed=100)
    assert cd == 3600
    _, cd = _check_cooldown("xsec_mom_buy", policy.CloseType.EARLY_STOP, {}, "1", elapsed=100)
    assert cd == 10







