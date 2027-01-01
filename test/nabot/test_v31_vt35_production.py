"""Comprehensive unit & parity tests for V3.1_VT35_Fixed production upgrade."""

from __future__ import annotations

import sys
import time
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from nabot.cli.main import app as cli_app
from nabot.config.settings import PortfolioV31Config, load_bot_config
from nabot.execution.models import PositionSpec, TrailingStop, TripleBarrierConfig
from nabot.execution.virtual_router import V31PortfolioRouter, VirtualPositionManager
from nabot.market.store import MarketDataStore
from nabot.market.wide_feed import Wide1HDataFeed
from nabot.okx import constants as C
from nabot.okx.client import OKXPerpClient
from nabot.runtime.alerts import AlertDispatcher
from nabot.strategy.v31_overlays import (
    CORE_11_PAIRS,
    DeltaNeutralCarryEngine,
    EwmaVolTargetController,
    TsmomLongOnlyEngine,
    Xsec4TrancheEngine,
)
from nabot.types import BookTicker, CloseType, ExchangePosition, OrderState, OrderType, PositionSide, TradeType, TradingRule

ROOT = Path(__file__).resolve().parents[2]


def _make_client(pairs=("BTC-USDT", "ETH-USDT"), acct_lv=3) -> OKXPerpClient:
    c = OKXPerpClient(api_key="ak", secret_key="sk", passphrase="pp", trading_pairs=list(pairs))
    c._account_level = acct_lv
    c._total_eq_usd = Decimal("10000")
    c._account_balances["USDT"] = Decimal("10000")
    c._account_available_balances["USDT"] = Decimal("10000")
    c._ready_flags.update({"trading_rules": True, "balances": True, "positions": True})
    for p in pairs:
        ct = Decimal("0.01") if p == "BTC-USDT" else Decimal("0.1")
        c._contract_sizes[p] = ct
        c._leverage_by_pair[p] = 3
        c.trading_rules[p] = TradingRule(
            trading_pair=p,
            inst_id=f"{p}-SWAP",
            contract_size=ct,
            min_order_size=ct,
            min_price_increment=Decimal("0.1"),
            min_base_amount_increment=ct,
            min_notional_size=Decimal("5"),
        )
        c.spot_trading_rules[p] = TradingRule(
            trading_pair=p,
            inst_id=p,
            contract_size=Decimal("1"),
            min_order_size=Decimal("0.0001"),
            min_price_increment=Decimal("0.1"),
            min_base_amount_increment=Decimal("0.0001"),
            min_notional_size=Decimal("1"),
        )
    return c


def _synthetic_panel(n_bars: int = 800, coins=None) -> dict:
    if coins is None:
        coins = list(CORE_11_PAIRS) + ["AAVE-USDT", "UNI-USDT", "BCH-USDT", "BNB-USDT"]
    rng = np.random.default_rng(42)
    idx = pd.date_range("2026-01-01", periods=n_bars, freq="1h", tz="UTC")
    closes, highs, lows, qvols, prems, frs = {}, {}, {}, {}, {}, {}
    for i, p in enumerate(coins):
        drift = 0.0004 * (1 if i % 2 == 0 else -0.5)
        rets = rng.normal(drift, 0.01, size=n_bars)
        px = 100.0 * (i + 1) * np.exp(np.cumsum(rets))
        closes[p] = px
        highs[p] = px * (1.0 + np.abs(rng.normal(0.004, 0.002, size=n_bars)))
        lows[p] = px * (1.0 - np.abs(rng.normal(0.004, 0.002, size=n_bars)))
        qvols[p] = 1e7 * (len(coins) - i + 1) * rng.uniform(0.8, 1.2, size=n_bars)
        prems[p] = rng.normal(0.0002, 0.0005, size=n_bars)
        frs[p] = np.full(n_bars, 0.00025 if i == 1 else 0.00002)
    close_df = pd.DataFrame(closes, index=idx)
    return {
        "index": idx,
        "close": close_df,
        "high": pd.DataFrame(highs, index=idx),
        "low": pd.DataFrame(lows, index=idx),
        "ret": close_df.pct_change(fill_method=None).fillna(0.0),
        "qvol": pd.DataFrame(qvols, index=idx),
        "prem": pd.DataFrame(prems, index=idx),
        "fund_rate": pd.DataFrame(frs, index=idx),
    }


def test_production_config_v31_vt35_fixed():
    cfg = load_bot_config("conf_okx_multi.yml")
    assert cfg.portfolio_v31 is not None
    v = cfg.portfolio_v31
    assert v.enabled is True
    assert v.version == "V10_110u_NoCarry30x_SubAcct"
    assert v.virtual_books is True
    assert v.core_weight == 1.00
    assert v.xsec_4tr_weight == 0.35
    assert v.xsec_struct_weight == 0.35
    assert v.xsec_perp_carry_weight == 0.25
    assert v.xsec_crowd_weight == 0.35
    assert v.total_xsec_weight == 1.30
    assert v.carry_weight == 0.00
    assert v.carry_enabled is False
    assert v.tsmom_lo_weight == 0.00
    assert v.vol_target_mode == "downside_ewma"
    assert v.vol_rebal_hours == 4
    assert v.target_vol == 0.32
    assert v.max_vol_scale == 1.00
    assert v.max_gross_lev == 3.0
    assert v.xsec_buffer_mult == 2.2
    assert v.xsec_tranche_phases == [0, 6, 12, 18]
    assert v.xsec_blend_mode == "blend"
    assert v.xsec_factor_weights == {
        "mom_120": 1.0,
        "fund_72": 0.5,
        "fund_24": 0.5,
        "basis_24": 0.5,
        "neg_max14d": 0.5,
        "low_idiovol": 0.5,
        "adr_act": 0.5,
    }
    assert v.onchain_enabled is True
    assert v.onchain_cex_veto_enabled is True
    assert v.onchain_refresh_hours == 6
    assert v.crowd_enabled is True
    assert v.crowd_refresh_hours == 1
    assert v.overlay_leverage == 5
    assert len(v.wide_universe) == 34
    assert len(cfg.all_swap_pairs) == 34
    for p in cfg.pairs:
        assert p.chop_mr_margin_ratio == Decimal("0.08")
        assert p.chop_mr_allow_short is True
        assert p.core_yield_to_swing is True  # backward-compat preserved
        assert p.core_trend_risk_pct == Decimal("0.008")
        assert p.core_trend_max_pos == 4
        assert p.chop_mr_same_dir_handoff is True
        assert p.chop_mr_confirmed_regime_exit is True
        assert p.chop_b3_confirmed_regime_exit is True


def test_cli_validate_shows_v31():
    runner = CliRunner()
    res = runner.invoke(cli_app, ["validate", "--config", "conf_okx_multi.yml"])
    assert res.exit_code == 0, res.output
    assert "V10_110u_NoCarry30x_SubAcct" in res.output
    assert "xsec_total=1.30" in res.output
    assert "vt_mode=downside_ewma" in res.output
    assert "target_vol=0.32" in res.output
    assert "max_vol_scale=1.0" in res.output
    assert "max_gross_lev=3.0x" in res.output


@pytest.mark.asyncio
async def test_carry_auto_guard_by_acct_lv():
    cfg = PortfolioV31Config(enabled=True, carry_enabled=True)
    md = MarketDataStore(_make_client(), [])

    # acctLv=3 -> Carry enabled
    c3 = _make_client(acct_lv=3)
    c3.get_account_level = AsyncMock(return_value=3)
    c3.load_spot_trading_rules = AsyncMock(return_value=c3.spot_trading_rules)
    r3 = V31PortfolioRouter(cfg, c3, md, Wide1HDataFeed(c3, cfg.wide_universe))
    assert await r3.initialize_account_mode() is True
    assert r3.carry_active is True

    # acctLv=2 -> Carry auto-disabled + warning alert emitted
    c2 = _make_client(acct_lv=2)
    c2.get_account_level = AsyncMock(return_value=2)
    alerter = MagicMock(spec=AlertDispatcher)
    r2 = V31PortfolioRouter(cfg, c2, md, Wide1HDataFeed(c2, cfg.wide_universe), alerts=alerter)
    assert await r2.initialize_account_mode() is False
    assert r2.carry_active is False
    alerter.notify.assert_called_once()
    assert alerter.notify.call_args.args[0] == "WARNING"


@pytest.mark.asyncio
async def test_place_spot_order_uses_no_swap_and_tgt_ccy_base():
    c = _make_client()
    captured = {}

    async def fake_rest(method, endpoint, *, params=None, data=None, auth_required=False, retries=None):
        captured["method"] = method
        captured["endpoint"] = endpoint
        captured["data"] = data
        return {"code": "0", "data": [{"sCode": "0", "ordId": "12345"}]}

    c.rest_request = fake_rest
    ord_ = await c.place_spot_order(
        trading_pair="BTC-USDT",
        side=TradeType.BUY,
        order_type=OrderType.MARKET,
        amount=Decimal("0.0123"),
        td_mode="cash",
    )
    assert captured["endpoint"] == C.EP_PLACE_ORDER
    assert captured["data"]["instId"] == "BTC-USDT"
    assert "-SWAP" not in captured["data"]["instId"]
    assert captured["data"]["tdMode"] == "cash"
    assert captured["data"]["tgtCcy"] == "base_ccy"
    assert ord_.client_order_id in c._spot_order_ids

    # Ensure spot fill does NOT multiply by SWAP ctVal (0.01)
    c._process_order_message(
        {
            "clOrdId": ord_.client_order_id,
            "ordId": "12345",
            "state": "filled",
            "fillSz": "0.0123",
            "fillPx": "100000",
            "fillFee": "-0.00001",
            "tradeId": "spot-tr-1",
            "uTime": str(int(time.time() * 1000)),
        }
    )
    assert ord_.executed_amount_base == Decimal("0.0123")


def test_overlay_engines_and_state_roundtrip():
    panel = _synthetic_panel(800)

    xsec = Xsec4TrancheEngine(max_univ=15, top_k=3, rebal_hours=24, phases=(0, 6, 12, 18))
    w_x = xsec.update(panel)
    assert len(w_x) > 0
    # 4 staggered tranches net opposing positions naturally, so combined gross is <= 1.0
    assert 0.5 <= sum(abs(v) for v in w_x.values()) <= 1.05
    xsec2 = Xsec4TrancheEngine(max_univ=15, top_k=3, rebal_hours=24, phases=(0, 6, 12, 18))
    xsec2.import_state(xsec.export_state())
    assert xsec2.current_weights == w_x

    tsm = TsmomLongOnlyEngine(allowed_pairs=CORE_11_PAIRS, target_vol=0.22, max_gross_lev=1.5)
    w_t = tsm.update(panel)
    assert all(v >= 0.0 for v in w_t.values())
    assert sum(w_t.values()) <= 1.501
    tsm2 = TsmomLongOnlyEngine(allowed_pairs=CORE_11_PAIRS)
    tsm2.import_state(tsm.export_state())
    assert tsm2.current_weights == w_t

    carry = DeltaNeutralCarryEngine(max_univ=15, max_pairs=3, enter_fr=0.00015, exit_fr=0.00003)
    sw, pw = carry.update(panel)
    assert "ETH-USDT" in sw and "ETH-USDT" in pw
    assert abs(sw["ETH-USDT"] + pw["ETH-USDT"]) < 1e-12
    carry2 = DeltaNeutralCarryEngine(max_univ=15, max_pairs=3)
    carry2.import_state(carry.export_state())
    assert carry2.current_weights() == (sw, pw)


def test_ewma_vol_target_warmup_clamp_and_hard_cap():
    vt = EwmaVolTargetController(target_vol=0.35, halflife_days=20.0, min_scale=0.45, max_scale=1.35, max_gross_lev=3.0)
    # Warmup: scale=1.0, still enforces 3.0x hard gross cap!
    assert vt.compute_scale(2.0) == 1.0
    assert abs(vt.compute_scale(4.0) - 0.75) < 1e-9

    # Feed 120 hours of high-vol equity swings -> scale drops to min_scale (0.45)
    eq = 10000.0
    t0 = 1_750_000_000
    for h in range(120):
        eq *= 1.02 if h % 2 == 0 else 0.98
        vt.record_hourly_equity(t0 + h * 3600, eq)
    s_high = vt.compute_scale(1.0)
    assert abs(s_high - 0.45) < 1e-6

    # State roundtrip
    vt2 = EwmaVolTargetController(target_vol=0.35, max_gross_lev=3.0)
    vt2.import_state(vt.export_state())
    assert abs(vt2.compute_scale(1.0) - s_high) < 1e-9


@pytest.mark.asyncio
async def test_virtual_books_coexistence_and_spot_isolation():
    c = _make_client(("BTC-USDT", "ETH-USDT"), acct_lv=3)
    # User holds 5.0 pre-existing ETH spot that Nabot MUST NEVER sell!
    c._account_balances["ETH"] = Decimal("5.0")
    c._account_available_balances["ETH"] = Decimal("5.0")
    md = MarketDataStore(c, [])
    md.tickers["BTC-USDT"] = BookTicker("BTC-USDT", Decimal("99990"), Decimal("100010"), last_price=Decimal("100000"))
    md.tickers["ETH-USDT"] = BookTicker("ETH-USDT", Decimal("2999"), Decimal("3001"), last_price=Decimal("3000"))

    cfg = PortfolioV31Config(enabled=True, wide_universe=["BTC-USDT", "ETH-USDT"], min_rebal_notional_usd=10.0)
    router = V31PortfolioRouter(cfg, c, md, Wide1HDataFeed(c, cfg.wide_universe))
    router.carry_active = True

    # 3 virtual books coexist simultaneously on BTC-USDT!
    tb = TripleBarrierConfig(stop_loss=Decimal("0.05"), take_profit=Decimal("0.20"))
    vpm = router.virtual_pm
    vpm.open_position(PositionSpec("ctrl_btc", "BTC-USDT", TradeType.BUY, Decimal("0.05"), Decimal("100000"), 5, tb, mode="SWING"))
    vpm.open_position(PositionSpec("ctrl_btc", "BTC-USDT", TradeType.BUY, Decimal("0.03"), Decimal("100000"), 3, tb, mode="CORE_TREND"))
    vpm.open_position(PositionSpec("ctrl_btc", "BTC-USDT", TradeType.SELL, Decimal("0.02"), Decimal("100000"), 3, tb, mode="CHOP_MR"))
    now = time.time()
    vpm.on_tick(now)
    # Net BTC target = +0.05 + 0.03 - 0.02 = +0.06 BTC
    assert vpm.net_target_quantities()["BTC-USDT"] == Decimal("0.06")

    # Test STOP_LOSS sets pair as urgent (routed via immediate MARKET)
    vpm.stop_position("BTC-USDT", "SWING", close_type=CloseType.STOP_LOSS, now=now)
    assert "BTC-USDT" in vpm.urgent_pairs

    # Test SPOT isolation: managed_spot_qty=0.1, user holds 5.0 -> sell MUST be capped at 0.1!
    placed_spot = []

    async def fake_spot(**kwargs):
        placed_spot.append(kwargs)
        return MagicMock(client_order_id="s1", is_done=False, order_type=OrderType.MARKET)

    c.place_spot_order = fake_spot
    router.managed_spot_qty["ETH-USDT"] = Decimal("0.1")
    await router._reconcile_spot_deltas(now, {})
    assert len(placed_spot) == 1
    assert placed_spot[0]["side"] == TradeType.SELL
    assert placed_spot[0]["amount"] == Decimal("0.1")


def test_xsec_4tranche_parity_against_research_engine():
    """Verify production Xsec4TrancheEngine matches scripts/exp_v3/engines_1h.py output closely."""
    exp_dir = str(ROOT / "scripts" / "exp_v3")
    if exp_dir not in sys.path:
        sys.path.insert(0, exp_dir)
    from run_overfit_deep_audit import run_xsec_with_phase

    panel_prod = _synthetic_panel(800)
    coins_short = [p.replace("-USDT", "") for p in panel_prod["close"].columns]
    panel_res = {
        k: (v.rename(columns=lambda x: x.replace("-USDT", "")) if isinstance(v, pd.DataFrame) else v)
        for k, v in panel_prod.items()
    }
    panel_res["fund_settle"] = pd.DataFrame(0.0, index=panel_res["index"], columns=coins_short)
    # Research _slice_panel_and_eval applies shift(1), so e_ph.iloc[-1] equals signal computed at bar -2
    panel_prod_sig = {
        k: (v.iloc[:-1] if isinstance(v, pd.DataFrame) else (v[:-1] if isinstance(v, pd.DatetimeIndex) else v))
        for k, v in panel_prod.items()
    }
    prod = Xsec4TrancheEngine(max_univ=15, top_k=3, rebal_hours=24, phases=(0, 6, 12, 18))
    w_prod = prod.update(panel_prod_sig)

    w_res_avg = {}
    for ph in (0, 6, 12, 18):
        _, e_ph, _ = run_xsec_with_phase(
            panel_res,
            universe="custom",
            allowed_coins=coins_short,
            factor_mode="blend",
            max_univ=15,
            top_k=3,
            rebal_hours=24,
            phase_offset_h=ph,
            gross_lev=1.0,
            fee_bps_per_side=3.0,
            date_range=None,
        )
        last_row = e_ph.iloc[-1]
        for col, val in last_row.items():
            pair = col.replace("-USDT-SWAP", "-USDT")
            w_res_avg[pair] = w_res_avg.get(pair, 0.0) + float(val) * 0.25

    all_p = set(w_prod.keys()) | set(w_res_avg.keys())
    max_diff = max(abs(w_prod.get(p, 0.0) - w_res_avg.get(p, 0.0)) for p in all_p)
    assert max_diff < 1e-6, f"Parity mismatch vs research xsec_4tr: max_diff={max_diff}"


def test_router_update_overlays_and_compute_targets_end_to_end():
    """Regression test: router.update_overlays() and compute_scaled_targets() run cleanly end-to-end."""
    panel = _synthetic_panel(760)
    coins = list(panel["close"].columns)
    c = _make_client(pairs=coins, acct_lv=3)
    md = MarketDataStore(c, [])
    feed = Wide1HDataFeed(c, coins)
    feed.active_pairs = list(coins)
    for p in coins:
        last_px = float(panel["close"][p].iloc[-1])
        feed.swap_tickers[p] = BookTicker(p, Decimal(str(last_px * 0.999)), Decimal(str(last_px * 1.001)), last_price=Decimal(str(last_px)))
        feed.spot_tickers[p] = BookTicker(p, Decimal(str(last_px * 0.999)), Decimal(str(last_px * 1.001)), last_price=Decimal(str(last_px)))
    # Populate completed 1H bars directly on feed so feed.ready is True
    for p in coins:
        feed._bars[p] = {
            int(ts.timestamp()): (
                float(panel["close"][p].iloc[i]),
                float(panel["high"][p].iloc[i]),
                float(panel["low"][p].iloc[i]),
                float(panel["close"][p].iloc[i]),
                1000.0,
                float(panel["qvol"][p].iloc[i]),
            )
            for i, ts in enumerate(panel["index"])
        }
        feed._funding[p] = {int(ts.timestamp()): float(panel["fund_rate"][p].iloc[i]) for i, ts in enumerate(panel["index"])}
    assert feed.ready is True

    cfg = PortfolioV31Config(enabled=True, wide_universe=coins, xsec_max_univ=len(coins), xsec_top_k=3)
    router = V31PortfolioRouter(cfg, c, md, feed)
    router.carry_active = True
    now_s = float(panel["index"][-1].timestamp()) + 3601.0
    assert router.update_overlays(now_s) is True
    # Calling again within the same completed hour is a no-op
    assert router.update_overlays(now_s + 60.0) is False

    t_swap, t_spot = router.compute_scaled_targets(now_s, Decimal("10000"))
    assert len(t_swap) > 0
    assert "ETH-USDT" in t_spot
    summary = router.get_status_summary()
    assert summary["xsec_legs"] > 0
    assert summary["vol_target"]["eff_gross_lev"] <= 3.001


def test_wide_feed_ready_guards_partial_preload():
    """Wide1HDataFeed.ready must stay False mid-preload or when only a few pairs have loaded."""
    coins = list(CORE_11_PAIRS) + ["AAVE-USDT", "UNI-USDT", "BCH-USDT", "BNB-USDT"]
    c = _make_client(pairs=coins, acct_lv=3)
    feed = Wide1HDataFeed(c, coins)
    feed.active_pairs = list(coins)
    bars_740 = {1_750_000_000 + i * 3600: (1.0, 1.1, 0.9, 1.0, 10.0, 100.0) for i in range(740)}

    # Only BTC + DOGE loaded -> NOT ready (regression for live partial-preload race)
    feed._bars["BTC-USDT"] = dict(bars_740)
    feed._bars["DOGE-USDT"] = dict(bars_740)
    assert feed.ready is False

    # Load all 15 pairs, but preload still in progress -> NOT ready
    for p in coins:
        feed._bars[p] = dict(bars_740)
    feed._preload_in_progress = True
    assert feed.ready is False

    # Preload finished with >=80% pairs loaded -> READY
    feed._preload_in_progress = False
    assert feed.ready is True


def test_xsec_aqr_6factor_parity_against_research_engine():
    """Verify production Xsec4TrancheEngine(AQR 6-factor, buf=2.2) matches exp_v4 research engine."""
    exp_v4_dir = str(ROOT / "scripts" / "exp_v4")
    if exp_v4_dir not in sys.path:
        sys.path.insert(0, exp_v4_dir)
    from run_round5_new_alphas_is import build_round5_xsec_fbank
    from run_round6_synthesis_is import run_xsec_aqr_tranches

    aqr_fw = {
        "mom_120": 1.0,
        "fund_72": 0.5,
        "fund_24": 0.5,
        "basis_24": 0.5,
        "neg_max14d": 0.5,
        "low_idiovol": 0.5,
    }
    panel_prod = _synthetic_panel(800)
    coins_short = [p.replace("-USDT", "") for p in panel_prod["close"].columns]
    panel_res = {
        k: (v.rename(columns=lambda x: x.replace("-USDT", "")) if isinstance(v, pd.DataFrame) else v)
        for k, v in panel_prod.items()
    }
    panel_res["ntrades"] = pd.DataFrame(100.0, index=panel_res["index"], columns=coins_short)
    panel_res["taker_imb"] = pd.DataFrame(0.0, index=panel_res["index"], columns=coins_short)
    panel_res["fund_settle"] = pd.DataFrame(0.0, index=panel_res["index"], columns=coins_short)

    fb5 = build_round5_xsec_fbank(panel_res, allowed_coins=coins_short, max_univ=len(coins_short))
    _, e_res, _ = run_xsec_aqr_tranches(
        panel_res,
        fb5,
        factor_weights=aqr_fw,
        top_k=3,
        buffer_mult=2.2,
        rebal_hours=24,
        phases=(0, 6, 12, 18),
        gross_lev=1.0,
        fee_bps_per_side=3.0,
        date_range=None,
    )
    w_res = {
        col.replace("-USDT-SWAP", "-USDT"): float(val)
        for col, val in e_res.iloc[-1].items()
        if abs(float(val)) > 1e-12
    }

    panel_prod_sig = {
        k: (v.iloc[:-1] if isinstance(v, pd.DataFrame) else (v[:-1] if isinstance(v, pd.DatetimeIndex) else v))
        for k, v in panel_prod.items()
    }
    prod = Xsec4TrancheEngine(
        max_univ=len(coins_short),
        top_k=3,
        buffer_mult=2.2,
        rebal_hours=24,
        phases=(0, 6, 12, 18),
        factor_weights=aqr_fw,
    )
    w_prod = prod.update(panel_prod_sig, allowed_pairs=list(panel_prod["close"].columns))
    all_p = set(w_prod.keys()) | set(w_res.keys())
    assert len(all_p) > 0
    max_diff = max(abs(w_prod.get(p, 0.0) - w_res.get(p, 0.0)) for p in all_p)
    assert max_diff < 1e-6, f"Parity mismatch vs exp_v4 AQR XSEC: max_diff={max_diff}"


def test_downside_ewma_vol_target_4h_bucket_and_mode_switch():
    """Verify downside semi-vol ignores upside spikes, buckets 4H, keeps hard cap & research-parity <=1.0x cap."""
    vt_pos = EwmaVolTargetController(
        mode="downside_ewma", target_vol=0.32, halflife_days=20.0,
        min_scale=0.45, max_scale=1.50, max_gross_lev=3.5, rebal_hours=4,
    )
    eq = 10000.0
    t0 = 1_750_000_000 // 14400 * 14400
    for h in range(120):
        eq *= 1.03 if h % 2 == 0 else 1.00  # Pure positive spikes only!
        vt_pos.record_hourly_equity(t0 + h * 3600, eq)
    # No downside variance -> raw cached scale hits max_scale (1.50), while parity lev_cap_mult clamps applied scale to 1.0
    assert abs(vt_pos.compute_scale(1.0, now_s=t0 + 120 * 3600) - 1.00) < 1e-6
    assert abs(vt_pos._cached_vol_scale - 1.50) < 1e-6
    # Hard leverage cap (3.5x) still clamps immediately inside the same 4H bucket!
    assert abs(vt_pos.compute_scale(5.0, now_s=t0 + 120 * 3600 + 60) - 0.70) < 1e-6

    # Feed negative spikes -> scale drops on next 4H bucket, NOT mid-bucket
    vt_neg = EwmaVolTargetController(
        mode="downside_ewma", target_vol=0.32, halflife_days=20.0,
        min_scale=0.45, max_scale=1.50, max_gross_lev=3.5, rebal_hours=4,
    )
    eq_n = 10000.0
    for h in range(100):
        eq_n *= 1.00
        vt_neg.record_hourly_equity(t0 + h * 3600, eq_n)
    bucket_start = t0 + 100 * 3600
    assert abs(vt_neg.compute_scale(1.0, now_s=bucket_start) - 1.00) < 1e-6
    assert abs(vt_neg._cached_vol_scale - 1.50) < 1e-6
    for h in range(100, 108):
        eq_n *= 0.96 if h % 2 == 0 else 1.00
        vt_neg.record_hourly_equity(t0 + h * 3600, eq_n)
    # Same 4H bucket -> cached scale remains 1.50 (applied scale 1.00)
    assert abs(vt_neg.compute_scale(1.0, now_s=bucket_start + 3600) - 1.00) < 1e-6
    assert abs(vt_neg._cached_vol_scale - 1.50) < 1e-6
    # Next 4H bucket -> downside brake kicks in and lowers scale toward min_scale
    s_down = vt_neg.compute_scale(1.0, now_s=bucket_start + 8 * 3600)
    assert s_down < 0.60

    # Mode switch preserves history while resetting cached scale
    exported = vt_neg.export_state()
    vt_full = EwmaVolTargetController(
        mode="full_ewma", target_vol=0.35, min_scale=0.45, max_scale=1.35, max_gross_lev=3.0, rebal_hours=4,
    )
    vt_full.import_state(exported)
    assert len(vt_full._history) == len(vt_neg._history)
    assert vt_full._last_vol_scale_bucket is None
    assert vt_full._cached_vol_scale == 1.0


def test_xsec_config_sig_invalidates_stale_v31_state():
    """Upgrading from V3.1 legacy state (no config_sig) to V4 AQR must discard stale tranche state."""
    legacy = Xsec4TrancheEngine(max_univ=28, top_k=5, buffer_mult=1.5)
    legacy._avg_weights = {"BTC-USDT": 0.25, "ETH-USDT": -0.25}
    legacy._last_hour_processed[0] = 480000
    stale_state = legacy.export_state()
    stale_state.pop("config_sig", None)  # simulate pre-upgrade V3.1 SQLite snapshot

    v4_aqr = Xsec4TrancheEngine(
        max_univ=28, top_k=5, buffer_mult=2.2,
        factor_weights={"mom_120": 1.0, "fund_72": 0.5, "fund_24": 0.5, "basis_24": 0.5, "neg_max14d": 0.5, "low_idiovol": 0.5},
    )
    v4_aqr.import_state(stale_state)
    assert v4_aqr.current_weights == {}
    assert all(v is None for v in v4_aqr._last_hour_processed.values())

    # Same-config roundtrip still restores normally
    v4_aqr._avg_weights = {"SOL-USDT": 0.12}
    v4_aqr._last_hour_processed[0] = 480010
    v4_copy = Xsec4TrancheEngine(
        max_univ=28, top_k=5, buffer_mult=2.2,
        factor_weights={"mom_120": 1.0, "fund_72": 0.5, "fund_24": 0.5, "basis_24": 0.5, "neg_max14d": 0.5, "low_idiovol": 0.5},
    )
    v4_copy.import_state(v4_aqr.export_state())
    assert v4_copy.current_weights == {"SOL-USDT": 0.12}
    assert v4_copy._last_hour_processed[0] == 480010


@pytest.mark.asyncio
async def test_c_v4_chop_mr_handoff_and_confirmed_regime_exits():
    """Verify V4 CHOP_MR same-dir handoff BE lock (+0.2% at >= +0.4%) and confirmed adverse exits."""
    from nabot.config.settings import PairConfig
    from nabot.strategy.coordinator import StrategyCoordinator

    c = _make_client(("BTC-USDT", "ETH-USDT"), acct_lv=3)
    md = MarketDataStore(c, [])
    md.tickers["BTC-USDT"] = BookTicker("BTC-USDT", Decimal("100500"), Decimal("100510"), last_price=Decimal("100505"))
    md.tickers["ETH-USDT"] = BookTicker("ETH-USDT", Decimal("2999"), Decimal("3001"), last_price=Decimal("3000"))
    vpm = VirtualPositionManager(md)
    cfg_btc = PairConfig(
        id="btc", trading_pair="BTC-USDT",
        chop_mr_same_dir_handoff=True, chop_mr_confirmed_regime_exit=True, chop_b3_confirmed_regime_exit=True,
    )
    cfg_eth = PairConfig(
        id="eth", trading_pair="ETH-USDT",
        chop_mr_same_dir_handoff=True, chop_mr_confirmed_regime_exit=True, chop_b3_confirmed_regime_exit=True,
    )
    coord = StrategyCoordinator([cfg_btc, cfg_eth], c, md, MagicMock(), virtual_pm=vpm)

    tb = TripleBarrierConfig(stop_loss=Decimal("0.04"), take_profit=Decimal("0.05"))
    # Open filled LONG CHOP_MR on BTC @ 100000; live mid is 100505 (+0.505% >= +0.4%)
    vp_mr = vpm.open_position(PositionSpec("btc", "BTC-USDT", TradeType.BUY, Decimal("0.01"), Decimal("100000"), 3, tb, mode="CHOP_MR"))
    vp_mr.status = vpm.books[("BTC-USDT", "CHOP_MR")].status = vp_mr.status.__class__.ACTIVE
    vp_mr.filled_amount = vp_mr.remaining_amount = Decimal("0.01")

    ctrl_btc = coord.controllers["BTC-USDT"]
    # 1. Same-dir regime (+1): keep open and lock +0.2% BE floor
    ctrl_btc.processed_data.update({"regime_dir": 1, "regime_confirmed": True})
    assert await coord._evaluate_stops(ctrl_btc, time.time()) is False
    assert vpm.get_active("BTC-USDT", "CHOP_MR") is not None
    assert vp_mr.soft_be_triggered is True
    assert vp_mr.effective_sl_floor_pct == Decimal("0.002")

    # 2. Adverse regime (-1) but UNCONFIRMED: do NOT exit
    ctrl_btc.processed_data.update({"regime_dir": -1, "regime_confirmed": False})
    assert await coord._evaluate_stops(ctrl_btc, time.time()) is False
    assert vpm.get_active("BTC-USDT", "CHOP_MR") is not None

    # 3. Adverse regime (-1) and CONFIRMED: exit
    ctrl_btc.processed_data.update({"regime_dir": -1, "regime_confirmed": True})
    assert await coord._evaluate_stops(ctrl_btc, time.time()) is True
    assert vpm.get_active("BTC-USDT", "CHOP_MR") is None

    # 4. CHOP_B3 short on ETH: adverse bull (+1) unconfirmed stays open, confirmed exits
    vp_b3 = vpm.open_position(PositionSpec("eth", "ETH-USDT", TradeType.SELL, Decimal("0.5"), Decimal("3000"), 3, tb, mode="CHOP_B3"))
    vp_b3.status = vp_b3.status.__class__.ACTIVE
    vp_b3.filled_amount = vp_b3.remaining_amount = Decimal("0.5")
    ctrl_eth = coord.controllers["ETH-USDT"]
    ctrl_eth.processed_data.update({"regime_dir": 1, "regime_confirmed": False})
    assert await coord._evaluate_stops(ctrl_eth, time.time()) is False
    assert vpm.get_active("ETH-USDT", "CHOP_B3") is not None
    ctrl_eth.processed_data.update({"regime_dir": 1, "regime_confirmed": True})
    assert await coord._evaluate_stops(ctrl_eth, time.time()) is True
    assert vpm.get_active("ETH-USDT", "CHOP_B3") is None


@pytest.mark.asyncio
async def test_wide_feed_basis_1h_history_backfill():
    """Verify _fetch_premium_1h_history computes (mark - index) / index and merges into build_panel()['prem']."""
    c = _make_client(pairs=("BTC-USDT",), acct_lv=3)
    ts0_s = 1_750_000_000 // 3600 * 3600
    ts0_ms = str(ts0_s * 1000)

    async def fake_rest(method, endpoint, *, params=None, data=None, auth_required=False, retries=None):
        if endpoint == C.EP_MARK_PRICE_CANDLES:
            return {"code": "0", "data": [[ts0_ms, "100", "101", "99", "100.5", "1"]]}
        if endpoint == C.EP_INDEX_CANDLES:
            return {"code": "0", "data": [[ts0_ms, "100", "101", "99", "100.0", "1"]]}
        return {"code": "0", "data": []}

    c.rest_request = fake_rest
    feed = Wide1HDataFeed(c, ["BTC-USDT"])
    feed.active_pairs = ["BTC-USDT"]
    pmap = await feed._fetch_premium_1h_history("BTC-USDT", limit=48)
    assert ts0_s in pmap
    assert abs(pmap[ts0_s] - 0.005) < 1e-9

    feed._merge_premiums("BTC-USDT", pmap)
    feed._bars["BTC-USDT"] = {ts0_s: (100.0, 101.0, 99.0, 100.0, 10.0, 1000.0)}
    panel = feed.build_panel(now_s=ts0_s + 3601.0)
    assert abs(float(panel["prem"]["BTC-USDT"].iloc[-1]) - 0.005) < 1e-9

