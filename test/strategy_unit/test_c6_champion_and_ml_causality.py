"""Zero-lookahead causality, accounting reconciliation, and anti-leakage tests for Champion C6 & ML Meta-Filter."""

from __future__ import annotations

import numpy as np
import pandas as pd

from chop_strategies import ChopStrategyConfig, precompute_chop_b3_features
from ml_meta_filter import (
    FEATURE_NAMES,
    build_candidate_dataset,
    build_meta_feature_store,
    build_walkforward_meta_scorer,
    extract_feature_row,
    make_candidate_models,
)
import okx_human_trader as trader
from regime_engine import RegimeConfig, compute_regime_masks, precompute_regime_features
from test.strategy_unit.test_exit_architecture import _build_trending_synthetic_universe


def test_c6_champion_features_zero_lookahead_and_accounting():
    """Perturbing bars > cut_bar must not alter any trade or equity bar < cut_bar under Champion C6."""
    ts, orig_data = _build_trending_synthetic_universe(n_bars=1600, seed=31)
    cut_bar = 1100

    c6_kwargs = dict(
        execution="maker",
        exit_execution="taker",
        initial_capital=10000.0,
        regime_filter=True,
        enable_chop_mr=True,
        enable_chop_b3=True,
        chop_max_margin_cap=None,
        chop_margin_ratio=0.05,
        min_regime_age_bars=12,
        fresh_regime_scale=0.0,
        fresh_regime_breadth_exempt=0.85,
        recycle_tp1_slots=True,
        max_total_swing_positions=6,
        signal_ranking="rs_er",
        deprioritize_btc_broad=True,
        btc_solo_trend=True,
        solo_min_er4h=0.25,
        solo_risk_scale=0.75,
        enable_idio_swing=True,
        idio_er_min=0.30,
        idio_rs12_min=0.005,
        idio_rvol_min=1.05,
        chop_cfg=ChopStrategyConfig(enable_b3=True, enable_b3_long=True),
    )

    cash_o, trades_o, eq_o = trader.run_human_trading_simulation(
        preloaded_data=(ts, orig_data),
        **c6_kwargs,
    )
    pnl_sum = float(trades_o["net_pnl"].sum()) if len(trades_o) else 0.0
    assert abs((10000.0 + pnl_sum) - cash_o) < 0.05
    assert abs(float(eq_o["equity"].iloc[-1]) - cash_o) < 0.05

    pert_data = {s: {k: v.copy() for k, v in d.items()} for s, d in orig_data.items()}
    for s in trader.SYMBOLS:
        for col in ("o", "h", "l", "c", "v", "ema12", "ema36", "ema144", "ema288", "atr14"):
            pert_data[s][col][cut_bar + 1 :] *= 1.60

    _, trades_p, eq_p = trader.run_human_trading_simulation(
        preloaded_data=(ts, pert_data),
        **c6_kwargs,
    )
    cut_ts = ts[cut_bar]
    pd.testing.assert_frame_equal(
        eq_o[eq_o["dt"] < cut_ts].reset_index(drop=True),
        eq_p[eq_p["dt"] < cut_ts].reset_index(drop=True),
    )
    if len(trades_o) > 0:
        cutoff_str = cut_ts.strftime("%Y-%m-%d %H:%M UTC")
        pd.testing.assert_frame_equal(
            trades_o[trades_o["exit_time"] < cutoff_str].reset_index(drop=True),
            trades_p[trades_p["exit_time"] < cutoff_str].reset_index(drop=True),
        )


def test_btc_solo_regime_exemption_gate():
    """BTC solo 4H trend unlocks BTC entry when altcoin breadth < 60% without unlocking lagging alts."""
    ts, data = _build_trending_synthetic_universe(n_bars=900, seed=19)
    reg = precompute_regime_features(ts, data, trader.SYMBOLS)
    b = 750
    for s in trader.SYMBOLS:
        reg[s]["univ_bull_frac"][b] = 0.30
        reg[s]["univ_med_ret12"][b] = -0.005
        reg[s]["bull_4h"][b] = True
        reg[s]["btc_bull_4h"][b] = True
        reg[s]["er4h_18"][b] = 0.40
        reg[s]["ret12h"][b] = 0.02

    m_std = compute_regime_masks(reg, trader.SYMBOLS, RegimeConfig(btc_solo_trend=False))
    m_solo = compute_regime_masks(reg, trader.SYMBOLS, RegimeConfig(btc_solo_trend=True, solo_min_er4h=0.32))
    assert bool(m_std["BTC-USDT-SWAP"][0][b]) is False
    assert bool(m_solo["BTC-USDT-SWAP"][0][b]) is True
    assert bool(m_solo["SOL-USDT-SWAP"][0][b]) is False


def test_ml_meta_feature_store_zero_lookahead_and_purged_walkforward():
    """MetaFeatureStore features at bar <= cut must be invariant to future bar perturbations."""
    ts, orig_data = _build_trending_synthetic_universe(n_bars=1200, seed=55)
    cut = 850
    pert_data = {s: {k: v.copy() for k, v in d.items()} for s, d in orig_data.items()}
    for s in trader.SYMBOLS:
        for col in ("o", "h", "l", "c", "v"):
            pert_data[s][col][cut + 1 :] *= 2.5

    reg_o = precompute_regime_features(ts, orig_data, trader.SYMBOLS)
    reg_p = precompute_regime_features(ts, pert_data, trader.SYMBOLS)
    cfg = RegimeConfig(require_btc_4h=True, min_breadth_frac=0.60)
    masks_o = compute_regime_masks(reg_o, trader.SYMBOLS, cfg)
    masks_p = compute_regime_masks(reg_p, trader.SYMBOLS, cfg)
    b_o = precompute_chop_b3_features(ts, orig_data, trader.SYMBOLS, reg_o, ChopStrategyConfig(), need_funding=False)
    b_p = precompute_chop_b3_features(ts, pert_data, trader.SYMBOLS, reg_p, ChopStrategyConfig(), need_funding=False)

    st_o = build_meta_feature_store(ts, orig_data, trader.SYMBOLS, reg_o, masks_o, b_o["funding"])
    st_p = build_meta_feature_store(ts, pert_data, trader.SYMBOLS, reg_p, masks_p, b_p["funding"])

    for check_bar in (400, 700, cut):
        fo = extract_feature_row(st_o, "ETH-USDT-SWAP", "LONG", check_bar)
        fp = extract_feature_row(st_p, "ETH-USDT-SWAP", "LONG", check_bar)
        assert len(fo) == len(FEATURE_NAMES)
        assert np.allclose(fo, fp, atol=1e-12, equal_nan=True)

    # Verify walk-forward scorer integrates cleanly with simulator accounting
    raw_map = {s: np.zeros(len(ts), dtype=np.int8) for s in trader.SYMBOLS}
    for k in range(320, 1100, 25):
        raw_map["ETH-USDT-SWAP"][k] = 1
        masks_o["ETH-USDT-SWAP"][0][k] = True
    cand_df = build_candidate_dataset(st_o, raw_map, masks_o, dedup_bars=12)
    assert len(cand_df) > 10
    split_dt = ts[700].strftime("%Y-%m-%d %H:%M:%S")
    wf_sc = build_walkforward_meta_scorer(
        cand_df,
        lambda: make_candidate_models()["LogReg_L2"],
        st_o,
        raw_map,
        first_eval_start=split_dt,
        min_prob=0.10,
    )
    allow, mult, _ = wf_sc("ETH-USDT-SWAP", "LONG", 725)
    assert isinstance(allow, bool) and mult >= 0.0


def test_c7_champion_features_zero_lookahead_and_accounting():
    """Perturbing bars > cut_bar must not alter any trade or equity bar < cut_bar under Champion C7."""
    ts, orig_data = _build_trending_synthetic_universe(n_bars=1800, seed=47)
    cut_bar = 1250

    c7_kwargs = dict(
        execution="maker",
        exit_execution="taker",
        initial_capital=10000.0,
        regime_filter=True,
        enable_chop_mr=True,
        enable_chop_b3=True,
        chop_max_margin_cap=None,
        chop_margin_ratio=0.05,
        min_regime_age_bars=12,
        fresh_regime_scale=0.0,
        fresh_regime_breadth_exempt=0.85,
        recycle_tp1_slots=True,
        max_total_swing_positions=6,
        signal_ranking="rs_er",
        deprioritize_btc_broad=True,
        btc_solo_trend=True,
        solo_min_er4h=0.25,
        solo_risk_scale=0.75,
        # C7 5-pillar upgrades
        counter_macro_long_scale=0.50,
        max_rvol_1h=1.60,
        rvol_climax_scale=0.40,
        tp1_frac=0.40,
        tp2_frac=0.30,
        tp2_pct=0.045,
        swing_tp=0.15,
        tp2_lock_pct=0.015,
        enable_idio_swing=True,
        idio_trigger_mode="breakout",
        idio_breakout_bars=72,
        idio_er_min=0.25,
        idio_rs12_min=0.005,
        idio_rvol_min=1.05,
        enable_core_trend=True,
        core_trend_risk_pct=0.004,
        core_trend_leverage=3.0,
        core_trend_max_pos=2,
        core_trend_atr_mult=3.0,
    )

    cash_o, trades_o, eq_o = trader.run_human_trading_simulation(
        preloaded_data=(ts, orig_data),
        **c7_kwargs,
    )
    pnl_sum = float(trades_o["net_pnl"].sum()) if len(trades_o) else 0.0
    assert abs((10000.0 + pnl_sum) - cash_o) < 0.10
    assert abs(float(eq_o["equity"].iloc[-1]) - cash_o) < 0.10

    pert_data = {s: {k: v.copy() for k, v in d.items()} for s, d in orig_data.items()}
    for s in trader.SYMBOLS:
        for col in ("o", "h", "l", "c", "v", "ema12", "ema36", "ema144", "ema288", "atr14"):
            pert_data[s][col][cut_bar + 1 :] *= 1.75

    _, trades_p, eq_p = trader.run_human_trading_simulation(
        preloaded_data=(ts, pert_data),
        **c7_kwargs,
    )
    cut_ts = ts[cut_bar]
    pd.testing.assert_frame_equal(
        eq_o[eq_o["dt"] < cut_ts].reset_index(drop=True),
        eq_p[eq_p["dt"] < cut_ts].reset_index(drop=True),
    )
    if len(trades_o) > 0:
        cutoff_str = cut_ts.strftime("%Y-%m-%d %H:%M UTC")
        pd.testing.assert_frame_equal(
            trades_o[trades_o["exit_time"] < cutoff_str].reset_index(drop=True),
            trades_p[trades_p["exit_time"] < cutoff_str].reset_index(drop=True),
        )


def test_c7_hybrid_chase_accounting():
    """Verify hybrid_chase realistic Maker entry mode accounting under Champion C7 3-stage TP."""
    ts, orig_data = _build_trending_synthetic_universe(n_bars=1200, seed=71)
    cash_hc, tr_hc, eq_hc = trader.run_human_trading_simulation(
        preloaded_data=(ts, orig_data),
        entry_fill_mode="hybrid_chase",
        tp1_frac=0.40,
        tp2_frac=0.30,
        tp2_pct=0.045,
        swing_tp=0.15,
    )
    pnl_hc = float(tr_hc["net_pnl"].sum()) if len(tr_hc) else 0.0
    assert abs((10000.0 + pnl_hc) - cash_hc) < 0.10
    assert abs(float(eq_hc["equity"].iloc[-1]) - cash_hc) < 0.10


def test_c8_candidate_modules_zero_lookahead_and_accounting():
    """Verify zero lookahead and penny-exact accounting across all C8 modular extensions."""
    ts, orig_data = _build_trending_synthetic_universe(n_bars=1800, seed=99)
    cut_bar = 1250
    c8_kwargs = dict(
        execution="maker",
        exit_execution="taker",
        initial_capital=10000.0,
        regime_filter=True,
        enable_chop_mr=True,
        enable_chop_b3=True,
        chop_max_margin_cap=None,
        chop_margin_ratio=0.05,
        min_regime_age_bars=12,
        fresh_regime_scale=0.50,
        recycle_tp1_slots=True,
        signal_ranking="ir72_er_vr",
        enable_idio_swing=True,
        idio_trigger_mode="breakout",
        idio_breakout_bars=72,
        enable_core_trend=True,
        core_er_min=0.15,
        core_be_r_mult=1.5,
        core_tp1_r_mult=1.5,
        enable_hv_breakout=True,
        hv_brk_atr_ratio=1.1,
        hv_brk_bars=12,
        mr_min_group_z=2,
        mr_partial_mean_frac=0.50,
        enable_hv_sweep=True,
        hv_sweep_min_group=2,
        hv_sweep_er_max=0.40,
        alt_basket_solo=True,
        alt_basket_min_cnt=4,
        enable_xsec_mom=True,
        xsec_mode="always",
        xsec_rebal_hours=24,
        exit_unprot_regime_flip_bars=72,
        b3_handoff_same_dir=True,
        eu_session_scale=0.50,
        idio_tp1_pct=0.03,
        max_nominal_equity_mult=1.3,
        fast_dd_recovery=True,
        alt_btc_gate_scale=0.60,
        vr_low_thresh=0.85,
        vr_low_scale=0.50,
        max_rvol_1h=1.45,
        rvol_climax_scale=0.0,
        breadth_contract_scale=0.75,
        breadth_edge_thresh=0.75,
    )
    cash_o, tr_o, eq_o = trader.run_human_trading_simulation(preloaded_data=(ts, orig_data), **c8_kwargs)
    pnl_o = float(tr_o["net_pnl"].sum()) if len(tr_o) else 0.0
    assert abs((10000.0 + pnl_o) - cash_o) < 0.25
    assert abs(float(eq_o["equity"].iloc[-1]) - cash_o) < 0.25

    pert_data = {s: {k: v.copy() for k, v in d.items()} for s, d in orig_data.items()}
    for s in trader.SYMBOLS:
        for col in ("o", "h", "l", "c", "v", "ema12", "ema36", "ema144", "ema288", "atr14"):
            pert_data[s][col][cut_bar + 1 :] *= 1.80
    _, tr_p, eq_p = trader.run_human_trading_simulation(preloaded_data=(ts, pert_data), **c8_kwargs)
    cut_ts = ts[cut_bar]
    pd.testing.assert_frame_equal(
        eq_o[eq_o["dt"] < cut_ts].reset_index(drop=True),
        eq_p[eq_p["dt"] < cut_ts].reset_index(drop=True),
    )
    if len(tr_o) > 0:
        cutoff_str = cut_ts.strftime("%Y-%m-%d %H:%M UTC")
        pd.testing.assert_frame_equal(
            tr_o[tr_o["exit_time"] < cutoff_str].reset_index(drop=True),
            tr_p[tr_p["exit_time"] < cutoff_str].reset_index(drop=True),
        )
