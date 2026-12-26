"""Phase 5 tests: TradingEngine snapshot/drawdown/reconcile and Typer CLI commands."""

from __future__ import annotations

from pathlib import Path
from typer.testing import CliRunner

from nabot.cli.main import app


def test_cli_version_validate_doctor_and_status_stopped(tmp_path: Path, monkeypatch):
    runner = CliRunner()

    res_ver = runner.invoke(app, ["--version"])
    assert res_ver.exit_code == 0
    assert "nabot 2.0.0" in res_ver.stdout

    res_val = runner.invoke(app, ["validate", "--config", "conf_okx_multi.yml"])
    assert res_val.exit_code == 0
    assert "Validated 11 pair configs" in res_val.stdout

    res_doc = runner.invoke(app, ["doctor", "--config", "conf_okx_multi.yml"])
    assert res_doc.exit_code == 0
    assert "conf_okx_multi.yml" in res_doc.stdout

    # Isolated empty root -> status reports STOPPED with exit code 3
    monkeypatch.setenv("OKX_TRADER_ROOT", str(tmp_path))
    res_st = runner.invoke(app, ["status"])
    assert res_st.exit_code == 3
    assert "STOPPED" in res_st.stdout


def test_render_structured_status_dashboard():
    from nabot.cli.status_render import Palette, render_structured_status

    snap = {
        "name": "conf_okx_multi",
        "pid": 12345,
        "running": True,
        "updated_at": 1000.0,
        "health": {
            "loop_lag_ms": 45.0,
            "max_loop_lag_ms": 300.0,
            "server_time_offset_s": 0.01,
            "order_failures_1h": 0,
            "ws": {
                "private": {"connected": True, "reconnects": 0},
                "public": {"connected": True, "reconnects": 1},
            },
        },
        "balances": {
            "okx_perpetual": {
                "USDT": 434.89,
                "USDC": 0.002,
                "BTC": 1e-8,
            }
        },
        "account_positions": {
            "okx_perpetual": [
                {
                    "trading_pair": "BTC-USDT",
                    "side": "SHORT",
                    "amount": 0.0002,
                    "entry_price": 47345.5,
                    "unrealized_pnl": 0.02,
                    "leverage": 15.0,
                },
                {
                    "trading_pair": "PEPE-USDT",
                    "side": "LONG",
                    "amount": 1000000.0,
                    "entry_price": 3.9279e-6,
                    "unrealized_pnl": -0.05,
                    "leverage": 3.0,
                },
            ]
        },
        "strategy_data": {
            "controllers": {
                "okx_pmm_btc": {
                    "trading_pair": "BTC-USDT",
                    "signal_mode": "human_swing",
                    "status": "RUNNING",
                    "custom_info": {
                        "strategy": "human_swing",
                        "regime_dir": 0,
                        "reference_price": "47245.5",
                        "rsi9": "50.55",
                        "er4h": "0.0873",
                        "chop_mr_z": "0.38",
                        "chop_mr_reason": "chop_mr_no_signal",
                        "chop_funding_z": "1.97",
                        "reason": "regime_neutral",
                    },
                    "performance": {
                        "realized_pnl_quote": 0.0,
                        "unrealized_pnl_quote": 0.02,
                        "global_pnl_quote": 0.02,
                        "closed_trades": 0,
                        "active": {"mode": "CHOP_B3", "opened_at": 640.0},
                    },
                }
            }
        },
    }
    out = render_structured_status(
        snapshot=snap,
        meta={"name": "conf_okx_multi", "file": "conf_okx_multi.yml", "started_at": 400.0},
        issues=[],
        errors={"count": 0, "messages": [], "window": 600},
        pal=Palette(enabled=False),
        now=1002.0,
    )
    assert "● RUNNING" in out
    assert "434.89 USDT (+2 dust)" in out
    assert "POSITIONS (2)" in out
    assert "47,345.50" in out
    assert "0.00000393" in out
    assert "CHOP_B3 6m 02s" in out
    assert "external" in out
    assert "CONTROLLERS & SIGNALS (1)" in out
    assert "◆ CHOP" in out
    assert "chop_mr_no_signal" in out
    assert "TOTAL (1)" in out


def test_render_portfolio_cockpit_v4_full():
    from nabot.cli.status_render import Palette, render_structured_status

    snap = {
        "name": "conf_okx_multi",
        "pid": 24680,
        "running": True,
        "updated_at": 1000.0,
        "health": {
            "loop_lag_ms": 38.0,
            "max_loop_lag_ms": 210.0,
            "server_time_offset_s": 0.01,
            "order_failures_1h": 0,
            "ws": {
                "private": {"connected": True, "reconnects": 0},
                "public": {"connected": True, "reconnects": 0},
            },
        },
        "account_summary": {
            "total_equity_usd": 5120.50,
            "available_usdt": 3840.20,
        },
        "balances": {
            "okx_perpetual": {
                "USDT": 3840.20,
                "BTC": 0.012,
                "USDC": 0.001,
            }
        },
        "account_positions": {
            "okx_perpetual": [
                {
                    "trading_pair": "BTC-USDT",
                    "side": "LONG",
                    "amount": 0.03,
                    "entry_price": 84200.0,
                    "mark_price": 84850.0,
                    "unrealized_pnl": 19.50,
                    "leverage": 5.0,
                },
                {
                    "trading_pair": "SOL-USDT",
                    "side": "SHORT",
                    "amount": 10.0,
                    "entry_price": 142.0,
                    "mark_price": 140.5,
                    "unrealized_pnl": 15.00,
                    "leverage": 5.0,
                },
            ]
        },
        "strategy_data": {
            "market_regime": {
                "btc_4h_dir": 1,
                "btc_1d_bull": True,
                "breadth_bull": 0.72,
                "breadth_bear": 0.18,
                "any_swing_regime": True,
                "has_macro_swing_open": False,
            },
            "controllers": {
                "okx_pmm_btc": {
                    "trading_pair": "BTC-USDT",
                    "signal_mode": "human_swing",
                    "status": "RUNNING",
                    "custom_info": {
                        "strategy": "human_swing",
                        "regime_dir": 1,
                        "reference_price": "84850.0",
                        "rsi9": "56.20",
                        "er4h": "0.42",
                        "reason": "in_position",
                    },
                    "performance": {
                        "realized_pnl_quote": 42.10,
                        "unrealized_pnl_quote": 12.30,
                        "global_pnl_quote": 54.40,
                        "closed_trades": 3,
                        "active": {"mode": "SWING", "opened_at": 640.0},
                    },
                }
            },
        },
        "v31_portfolio": {
            "version": "V4_Balanced_Champion",
            "account_level": "3",
            "equity_usd": 5120.50,
            "carry_active": True,
            "carry_pairs": ["SOL-USDT"],
            "wide_ready": True,
            "wide_active_pairs": 35,
            "weights": {
                "core": 1.0,
                "xsec": 0.55,
                "tsmom": 0.0,
                "carry": 0.50,
            },
            "vol_target": {
                "mode": "downside_ewma",
                "scale": 1.15,
                "est_ann_vol": 0.278,
                "target_vol": 0.32,
                "rebal_hours": 4,
                "min_scale": 0.45,
                "max_scale": 1.50,
                "eff_gross_lev": 0.77,
                "max_gross_lev": 3.5,
            },
            "sleeve_swap_usd": {
                "core": {"BTC-USDT": 1800.0},
                "xsec": {"BTC-USDT": 745.5, "SOL-USDT": -600.0},
                "tsmom": {},
                "carry": {"SOL-USDT": -805.0},
            },
            "managed_spot_pairs": {"SOL-USDT": 5.73},
            "managed_spot_usd": {"SOL-USDT": 805.0},
            "xsec_legs": 10,
            "xsec_long_count": 5,
            "xsec_short_count": 5,
            "xsec_tranche_counts": {"BTC-USDT": 3, "SOL-USDT": 2},
            "xsec_tranche_phases": [0, 6, 12, 18],
            "targets_swap_usd": {"BTC-USDT": 2545.5, "SOL-USDT": -1405.0},
            "pending_orders": {
                "swap": {"BTC-USDT": {"side": "BUY", "order_type": "MAKER", "age_s": 4.2}},
                "spot": {},
            },
            "disaster_stops": ["BTC-USDT"],
            "virtual_books": True,
            "virtual_books_detail": [
                {
                    "pair": "BTC-USDT",
                    "book": "SWING",
                    "side": "BUY",
                    "status": "ACTIVE",
                    "qty": 0.015,
                    "orig_qty": 0.025,
                    "entry": 84000.0,
                    "mark": 84850.0,
                    "upnl": 12.75,
                    "realized": 8.50,
                    "peak_pct": 0.0145,
                    "sl_floor_pct": 0.0015,
                    "tp1": True,
                    "tp2": False,
                    "soft_be": True,
                    "b3_handoff": False,
                    "opened_at": 640.0,
                }
            ],
        },
    }

    out = render_structured_status(
        snapshot=snap,
        meta={"name": "conf_okx_multi", "file": "conf_okx_multi.yml", "started_at": 400.0},
        issues=[],
        errors={"count": 0, "messages": [], "window": 600},
        pal=Palette(enabled=False),
        now=1002.0,
    )
    assert "● RUNNING" in out
    assert "V4_Balanced_Champion" in out
    assert "acctLv=3" in out
    assert "SLEEVES" in out
    assert "CORE" in out
    assert "XSEC" in out
    assert "CARRY" in out
    assert "NET POSITIONS & ATTRIBUTION" in out
    assert "!noSL" in out
    assert "VIRTUAL SUB-BOOKS" in out
    assert "TP1" in out
    assert "BE" in out
    assert "CORE 5m SIGNALS" in out


def test_render_portfolio_cockpit_minimal_backward_compat():
    from nabot.cli.status_render import Palette, render_structured_status

    snap = {
        "name": "conf_okx_multi",
        "pid": 11111,
        "running": True,
        "updated_at": 1000.0,
        "balances": {"okx_perpetual": {"USDT": 1000.0}},
        "account_positions": {"okx_perpetual": []},
        "strategy_data": {"controllers": {}},
        "v31_portfolio": {
            "version": "V3.1",
            "gross_leverage": 0.0,
            "max_gross_lev": 3.5,
            "vol_target": {"scale": 1.0},
        },
    }
    out = render_structured_status(
        snapshot=snap,
        meta={"name": "conf_okx_multi", "file": "conf_okx_multi.yml", "started_at": 900.0},
        issues=[],
        errors={"count": 0, "messages": [], "window": 600},
        pal=Palette(enabled=False),
        now=1001.0,
    )
    assert "● RUNNING" in out
    assert "V3.1" in out
    assert "SLEEVES" in out


def test_render_portfolio_cockpit_v7_onchain():
    import copy
    from nabot.cli.status_render import Palette, render_structured_status

    base_snap = {
        "name": "conf_okx_multi",
        "pid": 1867314,
        "running": True,
        "updated_at": 1000.0,
        "balances": {"okx_perpetual": {"USDT": 451.58}},
        "account_positions": {"okx_perpetual": []},
        "strategy_data": {"controllers": {}},
        "v31_portfolio": {
            "version": "V7_CEX_ADR_Blend65",
            "account_level": 3,
            "carry_active": True,
            "wide_ready": True,
            "wide_active_pairs": 34,
            "xsec_blend_mode": "blend",
            "xsec_legs": 15,
            "xsec_long_count": 8,
            "xsec_short_count": 7,
            "xsec_tranche_phases": [0, 6, 12, 18],
            "weights": {"core": 1.0, "xsec": 0.65, "tsmom": 0.0, "carry": 0.5},
            "vol_target": {"mode": "downside_ewma", "target_vol": 0.32, "scale": 1.0, "max_gross_lev": 3.5},
            "onchain": {
                "ready": True,
                "assets_covered": 19,
                "adr_assets": 19,
                "cex_nf_z3": -0.33,
                "cex_sply_7d": -0.029,
                "last_refresh_ts": 820.0,
                "last_error": None,
            },
        },
    }
    out_normal = render_structured_status(
        snapshot=base_snap,
        meta={"name": "conf_okx_multi", "file": "conf_okx_multi.yml", "started_at": 700.0},
        issues=[],
        errors={"count": 0, "messages": [], "window": 600},
        pal=Palette(enabled=False),
        now=1000.0,
    )
    assert "V7_CEX_ADR_Blend65" in out_normal
    assert "OnChain" in out_normal
    assert "CoinMetrics 19/21" in out_normal
    assert "Gate NORMAL (1.0x)" in out_normal
    assert "ADR 19 coins" in out_normal
    assert "XSEC_V7" in out_normal
    assert "blend 7F · L:8  S:7" in out_normal

    inflow_snap = copy.deepcopy(base_snap)
    inflow_snap["v31_portfolio"]["onchain"]["cex_nf_z3"] = 2.15
    inflow_snap["v31_portfolio"]["onchain"]["cex_sply_7d"] = 0.015
    out_inflow = render_structured_status(
        snapshot=inflow_snap,
        meta={"name": "conf_okx_multi", "file": "conf_okx_multi.yml", "started_at": 700.0},
        issues=[],
        errors={"count": 0, "messages": [], "window": 600},
        pal=Palette(enabled=False),
        now=1000.0,
    )
    assert "Gate LONG×0.5 (inflow)" in out_inflow
    assert "[CEX LONG×0.5]" in out_inflow
