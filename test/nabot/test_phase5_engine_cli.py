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
