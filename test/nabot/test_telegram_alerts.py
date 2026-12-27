"""Tests for Telegram bot alerting, env loading, engine lifecycle alerts, and CLI alert-test."""

from __future__ import annotations

import json
import types
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from aioresponses import aioresponses
from typer.testing import CliRunner
from yarl import URL

from nabot.cli.main import ExitCode, app
from nabot.runtime.alerts import (
    TELEGRAM_MAX_LEN,
    AlertDispatcher,
    chunk_telegram_text,
    detect_telegram_chat_ids,
    load_compose_env_defaults,
)
from nabot.runtime.engine import RECONCILE_FAIL_ALERT_STREAK, WS_DISCONNECT_ALERT_S, TradingEngine
from nabot.types import CloseType, TradeType


@pytest.mark.asyncio
async def test_telegram_send_success_and_thread_id():
    token = "123456:SECRET_TOKEN_ABC"
    alerter = AlertDispatcher(
        bot_name="conf_okx_multi",
        telegram_token=token,
        telegram_chat_id="-100999888",
        telegram_thread_id="42",
    )
    tg_url = f"https://api.telegram.org/bot{token}/sendMessage"
    with aioresponses() as mocked:
        mocked.post(tg_url, payload={"ok": True, "result": {"message_id": 1}})
        results = await alerter.send_detailed("ERROR", "WS down", "private stream lost")

    assert results == {"telegram": (True, "HTTP 200 (1 part(s))")}
    req = mocked.requests[("POST", URL(tg_url))][0]
    body = req.kwargs["json"]
    assert body["chat_id"] == "-100999888"
    assert body["message_thread_id"] == 42
    assert body["disable_web_page_preview"] is True
    assert "[conf_okx_multi] [ERROR] WS down" in body["text"]
    assert "private stream lost" in body["text"]


@pytest.mark.asyncio
async def test_telegram_errors_and_token_redaction(caplog):
    token = "987654:SUPER_SECRET_XYZ"
    alerter = AlertDispatcher(
        bot_name="nabot",
        telegram_token=token,
        telegram_chat_id="111222",
    )
    tg_url = f"https://api.telegram.org/bot{token}/sendMessage"

    # HTTP 401 with description
    with aioresponses() as mocked:
        mocked.post(tg_url, status=401, body=json.dumps({"ok": False, "description": "Unauthorized"}))
        res = await alerter.send_detailed("ERROR", "Test", "msg")
    assert res["telegram"][0] is False
    assert "401" in res["telegram"][1]
    assert "Unauthorized" in res["telegram"][1]
    assert token not in res["telegram"][1]

    # HTTP 200 but Telegram ok=false
    with aioresponses() as mocked:
        mocked.post(tg_url, status=200, payload={"ok": False, "description": "chat not found"})
        res2 = await alerter.send_detailed("ERROR", "Test", "msg")
    assert res2["telegram"][0] is False
    assert "chat not found" in res2["telegram"][1]

    # Network exception echoing token URL must be redacted
    with aioresponses() as mocked:
        mocked.post(tg_url, exception=RuntimeError(f"failed POST {tg_url}"))
        res3 = await alerter.send_detailed("ERROR", "Test", "msg")
    assert res3["telegram"][0] is False
    assert token not in res3["telegram"][1]
    assert "***" in res3["telegram"][1]
    assert token not in caplog.text


def test_telegram_chunking_and_min_level_and_cooldown():
    long_msg = ("line of text\n" * 1000)
    chunks = chunk_telegram_text(long_msg)
    assert 1 <= len(chunks) <= 3
    assert all(len(c) <= TELEGRAM_MAX_LEN for c in chunks)
    assert chunks[-1].endswith("...(truncated)")

    # notify() outside event loop must NOT burn dedup cooldown
    alerter = AlertDispatcher(
        bot_name="nabot",
        telegram_token="tok",
        telegram_chat_id="123",
        min_level="WARNING",
        default_cooldown_s=300.0,
    )
    assert alerter.notify("WARNING", "T", "M", dedup_key="k1") is False
    assert "k1" not in alerter._last_sent


@pytest.mark.asyncio
async def test_notify_filters_below_min_level_and_dedups():
    alerter = AlertDispatcher(
        bot_name="nabot",
        telegram_token="tok",
        telegram_chat_id="123",
        min_level="ERROR",
        default_cooldown_s=300.0,
    )
    alerter.send_detailed = AsyncMock(return_value={"telegram": (True, "HTTP 200")})
    assert alerter.notify("INFO", "ignored", "x") is False
    assert alerter.notify("WARNING", "ignored", "x") is False
    assert alerter.notify("ERROR", "sent", "x", dedup_key="e1") is True
    assert alerter.notify("ERROR", "deduped", "x", dedup_key="e1") is False
    await alerter.flush()
    assert alerter.send_detailed.await_count == 1


@pytest.mark.asyncio
async def test_detect_telegram_chat_ids():
    token = "55555:DETECT_TOKEN"
    url = f"https://api.telegram.org/bot{token}/getUpdates"
    with aioresponses() as mocked:
        mocked.get(
            url,
            payload={
                "ok": True,
                "result": [
                    {"update_id": 1, "message": {"chat": {"id": 123456, "type": "private", "username": "alice"}}},
                    {
                        "update_id": 2,
                        "message": {"chat": {"id": -100777, "type": "supergroup", "title": "Alerts"}, "message_thread_id": 9},
                    },
                ],
            },
        )
        chats, err = await detect_telegram_chat_ids(token)
    assert err is None
    assert len(chats) == 2
    assert chats[0]["chat_id"] == "123456"
    assert chats[1]["chat_id"] == "-100777"
    assert chats[1]["thread_id"] == "9"


def test_load_compose_env_defaults_respects_existing_env(tmp_path: Path, monkeypatch):
    env_file = tmp_path / ".compose.env"
    env_file.write_text(
        "\n".join([
            "HBOT_PASSWORD=should_not_load",
            "NABOT_TELEGRAM_BOT_TOKEN='file_tok'",
            "NABOT_TELEGRAM_CHAT_ID=999",
            "OKX_HTTP_PROXY=http://127.0.0.1:7897",
        ]),
        encoding="utf-8",
    )
    monkeypatch.setenv("NABOT_TELEGRAM_CHAT_ID", "override_chat")
    monkeypatch.delenv("NABOT_TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("OKX_HTTP_PROXY", raising=False)

    loaded = load_compose_env_defaults(env_file)
    assert loaded == {"NABOT_TELEGRAM_BOT_TOKEN": "file_tok", "OKX_HTTP_PROXY": "http://127.0.0.1:7897"}
    assert "HBOT_PASSWORD" not in loaded
    assert __import__("os").environ["NABOT_TELEGRAM_CHAT_ID"] == "override_chat"
    assert __import__("os").environ["NABOT_TELEGRAM_BOT_TOKEN"] == "file_tok"


@pytest.mark.asyncio
async def test_engine_ws_recovery_reconcile_streak_and_trade_close_alerts():
    # Construct a lightweight TradingEngine shell without touching keystore/disk
    engine = object.__new__(TradingEngine)
    engine.alerts = MagicMock()
    engine.alerts.trade_events_enabled = True
    engine._ws_disconnected_since = {}
    engine._ws_alerted_down = set()
    engine._reconcile_fail_streak = 0
    engine._reconcile_alerted = False
    engine._last_reconcile_ok = True
    engine._last_reconcile_at = 0.0
    engine._last_reconcile_error = None
    engine.bot_config = types.SimpleNamespace(pairs=[])
    engine.coordinator = types.SimpleNamespace(controllers={})
    engine.v31_router = None
    engine.position_manager = MagicMock()
    engine._seen_external_positions = set()

    fake_ws = types.SimpleNamespace(is_connected=False, url="wss://example/ws", connected_count=2)
    engine.okx = types.SimpleNamespace(_private_ws=fake_ws, account_positions={}, reconcile_state=AsyncMock())
    engine.market_data = types.SimpleNamespace(_public_ws=None, candles=None)

    # 1) WS disconnect -> alert after threshold -> reconnect -> RESOLVED alert
    engine._check_ws_health_alerts(100.0)
    assert engine.alerts.notify.call_count == 0
    engine._check_ws_health_alerts(100.0 + WS_DISCONNECT_ALERT_S + 1)
    assert engine.alerts.notify.call_args.args[0] == "ERROR"
    assert "disconnected" in engine.alerts.notify.call_args.args[1]

    fake_ws.is_connected = True
    engine._check_ws_health_alerts(100.0 + WS_DISCONNECT_ALERT_S + 30)
    assert engine.alerts.notify.call_args.args[0] == "RESOLVED"
    assert "reconnected" in engine.alerts.notify.call_args.args[1]

    # 2) Reconcile failure streak -> alert on Nth failure -> RESOLVED on recovery
    engine.alerts.reset_mock()
    engine.okx.reconcile_state = AsyncMock(side_effect=RuntimeError("boom"))
    for _ in range(RECONCILE_FAIL_ALERT_STREAK - 1):
        await engine._run_reconcile_job()
    assert engine.alerts.notify.call_count == 0
    await engine._run_reconcile_job()
    assert engine.alerts.notify.call_args.args[0] == "ERROR"
    assert "reconcile failing" in engine.alerts.notify.call_args.args[1].lower()

    engine.okx.reconcile_state = AsyncMock(return_value=None)
    await engine._run_reconcile_job()
    assert engine.alerts.notify.call_args.args[0] == "RESOLVED"
    assert "recovered" in engine.alerts.notify.call_args.args[1].lower()

    # 3) Trade close alert (enabled vs disabled)
    engine.alerts.reset_mock()
    fake_pos = types.SimpleNamespace(
        trading_pair="BTC-USDT",
        spec=types.SimpleNamespace(trading_pair="BTC-USDT", side=TradeType.BUY, mode="SWING"),
        close_type=CloseType.STOP_LOSS,
        realized_pnl_quote=lambda: Decimal("-12.50"),
        total_fees_quote=Decimal("1.20"),
    )
    engine._notify_position_closed(fake_pos, virtual=False)
    assert engine.alerts.notify.call_args.args[0] == "WARNING"
    assert "BTC-USDT" in engine.alerts.notify.call_args.args[1]
    assert "-12.50" in engine.alerts.notify.call_args.args[2]

    engine.alerts.reset_mock()
    engine.alerts.trade_events_enabled = False
    engine._notify_position_closed(fake_pos, virtual=False)
    assert engine.alerts.notify.call_count == 0


def test_cli_alert_test_unconfigured_and_success(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("OKX_TRADER_ROOT", str(tmp_path))
    monkeypatch.delenv("NABOT_TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("NABOT_TELEGRAM_CHAT_ID", raising=False)
    monkeypatch.delenv("NABOT_ALERT_WEBHOOK_URL", raising=False)

    runner = CliRunner()
    res = runner.invoke(app, ["alert-test"])
    assert res.exit_code == ExitCode.ERROR
    assert "not configured" in res.output.lower()

    token = "222333:CLI_TEST_TOKEN"
    monkeypatch.setenv("NABOT_TELEGRAM_BOT_TOKEN", token)
    monkeypatch.setenv("NABOT_TELEGRAM_CHAT_ID", "444555")
    with aioresponses() as mocked:
        mocked.post(f"https://api.telegram.org/bot{token}/sendMessage", payload={"ok": True, "result": {"message_id": 7}})
        res_ok = runner.invoke(app, ["alert-test", "-m", "hello from pytest"])
    assert res_ok.exit_code == 0
    assert "[OK] telegram" in res_ok.output
    assert token not in res_ok.output


def test_tg_command_formatting_and_parser():
    from nabot.runtime.tg_bot import format_positions_message, format_status_message, parse_command

    assert parse_command("/pos") == "/pos"
    assert parse_command("/pos@my_nabot_bot extra") == "/pos"
    assert parse_command("/STATUS") == "/status"
    assert parse_command("hello") is None
    assert parse_command("") is None

    empty_snap = {
        "running": True,
        "engine": {"demo": True},
        "account_summary": {"total_equity_usd": 1000.0, "available_usdt": 1000.0},
        "account_positions": {"okx_perpetual": []},
        "health": {"ws": {"private": {"connected": True, "last_recv_age_s": 2.0}}, "reconcile_ok": True, "loop_lag_ms": 12.5},
    }
    empty_pos_msg = format_positions_message(empty_snap, bot_name="nabot")
    assert "DEMO" in empty_pos_msg
    assert "当前无永续净持仓" in empty_pos_msg

    rich_snap = {
        "running": True,
        "engine": {"demo": False},
        "account_summary": {"total_equity_usd": 5234.56, "available_usdt": 2100.0},
        "account_positions": {
            "okx_perpetual": [
                {
                    "trading_pair": "BTC-USDT",
                    "side": "LONG",
                    "amount": 0.05,
                    "entry_price": 95000.0,
                    "mark_price": 96000.0,
                    "unrealized_pnl": 50.0,
                    "leverage": 5.0,
                },
                {
                    "trading_pair": "ETH-USDT",
                    "side": "SHORT",
                    "amount": 1.0,
                    "entry_price": 3200.0,
                    "mark_price": 3250.0,
                    "unrealized_pnl": -50.0,
                    "leverage": 3.0,
                },
            ]
        },
        "health": {
            "ws": {
                "private": {"connected": True, "last_recv_age_s": 1.2},
                "public": {"connected": True, "last_recv_age_s": 0.5},
                "candles": {"connected": False, "last_recv_age_s": 70.0},
            },
            "reconcile_ok": True,
            "loop_lag_ms": 8.4,
            "order_failures_1h": 0,
            "drawdown_halted": False,
        },
        "v31_portfolio": {
            "version": "V7_CEX_ADR_Blend65",
            "virtual_open_count": 1,
            "xsec_legs": 10,
            "xsec_long_count": 5,
            "xsec_short_count": 5,
            "carry_active": True,
            "carry_pairs": ["SOL-USDT"],
            "managed_spot_usd": {"SOL-USDT": 450.0},
            "virtual_books_detail": [
                {"pair": "BTC-USDT", "book": "SWING", "side": "BUY", "qty": 0.05, "entry": 95000.0, "upnl": 50.0, "tp1": True, "tp2": False, "soft_be": True}
            ],
            "vol_target": {"target_vol": 0.32, "est_ann_vol": 0.28, "scale": 1.14, "eff_gross_lev": 1.85, "max_gross_lev": 3.5},
        },
    }
    pos_msg = format_positions_message(rich_snap, bot_name="conf_okx_multi")
    assert "5,234.56 USDT" in pos_msg
    assert "总杠杆 1.85x" in pos_msg
    assert "BTC 5x" in pos_msg
    assert "ETH 3x" in pos_msg
    assert "Carry 现货: SOL $450" in pos_msg
    assert "[TP1/BE]" in pos_msg

    status_msg = format_status_message(rich_snap, bot_name="conf_okx_multi", started_at=None)
    assert "RUNNING" in status_msg
    assert "private:OK" in status_msg
    assert "candles:DOWN" in status_msg
    assert "V7_CEX_ADR_Blend65" in status_msg


@pytest.mark.asyncio
async def test_tg_command_listener_allowlist_and_reply(monkeypatch):
    import aiohttp
    from nabot.runtime.tg_bot import TelegramCommandListener

    monkeypatch.setenv("NABOT_TELEGRAM_COMMANDS", "0")
    assert TelegramCommandListener.commands_enabled_from_env() is False
    monkeypatch.setenv("NABOT_TELEGRAM_COMMANDS", "1")
    assert TelegramCommandListener.commands_enabled_from_env() is True

    token = "777888:LISTENER_TOK"
    snap = {
        "running": True,
        "engine": {"demo": False},
        "account_summary": {"total_equity_usd": 1200.0, "available_usdt": 800.0},
        "account_positions": {
            "okx_perpetual": [
                {"trading_pair": "SOL-USDT", "side": "LONG", "amount": 2.0, "entry_price": 180.0, "mark_price": 185.0, "unrealized_pnl": 10.0, "leverage": 3.0}
            ]
        },
        "health": {"ws": {}, "reconcile_ok": True, "loop_lag_ms": 5.0},
    }
    listener = TelegramCommandListener(
        bot_name="nabot",
        token=token,
        allowed_chat_id="12345",
        snapshot_provider=lambda: snap,
    )
    send_url = f"https://api.telegram.org/bot{token}/sendMessage"
    with aioresponses() as mocked:
        mocked.post(send_url, payload={"ok": True, "result": {"message_id": 1}})
        async with aiohttp.ClientSession() as session:
            # Unauthorized chat must be ignored with no POST
            ok_unauth = await listener.handle_update(
                {"update_id": 1, "message": {"chat": {"id": 99999}, "text": "/pos"}},
                session=session,
            )
            assert ok_unauth is False
            assert len(mocked.requests) == 0

            # Authorized chat receives /pos reply
            ok_auth = await listener.handle_update(
                {"update_id": 2, "message": {"chat": {"id": 12345}, "text": "/pos@my_bot", "message_thread_id": 7}},
                session=session,
            )
            assert ok_auth is True

        req = mocked.requests[("POST", URL(send_url))][0]
        body = req.kwargs["json"]
        assert body["chat_id"] == "12345"
        assert body["message_thread_id"] == 7
        assert "SOL 3x" in body["text"]
        assert "+10.00" in body["text"]


@pytest.mark.asyncio
async def test_daily_report_schedule_format_and_dedup(tmp_path: Path, monkeypatch):
    from datetime import datetime, timedelta, timezone
    from nabot.runtime.daily_report import (
        DAILY_REPORT_STATE_KEY,
        DailyReportScheduler,
        collect_24h_stats,
        format_daily_report,
        parse_report_time,
        resolve_report_tz,
        seconds_until_next_report,
    )
    from nabot.storage.db import LedgerDB

    # Default time is 23:00; supports disabling
    monkeypatch.delenv("NABOT_DAILY_REPORT_TIME", raising=False)
    assert parse_report_time() == (23, 0)
    assert parse_report_time("08:30") == (8, 30)
    assert parse_report_time("off") is None
    assert parse_report_time("0") is None

    # Exact Beijing UTC+8 timing math: 14:30 UTC == 22:30 BJT -> 30 min to 23:00 BJT
    tz = resolve_report_tz("Asia/Shanghai")
    now_before = datetime(2026, 12, 28, 14, 30, 0, tzinfo=timezone.utc)
    delay1, target1 = seconds_until_next_report(23, 0, tz=tz, now=now_before)
    assert delay1 == 1800.0
    assert target1.hour == 23 and target1.minute == 0 and target1.day == 28

    # 15:01 UTC == 23:01 BJT -> next day 23:00 BJT
    now_after = datetime(2026, 12, 28, 15, 1, 0, tzinfo=timezone.utc)
    delay2, target2 = seconds_until_next_report(23, 0, tz=tz, now=now_after)
    assert delay2 == (timedelta(hours=23, minutes=59)).total_seconds()
    assert target2.day == 29

    # Ledger 24h stats + persisted dedup + equity delta
    db = LedgerDB(db_path=tmp_path / "dr.sqlite")
    try:
        import time as _t

        now_ts = _t.time()
        db.record_funding_payment(trading_pair="BTC-USDT", rate=0.0001, amount=-1.50, timestamp_s=now_ts - 3600)
        db.record_funding_payment(trading_pair="ETH-USDT", rate=-0.0001, amount=0.75, timestamp_s=now_ts - 7200)
        stats = collect_24h_stats(db)
        assert stats["trades"] == 0
        assert abs(stats["funding_usd"] - (-0.75)) < 1e-9

        snap = {
            "running": True,
            "engine": {"demo": False},
            "account_summary": {"total_equity_usd": 5100.0, "available_usdt": 3000.0},
            "account_positions": {
                "okx_perpetual": [
                    {"trading_pair": "BTC-USDT", "side": "LONG", "amount": 0.02, "entry_price": 95000.0, "mark_price": 96000.0, "unrealized_pnl": 20.0, "leverage": 3.0}
                ]
            },
            "health": {"ws": {"private": {"connected": True}}, "reconcile_ok": True, "order_failures_1h": 1},
        }
        report_dt = datetime(2026, 12, 28, 23, 0, 0, tzinfo=tz)
        body = format_daily_report(snap, bot_name="nabot", report_dt=report_dt, stats_24h=stats, prev_equity_usd=5000.0)
        assert "+100.00 USDT (+2.00%)" in body
        assert "资金费 -0.75 USDT" in body
        assert "北京时间" in body
        assert "BTC 3x" in body
        assert "下单失败(1h) 1" in body

        # Scheduler sends once per day and persists last_date & equity
        alerter = AlertDispatcher(bot_name="nabot", telegram_token="tok", telegram_chat_id="123")
        alerter.send_detailed = AsyncMock(return_value={"telegram": (True, "HTTP 200")})
        sched = DailyReportScheduler(
            bot_name="nabot",
            alerts=alerter,
            snapshot_provider=lambda: snap,
            ledger=db,
            report_time=(23, 0),
            tz=tz,
        )
        assert await sched.send_report_now(report_dt=report_dt) is True
        assert await sched.send_report_now(report_dt=report_dt) is False
        assert alerter.send_detailed.await_count == 1
        saved = db.get_runtime_state(DAILY_REPORT_STATE_KEY)
        assert saved == {"last_date": "2026-12-28", "last_equity_usd": 5100.0}

        # Next restart on the same day must not double-send
        sched2 = DailyReportScheduler(
            bot_name="nabot",
            alerts=alerter,
            snapshot_provider=lambda: snap,
            ledger=db,
            report_time=(23, 0),
            tz=tz,
        )
        sched2._load_state()
        assert await sched2.send_report_now(report_dt=report_dt) is False
    finally:
        db.close()


def test_cli_alert_test_daily_report(tmp_path: Path, monkeypatch):
    # CLI preview flag works with mock Telegram
    monkeypatch.setenv("OKX_TRADER_ROOT", str(tmp_path))
    token = "333444:DR_CLI_TOK"
    monkeypatch.setenv("NABOT_TELEGRAM_BOT_TOKEN", token)
    monkeypatch.setenv("NABOT_TELEGRAM_CHAT_ID", "555666")
    runner = CliRunner()
    with aioresponses() as mocked:
        mocked.post(f"https://api.telegram.org/bot{token}/sendMessage", payload={"ok": True, "result": {"message_id": 9}})
        res = runner.invoke(app, ["alert-test", "--daily-report"])
    assert res.exit_code == 0
    assert "[OK] telegram" in res.output
    req = mocked.requests[("POST", URL(f"https://api.telegram.org/bot{token}/sendMessage"))][0]
    assert "每日持仓日报预览" in req.kwargs["json"]["text"]
    assert "北京时间" in req.kwargs["json"]["text"]
