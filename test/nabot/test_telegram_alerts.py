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
    assert "<code>5,234.56</code> USDT" in pos_msg
    assert "杠杆 <code>1.85x</code>" in pos_msg
    assert "<pre>" in pos_msg
    assert "L 5x" in pos_msg
    assert "S 3x" in pos_msg
    assert "Carry 现货</b>: SOL <code>$450</code>" in pos_msg
    assert "<blockquote expandable>" in pos_msg
    assert "TP1/BE" in pos_msg

    # Mobile-friendly table line widths (<= 40 chars inside <pre>)
    import re
    for block in re.findall(r"<pre>(.*?)</pre>", pos_msg, flags=re.S):
        for ln in block.splitlines():
            assert len(ln) <= 40, f"Table line too wide ({len(ln)}): {ln!r}"

    # Plain-text fallback preserves clean non-HTML formatting (used by daily_report.py)
    plain_pos_msg = format_positions_message(rich_snap, bot_name="conf_okx_multi", html=False)
    assert "<b>" not in plain_pos_msg
    assert "BTC 5x" in plain_pos_msg
    assert "Carry 现货: SOL $450" in plain_pos_msg

    status_msg = format_status_message(rich_snap, bot_name="conf_okx_multi", started_at=None)
    assert "<b>RUNNING</b>" in status_msg
    assert "<blockquote>" in status_msg
    assert "private:✅" in status_msg
    assert "candles:❌" in status_msg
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
        assert body["parse_mode"] == "HTML"
        assert "reply_markup" in body
        assert "inline_keyboard" in body["reply_markup"]
        assert "SOL" in body["text"]
        assert "L 3x" in body["text"]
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


@pytest.mark.asyncio
async def test_equity_drop_sl_guard_and_v31_drawdown_alerts():
    from collections import deque
    from nabot.runtime.engine import SL_GUARD_MISMATCH_ALERT_S, TradingEngine

    engine = object.__new__(TradingEngine)
    engine.alerts = MagicMock()
    engine.alerts.equity_drop_1h_pct = 5.0
    engine._equity_history = deque()
    engine._last_equity_sample_at = 0.0
    engine._sl_mismatch_since = None
    engine._sl_mismatch_alerted = False
    engine._drawdown_halted = False
    engine._exit_code = 0
    engine._max_global_pnl = Decimal("0")
    engine._max_global_equity_usd = Decimal("0")
    engine._base_realized_pnl = {}
    engine._save_drawdown_state = MagicMock()
    engine.request_stop = MagicMock()
    engine.bot_config = types.SimpleNamespace(max_controller_drawdown_quote=None, max_global_drawdown_quote=90.0)
    engine.coordinator = types.SimpleNamespace(controllers={}, get_structured_status=lambda: {"controllers": {}})
    engine.v31_router = types.SimpleNamespace(
        is_managed_pair=lambda p: True,
        disaster_algos={"BTC-USDT": ("a1", Decimal("40000"))},
    )
    engine.position_manager = MagicMock()

    eq_box = [Decimal("500")]
    pos_btc = types.SimpleNamespace(trading_pair="BTC-USDT", amount=Decimal("0.01"))
    pos_eth = types.SimpleNamespace(trading_pair="ETH-USDT", amount=Decimal("0.1"))
    engine.okx = types.SimpleNamespace(
        get_total_equity_usd=lambda: eq_box[0],
        account_positions={"BTC": pos_btc, "ETH": pos_eth},
    )

    # 1) 1h equity drop >= 5% triggers ERROR alert
    engine._check_equity_drop_alert(1000.0)
    assert engine.alerts.notify.call_count == 0
    eq_box[0] = Decimal("470")  # -6% drop
    engine._check_equity_drop_alert(1035.0)
    assert engine.alerts.notify.call_args.args[0] == "ERROR"
    assert "6.00%" in engine.alerts.notify.call_args.args[1]

    # 2) SL guard mismatch persists > threshold -> WARNING -> RESOLVED when restored
    engine.alerts.reset_mock()
    engine._check_sl_guard_mismatch_alert(2000.0)
    assert engine.alerts.notify.call_count == 0
    engine._check_sl_guard_mismatch_alert(2000.0 + SL_GUARD_MISMATCH_ALERT_S + 1)
    assert engine.alerts.notify.call_args.args[0] == "WARNING"
    assert "1/2" in engine.alerts.notify.call_args.args[1]
    assert "ETH-USDT" in engine.alerts.notify.call_args.args[2]

    engine.v31_router.disaster_algos["ETH-USDT"] = ("a2", Decimal("1200"))
    engine._check_sl_guard_mismatch_alert(2090.0)
    assert engine.alerts.notify.call_args.args[0] == "RESOLVED"

    # 3) V3.1 global equity drawdown halt
    engine.alerts.reset_mock()
    eq_box[0] = Decimal("500")
    await engine._check_drawdown_limits()
    assert engine._max_global_equity_usd == Decimal("500")
    assert engine._drawdown_halted is False
    eq_box[0] = Decimal("405")  # -95 > 90 limit
    await engine._check_drawdown_limits()
    assert engine._drawdown_halted is True
    engine.request_stop.assert_called_once()
    assert engine.alerts.notify.call_args.args[0] == "CRITICAL"


def test_tg_pnl_logs_and_enhanced_status(tmp_path: Path):
    import time as _t
    from nabot.runtime.tg_bot import (
        format_logs_message,
        format_pnl_message,
        format_status_message,
        parse_command_and_arg,
    )
    from nabot.storage.db import LedgerDB

    assert parse_command_and_arg("/logs@my_bot all 10") == ("/logs", "all 10")

    log_file = tmp_path / "logs_nabot.log"
    log_file.write_text(
        "\n".join([
            "2026-12-28 00:01:00 - 1 - test - INFO - normal info",
            "2026-12-28 00:02:00 - 1 - test - WARNING - minor warn token=SECRET123",
            "2026-12-28 00:03:00 - 1 - test - ERROR - something broke",
        ]) + "\n",
        encoding="utf-8",
    )
    warn_only = format_logs_message(
        bot_name="nabot",
        arg="",
        log_path=log_file,
        redact_fn=lambda s: s.replace("SECRET123", "***"),
    )
    assert "normal info" not in warn_only
    assert "minor warn" in warn_only
    assert "SECRET123" not in warn_only
    assert "***" in warn_only
    assert "something broke" in warn_only

    all_logs = format_logs_message(bot_name="nabot", arg="all 5", log_path=log_file)
    assert "normal info" in all_logs

    db = LedgerDB(db_path=tmp_path / "pnl.sqlite")
    try:
        db.record_funding_payment(trading_pair="BTC-USDT", rate=0.0001, amount=-2.0, timestamp_s=_t.time() - 600)
        snap = {
            "running": True,
            "engine": {"demo": False},
            "account_summary": {"total_equity_usd": 450.0, "available_usdt": 110.0},
            "account_positions": {
                "okx_perpetual": [
                    {"trading_pair": "BTC-USDT", "side": "LONG", "amount": 0.01, "entry_price": 50000.0, "mark_price": 50500.0, "unrealized_pnl": 5.0, "leverage": 5.0}
                ]
            },
            "health": {
                "ws": {"private": {"connected": True, "last_recv_age_s": 1.0}},
                "reconcile_ok": True,
                "loop_lag_ms": 12.0,
                "order_failures_1h": 0,
                "sl_guards": {"guarded": 8, "total": 8},
                "peak_equity_usd": 460.0,
                "max_global_drawdown_quote": 90.0,
            },
            "v31_portfolio": {
                "version": "V7_CEX_ADR_Blend65",
                "wide_active_pairs": 34,
                "wide_ready": True,
                "virtual_open_count": 0,
                "xsec_legs": 14,
                "xsec_long_count": 8,
                "xsec_short_count": 6,
                "carry_active": True,
                "carry_pairs": [],
                "onchain": {"ready": True, "assets_covered": 19, "adr_assets": 19, "cex_nf_z3": 0.1, "cex_sply_7d": -0.0276},
                "vol_target": {"target_vol": 0.32, "est_ann_vol": None, "scale": 1.0, "eff_gross_lev": 0.64, "max_gross_lev": 3.5},
            },
        }
        pnl_msg = format_pnl_message(snap, bot_name="nabot", ledger=db)
        assert "<code>450.00</code> USDT" in pnl_msg
        assert "<code>-10.00</code>" in pnl_msg
        assert "<pre>" in pnl_msg
        assert "-2.00" in pnl_msg
        assert "▓" in pnl_msg or "░" in pnl_msg

        status_msg = format_status_message(snap, bot_name="nabot", log_path=log_file)
        assert "SL Guards: ✅ <code>8/8</code>" in status_msg
        assert "Wide <code>34</code> (ready)" in status_msg
        assert "OnChain <code>READY</code>" in status_msg
        assert "CEX Z3 <code>+0.10</code>" in status_msg
        assert "Sply7d <code>-2.76%</code>" in status_msg
        assert "日志错误 <code>1</code>" in status_msg
    finally:
        db.close()


@pytest.mark.asyncio
async def test_tg_html_escaping_and_callback_query_views(tmp_path: Path):
    import aiohttp
    from nabot.runtime.tg_bot import (
        TelegramCommandListener,
        format_logs_message,
        format_positions_message,
        format_status_message,
    )

    # 1) HTML special characters are escaped in bot_name, reconcile error, and log lines
    snap = {
        "running": True,
        "engine": {"demo": False},
        "account_summary": {"total_equity_usd": 1000.0, "available_usdt": 600.0},
        "account_positions": {
            "okx_perpetual": [
                {"trading_pair": "BTC-USDT", "side": "LONG", "amount": 0.01, "entry_price": 90000.0, "mark_price": 91000.0, "unrealized_pnl": 10.0, "leverage": 5.0}
            ]
        },
        "health": {
            "ws": {"private": {"connected": True, "last_recv_age_s": 1.0}},
            "reconcile_ok": False,
            "last_reconcile_error": "a < b & c > d",
            "loop_lag_ms": 5.0,
        },
        "v31_portfolio": {
            "virtual_books_detail": [
                {"pair": "BTC-USDT", "book": "SWING", "side": "BUY", "qty": 0.01, "entry": 90000.0, "upnl": 10.0, "tp1": True, "tp2": False, "soft_be": False}
            ],
        },
    }
    st = format_status_message(snap, bot_name="bot<1>&2")
    assert "bot&lt;1&gt;&amp;2" in st
    assert "a &lt; b &amp; c &gt; d" in st

    log_file = tmp_path / "esc.log"
    log_file.write_text("2026-12-28 00:01:00 - 1 - test - ERROR - <bad> & error\n", encoding="utf-8")
    lg = format_logs_message(bot_name="bot<1>", log_path=log_file)
    assert "&lt;bad&gt; &amp; error" in lg
    assert "<blockquote expandable><pre>" in lg

    # 2) Sub-views render cleanly
    pos_detail = format_positions_message(snap, bot_name="nabot", view="detail")
    assert "ENTRY" in pos_detail and "MARK" in pos_detail
    pos_vbooks = format_positions_message(snap, bot_name="nabot", view="vbooks")
    assert "SWING" in pos_vbooks and "TP1" in pos_vbooks

    # 3) callback_query handling: unauthorized ignored, authorized calls editMessageText + answerCallbackQuery
    token = "888999:CB_TEST_TOK"
    listener = TelegramCommandListener(
        bot_name="nabot",
        token=token,
        allowed_chat_id="12345",
        snapshot_provider=lambda: snap,
    )
    edit_url = f"https://api.telegram.org/bot{token}/editMessageText"
    answer_url = f"https://api.telegram.org/bot{token}/answerCallbackQuery"
    with aioresponses() as mocked:
        mocked.post(edit_url, payload={"ok": True, "result": {"message_id": 42}})
        mocked.post(answer_url, payload={"ok": True, "result": True})
        async with aiohttp.ClientSession() as session:
            unauth = await listener.handle_update(
                {"update_id": 10, "callback_query": {"id": "cb0", "data": "nav:pos", "message": {"message_id": 42, "chat": {"id": 99999}}}},
                session=session,
            )
            assert unauth is False
            assert len(mocked.requests) == 0

            ok_cb = await listener.handle_update(
                {"update_id": 11, "callback_query": {"id": "cb1", "data": "nav:pos:detail", "message": {"message_id": 42, "chat": {"id": 12345}}}},
                session=session,
            )
            assert ok_cb is True

        edit_body = mocked.requests[("POST", URL(edit_url))][0].kwargs["json"]
        assert edit_body["chat_id"] == "12345"
        assert edit_body["message_id"] == 42
        assert edit_body["parse_mode"] == "HTML"
        assert "ENTRY" in edit_body["text"] and "MARK" in edit_body["text"]
        assert "reply_markup" in edit_body

        ans_body = mocked.requests[("POST", URL(answer_url))][0].kwargs["json"]
        assert ans_body["callback_query_id"] == "cb1"

    # 4) "message is not modified" HTTP 400 is handled gracefully without error
    with aioresponses() as mocked:
        mocked.post(edit_url, status=400, payload={"ok": False, "description": "Bad Request: message is not modified"})
        mocked.post(answer_url, payload={"ok": True, "result": True})
        async with aiohttp.ClientSession() as session:
            ok_same = await listener.handle_update(
                {"update_id": 12, "callback_query": {"id": "cb2", "data": "nav:status", "message": {"message_id": 42, "chat": {"id": 12345}}}},
                session=session,
            )
            assert ok_same is True
