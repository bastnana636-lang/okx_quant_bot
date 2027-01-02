"""Tests for Telegram read-only group access and Bot-to-Bot reply routing."""

from __future__ import annotations

from unittest.mock import MagicMock

import aiohttp
import pytest
from aioresponses import aioresponses
from yarl import URL

from nabot.runtime.tg_bot import TelegramCommandListener


def _make_snapshot() -> dict:
    return {
        "running": True,
        "paused": False,
        "equity_usd": 10000.0,
        "positions": [],
        "spot_positions": [],
    }


@pytest.mark.asyncio
async def test_readonly_group_allows_positions_and_replies_to_message():
    token = "123456:TEST_TOKEN"
    on_pause = MagicMock()
    on_resume = MagicMock()
    on_flatten = MagicMock()
    listener = TelegramCommandListener(
        bot_name="nabot",
        token=token,
        allowed_chat_id="111",
        readonly_chat_ids=["-100222333"],
        snapshot_provider=_make_snapshot,
        on_pause=on_pause,
        on_resume=on_resume,
        on_flatten=on_flatten,
    )
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    update = {
        "update_id": 1,
        "message": {
            "message_id": 77,
            "chat": {"id": -100222333, "type": "supergroup"},
            "from": {"id": 9165572712, "is_bot": True, "username": "bastnana_read_bot"},
            "text": "/positions@bastnana_bot",
        },
    }
    with aioresponses() as mocked:
        mocked.post(url, payload={"ok": True, "result": {"message_id": 78}})
        async with aiohttp.ClientSession() as session:
            handled = await listener.handle_update(update, session=session)

    assert handled is True
    req = mocked.requests[("POST", URL(url))][0]
    body = req.kwargs["json"]
    assert body["chat_id"] == "-100222333"
    assert body["reply_to_message_id"] == 77
    assert body["allow_sending_without_reply"] is True
    on_pause.assert_not_called()
    on_resume.assert_not_called()
    on_flatten.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("cmd_text", ["/pause", "/resume", "/flatten", "/flatten CONFIRM ABC123", "/logs", "/logs all"])
async def test_readonly_group_blocks_mutating_and_log_commands(cmd_text: str):
    token = "123456:TEST_TOKEN"
    on_pause = MagicMock()
    on_resume = MagicMock()
    on_flatten = MagicMock()
    listener = TelegramCommandListener(
        bot_name="nabot",
        token=token,
        allowed_chat_id="111",
        readonly_chat_ids=["-100222333"],
        snapshot_provider=_make_snapshot,
        on_pause=on_pause,
        on_resume=on_resume,
        on_flatten=on_flatten,
    )
    update = {
        "update_id": 2,
        "message": {
            "message_id": 88,
            "chat": {"id": -100222333, "type": "supergroup"},
            "from": {"id": 9165572712, "is_bot": True, "username": "bastnana_read_bot"},
            "text": cmd_text,
        },
    }
    with aioresponses() as mocked:
        async with aiohttp.ClientSession() as session:
            handled = await listener.handle_update(update, session=session)

    assert handled is False
    assert len(mocked.requests) == 0
    on_pause.assert_not_called()
    on_resume.assert_not_called()
    on_flatten.assert_not_called()


@pytest.mark.asyncio
async def test_readonly_group_blocks_logs_callback_and_unknown_chat():
    token = "123456:TEST_TOKEN"
    listener = TelegramCommandListener(
        bot_name="nabot",
        token=token,
        allowed_chat_id="111",
        readonly_chat_ids=["-100222333"],
        snapshot_provider=_make_snapshot,
    )
    cb_url = f"https://api.telegram.org/bot{token}/answerCallbackQuery"
    logs_cb = {
        "update_id": 3,
        "callback_query": {
            "id": "cb-1",
            "data": "nav:logs",
            "message": {"message_id": 10, "chat": {"id": -100222333, "type": "supergroup"}},
        },
    }
    unknown_msg = {
        "update_id": 4,
        "message": {
            "message_id": 11,
            "chat": {"id": -999999, "type": "supergroup"},
            "text": "/pos",
        },
    }
    with aioresponses() as mocked:
        mocked.post(cb_url, payload={"ok": True})
        async with aiohttp.ClientSession() as session:
            assert await listener.handle_update(logs_cb, session=session) is False
            assert await listener.handle_update(unknown_msg, session=session) is False


def test_readonly_chat_ids_from_env(monkeypatch):
    monkeypatch.setenv("NABOT_TELEGRAM_READONLY_CHAT_IDS", " -1001 , -1002 , ")
    assert TelegramCommandListener.readonly_chat_ids_from_env() == frozenset({"-1001", "-1002"})
    monkeypatch.delenv("NABOT_TELEGRAM_READONLY_CHAT_IDS", raising=False)
    assert TelegramCommandListener.readonly_chat_ids_from_env() == frozenset()
