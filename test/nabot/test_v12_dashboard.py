"""Unit tests for V12 Track 5 local read-only web dashboard."""

from __future__ import annotations

import asyncio
import json

from aiohttp.test_utils import TestClient, TestServer

from nabot.storage.db import LedgerDB
from nabot.web.dashboard import build_dashboard_app


def test_dashboard_endpoints_read_only(tmp_path):
    db_path = str(tmp_path / "dash.sqlite")
    db = LedgerDB(db_path=db_path)
    db.close()
    wj = tmp_path / "wealth.json"
    wj.write_text(json.dumps({"total_wealth_5y": {"TW_75": {"sharpe": 3.37, "cagr": 1.24, "max_dd": 0.17, "p_beat_v10_erc": 0.99}}}), encoding="utf-8")

    async def _run():
        app = build_dashboard_app(db_path, wealth_json_path=str(wj))
        async with TestClient(TestServer(app)) as cli:
            r = await cli.get("/")
            assert r.status == 200
            txt = await r.text()
            assert "Nabot V12" in txt

            for ep in ("/api/summary", "/api/equity", "/api/attribution", "/api/tca", "/api/wealth"):
                rr = await cli.get(ep)
                assert rr.status == 200
            w = await (await cli.get("/api/wealth")).json()
            assert "TW_75" in w["total_wealth_5y"]

    asyncio.run(_run())
