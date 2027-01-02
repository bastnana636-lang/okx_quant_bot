"""Read-only local web dashboard bound strictly to 127.0.0.1 (V12 Track 5).

Zero trading mutations, zero external CDNs, pure Python ``aiohttp.web`` serving:
- ``/``                 : dark-mode single-page dashboard with inline SVG charts
- ``/api/summary``      : equity, drawdown, ledger activity & ERC shadow delta
- ``/api/equity``       : hourly EquitySnapshot time series
- ``/api/attribution``  : sleeve PnL attribution
- ``/api/tca``          : execution TCA summary
- ``/api/wealth``       : V12 Track 1 Total-Wealth backtest summary (if available)
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from aiohttp import web

from nabot.runtime import state as bot_state
from nabot.storage.db import LedgerDB


def _open_ro_ledger(db_path: str) -> Optional[LedgerDB]:
    if not Path(db_path).is_file():
        return None
    return LedgerDB(db_path=db_path, readonly=True)


def _load_summary_payload(ledger: Optional[LedgerDB], days: float = 30.0) -> Dict[str, Any]:
    if ledger is None:
        return {"tca": {}, "activity": {"fills": 0, "volume_usd": 0.0, "fees_usd": 0.0, "funding_usd": 0.0}}
    tca = ledger.get_execution_tca_summary(days=days)
    fills = ledger.get_trades(days=days)
    funds = ledger.get_funding_payments(days=days)
    vol = sum(abs(float(f.amount) * float(f.price)) for f in fills) if fills else 0.0
    fees = sum(float(f.trade_fee_in_quote or 0.0) for f in fills) if fills else 0.0
    funding = sum(float(fp.amount or 0.0) for fp in funds) if funds else 0.0
    return {
        "tca": tca,
        "activity": {
            "fills": len(fills),
            "volume_usd": round(vol, 2),
            "fees_usd": round(fees, 4),
            "funding_usd": round(funding, 4),
        },
    }


def _load_equity_rows(ledger: Optional[LedgerDB], days: float = 30.0) -> List[Dict[str, Any]]:
    if ledger is None:
        return []
    snaps = ledger.get_equity_snapshots(days=days)
    return [
        {
            "hour_ts": int(s.hour_ts),
            "equity_usd": round(float(s.equity_usd), 2),
            "gross_lev": round(float(s.gross_lev or 0.0), 3),
            "vol_scale": round(float(s.vol_scale or 1.0), 3),
        }
        for s in snaps
    ]


def _load_equity_payload(db_path: str, days: float = 30.0) -> Dict[str, Any]:
    ledger = _open_ro_ledger(db_path)
    try:
        summary = _load_summary_payload(ledger, days=days)
        eq_rows = _load_equity_rows(ledger, days=days)
        attr = ledger.get_sleeve_attribution(days=days) if ledger is not None else {}
    finally:
        if ledger is not None:
            ledger.close()
    return {
        "equity": eq_rows,
        "attribution": attr,
        "tca": summary["tca"],
        "activity": summary["activity"],
    }


def render_index_html() -> str:
    return """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Nabot V12 Read-Only Cockpit</title>
<style>
  body{margin:0;background:#0f172a;color:#e2e8f0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;padding:20px;}
  h1{font-size:20px;margin:0 0 12px;color:#f8fafc;}
  .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin-bottom:16px;}
  .card{background:#1e293b;border:1px solid #334155;border-radius:10px;padding:14px;}
  .label{font-size:12px;color:#94a3b8;margin-bottom:4px;}
  .val{font-size:20px;font-weight:600;color:#38bdf8;}
  .sub{font-size:12px;color:#cbd5e1;margin-top:4px;}
  table{width:100%;border-collapse:collapse;font-size:13px;}
  th,td{padding:6px 8px;border-bottom:1px solid #334155;text-align:left;}
  th{color:#94a3b8;}
  .pos{color:#22c55e;} .neg{color:#ef4444;}
  svg{width:100%;height:180px;display:block;}
  .note{font-size:11px;color:#64748b;margin-top:12px;}
</style>
</head>
<body>
  <h1>Nabot V12 — Local Read-Only Cockpit</h1>
  <div class="grid" id="cards"></div>
  <div class="card" style="margin-bottom:16px;">
    <div class="label">Hourly Equity Curve (SVG)</div>
    <svg id="eq-svg" viewBox="0 0 800 180"></svg>
  </div>
  <div class="grid">
    <div class="card">
      <div class="label">Sleeve Attribution</div>
      <table id="attr-tbl"><thead><tr><th>Sleeve</th><th>PnL (USDT)</th><th>Avg Gross</th></tr></thead><tbody></tbody></table>
    </div>
    <div class="card">
      <div class="label">V12 Total-Wealth Research Snapshot</div>
      <table id="wealth-tbl"><thead><tr><th>Blend</th><th>SR</th><th>CAGR</th><th>MaxDD</th><th>P(beat)</th></tr></thead><tbody></tbody></table>
    </div>
  </div>
  <div class="note">Bound to 127.0.0.1 · Strictly Read-Only · Zero OKX Trading Calls</div>
<script>
async function load(){
  const [sum, eq, attr, wealth] = await Promise.all([
    fetch('/api/summary').then(r=>r.json()),
    fetch('/api/equity').then(r=>r.json()),
    fetch('/api/attribution').then(r=>r.json()),
    fetch('/api/wealth').then(r=>r.json()),
  ]);
  const a = sum.activity || {};
  const t = sum.tca || {};
  document.getElementById('cards').innerHTML = [
    ['Equity Points', `${(eq.rows||[]).length}h`, sum.db_path || ''],
    ['Fills / Volume', `${a.fills||0}`, `$${(a.volume_usd||0).toLocaleString()}`],
    ['Fees / Funding', `-$${(a.fees_usd||0).toFixed(2)}`, `Funding ${(a.funding_usd||0)>=0?'+':''}${(a.funding_usd||0).toFixed(2)}`],
    ['TCA Slippage', t.weighted_slippage_bps != null ? `${t.weighted_slippage_bps} bps` : 'n/a', `Maker fill: ${t.maker_fill_rate != null ? (t.maker_fill_rate*100).toFixed(1)+'%' : 'n/a'}`],
  ].map(([l,v,s])=>`<div class="card"><div class="label">${l}</div><div class="val">${v}</div><div class="sub">${s}</div></div>`).join('');

  const rows = eq.rows || [];
  const svg = document.getElementById('eq-svg');
  if(rows.length >= 2){
    const vals = rows.map(r=>r.equity_usd);
    const min = Math.min(...vals), max = Math.max(...vals);
    const span = Math.max(max-min, 1);
    const pts = vals.map((v,i)=>`${(i/(vals.length-1))*780+10},${165-((v-min)/span)*145}`).join(' ');
    svg.innerHTML = `<polyline fill="none" stroke="#38bdf8" stroke-width="2" points="${pts}"/>`;
  } else {
    svg.innerHTML = `<text x="20" y="95" fill="#94a3b8" font-size="13">No EquitySnapshot rows yet (populated every UTC hour).</text>`;
  }

  const ab = document.querySelector('#attr-tbl tbody');
  const ak = Object.keys(attr.attribution||{});
  ab.innerHTML = ak.length ? ak.map(k=>{
    const v = attr.attribution[k];
    const cls = v.pnl_usd >= 0 ? 'pos' : 'neg';
    return `<tr><td>${k}</td><td class="${cls}">${v.pnl_usd>=0?'+':''}${Number(v.pnl_usd).toFixed(2)}</td><td>$${Number(v.avg_gross_usd||0).toLocaleString()}</td></tr>`;
  }).join('') : '<tr><td colspan="3" style="color:#64748b">No rows yet</td></tr>';

  const wb = document.querySelector('#wealth-tbl tbody');
  const tw = wealth.total_wealth_5y || {};
  const wk = Object.keys(tw);
  wb.innerHTML = wk.length ? wk.map(k=>{
    const v = tw[k];
    const pb = v.p_beat_v10_erc == null ? '--' : (v.p_beat_v10_erc*100).toFixed(1)+'%';
    return `<tr><td>${k}</td><td>${Number(v.sharpe).toFixed(2)}</td><td>${(v.cagr*100).toFixed(1)}%</td><td>${(v.max_dd*100).toFixed(1)}%</td><td>${pb}</td></tr>`;
  }).join('') : '<tr><td colspan="5" style="color:#64748b">Run track1_multi_asset_v12.py</td></tr>';
}
load();
</script>
</body>
</html>"""


def build_dashboard_app(
    db_path: str,
    *,
    wealth_json_path: Optional[str] = "data/exp_v12/track1_results.json",
) -> web.Application:
    app = web.Application()
    shared_ledger: Dict[str, Optional[LedgerDB]] = {"db": _open_ro_ledger(db_path)}

    def _get_ledger() -> Optional[LedgerDB]:
        if shared_ledger["db"] is None and Path(db_path).is_file():
            shared_ledger["db"] = _open_ro_ledger(db_path)
        return shared_ledger["db"]

    async def _cleanup(_app: web.Application) -> None:
        if shared_ledger["db"] is not None:
            shared_ledger["db"].close()
            shared_ledger["db"] = None

    app.on_cleanup.append(_cleanup)

    async def index(_req: web.Request) -> web.Response:
        return web.Response(text=render_index_html(), content_type="text/html")

    async def api_summary(_req: web.Request) -> web.Response:
        data = await asyncio.to_thread(_load_summary_payload, _get_ledger(), 30.0)
        return web.json_response(
            {"db_path": db_path, "activity": data["activity"], "tca": data["tca"]}
        )

    async def api_equity(_req: web.Request) -> web.Response:
        rows = await asyncio.to_thread(_load_equity_rows, _get_ledger(), 30.0)
        return web.json_response({"rows": rows})

    async def api_attribution(_req: web.Request) -> web.Response:
        ledger = _get_ledger()
        attr = await asyncio.to_thread(ledger.get_sleeve_attribution, days=30.0) if ledger is not None else {}
        return web.json_response({"attribution": attr})

    async def api_tca(_req: web.Request) -> web.Response:
        ledger = _get_ledger()
        tca = await asyncio.to_thread(ledger.get_execution_tca_summary, days=30.0) if ledger is not None else {}
        return web.json_response({"tca": tca})

    async def api_wealth(_req: web.Request) -> web.Response:
        if wealth_json_path and Path(wealth_json_path).is_file():
            txt = await asyncio.to_thread(Path(wealth_json_path).read_text, encoding="utf-8")
            return web.json_response(json.loads(txt))
        return web.json_response({})

    app.router.add_get("/", index)
    app.router.add_get("/api/summary", api_summary)
    app.router.add_get("/api/equity", api_equity)
    app.router.add_get("/api/attribution", api_attribution)
    app.router.add_get("/api/tca", api_tca)
    app.router.add_get("/api/wealth", api_wealth)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Nabot V12 local read-only dashboard on 127.0.0.1.")
    parser.add_argument("--db", default=None, help="Path to SQLite ledger.")
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args()
    db_path = args.db or bot_state.resolve_db_path()
    app = build_dashboard_app(db_path)
    web.run_app(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
