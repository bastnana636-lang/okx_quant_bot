"""Live-vs-Backtest Parity, Sleeve Attribution & TCA Audit Script.

Reads ``EquitySnapshot``, ``SleeveAttribution``, ``ExecutionTca``, ``TradeFill``,
and ``FundingPayment`` from the runtime SQLite ledger and prints a concise
health/parity report (or JSON with ``--json``).

Usage:
    python -m scripts.audit_live_parity --db data/conf_okx_multi.sqlite --days 14 [--json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from nabot.runtime import state as bot_state
from nabot.storage.db import LedgerDB

# Reference transaction-cost benchmarks from V10 backtest (bps per leg)
V10_REF_BASE_SLIP_BPS = 2.0
V10_REF_STRESS_SLIP_BPS = 5.0


def _compute_equity_metrics(snaps: List[Any]) -> Dict[str, Any]:
    if not snaps:
        return {"hours": 0}
    eqs = [float(s.equity_usd) for s in snaps if float(s.equity_usd) > 0]
    if not eqs:
        return {"hours": 0}
    start_eq = eqs[0]
    end_eq = eqs[-1]
    total_ret = (end_eq / start_eq) - 1.0 if start_eq > 0 else 0.0

    peak = eqs[0]
    max_dd = 0.0
    for eq in eqs:
        if eq > peak:
            peak = eq
        if peak > 0:
            dd = (peak - eq) / peak
            if dd > max_dd:
                max_dd = dd

    rets: List[float] = []
    for i in range(1, len(eqs)):
        if eqs[i - 1] > 0:
            rets.append((eqs[i] / eqs[i - 1]) - 1.0)

    ann_vol: Optional[float] = None
    sharpe: Optional[float] = None
    if len(rets) >= 72:
        mean_r = sum(rets) / len(rets)
        var_r = sum((r - mean_r) ** 2 for r in rets) / len(rets)
        std_r = math.sqrt(var_r)
        ann_vol = std_r * math.sqrt(8760.0)
        if std_r > 0:
            sharpe = (mean_r / std_r) * math.sqrt(8760.0)

    gross_levs = [float(s.gross_lev or 0.0) for s in snaps]
    vol_scales = [float(s.vol_scale or 1.0) for s in snaps]
    return {
        "hours": len(snaps),
        "start_ts_ms": int(snaps[0].hour_ts),
        "end_ts_ms": int(snaps[-1].hour_ts),
        "start_equity_usd": round(start_eq, 2),
        "end_equity_usd": round(end_eq, 2),
        "total_return_pct": round(total_ret * 100.0, 3),
        "max_drawdown_pct": round(max_dd * 100.0, 3),
        "ann_vol_pct": round(ann_vol * 100.0, 2) if ann_vol is not None else None,
        "sharpe": round(sharpe, 2) if sharpe is not None else None,
        "avg_gross_lev": round(sum(gross_levs) / len(gross_levs), 3),
        "avg_vol_scale": round(sum(vol_scales) / len(vol_scales), 3),
    }


def build_parity_report(db_path: str, days: float = 14.0) -> Dict[str, Any]:
    ledger = LedgerDB(db_path=db_path)
    try:
        snaps = ledger.get_equity_snapshots(days=days)
        attr = ledger.get_sleeve_attribution(days=days)
        tca = ledger.get_execution_tca_summary(days=days)
        fills = ledger.get_trades(days=days)
        fundings = ledger.get_funding_payments(days=days)
    finally:
        ledger.close()

    total_vol = sum(float(f.amount) * float(f.price) for f in fills) if fills else 0.0
    total_fees = sum(float(f.trade_fee_in_quote or 0.0) for f in fills) if fills else 0.0
    total_funding = sum(float(fp.amount or 0.0) for fp in fundings) if fundings else 0.0

    ws = tca.get("weighted_slippage_bps")
    slip_flag = "n/a"
    if ws is not None:
        if float(ws) <= V10_REF_BASE_SLIP_BPS:
            slip_flag = "PASS (<= 2bps ref)"
        elif float(ws) <= V10_REF_STRESS_SLIP_BPS:
            slip_flag = "WARN (2..5bps)"
        else:
            slip_flag = "HIGH (> 5bps stress)"

    erc_delta: Optional[float] = None
    if "erc_shadow" in attr:
        live_sum = sum(
            float(v.get("pnl_usd", 0.0))
            for k, v in attr.items()
            if k not in ("erc_shadow", "tsmom")
        )
        erc_delta = round(float(attr["erc_shadow"]["pnl_usd"]) - live_sum, 4)

    return {
        "db_path": db_path,
        "window_days": days,
        "equity": _compute_equity_metrics(snaps),
        "sleeve_attribution": attr,
        "erc_shadow_vs_live_pnl_usd": erc_delta,
        "tca": tca,
        "slippage_vs_v10_ref": slip_flag,
        "ledger_activity": {
            "fills": len(fills),
            "volume_usd": round(total_vol, 2),
            "fees_usd": round(total_fees, 4),
            "funding_usd": round(total_funding, 4),
            "net_cost_drag_usd": round(total_funding - total_fees, 4),
        },
    }


def _print_report(report: Dict[str, Any]) -> None:
    eq = report["equity"]
    print(f"=== Nabot Live Parity Audit ({report['window_days']:g}d) ===")
    print(f"DB: {report['db_path']}")
    if eq.get("hours", 0) == 0:
        print("\nNo EquitySnapshot rows found yet. Run the engine across at least one UTC hour boundary to begin tracking.")
    else:
        print(
            f"\n[Equity Curve] hours={eq['hours']} | "
            f"${eq['start_equity_usd']:,.2f} -> ${eq['end_equity_usd']:,.2f} "
            f"({eq['total_return_pct']:+.2f}%) | MaxDD {eq['max_drawdown_pct']:.2f}%"
        )
        print(
            f"  Avg gross={eq['avg_gross_lev']:.2f}x | Avg vol_scale={eq['avg_vol_scale']:.3f} | "
            f"AnnVol={eq['ann_vol_pct'] if eq['ann_vol_pct'] is not None else 'warmup(<72h)'} | "
            f"Sharpe={eq['sharpe'] if eq['sharpe'] is not None else 'warmup(<72h)'}"
        )

    attr = report.get("sleeve_attribution") or {}
    print("\n[Sleeve Attribution]")
    if not attr:
        print("  (no rows yet)")
    else:
        for sl, vals in sorted(attr.items()):
            print(
                f"  {sl:<14} pnl={vals['pnl_usd']:+10.2f} USDT | "
                f"cum={vals['cum_pnl_usd']:+10.2f} | avg_gross=${vals['avg_gross_usd']:10,.2f} ({vals['hours']}h)"
            )
        if report.get("erc_shadow_vs_live_pnl_usd") is not None:
            print(f"  ERC Shadow vs Live delta: {report['erc_shadow_vs_live_pnl_usd']:+.2f} USDT")

    tca = report.get("tca") or {}
    print("\n[Execution TCA]")
    if int(tca.get("total_orders") or 0) == 0:
        print("  (no rows yet)")
    else:
        mf = tca.get("maker_fill_rate")
        ws = tca.get("weighted_slippage_bps")
        print(
            f"  Orders={tca['total_orders']} (filled={tca['filled_orders']}) | "
            f"Maker={tca['maker_fills']}/{tca['maker_attempts']} "
            f"({f'{mf*100:.1f}%' if mf is not None else 'n/a'}) | timeouts={tca['maker_timeouts']}"
        )
        print(
            f"  Weighted slippage={f'{ws:+.2f}bps' if ws is not None else 'n/a'} "
            f"[{report['slippage_vs_v10_ref']}]"
        )

    la = report["ledger_activity"]
    print(
        f"\n[Ledger Activity] fills={la['fills']} | vol=${la['volume_usd']:,.2f} | "
        f"fees=-${la['fees_usd']:.4f} | funding={la['funding_usd']:+.4f} | net_drag={la['net_cost_drag_usd']:+.4f} USDT"
    )


def format_telegram_html(report: Dict[str, Any]) -> str:
    """Format parity audit report as compact Telegram HTML (no network send)."""
    import html as _html

    eq = report.get("equity") or {}
    tca = report.get("tca") or {}
    la = report.get("ledger_activity") or {}
    lines = [f"<b>📋 Nabot Parity 周报 ({report['window_days']:g}d)</b>"]
    if eq.get("hours", 0) > 0:
        lines.append(
            f"净值: ${eq['start_equity_usd']:,.2f} → <b>${eq['end_equity_usd']:,.2f}</b> "
            f"({eq['total_return_pct']:+.2f}%) | MaxDD {eq['max_drawdown_pct']:.2f}%"
        )
    else:
        lines.append("净值快照: 暂无 (等待跨整点)")
    attr = report.get("sleeve_attribution") or {}
    if attr:
        lines.append("<pre>")
        lines.append(f"{'SLEEVE':<12} {'PNL':>9}")
        for sl, vals in sorted(attr.items()):
            lines.append(f"{_html.escape(sl):<12} {float(vals['pnl_usd']):>+9.2f}")
        lines.append("</pre>")
        if report.get("erc_shadow_vs_live_pnl_usd") is not None:
            lines.append(f"ERC Shadow vs Live: <code>{report['erc_shadow_vs_live_pnl_usd']:+.2f} USDT</code>")
    if int(tca.get("total_orders") or 0) > 0:
        mf = tca.get("maker_fill_rate")
        ws = tca.get("weighted_slippage_bps")
        lines.append(
            f"TCA: Maker={f'{mf*100:.1f}%' if mf is not None else 'n/a'} | "
            f"滑点={f'{ws:+.2f}bps' if ws is not None else 'n/a'} ({_html.escape(report['slippage_vs_v10_ref'])})"
        )
    lines.append(
        f"成交 {la.get('fills', 0)} 笔 (${la.get('volume_usd', 0):,.0f}) | "
        f"费用 -${la.get('fees_usd', 0):.2f} | 资金费 {la.get('funding_usd', 0):+.2f}"
    )
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Audit live equity, sleeve attribution, and TCA vs V10 benchmarks.")
    parser.add_argument("--db", default=None, help="Path to SQLite ledger (default: auto-resolved runtime DB).")
    parser.add_argument("--days", type=float, default=14.0, help="Lookback window in days (default: 14).")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    parser.add_argument("--telegram-html", action="store_true", dest="tg_html", help="Emit Telegram HTML summary.")
    args = parser.parse_args(argv)

    db_path = args.db or bot_state.resolve_db_path()
    if not db_path or not Path(db_path).is_file():
        print(f"SQLite ledger not found: {db_path or '(none)'}", file=sys.stderr)
        return 1

    report = build_parity_report(db_path, days=args.days)
    if args.as_json:
        print(json.dumps(report, indent=2))
    elif args.tg_html:
        print(format_telegram_html(report))
    else:
        _print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
