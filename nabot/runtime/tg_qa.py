"""Offline Natural-Language Ledger QA Assistant for Telegram / CLI (V12 Track 4).

Answers Chinese/English operational questions directly from the local SQLite
ledger (``LedgerDB``) without requiring any external LLM API key.
"""

from __future__ import annotations

import html
import re
from typing import Any, Dict, Optional

from nabot.storage.db import LedgerDB


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=False)


def _extract_days(text: str, default: float = 7.0) -> float:
    m = re.search(r"(\d+)\s*(?:天|日|d|days?)", text, flags=re.IGNORECASE)
    if m:
        val = float(m.group(1))
        return max(1.0, min(365.0, val))
    return default


class LedgerQueryAssistant:
    """Deterministic NL-to-SQLite operational Q&A returning Telegram HTML."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path

    def answer(self, question: str) -> str:
        q = (question or "").strip()
        ql = q.lower()
        days = _extract_days(q, default=7.0)

        ledger = LedgerDB(db_path=self.db_path)
        try:
            if any(k in ql for k in ("erc", "shadow", "风险平价", "影子")):
                return self._answer_erc(ledger, days)
            if any(k in ql for k in ("滑点", "slippage", "tca", "maker", "成交")):
                return self._answer_tca(ledger, days)
            if any(k in ql for k in ("sleeve", "归因", "亏", "赚", "拖后腿", "attribution", "worst", "best")):
                return self._answer_attribution(ledger, days)
            if any(k in ql for k in ("手续费", "资金费", "fee", "funding", "成本")):
                return self._answer_costs(ledger, days)
            return self._answer_overview(ledger, days)
        finally:
            ledger.close()

    def _answer_attribution(self, ledger: LedgerDB, days: float) -> str:
        attr = ledger.get_sleeve_attribution(days=days)
        if not attr:
            return f"<b>📊 过去 {days:g} 天 Sleeve 归因</b>\n暂无小时级归因快照（引擎跨过 UTC 整点后自动记录）。"
        ranked = sorted(
            ((k, v) for k, v in attr.items() if k != "erc_shadow"),
            key=lambda kv: float(kv[1].get("pnl_usd", 0.0)),
        )
        worst_k, worst_v = ranked[0]
        best_k, best_v = ranked[-1]
        lines = [
            f"<b>📊 过去 {days:g} 天 Sleeve 归因</b>",
            f"拖后腿最多: <code>{_esc(worst_k)}</code> ({float(worst_v['pnl_usd']):+.2f} USDT)",
            f"贡献最多: <code>{_esc(best_k)}</code> ({float(best_v['pnl_usd']):+.2f} USDT)",
            "<pre>",
            f"{'SLEEVE':<12} {'PNL':>9} {'GROSS':>9}",
        ]
        for k, v in ranked:
            lines.append(f"{k:<12} {float(v['pnl_usd']):>+9.2f} {float(v['avg_gross_usd']):>9,.0f}")
        lines.append("</pre>")
        return "\n".join(lines)

    def _answer_tca(self, ledger: LedgerDB, days: float) -> str:
        tca = ledger.get_execution_tca_summary(days=days)
        if not tca or int(tca.get("orders", 0) or 0) == 0:
            return f"<b>⚡ 过去 {days:g} 天执行 TCA</b>\n暂无 ExecutionTca 样本。"
        lines = [
            f"<b>⚡ 过去 {days:g} 天执行 TCA</b>",
            f"样本数: {tca.get('orders', 0)} 笔 | 名义额: ${float(tca.get('notional_usd', 0)):,.0f}",
            f"加权滑点: <b>{tca.get('weighted_slippage_bps', '-')} bps</b>",
            f"Maker 成交率: {tca.get('maker_fill_rate_pct', '-')}% | 超时率: {tca.get('timeout_rate_pct', '-')}%",
        ]
        return "\n".join(lines)

    def _answer_erc(self, ledger: LedgerDB, days: float) -> str:
        attr = ledger.get_sleeve_attribution(days=days)
        if "erc_shadow" not in attr:
            return f"<b>⚖️ ERC Shadow 对照 ({days:g}d)</b>\n暂无 <code>erc_shadow</code> 归因记录。"
        erc_pnl = float(attr["erc_shadow"].get("pnl_usd", 0.0))
        live_sum = sum(
            float(v.get("pnl_usd", 0.0))
            for k, v in attr.items()
            if k not in ("erc_shadow", "tsmom")
        )
        diff = erc_pnl - live_sum
        verdict = "ERC 领先" if diff > 0 else ("Live 领先" if diff < 0 else "持平")
        return (
            f"<b>⚖️ ERC Shadow 对照 ({days:g}d)</b>\n"
            f"Live 组合: <code>{live_sum:+.2f} USDT</code>\n"
            f"ERC Shadow: <code>{erc_pnl:+.2f} USDT</code>\n"
            f"差额: <b>{diff:+.2f} USDT</b> ({verdict})"
        )

    def _answer_costs(self, ledger: LedgerDB, days: float) -> str:
        fills = ledger.get_trades(days=days)
        funds = ledger.get_funding_payments(days=days)
        vol = sum(abs(float(f.amount) * float(f.price)) for f in fills)
        fees = sum(float(f.trade_fee_in_quote or 0.0) for f in fills)
        funding = sum(float(fp.amount or 0.0) for fp in funds)
        fee_bps = (fees / vol * 10000.0) if vol > 0 else 0.0
        return (
            f"<b>💸 过去 {days:g} 天交易成本</b>\n"
            f"成交笔数: {len(fills)} | 成交额: ${vol:,.2f}\n"
            f"手续费: <code>{fees:.4f} USDT</code> ({fee_bps:.2f} bps)\n"
            f"资金费净额: <code>{funding:+.4f} USDT</code>\n"
            f"净成本拖累: <b>{funding - fees:+.4f} USDT</b>"
        )

    def _answer_overview(self, ledger: LedgerDB, days: float) -> str:
        snaps = ledger.get_equity_snapshots(days=days)
        fills = ledger.get_trades(days=days)
        if not snaps:
            return (
                f"<b>📈 过去 {days:g} 天概览</b>\n"
                f"暂无 EquitySnapshot 记录 | 成交笔数: {len(fills)}\n"
                "提示：可问“哪个sleeve亏钱最多”、“滑点怎么样”、“手续费和资金费”、“ERC怎么样”。"
            )
        start_eq = float(snaps[0].equity_usd)
        end_eq = float(snaps[-1].equity_usd)
        ret = (end_eq / start_eq - 1.0) * 100.0 if start_eq > 0 else 0.0
        peak = start_eq
        max_dd = 0.0
        for s in snaps:
            e = float(s.equity_usd)
            if e > peak:
                peak = e
            if peak > 0:
                max_dd = max(max_dd, (peak - e) / peak)
        return (
            f"<b>📈 过去 {days:g} 天概览</b>\n"
            f"净值: ${start_eq:,.2f} → <b>${end_eq:,.2f}</b> ({ret:+.2f}%)\n"
            f"最大回撤: {max_dd*100:.2f}% | 快照: {len(snaps)}h | 成交: {len(fills)} 笔"
        )
