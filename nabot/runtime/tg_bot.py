"""Lightweight Telegram command listener (``/pos``, ``/status``, ``/pnl``, ``/logs``, ``/help``).

Uses ``getUpdates`` long-polling restricted strictly to the configured
``NABOT_TELEGRAM_CHAT_ID``. Reads in-memory engine snapshots, local SQLite
ledger, and local rotating logs — zero extra OKX API calls and zero trading mutations
(aside from explicit ``/pause``, ``/resume``, and two-step ``/flatten`` callbacks).

Supports HTML rich text with compact ``<pre>`` ASCII tables, ``<blockquote expandable>``
collapsible sections, card-style ``/status`` with Unicode progress bars, and Inline
Keyboard buttons with ``callback_query`` + ``editMessageText`` in-place switching.
"""

from __future__ import annotations

import asyncio
import html as _html
import inspect
import json
import logging
import os
import secrets
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Tuple

import aiohttp

from nabot.okx.ws import resolve_http_proxy
from nabot.runtime import state as bot_state
from nabot.runtime.alerts import TELEGRAM_MAX_LEN, chunk_telegram_text

logger = logging.getLogger(__name__)

POLL_TIMEOUT_S = 25
REQUEST_TIMEOUT_S = 35.0
BACKOFF_SCHEDULE_S = (2.0, 5.0, 15.0, 30.0, 60.0)
_BEIJING_TZ = timezone(timedelta(hours=8), name="UTC+8")

# Commands/views permitted in read-only group chats (e.g. shared with a reader bot).
# Mutating commands (/pause, /resume, /flatten) and /logs are strictly blocked there.
READONLY_COMMANDS: FrozenSet[str] = frozenset({"/pos", "/positions", "/status", "/pnl", "/help", "/start"})
READONLY_VIEWS: FrozenSet[str] = frozenset({"pos", "pos:detail", "pos:vbooks", "status", "pnl", "help"})


def _esc(value: Any) -> str:
    """Escape text for Telegram HTML parse_mode."""
    return _html.escape(str(value), quote=False)


def _fmt_price(value: Any) -> str:
    if value is None:
        return "-"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "-"
    abs_n = abs(num)
    if abs_n == 0:
        return "0"
    if abs_n >= 1000:
        return f"{num:,.2f}"
    if abs_n >= 1:
        return f"{num:.4f}".rstrip("0").rstrip(".")
    return f"{num:.6f}".rstrip("0").rstrip(".")


def _fmt_price_compact(value: Any) -> str:
    """Compact price formatter for narrow mobile ASCII tables."""
    if value is None:
        return "-"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "-"
    abs_n = abs(num)
    if abs_n == 0:
        return "0"
    if abs_n >= 10000:
        return f"{num:,.0f}"
    if abs_n >= 100:
        return f"{num:.1f}"
    if abs_n >= 1:
        return f"{num:.3f}".rstrip("0").rstrip(".")
    return f"{num:.5f}".rstrip("0").rstrip(".")


def _fmt_qty(value: Any) -> str:
    if value is None:
        return "0"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "0"
    abs_n = abs(num)
    if abs_n >= 100:
        return f"{num:,.2f}".rstrip("0").rstrip(".")
    if abs_n >= 1:
        return f"{num:.4f}".rstrip("0").rstrip(".")
    return f"{num:.6f}".rstrip("0").rstrip(".")


def _fmt_compact_usd(value: float, *, signed: bool = False) -> str:
    """Format USD value compactly for narrow mobile tables (e.g. $950, $1.2k, $1.2M)."""
    sign = "-" if value < 0 else ("+" if signed and value > 0 else "")
    a = abs(value)
    if a >= 1_000_000:
        return f"{sign}${a / 1_000_000:.1f}M"
    if a >= 10_000:
        return f"{sign}${a / 1_000:.1f}k"
    if a >= 1_000:
        return f"{sign}${a:,.0f}"
    if a >= 10:
        return f"{sign}${a:.0f}"
    if a == 0:
        return "$0"
    return f"{sign}${a:.1f}"


def _progress_bar(ratio: float, width: int = 10) -> str:
    """Render a compact Unicode progress bar clamped to [0, 1]."""
    clamped = max(0.0, min(1.0, float(ratio)))
    filled = int(round(clamped * width))
    return "▓" * filled + "░" * (width - filled)


def _build_ascii_table(
    headers: List[str],
    rows: List[List[str]],
    aligns: List[str],
    *,
    footer: Optional[List[str]] = None,
    sep: str = " ",
) -> str:
    """Build a compact fixed-width ASCII table suitable for Telegram ``<pre>`` blocks."""
    all_rows = [headers] + list(rows)
    if footer is not None:
        all_rows.append(footer)
    ncols = len(headers)
    widths = [0] * ncols
    for r in all_rows:
        for i in range(ncols):
            cell = r[i] if i < len(r) else ""
            if len(cell) > widths[i]:
                widths[i] = len(cell)

    def _fmt_row(cells: List[str]) -> str:
        parts: List[str] = []
        for i in range(ncols):
            cell = cells[i] if i < len(cells) else ""
            al = aligns[i] if i < len(aligns) else "l"
            parts.append(cell.rjust(widths[i]) if al == "r" else cell.ljust(widths[i]))
        return sep.join(parts).rstrip()

    out = [_fmt_row(headers)]
    divider_len = sum(widths) + len(sep) * max(0, ncols - 1)
    divider = "─" * divider_len
    out.append(divider)
    for r in rows:
        out.append(_fmt_row(r))
    if footer is not None:
        out.append(divider)
        out.append(_fmt_row(footer))
    return "\n".join(out)


def _fmt_uptime(seconds: Optional[float]) -> str:
    if seconds is None or seconds < 0:
        return "-"
    total = int(seconds)
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    if days > 0:
        return f"{days}d {hours:02d}h {minutes:02d}m"
    if hours > 0:
        return f"{hours}h {minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def _short_pair(pair: str) -> str:
    return pair.replace("-USDT", "") if pair.endswith("-USDT") else pair


def _collect_positions(snapshot: Dict[str, Any]) -> List[Dict[str, Any]]:
    acct_pos = snapshot.get("account_positions") or {}
    out: List[Dict[str, Any]] = []
    if isinstance(acct_pos, dict):
        for items in acct_pos.values():
            if isinstance(items, list):
                for p in items:
                    if isinstance(p, dict):
                        out.append(p)
    return out


def _recent_log_error_count(log_path: Optional[Path] = None, scan_lines: int = 400) -> int:
    path = log_path or bot_state.structured_log_file()
    if not path.is_file():
        return 0
    lines = bot_state.tail_lines(path, scan_lines)
    return sum(1 for ln in lines if " - ERROR - " in ln or " - CRITICAL - " in ln)


def _pos_notional(p: Dict[str, Any]) -> float:
    px = p.get("mark_price") or p.get("entry_price") or 0.0
    return abs(float(p.get("amount") or 0.0) * float(px))


def _format_vbooks_table(vbooks: List[Dict[str, Any]]) -> str:
    rows: List[List[str]] = []
    for vb in vbooks:
        pair = _short_pair(str(vb.get("pair") or "?"))[:6]
        book = str(vb.get("book") or vb.get("mode") or "")[:5]
        side = "L" if str(vb.get("side") or "").upper() == "BUY" else "S"
        upnl = float(vb.get("upnl") or 0.0)
        flags: List[str] = []
        if vb.get("tp1"):
            flags.append("TP1")
        if vb.get("tp2"):
            flags.append("TP2")
        if vb.get("soft_be"):
            flags.append("BE")
        flag_str = "/".join(flags) if flags else "-"
        rows.append([pair, f"{book}/{side}", f"{upnl:+.2f}", flag_str])
    return _build_ascii_table(
        ["PAIR", "BOOK", "uPnL", "FLG"],
        rows,
        ["l", "l", "r", "l"],
    )


def format_positions_message(
    snapshot: Dict[str, Any],
    *,
    bot_name: str,
    html: bool = True,
    view: str = "overview",
) -> str:
    """Format current exchange net positions, spot carry legs, and virtual sub-books.

    When ``html=False``, returns plain text (used by ``daily_report.py`` for cross-channel safety).
    """
    acct = snapshot.get("account_summary") or {}
    equity = acct.get("total_equity_usd")
    avail = acct.get("available_usdt")
    positions = _collect_positions(snapshot)
    v31 = snapshot.get("v31_portfolio") if isinstance(snapshot.get("v31_portfolio"), dict) else None
    demo = bool((snapshot.get("engine") or {}).get("demo"))
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    if not html:
        header = f"📊 [{bot_name}] 持仓概览" + (" (DEMO)" if demo else "")
        lines = [header]
        summary_bits: List[str] = []
        if equity is not None:
            summary_bits.append(f"权益 {float(equity):,.2f} USDT")
        if avail is not None:
            summary_bits.append(f"可用 {float(avail):,.2f}")
        if v31 and isinstance(v31.get("vol_target"), dict):
            eff = v31["vol_target"].get("eff_gross_lev")
            act = v31["vol_target"].get("actual_gross_lev")
            if eff is not None:
                if act is not None:
                    summary_bits.append(f"目标杠杆 {float(eff):.2f}x / 实际 {float(act):.2f}x")
                else:
                    summary_bits.append(f"总杠杆 {float(eff):.2f}x")
        if summary_bits:
            lines.append(" | ".join(summary_bits))

        if not positions:
            lines.append("\n当前无永续净持仓。")
        else:
            positions_sorted = sorted(positions, key=_pos_notional, reverse=True)
            total_upnl = sum(float(p.get("unrealized_pnl") or 0.0) for p in positions_sorted)
            total_notional = sum(_pos_notional(p) for p in positions_sorted)
            lines.append(f"\n净持仓 ({len(positions_sorted)} 个 | 名义 {total_notional:,.1f} | 浮盈亏 {total_upnl:+.2f} USDT):")
            for p in positions_sorted:
                pair = _short_pair(str(p.get("trading_pair") or "?"))
                side = str(p.get("side") or "").upper()
                side_tag = "🟢多" if "LONG" in side or side == "BUY" else "🔴空"
                amt = _fmt_qty(p.get("amount"))
                entry = _fmt_price(p.get("entry_price"))
                mark = _fmt_price(p.get("mark_price"))
                upnl = float(p.get("unrealized_pnl") or 0.0)
                lev = p.get("leverage")
                lev_str = f" {int(round(float(lev)))}x" if lev else ""
                notional = _pos_notional(p)
                lines.append(
                    f"• {side_tag} {pair}{lev_str}: {amt} (~${notional:,.0f})\n"
                    f"  均价 {entry} → 标记 {mark} | uPnL {upnl:+.2f}"
                )

        if v31:
            spot_usd = v31.get("managed_spot_usd") or {}
            if isinstance(spot_usd, dict) and spot_usd:
                spot_items = ", ".join(f"{_short_pair(k)} ${float(v):,.0f}" for k, v in sorted(spot_usd.items()))
                lines.append(f"\nCarry 现货: {spot_items}")

            vbooks = v31.get("virtual_books_detail") or []
            if isinstance(vbooks, list) and vbooks:
                lines.append(f"\n虚拟子账本 ({len(vbooks)} 笔):")
                for vb in vbooks:
                    pair = _short_pair(str(vb.get("pair") or "?"))
                    book = str(vb.get("book") or vb.get("mode") or "")
                    side = "多" if str(vb.get("side") or "").upper() == "BUY" else "空"
                    upnl = float(vb.get("upnl") or 0.0)
                    flags: List[str] = []
                    if vb.get("tp1"):
                        flags.append("TP1")
                    if vb.get("tp2"):
                        flags.append("TP2")
                    if vb.get("soft_be"):
                        flags.append("BE")
                    flag_str = f" [{'/'.join(flags)}]" if flags else ""
                    lines.append(
                        f"• {pair} {book} {side}: qty={_fmt_qty(vb.get('qty'))} "
                        f"entry={_fmt_price(vb.get('entry'))} uPnL={upnl:+.2f}{flag_str}"
                    )

        lines.append(f"\ntime: {ts}")
        return "\n".join(lines)

    # HTML rich layout (Scheme 1)
    demo_tag = " <code>DEMO</code>" if demo else ""
    lines = [f"📊 <b>[{_esc(bot_name)}] 持仓概览</b>{demo_tag}"]

    summary_bits = []
    if equity is not None:
        summary_bits.append(f"权益 <code>{float(equity):,.2f}</code> USDT")
    if avail is not None:
        summary_bits.append(f"可用 <code>{float(avail):,.2f}</code>")
    if v31 and isinstance(v31.get("vol_target"), dict):
        eff = v31["vol_target"].get("eff_gross_lev")
        if eff is not None:
            summary_bits.append(f"杠杆 <code>{float(eff):.2f}x</code>")
    if summary_bits:
        lines.append(" · ".join(summary_bits))

    if view == "vbooks":
        vbooks = (v31.get("virtual_books_detail") or []) if v31 else []
        if not isinstance(vbooks, list) or not vbooks:
            lines.append("\n当前无虚拟子账本。")
        else:
            lines.append(f"\n<b>虚拟子账本</b> ({len(vbooks)} 笔)")
            table = _format_vbooks_table(vbooks)
            lines.append(f"<pre>{_esc(table)}</pre>")
        lines.append(f"\n<i>{_esc(ts)}</i>")
        return "\n".join(lines)

    if not positions:
        lines.append("\n当前无永续净持仓。")
    else:
        positions_sorted = sorted(positions, key=_pos_notional, reverse=True)
        total_upnl = sum(float(p.get("unrealized_pnl") or 0.0) for p in positions_sorted)
        total_notional = sum(_pos_notional(p) for p in positions_sorted)

        if view == "detail":
            lines.append(
                f"\n<b>价格明细</b> ({len(positions_sorted)} 个 · 浮盈 <code>{total_upnl:+.2f}</code>)"
            )
            rows: List[List[str]] = []
            for p in positions_sorted:
                pair = _short_pair(str(p.get("trading_pair") or "?"))[:7]
                side = str(p.get("side") or "").upper()
                dir_c = "L" if "LONG" in side or side == "BUY" else "S"
                entry = _fmt_price_compact(p.get("entry_price"))
                mark = _fmt_price_compact(p.get("mark_price"))
                rows.append([pair, dir_c, entry, mark])
            table = _build_ascii_table(
                ["PAIR", "D", "ENTRY", "MARK"],
                rows,
                ["l", "l", "r", "r"],
            )
            lines.append(f"<pre>{_esc(table)}</pre>")
        else:
            lines.append(
                f"\n<b>净持仓</b> ({len(positions_sorted)} 个 · "
                f"名义 <code>${total_notional:,.0f}</code> · 浮盈 <code>{total_upnl:+.2f}</code>)"
            )
            rows = []
            for p in positions_sorted:
                pair = _short_pair(str(p.get("trading_pair") or "?"))[:7]
                side = str(p.get("side") or "").upper()
                dir_c = "L" if "LONG" in side or side == "BUY" else "S"
                lev = p.get("leverage")
                lev_str = f"{int(round(float(lev)))}x" if lev else ""
                side_str = f"{dir_c} {lev_str}".strip()
                notional = _pos_notional(p)
                upnl = float(p.get("unrealized_pnl") or 0.0)
                rows.append([pair, side_str, _fmt_compact_usd(notional), f"{upnl:+.2f}"])
            footer = ["TOT", str(len(positions_sorted)), _fmt_compact_usd(total_notional), f"{total_upnl:+.2f}"]
            table = _build_ascii_table(
                ["PAIR", "SIDE", "NOTION", "uPnL"],
                rows,
                ["l", "l", "r", "r"],
                footer=footer,
            )
            lines.append(f"<pre>{_esc(table)}</pre>")

    if v31:
        spot_usd = v31.get("managed_spot_usd") or {}
        if isinstance(spot_usd, dict) and spot_usd:
            spot_items = " · ".join(
                f"{_esc(_short_pair(k))} <code>${float(v):,.0f}</code>"
                for k, v in sorted(spot_usd.items())
            )
            lines.append(f"<b>Carry 现货</b>: {spot_items}")

        vbooks = v31.get("virtual_books_detail") or []
        if isinstance(vbooks, list) and vbooks:
            vb_table = _format_vbooks_table(vbooks)
            lines.append(
                f"<blockquote expandable><b>虚拟子账本 ({len(vbooks)} 笔)</b>\n"
                f"<pre>{_esc(vb_table)}</pre></blockquote>"
            )

    lines.append(f"\n<i>{_esc(ts)}</i>")
    return "\n".join(lines)


def format_status_message(
    snapshot: Dict[str, Any],
    *,
    bot_name: str,
    started_at: Optional[float] = None,
    log_path: Optional[Path] = None,
    html: bool = True,
) -> str:
    """Format compact runtime, balance, health, SL Guards, OnChain Gate, and portfolio status."""
    running = bool(snapshot.get("running"))
    demo = bool((snapshot.get("engine") or {}).get("demo"))
    mode_tag = "DEMO" if demo else "LIVE"
    acct = snapshot.get("account_summary") or {}
    positions = _collect_positions(snapshot)
    total_upnl = sum(float(p.get("unrealized_pnl") or 0.0) for p in positions)
    health = snapshot.get("health") or {}
    ws_map = health.get("ws") or {}
    rec_ok = health.get("reconcile_ok")
    rec_str = "OK" if rec_ok is not False else f"FAIL ({health.get('last_reconcile_error') or 'err'})"
    lag_ms = health.get("loop_lag_ms")
    ord_fail = health.get("order_failures_1h", 0)
    err_count = _recent_log_error_count(log_path=log_path)
    sl_guards = health.get("sl_guards")
    peak_eq = health.get("peak_equity_usd")
    dd_lim = health.get("max_global_drawdown_quote")
    v31 = snapshot.get("v31_portfolio") if isinstance(snapshot.get("v31_portfolio"), dict) else None
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    if not html:
        state_icon = "✅ RUNNING" if running else "⏹ STOPPED"
        lines = [f"{state_icon} [{bot_name}] ({mode_tag})"]
        if started_at is not None and running:
            lines.append(f"运行时间: {_fmt_uptime(time.time() - started_at)}")
        if acct.get("total_equity_usd") is not None:
            lines.append(
                f"权益: {float(acct['total_equity_usd']):,.2f} USDT | "
                f"可用: {float(acct.get('available_usdt') or 0.0):,.2f} USDT"
            )
        lines.append(f"净持仓: {len(positions)} 个 | 总浮盈亏: {total_upnl:+.2f} USDT")
        ws_parts = [
            f"{name}:{'OK' if bool(ws_map[name].get('connected')) else 'DOWN'}"
            + (f"({ws_map[name]['last_recv_age_s']}s)" if ws_map[name].get("last_recv_age_s") is not None else "")
            for name in ("private", "public", "candles")
            if isinstance(ws_map.get(name), dict)
        ]
        if ws_parts:
            lines.append("WS: " + " | ".join(ws_parts))
        lines.append(f"对账: {rec_str} | tick: {lag_ms}ms | 下单失败(1h): {ord_fail} | 日志错误: {err_count}")
        if isinstance(sl_guards, dict) and sl_guards.get("total") is not None:
            g, t = int(sl_guards.get("guarded") or 0), int(sl_guards.get("total") or 0)
            lines.append(f"SL Guards: {'✅' if g >= t else '⚠️'} {g}/{t}")
        if peak_eq and dd_lim and acct.get("total_equity_usd") is not None:
            dd_cur = max(0.0, float(peak_eq) - float(acct["total_equity_usd"]))
            lines.append(f"回撤保护: 当前 -{dd_cur:.2f} / 上限 -{float(dd_lim):.0f} USDT (峰值 {float(peak_eq):.2f})")
        if health.get("drawdown_halted"):
            lines.append("🚨 回撤熔断已触发 (drawdown_halted=true)")
        if health.get("paused"):
            lines.append(f"⏸️ PAUSED (只平不开): {health.get('pause_reason') or 'manual'}")
        if v31:
            vt = v31.get("vol_target") or {}
            wide_ready = "ready" if v31.get("wide_ready") else "loading"
            lines.append(
                f"\n组合 {v31.get('version', 'V3.1')} | Wide {v31.get('wide_active_pairs', 0)} ({wide_ready})\n"
                f"子账本 {v31.get('virtual_open_count', 0)} | "
                f"XSEC {v31.get('xsec_legs', 0)} ({v31.get('xsec_long_count', 0)}L/{v31.get('xsec_short_count', 0)}S) | "
                f"Carry {'ON' if v31.get('carry_active') else 'OFF'}({len(v31.get('carry_pairs') or [])})"
            )
            oc = v31.get("onchain")
            if isinstance(oc, dict):
                z3 = oc.get("cex_nf_z3")
                sply = oc.get("cex_sply_7d")
                z3_s = f"{float(z3):+.2f}" if z3 is not None else "n/a"
                sply_s = f"{float(sply) * 100:+.2f}%" if sply is not None else "n/a"
                lines.append(
                    f"OnChain: {'READY' if oc.get('ready') else 'WARMUP'} "
                    f"({oc.get('assets_covered', 0)} assets, ADR {oc.get('adr_assets', 0)}) | "
                    f"CEX Z3 {z3_s} | Sply7d {sply_s}"
                )
            if vt:
                est = vt.get("est_ann_vol")
                est_str = f"{float(est):.2f}" if est is not None else "warmup"
                act_s = f" (实际 {float(vt['actual_gross_lev']):.2f}x)" if vt.get("actual_gross_lev") is not None else ""
                lines.append(
                    f"波动率目标 {float(vt.get('target_vol', 0)):.2f} (est {est_str}, scale {float(vt.get('scale', 1)):.2f}) | "
                    f"目标杠杆 {float(vt.get('eff_gross_lev', 0)):.2f}x{act_s} / {float(vt.get('max_gross_lev', 0)):.1f}x"
                )
        lines.append(f"\ntime: {ts}")
        return "\n".join(lines)

    # Card-style HTML layout (Scheme 2)
    state_html = "✅ <b>RUNNING</b>" if running else "⏹ <b>STOPPED</b>"
    header = f"{state_html} [<code>{_esc(bot_name)}</code>] · <code>{mode_tag}</code>"
    if started_at is not None and running:
        header += f"\n⏱ 运行 <code>{_esc(_fmt_uptime(time.time() - started_at))}</code>"
    blocks: List[str] = [header]

    # Card 1: 账户与风控
    acct_lines = ["<b>💰 账户与风控</b>"]
    if acct.get("total_equity_usd") is not None:
        acct_lines.append(
            f"权益 <code>{float(acct['total_equity_usd']):,.2f}</code> · "
            f"可用 <code>{float(acct.get('available_usdt') or 0.0):,.2f}</code> USDT"
        )
    acct_lines.append(
        f"净持仓 <code>{len(positions)}</code> 个 · 浮盈亏 <code>{total_upnl:+.2f}</code> USDT"
    )
    if isinstance(sl_guards, dict) and sl_guards.get("total") is not None:
        g, t = int(sl_guards.get("guarded") or 0), int(sl_guards.get("total") or 0)
        tag = "✅" if g >= t else "⚠️"
        acct_lines.append(f"SL Guards: {tag} <code>{g}/{t}</code>")
    if peak_eq and dd_lim and acct.get("total_equity_usd") is not None:
        dd_cur = max(0.0, float(peak_eq) - float(acct["total_equity_usd"]))
        lim_f = float(dd_lim)
        ratio = dd_cur / lim_f if lim_f > 0 else 0.0
        bar = _progress_bar(ratio)
        pct = min(999, int(round(ratio * 100)))
        acct_lines.append(
            f"回撤 <code>{bar} {pct}%</code>\n"
            f"当前 <code>-{dd_cur:.2f}</code> / 上限 <code>-{lim_f:.0f}</code> (峰值 <code>{float(peak_eq):.2f}</code>)"
        )
    if health.get("drawdown_halted"):
        acct_lines.append("🚨 <b>回撤熔断已触发</b> (<code>drawdown_halted=true</code>)")
    if health.get("paused"):
        reason = _esc(health.get("pause_reason") or "manual")
        acct_lines.append(f"⏸️ <b>PAUSED (只平不开)</b>: {reason}")
    blocks.append("<blockquote>" + "\n".join(acct_lines) + "</blockquote>")

    # Card 2: 系统健康
    health_lines = ["<b>🩺 系统健康</b>"]
    ws_parts = []
    for name in ("private", "public", "candles"):
        info = ws_map.get(name)
        if not isinstance(info, dict):
            continue
        ok = bool(info.get("connected"))
        age = info.get("last_recv_age_s")
        age_str = f"({age}s)" if age is not None else ""
        ws_parts.append(f"{name}:{'✅' if ok else '❌'}{age_str}")
    if ws_parts:
        health_lines.append("WS <code>" + " · ".join(ws_parts) + "</code>")
    health_lines.append(
        f"对账 <code>{_esc(rec_str)}</code> · tick <code>{_esc(lag_ms)}ms</code>\n"
        f"下单失败(1h) <code>{ord_fail}</code> · 日志错误 <code>{err_count}</code>"
    )
    blocks.append("<blockquote>" + "\n".join(health_lines) + "</blockquote>")

    # Card 3: 组合与模型
    if v31:
        vt = v31.get("vol_target") or {}
        wide_ready = "ready" if v31.get("wide_ready") else "loading"
        port_lines = [
            f"<b>🧩 组合</b> <code>{_esc(v31.get('version', 'V3.1'))}</code> · Wide <code>{v31.get('wide_active_pairs', 0)}</code> ({wide_ready})",
            f"子账本 <code>{v31.get('virtual_open_count', 0)}</code> · "
            f"XSEC <code>{v31.get('xsec_legs', 0)}</code> ({v31.get('xsec_long_count', 0)}L/{v31.get('xsec_short_count', 0)}S) · "
            f"Carry <code>{'ON' if v31.get('carry_active') else 'OFF'}({len(v31.get('carry_pairs') or [])})</code>",
        ]
        oc = v31.get("onchain")
        if isinstance(oc, dict):
            z3 = oc.get("cex_nf_z3")
            sply = oc.get("cex_sply_7d")
            z3_s = f"{float(z3):+.2f}" if z3 is not None else "n/a"
            sply_s = f"{float(sply) * 100:+.2f}%" if sply is not None else "n/a"
            gate_s = "READY" if oc.get("ready") else "WARMUP"
            port_lines.append(
                f"OnChain <code>{gate_s}</code> ({oc.get('assets_covered', 0)} assets, ADR {oc.get('adr_assets', 0)})\n"
                f"CEX Z3 <code>{z3_s}</code> · Sply7d <code>{sply_s}</code>"
            )
        if vt:
            eff = float(vt.get("eff_gross_lev", 0))
            act = vt.get("actual_gross_lev")
            max_lev = float(vt.get("max_gross_lev", 0))
            ratio = (eff / max_lev) if max_lev > 0 else 0.0
            bar = _progress_bar(ratio)
            pct = min(999, int(round(ratio * 100)))
            est = vt.get("est_ann_vol")
            est_str = f"{float(est):.2f}" if est is not None else "warmup"
            act_html = f" · 实际 <code>{float(act):.2f}x</code>" if act is not None else ""
            port_lines.append(
                f"杠杆 <code>{bar} {pct}%</code> (目标 <code>{eff:.2f}x</code>{act_html} / <code>{max_lev:.1f}x</code>)\n"
                f"波动目标 <code>{float(vt.get('target_vol', 0)):.2f}</code> "
                f"(est <code>{est_str}</code>, scale <code>{float(vt.get('scale', 1)):.2f}</code>)"
            )
        blocks.append("<blockquote>" + "\n".join(port_lines) + "</blockquote>")

    blocks.append(f"<i>{_esc(ts)}</i>")
    return "\n".join(blocks)


def _window_stats(ledger: Any, *, days: Optional[float]) -> Dict[str, Any]:
    out = {"trades": 0, "volume": 0.0, "fees": 0.0, "funding": 0.0}
    if ledger is None:
        return out
    try:
        fills = ledger.get_trades(days=days)
        out["trades"] = len(fills)
        if fills:
            out["volume"] = float(sum(Decimal(str(f.amount)) * Decimal(str(f.price)) for f in fills))
            out["fees"] = float(sum(Decimal(str(f.trade_fee_in_quote or 0)) for f in fills))
    except Exception:
        logger.debug("Failed to query trades for /pnl (days=%s)", days, exc_info=True)
    if hasattr(ledger, "get_funding_payments"):
        try:
            fps = ledger.get_funding_payments(days=days)
            if fps:
                out["funding"] = float(sum(Decimal(str(fp.amount or 0)) for fp in fps))
        except Exception:
            logger.debug("Failed to query funding for /pnl (days=%s)", days, exc_info=True)
    return out


def format_pnl_message(
    snapshot: Dict[str, Any],
    *,
    bot_name: str,
    ledger: Any = None,
    html: bool = True,
) -> str:
    """Format trading activity, fees, funding, unrealized PnL, and drawdown stats."""
    acct = snapshot.get("account_summary") or {}
    positions = _collect_positions(snapshot)
    total_upnl = sum(float(p.get("unrealized_pnl") or 0.0) for p in positions)
    health = snapshot.get("health") or {}
    peak_eq = health.get("peak_equity_usd")
    dd_lim = health.get("max_global_drawdown_quote")
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    if not html:
        lines = [f"💰 [{bot_name}] 盈亏与成交统计"]
        if acct.get("total_equity_usd") is not None:
            lines.append(f"当前权益: {float(acct['total_equity_usd']):,.2f} USDT | 浮盈亏: {total_upnl:+.2f} USDT")
        if peak_eq and acct.get("total_equity_usd") is not None:
            dd = max(0.0, float(peak_eq) - float(acct["total_equity_usd"]))
            pct = dd / float(peak_eq) * 100.0 if float(peak_eq) > 0 else 0.0
            lim_s = f" / 上限 {float(dd_lim):.0f} USDT" if dd_lim else ""
            lines.append(f"峰值权益: {float(peak_eq):,.2f} | 当前回撤: -{dd:.2f} USDT (-{pct:.2f}%){lim_s}")
        if ledger is not None:
            now_bjt = datetime.now(_BEIJING_TZ)
            midnight_bjt = now_bjt.replace(hour=0, minute=0, second=0, microsecond=0)
            today_days = max(0.001, (now_bjt - midnight_bjt).total_seconds() / 86400.0)
            for label, d in (("今日(北京时间)", today_days), ("近 7 天", 7.0), ("累计", None)):
                st = _window_stats(ledger, days=d)
                net_cost = st["funding"] - st["fees"]
                lines.append(
                    f"\n• {label}: {st['trades']} 笔 | 成交额 ${st['volume']:,.1f}\n"
                    f"  手续费 -{st['fees']:.2f} | 资金费 {st['funding']:+.2f} | 净费率 {net_cost:+.2f} USDT"
                )
        else:
            lines.append("\n（未挂载账本数据库，无法查询历史成交与资金费）")
        lines.append(f"\ntime: {ts}")
        return "\n".join(lines)

    lines = [f"💰 <b>[{_esc(bot_name)}] 盈亏与成交统计</b>"]
    card_lines: List[str] = []
    if acct.get("total_equity_usd") is not None:
        card_lines.append(
            f"权益 <code>{float(acct['total_equity_usd']):,.2f}</code> USDT · "
            f"浮盈亏 <code>{total_upnl:+.2f}</code>"
        )
    if peak_eq and acct.get("total_equity_usd") is not None:
        dd = max(0.0, float(peak_eq) - float(acct["total_equity_usd"]))
        pct = dd / float(peak_eq) * 100.0 if float(peak_eq) > 0 else 0.0
        if dd_lim:
            lim_f = float(dd_lim)
            bar = _progress_bar(dd / lim_f if lim_f > 0 else 0.0)
            card_lines.append(
                f"回撤 <code>{bar}</code> <code>-{dd:.2f}</code> / <code>-{lim_f:.0f}</code> (-{pct:.2f}%)\n"
                f"峰值 <code>{float(peak_eq):,.2f}</code> USDT"
            )
        else:
            card_lines.append(
                f"峰值 <code>{float(peak_eq):,.2f}</code> · 回撤 <code>-{dd:.2f}</code> USDT (-{pct:.2f}%)"
            )
    if card_lines:
        lines.append("<blockquote>" + "\n".join(card_lines) + "</blockquote>")

    if ledger is not None:
        now_bjt = datetime.now(_BEIJING_TZ)
        midnight_bjt = now_bjt.replace(hour=0, minute=0, second=0, microsecond=0)
        today_days = max(0.001, (now_bjt - midnight_bjt).total_seconds() / 86400.0)
        period_rows: List[List[str]] = []
        all_net = 0.0
        for label, d in (("1D", today_days), ("7D", 7.0), ("ALL", None)):
            st = _window_stats(ledger, days=d)
            if label == "ALL":
                all_net = st["funding"] - st["fees"]
            fee_str = f"-{st['fees']:.2f}" if st["fees"] > 0 else "0.00"
            period_rows.append([
                label,
                str(st["trades"]),
                _fmt_compact_usd(st["volume"]),
                fee_str,
                f"{st['funding']:+.2f}",
            ])
        table = _build_ascii_table(
            ["WIN", "TRD", "VOL", "FEE", "FUND"],
            period_rows,
            ["l", "r", "r", "r", "r"],
        )
        lines.append(f"<b>成交与费率</b> (1D=北京时间 · 累计净费 <code>{all_net:+.2f}</code>)")
        lines.append(f"<pre>{_esc(table)}</pre>")

        if hasattr(ledger, "get_sleeve_attribution"):
            try:
                attr = ledger.get_sleeve_attribution(days=7.0)
                if isinstance(attr, dict) and attr:
                    s_rows: List[List[str]] = []
                    for sl, vals in sorted(attr.items()):
                        s_rows.append([
                            str(sl)[:12],
                            f"{float(vals.get('pnl_usd', 0.0)):+.2f}",
                            f"{float(vals.get('cum_pnl_usd', 0.0)):+.2f}",
                        ])
                    s_table = _build_ascii_table(
                        ["SLEEVE", "7D", "CUM"],
                        s_rows,
                        ["l", "r", "r"],
                    )
                    if len(s_rows) > 6:
                        lines.append(
                            f"<blockquote expandable><b>7d Sleeve 归因 ({len(s_rows)})</b>\n"
                            f"<pre>{_esc(s_table)}</pre></blockquote>"
                        )
                    else:
                        lines.append(f"<b>7d Sleeve 归因</b>\n<pre>{_esc(s_table)}</pre>")
            except Exception:
                logger.debug("Failed to query sleeve attribution for /pnl", exc_info=True)

        if hasattr(ledger, "get_execution_tca_summary"):
            try:
                tca = ledger.get_execution_tca_summary(days=7.0)
                if isinstance(tca, dict) and int(tca.get("total_orders") or 0) > 0:
                    mf = tca.get("maker_fill_rate")
                    ws = tca.get("weighted_slippage_bps")
                    mf_s = f"{float(mf) * 100:.1f}%" if mf is not None else "n/a"
                    ws_s = f"{float(ws):+.2f}bps" if ws is not None else "n/a"
                    lines.append(
                        f"<b>7d 执行 TCA</b>: <code>{int(tca['total_orders'])}</code> 单 · "
                        f"Maker <code>{mf_s}</code> · 超时 <code>{int(tca.get('maker_timeouts') or 0)}</code> · "
                        f"滑点 <code>{ws_s}</code>"
                    )
            except Exception:
                logger.debug("Failed to query execution TCA for /pnl", exc_info=True)
    else:
        lines.append("\n<i>（未挂载账本数据库，无法查询历史成交与资金费）</i>")

    lines.append(f"\n<i>{_esc(ts)}</i>")
    return "\n".join(lines)


def format_logs_message(
    *,
    bot_name: str,
    arg: str = "",
    log_path: Optional[Path] = None,
    redact_fn: Optional[Callable[[str], str]] = None,
    html: bool = True,
) -> str:
    """Return recent WARNING/ERROR/CRITICAL lines (or all levels when ``all`` is given)."""
    path = log_path or bot_state.structured_log_file()
    if not path.is_file():
        return f"📋 <b>[{_esc(bot_name)}]</b> 暂无日志文件。" if html else f"📋 [{bot_name}] 暂无日志文件。"

    tokens = arg.strip().lower().split()
    show_all = "all" in tokens
    limit = 15
    for tok in tokens:
        if tok.isdigit():
            limit = max(5, min(30, int(tok)))

    raw_lines = bot_state.tail_lines(path, 500)
    if show_all:
        selected = raw_lines[-limit:]
        label = f"最近 {len(selected)} 条日志"
    else:
        matched = [
            ln for ln in raw_lines
            if " - WARNING - " in ln or " - ERROR - " in ln or " - CRITICAL - " in ln
        ]
        selected = matched[-limit:]
        label = f"最近 {len(selected)} 条告警/错误日志"

    if not selected:
        return (
            f"📋 <b>[{_esc(bot_name)}]</b> 最近 500 行内无 WARNING/ERROR 日志 ✅"
            if html
            else f"📋 [{bot_name}] 最近 500 行内无 WARNING/ERROR 日志 ✅"
        )

    cleaned: List[str] = []
    for ln in selected:
        text = redact_fn(ln) if redact_fn else ln
        if len(text) > 220:
            text = text[:217] + "..."
        cleaned.append(text)

    if not html:
        return f"📋 [{bot_name}] {label}\n" + "\n".join(cleaned)

    escaped_lines = [_esc(ln) for ln in cleaned]
    # Keep total body within Telegram's single-message limit so HTML tags are never split.
    kept: List[str] = []
    used = 0
    max_body = 3400
    for ln in reversed(escaped_lines):
        cost = len(ln) + 1
        if used + cost > max_body and kept:
            break
        kept.append(ln)
        used += cost
    kept.reverse()
    body = "\n".join(kept)
    return (
        f"📋 <b>[{_esc(bot_name)}] {label}</b>\n"
        f"<blockquote expandable><pre>{body}</pre></blockquote>"
    )


def format_help_message(bot_name: str, *, html: bool = True) -> str:
    if not html:
        return (
            f"🤖 [{bot_name}] 可用命令:\n"
            "/pos - 当前净持仓、浮盈亏、Carry 现货与虚拟子账本\n"
            "/status - 权益、WS/对账健康、SL Guards、OnChain Gate 与组合概览\n"
            "/pnl - 今日/近 7 天/累计成交、手续费、资金费、Sleeve 归因与 TCA\n"
            "/logs [all] [条数] - 最近 WARNING/ERROR 日志（默认 15 条）\n"
            "/pause [原因] - 暂停开新仓（只平不开，保留止损保护）\n"
            "/resume - 恢复正常开仓\n"
            "/flatten - 紧急全平（两步确认：/flatten CONFIRM <口令>）\n"
            "/help - 显示此帮助"
        )
    return (
        f"🤖 <b>[{_esc(bot_name)}] 可用命令</b>\n"
        "<blockquote>"
        "<code>/pos</code> - 当前净持仓、Carry 现货与虚拟子账本\n"
        "<code>/status</code> - 权益、WS/对账健康、风控与组合状态\n"
        "<code>/pnl</code> - 1D/7D/累计成交、费率、Sleeve 归因与 TCA\n"
        "<code>/logs</code> [all] [条数] - 最近告警/错误日志（默认 15 条）\n"
        "<code>/pause</code> [原因] - 暂停开新仓（只平不开）\n"
        "<code>/resume</code> - 恢复正常开仓\n"
        "<code>/flatten</code> - 紧急全平（两步口令确认）\n"
        "<code>/help</code> - 显示此帮助"
        "</blockquote>"
    )


def parse_command_and_arg(text: str) -> Tuple[Optional[str], str]:
    """Extract normalized slash command (without ``@botname``) and optional argument string."""
    if not text:
        return None, ""
    parts = text.strip().split(None, 1)
    first = parts[0]
    if not first.startswith("/"):
        return None, ""
    cmd = first.split("@", 1)[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""
    return cmd, arg


def parse_command(text: str) -> Optional[str]:
    """Extract normalized slash command without ``@botname`` suffix or arguments."""
    cmd, _ = parse_command_and_arg(text)
    return cmd


def _build_keyboard(
    view: str,
    snapshot: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Build inline keyboard markup for interactive in-place refresh and view switching."""
    if view == "help":
        return {
            "inline_keyboard": [
                [
                    {"text": "📊 持仓", "callback_data": "nav:pos"},
                    {"text": "💰 盈亏", "callback_data": "nav:pnl"},
                    {"text": "🩺 状态", "callback_data": "nav:status"},
                    {"text": "📋 日志", "callback_data": "nav:logs"},
                ]
            ]
        }
    if view not in ("pos", "pos:detail", "pos:vbooks", "status", "pnl", "logs", "logs:all"):
        return None

    rows: List[List[Dict[str, str]]] = [
        [
            {"text": "🔄 刷新", "callback_data": f"nav:{view}"},
            {"text": "📊 持仓", "callback_data": "nav:pos"},
            {"text": "💰 盈亏", "callback_data": "nav:pnl"},
            {"text": "🩺 状态", "callback_data": "nav:status"},
        ]
    ]
    if view.startswith("pos"):
        sub: List[Dict[str, str]] = [
            {"text": "📋 概览", "callback_data": "nav:pos"},
            {"text": "💵 价格明细", "callback_data": "nav:pos:detail"},
        ]
        v31 = (snapshot or {}).get("v31_portfolio") if isinstance(snapshot, dict) else None
        vbooks = (v31.get("virtual_books_detail") or []) if isinstance(v31, dict) else []
        if isinstance(vbooks, list) and vbooks:
            sub.append({"text": "📚 子账本", "callback_data": "nav:pos:vbooks"})
        rows.append(sub)
    elif view.startswith("logs"):
        rows.append([
            {"text": "⚠️ 仅告警", "callback_data": "nav:logs"},
            {"text": "📜 全部日志", "callback_data": "nav:logs:all"},
        ])
    return {"inline_keyboard": rows}


class TelegramCommandListener:
    """Async long-polling handler for Telegram commands and inline keyboard callbacks."""

    def __init__(
        self,
        *,
        bot_name: str,
        token: str,
        allowed_chat_id: str,
        snapshot_provider: Callable[[], Dict[str, Any]],
        ledger: Any = None,
        thread_id: Optional[int] = None,
        readonly_chat_ids: Optional[Iterable[str]] = None,
        admin_user_ids: Optional[Iterable[str]] = None,
        started_at: Optional[float] = None,
        on_pause: Optional[Callable[[str], Any]] = None,
        on_resume: Optional[Callable[[], Any]] = None,
        on_flatten: Optional[Callable[[str], Any]] = None,
    ):
        self.bot_name = bot_name
        self.token = token.strip()
        self.allowed_chat_id = str(allowed_chat_id).strip()
        self.readonly_chat_ids: FrozenSet[str] = frozenset(
            str(cid).strip() for cid in (readonly_chat_ids or ()) if str(cid).strip()
        )
        self.admin_user_ids: FrozenSet[str] = frozenset(
            str(uid).strip() for uid in (admin_user_ids or ()) if str(uid).strip()
        )
        self.thread_id = thread_id
        self.snapshot_provider = snapshot_provider
        self.ledger = ledger
        self.started_at = started_at
        self.on_pause = on_pause
        self.on_resume = on_resume
        self.on_flatten = on_flatten
        self._flatten_token: Optional[str] = None
        self._flatten_token_exp: float = 0.0
        self._offset: Optional[int] = None
        self._stop_event = asyncio.Event()
        self._task: Optional[asyncio.Task[None]] = None

    @staticmethod
    def commands_enabled_from_env() -> bool:
        raw = os.environ.get("NABOT_TELEGRAM_COMMANDS")
        if raw is None or raw.strip() == "":
            return True
        return raw.strip().lower() in ("1", "true", "yes", "on")

    @staticmethod
    def readonly_chat_ids_from_env() -> FrozenSet[str]:
        raw = os.environ.get("NABOT_TELEGRAM_READONLY_CHAT_IDS", "")
        if not raw.strip():
            return frozenset()
        return frozenset(part.strip() for part in raw.split(",") if part.strip())

    @staticmethod
    def admin_user_ids_from_env() -> FrozenSet[str]:
        raw = os.environ.get("NABOT_TELEGRAM_ADMIN_USER_IDS", "")
        if not raw.strip():
            return frozenset()
        return frozenset(part.strip() for part in raw.split(",") if part.strip())

    def _is_admin_sender(self, sender_id: Optional[str]) -> bool:
        """When NABOT_TELEGRAM_ADMIN_USER_IDS is set, require sender from.id membership for privileged ops."""
        if not self.admin_user_ids:
            return True
        if not sender_id:
            return False
        return str(sender_id).strip() in self.admin_user_ids

    def _chat_access(self, chat_id: str) -> Optional[str]:
        if chat_id == self.allowed_chat_id:
            return "admin"
        if chat_id in self.readonly_chat_ids:
            return "readonly"
        return None

    def _redact(self, text: str) -> str:
        if self.token and self.token in text:
            return text.replace(self.token, "***")
        return text

    def start(self) -> None:
        if not (self.token and self.allowed_chat_id):
            return
        if self._task is None or self._task.done():
            self._stop_event.clear()
            if self.allowed_chat_id.startswith("-") and not self.admin_user_ids:
                logger.warning(
                    "Telegram allowed_chat_id=%s looks like a group chat but NABOT_TELEGRAM_ADMIN_USER_IDS is unset; "
                    "set NABOT_TELEGRAM_ADMIN_USER_IDS to restrict /pause, /resume, /flatten, /logs to specific senders",
                    self.allowed_chat_id,
                )
            self._task = asyncio.create_task(self._run_loop(), name="nabot-tg-commands")
            logger.info("Started Telegram command listener (/pos, /status, /pnl, /logs, /help)")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        self._task = None

    async def _skip_backlog(self, session: aiohttp.ClientSession, proxy: Optional[str]) -> None:
        url = f"https://api.telegram.org/bot{self.token}/getUpdates"
        params = {"offset": -1, "timeout": 0}
        try:
            async with session.get(url, params=params, proxy=proxy) as resp:
                if resp.status != 200:
                    return
                data = json.loads(await resp.text())
                results = data.get("result") if isinstance(data, dict) else None
                if isinstance(results, list) and results:
                    last_id = results[-1].get("update_id")
                    if isinstance(last_id, int):
                        self._offset = last_id + 1
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Telegram backlog skip skipped: %s", self._redact(str(exc)))

    async def _run_loop(self) -> None:
        proxy = resolve_http_proxy()
        timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_S)
        err_streak = 0
        try:
            async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
                await self._skip_backlog(session, proxy)
                while not self._stop_event.is_set():
                    ok, wait_s = await self._poll_once(session, proxy)
                    if ok:
                        err_streak = 0
                        continue
                    delay = wait_s if wait_s is not None else BACKOFF_SCHEDULE_S[min(err_streak, len(BACKOFF_SCHEDULE_S) - 1)]
                    err_streak += 1
                    try:
                        await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
                    except asyncio.TimeoutError:
                        pass
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Telegram command listener exited unexpectedly: %s", self._redact(str(exc)))

    async def _poll_once(
        self,
        session: aiohttp.ClientSession,
        proxy: Optional[str],
    ) -> Tuple[bool, Optional[float]]:
        url = f"https://api.telegram.org/bot{self.token}/getUpdates"
        params: Dict[str, Any] = {
            "timeout": POLL_TIMEOUT_S,
            "allowed_updates": json.dumps(["message", "channel_post", "callback_query"]),
        }
        if self._offset is not None:
            params["offset"] = self._offset
        try:
            async with session.get(url, params=params, proxy=proxy) as resp:
                raw = await resp.text()
                if resp.status == 409:
                    logger.warning("Telegram getUpdates conflict (HTTP 409): another process is polling this bot token")
                    return False, 60.0
                if resp.status >= 400:
                    logger.warning("Telegram getUpdates returned HTTP %d: %s", resp.status, self._redact(raw[:200]))
                    return False, None
                data = json.loads(raw)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Telegram getUpdates error: %s", self._redact(str(exc)))
            return False, None

        if not isinstance(data, dict) or not data.get("ok"):
            logger.warning("Telegram getUpdates API error: %s", self._redact(str((data or {}).get("description", ""))))
            return False, None

        for update in data.get("result") or []:
            if not isinstance(update, dict):
                continue
            uid = update.get("update_id")
            if isinstance(uid, int):
                self._offset = uid + 1
            await self.handle_update(update, session=session, proxy=proxy)
        return True, None

    def _command_to_view(self, command: str, arg: str = "") -> Optional[str]:
        if command in ("/pos", "/positions"):
            low = arg.strip().lower()
            if low in ("detail", "px", "price"):
                return "pos:detail"
            if low in ("vbooks", "vbook", "sub", "books"):
                return "pos:vbooks"
            return "pos"
        if command == "/status":
            return "status"
        if command == "/pnl":
            return "pnl"
        if command == "/logs":
            tokens = arg.strip().lower().split()
            return "logs:all" if "all" in tokens else "logs"
        if command in ("/help", "/start"):
            return "help"
        return None

    def _render_view(self, view: str, *, log_arg: Optional[str] = None) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        if view in ("pos", "pos:detail", "pos:vbooks"):
            snap = self.snapshot_provider()
            sub_view = view.split(":", 1)[1] if ":" in view else "overview"
            text = format_positions_message(snap, bot_name=self.bot_name, html=True, view=sub_view)
            return text, _build_keyboard(view, snap)
        if view == "status":
            snap = self.snapshot_provider()
            text = format_status_message(snap, bot_name=self.bot_name, started_at=self.started_at, html=True)
            return text, _build_keyboard("status", snap)
        if view == "pnl":
            snap = self.snapshot_provider()
            text = format_pnl_message(snap, bot_name=self.bot_name, ledger=self.ledger, html=True)
            return text, _build_keyboard("pnl", snap)
        if view in ("logs", "logs:all"):
            arg = log_arg if log_arg is not None else ("all" if view == "logs:all" else "")
            text = format_logs_message(bot_name=self.bot_name, arg=arg, redact_fn=self._redact, html=True)
            return text, _build_keyboard(view)
        if view == "help":
            return format_help_message(self.bot_name, html=True), _build_keyboard("help")
        return None, None

    def build_reply(self, command: str, arg: str = "") -> Optional[str]:
        view = self._command_to_view(command, arg=arg)
        if view is None:
            return None
        text, _ = self._render_view(view, log_arg=arg if command == "/logs" else None)
        return text

    async def _build_reply_async(self, command: str, arg: str = "") -> Optional[str]:
        text, _ = await self._build_reply_with_markup_async(command, arg=arg)
        return text

    async def _build_reply_with_markup_async(
        self,
        command: str,
        arg: str = "",
    ) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        if command == "/pause":
            if self.on_pause is None:
                return f"⏸️ <b>[{_esc(self.bot_name)}]</b> 当前实例未挂载 pause 回调。", None
            reason = arg.strip() or "telegram"
            res = self.on_pause(reason)
            if inspect.isawaitable(res):
                await res
            return f"⏸️ <b>[{_esc(self.bot_name)}]</b> 已进入 <code>PAUSED</code> 模式（只平不开）。原因: {_esc(reason)}", None
        if command == "/resume":
            if self.on_resume is None:
                return f"▶️ <b>[{_esc(self.bot_name)}]</b> 当前实例未挂载 resume 回调。", None
            res = self.on_resume()
            if inspect.isawaitable(res):
                await res
            return f"▶️ <b>[{_esc(self.bot_name)}]</b> 已恢复正常运行。", None
        if command == "/flatten":
            if self.on_flatten is None:
                return f"🚨 <b>[{_esc(self.bot_name)}]</b> 当前实例未挂载 flatten 回调。", None
            parts = arg.strip().split()
            now_s = time.time()
            if len(parts) >= 2 and parts[0].upper() == "CONFIRM":
                tok = parts[1].strip()
                if self._flatten_token and tok == self._flatten_token and now_s <= self._flatten_token_exp:
                    self._flatten_token = None
                    self._flatten_token_exp = 0.0
                    reason = " ".join(parts[2:]).strip() or "telegram"
                    res = self.on_flatten(reason)
                    if inspect.isawaitable(res):
                        summary = await res
                    else:
                        summary = res
                    if isinstance(summary, dict):
                        return (
                            f"🚨 <b>[{_esc(self.bot_name)}] 紧急全平已执行</b>\n"
                            f"撤单 <code>{summary.get('cancelled_orders', 0)}</code> · "
                            f"平合约 <code>{len(summary.get('closed_swaps') or [])}</code> · "
                            f"平现货 <code>{len(summary.get('closed_spots') or [])}</code> · "
                            f"错误 <code>{len(summary.get('errors') or [])}</code>"
                        ), None
                    return f"🚨 <b>[{_esc(self.bot_name)}]</b> 紧急全平指令已提交。", None
                return f"⚠️ <b>[{_esc(self.bot_name)}]</b> 确认口令无效或已过期，请重新发送 <code>/flatten</code>。", None
            self._flatten_token = secrets.token_hex(3).upper()
            self._flatten_token_exp = now_s + 60.0
            return (
                f"⚠️ <b>[{_esc(self.bot_name)}]</b> 危险操作：紧急全平将撤销所有挂单、市价平掉全部受管合约与 Carry 现货并停机！\n"
                f"请在 60 秒内发送：\n<pre>\n/flatten CONFIRM {self._flatten_token}\n</pre>"
            ), None

        view = self._command_to_view(command, arg=arg)
        if view is None:
            return None, None
        # Offload SQLite / disk-log rendering to a worker thread so the trading asyncio loop never stalls.
        return await asyncio.to_thread(self._render_view, view, log_arg=arg if command == "/logs" else None)

    async def handle_update(
        self,
        update: Dict[str, Any],
        *,
        session: aiohttp.ClientSession,
        proxy: Optional[str] = None,
    ) -> bool:
        cb = update.get("callback_query")
        if isinstance(cb, dict):
            cb_id = str(cb.get("id") or "")
            msg = cb.get("message") or {}
            chat = msg.get("chat") if isinstance(msg, dict) else None
            if not isinstance(chat, dict) or "id" not in chat:
                return False
            chat_id = str(chat["id"])
            access = self._chat_access(chat_id)
            if access is None:
                logger.debug("Ignoring Telegram callback from unauthorized chat_id=%s", chat_id)
                return False
            cb_from = cb.get("from") if isinstance(cb.get("from"), dict) else {}
            cb_sender_id = str(cb_from["id"]) if "id" in cb_from else None
            data = str(cb.get("data") or "")
            if not data.startswith("nav:"):
                if cb_id:
                    await self._answer_callback(session, cb_id, text=None, proxy=proxy)
                return False
            view = data[4:]
            if access == "readonly" and view not in READONLY_VIEWS:
                logger.debug("Ignoring disallowed readonly callback view=%s from chat_id=%s", view, chat_id)
                if cb_id:
                    await self._answer_callback(session, cb_id, text="只读群不支持此视图", proxy=proxy)
                return False
            if view.startswith("logs") and not self._is_admin_sender(cb_sender_id):
                if cb_id:
                    await self._answer_callback(session, cb_id, text="无权限查看日志", proxy=proxy)
                return False
            text, reply_markup = await asyncio.to_thread(self._render_view, view)
            message_id = msg.get("message_id")
            if text and isinstance(message_id, int):
                await self._edit_reply(
                    session,
                    chat_id,
                    message_id,
                    text,
                    reply_markup=reply_markup,
                    proxy=proxy,
                )
            if cb_id:
                await self._answer_callback(session, cb_id, text="已更新", proxy=proxy)
            return bool(text)

        msg = update.get("message") or update.get("channel_post")
        if not isinstance(msg, dict):
            return False
        chat = msg.get("chat")
        if not isinstance(chat, dict) or "id" not in chat:
            return False
        chat_id = str(chat["id"])
        access = self._chat_access(chat_id)
        if access is None:
            logger.debug("Ignoring Telegram command from unauthorized chat_id=%s", chat_id)
            return False
        cmd, arg = parse_command_and_arg(str(msg.get("text") or ""))
        if cmd is None:
            return False
        if access == "readonly" and cmd not in READONLY_COMMANDS:
            logger.info("Blocked non-readonly command %s in readonly chat_id=%s", cmd, chat_id)
            return False
        msg_from = msg.get("from") if isinstance(msg.get("from"), dict) else {}
        sender_id = str(msg_from["id"]) if "id" in msg_from else None
        if cmd in ("/pause", "/resume", "/flatten", "/logs") and not self._is_admin_sender(sender_id):
            logger.warning("Blocked privileged command %s from non-admin sender_id=%s in chat_id=%s", cmd, sender_id, chat_id)
            return False
        reply, reply_markup = await self._build_reply_with_markup_async(cmd, arg=arg)
        if not reply:
            return False
        msg_thread_id = msg.get("message_thread_id") or self.thread_id
        msg_id = msg.get("message_id")
        reply_to_id = msg_id if (access == "readonly" and isinstance(msg_id, int)) else None
        await self._send_reply(
            session,
            chat_id,
            reply,
            proxy=proxy,
            thread_id=msg_thread_id,
            reply_to_message_id=reply_to_id,
            reply_markup=reply_markup,
            parse_mode="HTML",
        )
        return True

    async def _send_reply(
        self,
        session: aiohttp.ClientSession,
        chat_id: str,
        text: str,
        *,
        proxy: Optional[str],
        thread_id: Optional[int] = None,
        reply_to_message_id: Optional[int] = None,
        reply_markup: Optional[Dict[str, Any]] = None,
        parse_mode: Optional[str] = "HTML",
    ) -> None:
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        chunks = chunk_telegram_text(text)
        # Only use HTML parse_mode when the full message fits in a single chunk so tags are never split.
        effective_parse_mode = parse_mode if len(chunks) == 1 else None
        for idx, chunk in enumerate(chunks):
            if len(chunk) > TELEGRAM_MAX_LEN:
                chunk = chunk[:TELEGRAM_MAX_LEN]
            payload: Dict[str, Any] = {
                "chat_id": chat_id,
                "text": chunk,
                "disable_web_page_preview": True,
            }
            if effective_parse_mode:
                payload["parse_mode"] = effective_parse_mode
            if thread_id is not None:
                payload["message_thread_id"] = thread_id
            if reply_to_message_id is not None and idx == 0:
                payload["reply_to_message_id"] = reply_to_message_id
                payload["allow_sending_without_reply"] = True
            if reply_markup is not None and idx == len(chunks) - 1:
                payload["reply_markup"] = reply_markup
            try:
                async with session.post(url, json=payload, proxy=proxy) as resp:
                    if resp.status >= 400:
                        raw = await resp.text()
                        if resp.status == 400 and effective_parse_mode and "can't parse entities" in raw.lower():
                            payload.pop("parse_mode", None)
                            async with session.post(url, json=payload, proxy=proxy) as retry_resp:
                                if retry_resp.status >= 400:
                                    retry_raw = await retry_resp.text()
                                    logger.warning(
                                        "Telegram command reply retry failed HTTP %d: %s",
                                        retry_resp.status,
                                        self._redact(retry_raw[:200]),
                                    )
                        else:
                            logger.warning(
                                "Telegram command reply failed HTTP %d: %s",
                                resp.status,
                                self._redact(raw[:200]),
                            )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Telegram command reply error: %s", self._redact(str(exc)))

    async def _edit_reply(
        self,
        session: aiohttp.ClientSession,
        chat_id: str,
        message_id: int,
        text: str,
        *,
        reply_markup: Optional[Dict[str, Any]] = None,
        proxy: Optional[str] = None,
        parse_mode: Optional[str] = "HTML",
    ) -> None:
        url = f"https://api.telegram.org/bot{self.token}/editMessageText"
        if len(text) > TELEGRAM_MAX_LEN:
            text = text[:TELEGRAM_MAX_LEN]
        payload: Dict[str, Any] = {
            "chat_id": chat_id,
            "message_id": message_id,
            "text": text,
            "disable_web_page_preview": True,
        }
        if parse_mode:
            payload["parse_mode"] = parse_mode
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        try:
            async with session.post(url, json=payload, proxy=proxy) as resp:
                if resp.status >= 400:
                    raw = await resp.text()
                    low = raw.lower()
                    if resp.status == 400 and "message is not modified" in low:
                        return
                    if resp.status == 400 and parse_mode and "can't parse entities" in low:
                        payload.pop("parse_mode", None)
                        async with session.post(url, json=payload, proxy=proxy) as retry_resp:
                            if retry_resp.status >= 400:
                                retry_raw = await retry_resp.text()
                                if "message is not modified" not in retry_raw.lower():
                                    logger.warning(
                                        "Telegram editMessageText retry failed HTTP %d: %s",
                                        retry_resp.status,
                                        self._redact(retry_raw[:200]),
                                    )
                    else:
                        logger.warning(
                            "Telegram editMessageText failed HTTP %d: %s",
                            resp.status,
                            self._redact(raw[:200]),
                        )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Telegram editMessageText error: %s", self._redact(str(exc)))

    async def _answer_callback(
        self,
        session: aiohttp.ClientSession,
        callback_query_id: str,
        *,
        text: Optional[str] = None,
        proxy: Optional[str] = None,
    ) -> None:
        url = f"https://api.telegram.org/bot{self.token}/answerCallbackQuery"
        payload: Dict[str, Any] = {"callback_query_id": callback_query_id}
        if text:
            payload["text"] = text
        try:
            async with session.post(url, json=payload, proxy=proxy) as resp:
                if resp.status >= 400:
                    raw = await resp.text()
                    logger.debug(
                        "Telegram answerCallbackQuery failed HTTP %d: %s",
                        resp.status,
                        self._redact(raw[:200]),
                    )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Telegram answerCallbackQuery error: %s", self._redact(str(exc)))
