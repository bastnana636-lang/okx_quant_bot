"""Lightweight read-only Telegram command listener (``/pos``, ``/status``, ``/pnl``, ``/logs``, ``/help``).

Uses ``getUpdates`` long-polling restricted strictly to the configured
``NABOT_TELEGRAM_CHAT_ID``. Reads in-memory engine snapshots, local SQLite
ledger, and local rotating logs — zero extra OKX API calls and zero trading mutations.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import secrets
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import aiohttp

from nabot.okx.ws import resolve_http_proxy
from nabot.runtime import state as bot_state
from nabot.runtime.alerts import TELEGRAM_MAX_LEN, chunk_telegram_text

logger = logging.getLogger(__name__)

POLL_TIMEOUT_S = 25
REQUEST_TIMEOUT_S = 35.0
BACKOFF_SCHEDULE_S = (2.0, 5.0, 15.0, 30.0, 60.0)
_BEIJING_TZ = timezone(timedelta(hours=8), name="UTC+8")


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


def format_positions_message(snapshot: Dict[str, Any], *, bot_name: str) -> str:
    """Format current exchange net positions, spot carry legs, and virtual sub-books."""
    acct = snapshot.get("account_summary") or {}
    equity = acct.get("total_equity_usd")
    avail = acct.get("available_usdt")
    positions = _collect_positions(snapshot)
    v31 = snapshot.get("v31_portfolio") if isinstance(snapshot.get("v31_portfolio"), dict) else None

    header_parts = [f"📊 [{bot_name}] 持仓概览"]
    demo = bool((snapshot.get("engine") or {}).get("demo"))
    if demo:
        header_parts[0] += " (DEMO)"
    lines = header_parts

    summary_bits: List[str] = []
    if equity is not None:
        summary_bits.append(f"权益 {float(equity):,.2f} USDT")
    if avail is not None:
        summary_bits.append(f"可用 {float(avail):,.2f}")
    if v31 and isinstance(v31.get("vol_target"), dict):
        eff = v31["vol_target"].get("eff_gross_lev")
        if eff is not None:
            summary_bits.append(f"总杠杆 {float(eff):.2f}x")
    if summary_bits:
        lines.append(" | ".join(summary_bits))

    if not positions:
        lines.append("\n当前无永续净持仓。")
    else:
        def _notional(p: Dict[str, Any]) -> float:
            px = p.get("mark_price") or p.get("entry_price") or 0.0
            return abs(float(p.get("amount") or 0.0) * float(px))

        positions_sorted = sorted(positions, key=_notional, reverse=True)
        total_upnl = sum(float(p.get("unrealized_pnl") or 0.0) for p in positions_sorted)
        total_notional = sum(_notional(p) for p in positions_sorted)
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
            notional = _notional(p)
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

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines.append(f"\ntime: {ts}")
    return "\n".join(lines)


def format_status_message(
    snapshot: Dict[str, Any],
    *,
    bot_name: str,
    started_at: Optional[float] = None,
    log_path: Optional[Path] = None,
) -> str:
    """Format compact runtime, balance, health, SL Guards, OnChain Gate, and portfolio status."""
    running = bool(snapshot.get("running"))
    demo = bool((snapshot.get("engine") or {}).get("demo"))
    mode_tag = "DEMO" if demo else "LIVE"
    state_icon = "✅ RUNNING" if running else "⏹ STOPPED"
    lines = [f"{state_icon} [{bot_name}] ({mode_tag})"]

    if started_at is not None and running:
        lines.append(f"运行时间: {_fmt_uptime(time.time() - started_at)}")

    acct = snapshot.get("account_summary") or {}
    positions = _collect_positions(snapshot)
    total_upnl = sum(float(p.get("unrealized_pnl") or 0.0) for p in positions)
    if acct.get("total_equity_usd") is not None:
        lines.append(
            f"权益: {float(acct['total_equity_usd']):,.2f} USDT | "
            f"可用: {float(acct.get('available_usdt') or 0.0):,.2f} USDT"
        )
    lines.append(f"净持仓: {len(positions)} 个 | 总浮盈亏: {total_upnl:+.2f} USDT")

    health = snapshot.get("health") or {}
    ws_map = health.get("ws") or {}
    ws_parts: List[str] = []
    for name in ("private", "public", "candles"):
        info = ws_map.get(name)
        if not isinstance(info, dict):
            continue
        ok = bool(info.get("connected"))
        age = info.get("last_recv_age_s")
        age_str = f"({age}s)" if age is not None else ""
        ws_parts.append(f"{name}:{'OK' if ok else 'DOWN'}{age_str}")
    if ws_parts:
        lines.append("WS: " + " | ".join(ws_parts))

    rec_ok = health.get("reconcile_ok")
    rec_str = "OK" if rec_ok is not False else f"FAIL ({health.get('last_reconcile_error') or 'err'})"
    lag_ms = health.get("loop_lag_ms")
    ord_fail = health.get("order_failures_1h", 0)
    err_count = _recent_log_error_count(log_path=log_path)
    lines.append(f"对账: {rec_str} | tick: {lag_ms}ms | 下单失败(1h): {ord_fail} | 日志错误: {err_count}")

    sl_guards = health.get("sl_guards")
    if isinstance(sl_guards, dict) and sl_guards.get("total") is not None:
        g, t = int(sl_guards.get("guarded") or 0), int(sl_guards.get("total") or 0)
        tag = "✅" if g >= t else "⚠️"
        lines.append(f"SL Guards: {tag} {g}/{t}")

    peak_eq = health.get("peak_equity_usd")
    dd_lim = health.get("max_global_drawdown_quote")
    if peak_eq and dd_lim and acct.get("total_equity_usd") is not None:
        dd_cur = max(0.0, float(peak_eq) - float(acct["total_equity_usd"]))
        lines.append(f"回撤保护: 当前 -{dd_cur:.2f} / 上限 -{float(dd_lim):.0f} USDT (峰值 {float(peak_eq):.2f})")

    if health.get("drawdown_halted"):
        lines.append("🚨 回撤熔断已触发 (drawdown_halted=true)")
    if health.get("paused"):
        reason = health.get("pause_reason") or "manual"
        lines.append(f"⏸️ PAUSED (只平不开): {reason}")

    v31 = snapshot.get("v31_portfolio") if isinstance(snapshot.get("v31_portfolio"), dict) else None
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
            gate_s = "READY" if oc.get("ready") else "WARMUP"
            lines.append(
                f"OnChain: {gate_s} ({oc.get('assets_covered', 0)} assets, ADR {oc.get('adr_assets', 0)}) | "
                f"CEX Z3 {z3_s} | Sply7d {sply_s}"
            )
        if vt:
            est = vt.get("est_ann_vol")
            est_str = f"{float(est):.2f}" if est is not None else "warmup"
            lines.append(
                f"波动率目标 {float(vt.get('target_vol', 0)):.2f} (est {est_str}, scale {float(vt.get('scale', 1)):.2f}) | "
                f"总杠杆 {float(vt.get('eff_gross_lev', 0)):.2f}x / {float(vt.get('max_gross_lev', 0)):.1f}x"
            )

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines.append(f"\ntime: {ts}")
    return "\n".join(lines)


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


def format_pnl_message(snapshot: Dict[str, Any], *, bot_name: str, ledger: Any = None) -> str:
    """Format trading activity, fees, funding, unrealized PnL, and drawdown stats."""
    acct = snapshot.get("account_summary") or {}
    positions = _collect_positions(snapshot)
    total_upnl = sum(float(p.get("unrealized_pnl") or 0.0) for p in positions)
    health = snapshot.get("health") or {}

    lines = [f"💰 [{bot_name}] 盈亏与成交统计"]
    if acct.get("total_equity_usd") is not None:
        lines.append(f"当前权益: {float(acct['total_equity_usd']):,.2f} USDT | 浮盈亏: {total_upnl:+.2f} USDT")

    peak_eq = health.get("peak_equity_usd")
    dd_lim = health.get("max_global_drawdown_quote")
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
        if hasattr(ledger, "get_sleeve_attribution"):
            try:
                attr = ledger.get_sleeve_attribution(days=7.0)
                if isinstance(attr, dict) and attr:
                    a_lines = ["\n• 7d Sleeve归因:"]
                    for sl, vals in sorted(attr.items()):
                        a_lines.append(
                            f"  {sl}: {float(vals.get('pnl_usd', 0.0)):+.2f} USDT "
                            f"(cum {float(vals.get('cum_pnl_usd', 0.0)):+.2f})"
                        )
                    lines.extend(a_lines)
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
                        f"\n• 7d 执行TCA: {int(tca['total_orders'])} 单 | Maker率 {mf_s} | "
                        f"超时 {int(tca.get('maker_timeouts') or 0)} | 加权滑点 {ws_s}"
                    )
            except Exception:
                logger.debug("Failed to query execution TCA for /pnl", exc_info=True)
    else:
        lines.append("\n（未挂载账本数据库，无法查询历史成交与资金费）")

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines.append(f"\ntime: {ts}")
    return "\n".join(lines)


def format_logs_message(
    *,
    bot_name: str,
    arg: str = "",
    log_path: Optional[Path] = None,
    redact_fn: Optional[Callable[[str], str]] = None,
) -> str:
    """Return recent WARNING/ERROR/CRITICAL lines (or all levels when ``all`` is given)."""
    path = log_path or bot_state.structured_log_file()
    if not path.is_file():
        return f"📋 [{bot_name}] 暂无日志文件。"

    tokens = arg.strip().lower().split()
    show_all = "all" in tokens
    limit = 15
    for tok in tokens:
        if tok.isdigit():
            limit = max(5, min(30, int(tok)))

    raw_lines = bot_state.tail_lines(path, 500)
    if show_all:
        selected = raw_lines[-limit:]
        title = f"📋 [{bot_name}] 最近 {len(selected)} 条日志"
    else:
        matched = [
            ln for ln in raw_lines
            if " - WARNING - " in ln or " - ERROR - " in ln or " - CRITICAL - " in ln
        ]
        selected = matched[-limit:]
        title = f"📋 [{bot_name}] 最近 {len(selected)} 条告警/错误日志"

    if not selected:
        return f"📋 [{bot_name}] 最近 500 行内无 WARNING/ERROR 日志 ✅"

    cleaned: List[str] = []
    for ln in selected:
        text = redact_fn(ln) if redact_fn else ln
        # Keep timestamp + level + concise message
        if len(text) > 220:
            text = text[:217] + "..."
        cleaned.append(text)
    return title + "\n" + "\n".join(cleaned)


def format_help_message(bot_name: str) -> str:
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


class TelegramCommandListener:
    """Async long-polling handler for read-only Telegram commands."""

    def __init__(
        self,
        *,
        bot_name: str,
        token: str,
        allowed_chat_id: str,
        snapshot_provider: Callable[[], Dict[str, Any]],
        ledger: Any = None,
        thread_id: Optional[int] = None,
        started_at: Optional[float] = None,
        on_pause: Optional[Callable[[str], Any]] = None,
        on_resume: Optional[Callable[[], Any]] = None,
        on_flatten: Optional[Callable[[str], Any]] = None,
    ):
        self.bot_name = bot_name
        self.token = token.strip()
        self.allowed_chat_id = str(allowed_chat_id).strip()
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

    def _redact(self, text: str) -> str:
        if self.token and self.token in text:
            return text.replace(self.token, "***")
        return text

    def start(self) -> None:
        if not (self.token and self.allowed_chat_id):
            return
        if self._task is None or self._task.done():
            self._stop_event.clear()
            self._task = asyncio.create_task(self._run_loop(), name="nabot-tg-commands")
            logger.info("Started Telegram read-only command listener (/pos, /status, /pnl, /logs, /help)")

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
            "allowed_updates": json.dumps(["message", "channel_post"]),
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

    def build_reply(self, command: str, arg: str = "") -> Optional[str]:
        if command in ("/pos", "/positions"):
            return format_positions_message(self.snapshot_provider(), bot_name=self.bot_name)
        if command == "/status":
            return format_status_message(
                self.snapshot_provider(),
                bot_name=self.bot_name,
                started_at=self.started_at,
            )
        if command == "/pnl":
            return format_pnl_message(
                self.snapshot_provider(),
                bot_name=self.bot_name,
                ledger=self.ledger,
            )
        if command == "/logs":
            return format_logs_message(
                bot_name=self.bot_name,
                arg=arg,
                redact_fn=self._redact,
            )
        if command in ("/help", "/start"):
            return format_help_message(self.bot_name)
        return None

    async def _build_reply_async(self, command: str, arg: str = "") -> Optional[str]:
        if command == "/pause":
            if self.on_pause is None:
                return f"⏸️ [{self.bot_name}] 当前实例未挂载 pause 回调。"
            reason = arg.strip() or "telegram"
            res = self.on_pause(reason)
            if inspect.isawaitable(res):
                await res
            return f"⏸️ [{self.bot_name}] 已进入 PAUSED 模式（只平不开）。原因: {reason}"
        if command == "/resume":
            if self.on_resume is None:
                return f"▶️ [{self.bot_name}] 当前实例未挂载 resume 回调。"
            res = self.on_resume()
            if inspect.isawaitable(res):
                await res
            return f"▶️ [{self.bot_name}] 已恢复正常运行。"
        if command == "/flatten":
            if self.on_flatten is None:
                return f"🚨 [{self.bot_name}] 当前实例未挂载 flatten 回调。"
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
                            f"🚨 [{self.bot_name}] 紧急全平已执行:\n"
                            f"撤单: {summary.get('cancelled_orders', 0)} | "
                            f"平合约: {len(summary.get('closed_swaps') or [])} | "
                            f"平现货: {len(summary.get('closed_spots') or [])} | "
                            f"错误: {len(summary.get('errors') or [])}"
                        )
                    return f"🚨 [{self.bot_name}] 紧急全平指令已提交。"
                return f"⚠️ [{self.bot_name}] 确认口令无效或已过期，请重新发送 /flatten。"
            self._flatten_token = secrets.token_hex(3).upper()
            self._flatten_token_exp = now_s + 60.0
            return (
                f"⚠️ [{self.bot_name}] 危险操作：紧急全平将撤销所有挂单、市价平掉全部受管合约与 Carry 现货并停机！\n"
                f"请在 60 秒内发送：\n/flatten CONFIRM {self._flatten_token}"
            )
        return self.build_reply(command, arg=arg)

    async def handle_update(
        self,
        update: Dict[str, Any],
        *,
        session: aiohttp.ClientSession,
        proxy: Optional[str] = None,
    ) -> bool:
        msg = update.get("message") or update.get("channel_post")
        if not isinstance(msg, dict):
            return False
        chat = msg.get("chat")
        if not isinstance(chat, dict) or "id" not in chat:
            return False
        chat_id = str(chat["id"])
        if chat_id != self.allowed_chat_id:
            logger.debug("Ignoring Telegram command from unauthorized chat_id=%s", chat_id)
            return False
        cmd, arg = parse_command_and_arg(str(msg.get("text") or ""))
        if cmd is None:
            return False
        reply = await self._build_reply_async(cmd, arg=arg)
        if not reply:
            return False
        msg_thread_id = msg.get("message_thread_id") or self.thread_id
        await self._send_reply(session, chat_id, reply, proxy=proxy, thread_id=msg_thread_id)
        return True

    async def _send_reply(
        self,
        session: aiohttp.ClientSession,
        chat_id: str,
        text: str,
        *,
        proxy: Optional[str],
        thread_id: Optional[int] = None,
    ) -> None:
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        for chunk in chunk_telegram_text(text):
            if len(chunk) > TELEGRAM_MAX_LEN:
                chunk = chunk[:TELEGRAM_MAX_LEN]
            payload: Dict[str, Any] = {
                "chat_id": chat_id,
                "text": chunk,
                "disable_web_page_preview": True,
            }
            if thread_id is not None:
                payload["message_thread_id"] = thread_id
            try:
                async with session.post(url, json=payload, proxy=proxy) as resp:
                    if resp.status >= 400:
                        raw = await resp.text()
                        logger.warning("Telegram command reply failed HTTP %d: %s", resp.status, self._redact(raw[:200]))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Telegram command reply error: %s", self._redact(str(exc)))
