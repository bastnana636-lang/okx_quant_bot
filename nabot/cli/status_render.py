"""Rich ANSI-colored terminal status renderer for ``nabot status``.

Supports two layouts automatically based on the live snapshot:
  - **Portfolio Cockpit (V4 / V3.1)**: Full multi-sleeve overview (Exposure & Leverage
    gauge, Downside/Full EWMA Vol-Targeting, Sleeves summary, Net Positions with
    CORE/XSEC/CARRY attribution & target drift, Virtual Sub-Books with TP1/BE/SL floor,
    and compact Core 5m Signals).
  - **Legacy Single-Layer**: Preserves the original borderless terminal tables when
    ``v31_portfolio`` is disabled.
"""

from __future__ import annotations

import re
import sqlite3
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from nabot import root_path

ERROR_SCAN_LINES = 600
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


class Palette:
    """Minimal ANSI 256-color helper with clean no-color fallback."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def wrap(self, text: str, code: str) -> str:
        if not self.enabled or not text:
            return text
        return f"\x1b[{code}m{text}\x1b[0m"

    def bold(self, text: str) -> str:
        return self.wrap(text, "1")

    def dim(self, text: str) -> str:
        return self.wrap(text, "38;5;245")

    def green(self, text: str) -> str:
        return self.wrap(text, "38;5;78")

    def bold_green(self, text: str) -> str:
        return self.wrap(text, "1;38;5;84")

    def red(self, text: str) -> str:
        return self.wrap(text, "38;5;203")

    def bold_red(self, text: str) -> str:
        return self.wrap(text, "1;38;5;203")

    def yellow(self, text: str) -> str:
        return self.wrap(text, "38;5;221")

    def bold_yellow(self, text: str) -> str:
        return self.wrap(text, "1;38;5;221")

    def cyan(self, text: str) -> str:
        return self.wrap(text, "38;5;81")

    def bold_cyan(self, text: str) -> str:
        return self.wrap(text, "1;38;5;81")

    def white(self, text: str) -> str:
        return self.wrap(text, "38;5;254")

    def bold_white(self, text: str) -> str:
        return self.wrap(text, "1;38;5;255")


def _visible_len(text: str) -> int:
    return len(_ANSI_RE.sub("", text))


def _pad_cell(text: str, width: int, align_right: bool = False) -> str:
    pad = max(0, width - _visible_len(text))
    return (" " * pad + text) if align_right else (text + " " * pad)


def _truncate_plain(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    if max_len <= 1:
        return text[:max_len]
    return text[: max_len - 1] + "…"


def _to_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt_duration(seconds: Optional[float]) -> str:
    if seconds is None:
        return "-"
    total = max(0, int(seconds))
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


def _fmt_price(value: Any) -> str:
    num = _to_float(value)
    if num is None:
        return "-"
    abs_num = abs(num)
    if abs_num == 0:
        return "0"
    if abs_num >= 1000:
        return f"{num:,.2f}"
    if abs_num >= 100:
        return f"{num:.4f}".rstrip("0").rstrip(".")
    if abs_num >= 1:
        return f"{num:.5f}".rstrip("0").rstrip(".")
    if abs_num >= 0.001:
        return f"{num:.6f}".rstrip("0").rstrip(".")
    return f"{num:.8f}".rstrip("0").rstrip(".")


def _fmt_pnl(value: Any) -> str:
    num = _to_float(value)
    if num is None:
        return "-"
    if 0 < abs(num) < 0.01:
        return f"{num:+.4f}"
    return f"{num:+.2f}"


def _fmt_usd(value: Any, *, signed: bool = False, decimals: Optional[int] = None) -> str:
    num = _to_float(value)
    if num is None:
        return "-"
    if decimals is None:
        decimals = 0 if abs(num) >= 100 else (2 if abs(num) > 0 else 0)
    sign = ""
    if num < 0:
        sign = "-"
    elif signed and num > 0:
        sign = "+"
    return f"{sign}${abs(num):,.{decimals}f}"


def _fmt_pct(value: Any, *, signed: bool = True, decimals: int = 1) -> str:
    num = _to_float(value)
    if num is None:
        return "-"
    pct = num * 100.0
    spec = f"+.{decimals}f" if signed else f".{decimals}f"
    return f"{format(pct, spec)}%"


def _fmt_num(value: Any, decimals: int = 2, signed: bool = False) -> str:
    num = _to_float(value)
    if num is None:
        return "-"
    spec = f"+.{decimals}f" if signed else f".{decimals}f"
    return format(num, spec)


def _fmt_balances_parts(balances: Optional[Dict[str, Dict[str, Any]]]) -> List[Tuple[str, str]]:
    if not balances:
        return []
    result: List[Tuple[str, str]] = []
    for connector, assets in sorted(balances.items()):
        if not isinstance(assets, dict) or not assets:
            continue
        stables: List[str] = []
        others: List[str] = []
        dust_count = 0
        for asset, raw_amt in sorted(assets.items()):
            amt = _to_float(raw_amt)
            if amt is None or amt == 0:
                continue
            upper = asset.upper()
            if upper in ("USDT", "USDC", "USD"):
                if abs(amt) >= 0.01:
                    stables.append(f"{amt:,.2f} {upper}")
                else:
                    dust_count += 1
            elif upper in ("BTC", "ETH"):
                if abs(amt) >= 0.0001:
                    others.append(f"{amt:.4f}".rstrip("0").rstrip(".") + f" {upper}")
                else:
                    dust_count += 1
            elif abs(amt) >= 0.01:
                others.append(f"{amt:.4f}".rstrip("0").rstrip(".") + f" {upper}")
            else:
                dust_count += 1

        ordered = stables + others
        summary = ", ".join(ordered) if ordered else "0"
        if dust_count:
            summary += f" (+{dust_count} dust)"
        result.append((connector, summary))
    return result


def _signal_regime_raw(sig: Dict[str, Any]) -> Tuple[str, Optional[int], bool]:
    regime_dir = sig.get("regime_dir")
    active = bool(
        sig.get("signal")
        or sig.get("chop_mr_signal")
        or sig.get("chop_funding_signal")
        or sig.get("core_trend_signal")
    )
    if regime_dir == 1:
        return "▲ BULL", 1, active
    if regime_dir == -1:
        return "▼ BEAR", -1, active
    if regime_dir == 0:
        return "◆ CHOP", 0, active
    return "-", None, active


def _signal_mode_label(sig: Dict[str, Any], fallback_mode: Optional[str] = None) -> str:
    strategy = sig.get("strategy") or fallback_mode or "-"
    if strategy == "human_swing":
        has_mr = "chop_mr_z" in sig or "chop_mr_reason" in sig
        has_fund = "chop_funding_z" in sig or "chop_funding_reason" in sig
        if has_mr and has_fund:
            return "swing+mr+f"
        if has_mr:
            return "swing+mr"
        return "swing"
    if strategy == "mean_reversion":
        return "mr"
    return str(strategy)


def _signal_reason_label(sig: Dict[str, Any]) -> str:
    if sig.get("signal"):
        return f"SIG({int(sig['signal']):+d}) {sig.get('reason', '-')}"
    if sig.get("chop_mr_signal"):
        return f"MR({int(sig['chop_mr_signal']):+d}) {sig.get('chop_mr_reason', '-')}"
    if sig.get("chop_funding_signal"):
        return f"FUND({int(sig['chop_funding_signal']):+d}) {sig.get('chop_funding_reason', '-')}"
    if sig.get("core_trend_signal"):
        return f"CORE({int(sig['core_trend_signal']):+d}) {sig.get('core_trend_reason', '-')}"
    if sig.get("regime_dir") == 0 and sig.get("chop_mr_reason"):
        return str(sig["chop_mr_reason"])
    return str(sig.get("reason") or "-")


def _color_pnl_text(text: str, value: Optional[float], pal: Palette) -> str:
    if value is None:
        return pal.dim(text)
    if value > 0.0001:
        return pal.green(text)
    if value < -0.0001:
        return pal.red(text)
    return pal.dim(text)


def _color_side(side: str, pal: Palette) -> str:
    upper = side.upper()
    if upper in ("LONG", "BUY"):
        return pal.green(f"▲ {upper}")
    if upper in ("SHORT", "SELL"):
        return pal.red(f"▼ {upper}")
    return upper


def _render_lev_bar(eff_lev: float, max_lev: float, pal: Palette, width: int = 10) -> str:
    ratio = (eff_lev / max_lev) if max_lev > 0 else 0.0
    filled = max(0, min(width, int(round(ratio * width))))
    bar = "█" * filled + "░" * (width - filled)
    txt = f"[{bar}]"
    if ratio >= 0.90:
        return pal.bold_red(txt)
    if ratio >= 0.70:
        return pal.yellow(txt)
    return pal.green(txt)


def _next_utc_phase_label(phases: Sequence[int], now_ts: float) -> Optional[str]:
    clean = sorted({int(p) % 24 for p in phases})
    if not clean:
        return None
    sec_of_day = int(now_ts) % 86400
    best_wait: Optional[int] = None
    best_hr: int = clean[0]
    for hr in clean:
        target_s = hr * 3600
        wait = (target_s - sec_of_day) % 86400
        if wait == 0:
            wait = 86400
        if best_wait is None or wait < best_wait:
            best_wait = wait
            best_hr = hr
    if best_wait is None:
        return None
    return f"next {best_hr:02d}:00 UTC ({_fmt_duration(best_wait)})"


def _next_bucket_countdown(rebal_hours: int, now_ts: float) -> Optional[str]:
    if rebal_hours <= 0:
        return None
    period = int(rebal_hours) * 3600
    rem = period - (int(now_ts) % period)
    return _fmt_duration(rem)


def _render_terminal_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    pal: Palette,
    *,
    right_align: Optional[Set[int]] = None,
    summary_last_row: bool = False,
    indent: str = "  ",
) -> List[str]:
    """Render a borderless, cleanly aligned terminal table."""
    if not rows:
        return [indent + pal.dim("(none)")]
    right = right_align or set()
    widths = [_visible_len(h) for h in headers]
    for row in rows:
        for i, cell_val in enumerate(row):
            widths[i] = max(widths[i], _visible_len(cell_val))

    gap = "  "
    header_line = indent + gap.join(
        pal.dim(_pad_cell(h, widths[i], i in right)) for i, h in enumerate(headers)
    )
    total_w = sum(widths) + len(gap) * (len(headers) - 1)
    rule_line = indent + pal.dim("─" * total_w)

    lines = [header_line, rule_line]
    for idx, row in enumerate(rows):
        if summary_last_row and idx == len(rows) - 1 and len(rows) > 1:
            lines.append(rule_line)
        line = indent + gap.join(
            _pad_cell(row[i], widths[i], i in right) for i in range(len(headers))
        )
        lines.append(line)
    return lines


def _render_section_header(title: str, subtitle: Optional[str], pal: Palette) -> str:
    head = pal.bold_cyan(title)
    if subtitle:
        head += "   " + pal.dim(subtitle)
    return head


def _dedup_error_messages(messages: Sequence[str]) -> List[Tuple[str, int]]:
    grouped: List[Tuple[str, int]] = []
    for msg in messages:
        if grouped and grouped[-1][0] == msg:
            grouped[-1] = (msg, grouped[-1][1] + 1)
        else:
            grouped.append((msg, 1))
    return grouped


def _render_health_line(health: Dict[str, Any], pal: Palette) -> str:
    tick_ms = _to_float(health.get("loop_lag_ms")) or 0.0
    max_ms = _to_float(health.get("max_loop_lag_ms")) or 0.0
    offset_s = _to_float(health.get("server_time_offset_s")) or 0.0
    ord_fail = int(health.get("order_failures_1h") or 0)

    tick_txt = f"{tick_ms:.0f}ms"
    tick_str = pal.yellow(tick_txt) if tick_ms >= 500 else pal.white(tick_txt)
    fail_str = pal.red(str(ord_fail)) if ord_fail > 0 else pal.green("0")

    ws_parts: List[str] = []
    for k, v in (health.get("ws") or {}).items():
        if not isinstance(v, dict):
            continue
        re_cnt = int(v.get("reconnects") or 0)
        if v.get("connected"):
            lbl = f"{k}:up" + (f"({re_cnt})" if re_cnt else "")
            ws_parts.append(pal.green(lbl) if re_cnt == 0 else pal.yellow(lbl))
        else:
            ws_parts.append(pal.bold_red(f"{k}:DOWN"))
    ws_str = " ".join(ws_parts) if ws_parts else pal.dim("-")

    return (
        f"tick {tick_str} {pal.dim(f'(max {max_ms:.0f}ms)')}"
        f"  ·  clock {pal.white(f'{offset_s:+.2f}s')}"
        f"  ·  ord_fail {fail_str}"
        f"  ·  WS {ws_str}"
    )


def _format_market_regime_subtitle(market_regime: Dict[str, Any], pal: Palette) -> Optional[str]:
    if not market_regime:
        return None
    parts: List[str] = []
    btc_4h = market_regime.get("btc_4h_dir")
    btc_1d = market_regime.get("btc_1d_bull")
    if btc_4h is not None:
        b4_txt = "▲ BULL" if btc_4h == 1 else ("▼ BEAR" if btc_4h == -1 else "◆ CHOP")
        b1_part = ""
        if btc_1d is not None:
            b1_part = f" (1D: {'BULL' if btc_1d else 'BEAR'})"
        parts.append(f"BTC 4H: {b4_txt}{b1_part}")
    br_bull = _to_float(market_regime.get("breadth_bull"))
    br_bear = _to_float(market_regime.get("breadth_bear"))
    if br_bull is not None:
        if br_bear is not None and br_bear > br_bull and btc_4h == -1:
            parts.append(f"Breadth: {br_bear * 100:.0f}% bear")
        else:
            parts.append(f"Breadth: {br_bull * 100:.0f}% bull")
    swing_lock = bool(market_regime.get("any_swing_regime") or market_regime.get("has_macro_swing_open"))
    parts.append(f"SwingLock: {'ON' if swing_lock else 'OFF'}")
    return " · ".join(parts) if parts else None


def _load_baseline_equity_usd(name: str, cfg_file: Optional[str] = None) -> Optional[float]:
    """Read the earliest positive account equity snapshot from SQLite (read-only)."""
    clean_name = str(name or "").strip()
    if not clean_name or clean_name == "-":
        return None
    db_path = root_path() / "data" / f"{clean_name}.sqlite"
    if not db_path.is_file():
        return None
    try:
        uri = f"file:{db_path}?mode=ro"
        with sqlite3.connect(uri, uri=True, timeout=0.5) as conn:
            row = conn.execute(
                """
                SELECT equity_usd FROM EquitySnapshot
                WHERE equity_usd IS NOT NULL AND equity_usd > 0
                  AND (? IS NULL OR config_file_path = ?)
                ORDER BY hour_ts ASC, timestamp ASC
                LIMIT 1
                """,
                (cfg_file, cfg_file),
            ).fetchone()
            if row is None and cfg_file:
                row = conn.execute(
                    """
                    SELECT equity_usd FROM EquitySnapshot
                    WHERE equity_usd IS NOT NULL AND equity_usd > 0
                    ORDER BY hour_ts ASC, timestamp ASC
                    LIMIT 1
                    """
                ).fetchone()
    except (sqlite3.Error, OSError):
        return None
    val = _to_float(row[0]) if row else None
    return val if (val is not None and val > 0) else None


def _render_portfolio_cockpit(
    *,
    snapshot: Dict[str, Any],
    meta: Dict[str, Any],
    issues: Sequence[str],
    errors: Dict[str, Any],
    pal: Palette,
    now_ts: float,
    v31: Dict[str, Any],
) -> str:
    """Render Option A: Portfolio Cockpit dashboard for V4 / V3.1 multi-sleeve strategies."""
    running = bool(snapshot.get("running", True))
    name = snapshot.get("name") or meta.get("name") or "-"
    pid = snapshot.get("pid")
    started_at = _to_float(meta.get("started_at"))
    updated_at = _to_float(snapshot.get("updated_at"))
    uptime = (now_ts - started_at) if (running and started_at) else None
    snapshot_age = max(0.0, now_ts - updated_at) if updated_at is not None else None

    health = snapshot.get("health") or {}
    balances = snapshot.get("balances") or {}
    acct_summary = snapshot.get("account_summary") or {}
    account_positions = snapshot.get("account_positions") or {}
    strategy_data = snapshot.get("strategy_data") or {}
    ctrls: Dict[str, Dict[str, Any]] = strategy_data.get("controllers") or {}
    market_regime: Dict[str, Any] = strategy_data.get("market_regime") or {}

    ver_str = str(v31.get("version") or "V4")
    ver_upper = ver_str.upper()
    is_v7 = ver_upper.startswith("V7")
    is_v4 = ver_upper.startswith("V4")
    blend_mode = str(v31.get("xsec_blend_mode") or "standard").strip().lower()
    onchain = v31.get("onchain") if isinstance(v31.get("onchain"), dict) else None
    acct_lv = v31.get("account_level")
    carry_active = bool(v31.get("carry_active"))
    wide_ready = bool(v31.get("wide_ready"))
    wide_pairs = int(v31.get("wide_active_pairs") or 0)
    vt = v31.get("vol_target") or {}
    weights = v31.get("weights") or {}
    vbooks_detail: List[Dict[str, Any]] = list(v31.get("virtual_books_detail") or [])
    sleeve_swap: Dict[str, Dict[str, float]] = v31.get("sleeve_swap_usd") or {}
    targets_swap: Dict[str, Any] = v31.get("targets_swap_usd") or {}
    targets_spot: Dict[str, Any] = v31.get("targets_spot_usd") or {}
    managed_spot_pairs: Dict[str, Any] = v31.get("managed_spot_pairs") or {}
    managed_spot_usd: Dict[str, Any] = v31.get("managed_spot_usd") or {}
    _raw_tr = v31.get("xsec_tranche_counts")
    xsec_tranche_counts: Dict[str, int] = _raw_tr if isinstance(_raw_tr, dict) else {}
    xsec_phases: List[int] = list(v31.get("xsec_tranche_phases") or [0, 6, 12, 18])
    pending_orders = v31.get("pending_orders") or {}
    pending_swap: Dict[str, Dict[str, Any]] = pending_orders.get("swap") or {}
    disaster_stops_raw = v31.get("disaster_stops")
    has_disaster_info = isinstance(disaster_stops_raw, list)
    disaster_stops: Set[str] = set(disaster_stops_raw or [])

    # Reference prices from controllers & virtual books
    mark_by_pair: Dict[str, float] = {}
    for info in ctrls.values():
        pair = info.get("trading_pair")
        ref = _to_float((info.get("custom_info") or {}).get("reference_price"))
        if pair and ref is not None and ref > 0:
            mark_by_pair[pair] = ref
    for vb in vbooks_detail:
        p = vb.get("pair")
        mk = _to_float(vb.get("mark"))
        if p and mk is not None and mk > 0 and p not in mark_by_pair:
            mark_by_pair[p] = mk

    # Flatten exchange positions
    flat_positions: List[Dict[str, Any]] = []
    for plist in account_positions.values():
        if isinstance(plist, list):
            flat_positions.extend(plist)

    # Compute Equity, PnL, Exposure
    vbook_realized = sum(
        (_to_float((info.get("performance") or {}).get("realized_pnl_quote")) or 0.0)
        for info in ctrls.values()
    )
    exch_upnl = sum((_to_float(pos.get("unrealized_pnl")) or 0.0) for pos in flat_positions)
    total_margin = 0.0
    swap_long_usd = 0.0
    swap_short_usd = 0.0
    for pos in flat_positions:
        pair = pos.get("trading_pair") or ""
        side_raw = str(pos.get("side") or "").upper()
        amt = _to_float(pos.get("amount")) or 0.0
        entry = _to_float(pos.get("entry_price")) or 0.0
        lev = _to_float(pos.get("leverage")) or 1.0
        mark = _to_float(pos.get("mark_price")) or mark_by_pair.get(pair) or entry
        notional = amt * mark
        if side_raw == "SHORT":
            swap_short_usd += notional
        else:
            swap_long_usd += notional
        if lev > 0 and entry > 0:
            total_margin += amt * entry / lev

    spot_long_usd = sum(abs(_to_float(v) or 0.0) for v in managed_spot_usd.values())
    if spot_long_usd == 0.0 and targets_spot:
        spot_long_usd = sum(abs(_to_float(v) or 0.0) for v in targets_spot.values())

    total_long_usd = swap_long_usd + spot_long_usd
    total_short_usd = swap_short_usd
    net_usd = total_long_usd - total_short_usd
    gross_usd = total_long_usd + total_short_usd

    equity_usd = _to_float(acct_summary.get("total_equity_usd")) or _to_float(v31.get("equity_usd"))
    if equity_usd is None or equity_usd <= 0:
        for assets in balances.values():
            if isinstance(assets, dict) and _to_float(assets.get("USDT")):
                equity_usd = _to_float(assets.get("USDT"))
                break
    avail_usdt = _to_float(acct_summary.get("available_usdt"))
    total_roe = (exch_upnl / total_margin * 100.0) if total_margin > 0 else None

    eff_lev = _to_float(vt.get("eff_gross_lev"))
    if (eff_lev is None or eff_lev == 0.0) and equity_usd and equity_usd > 0 and gross_usd > 0:
        eff_lev = gross_usd / equity_usd
    eff_lev = eff_lev or 0.0
    max_lev = _to_float(vt.get("max_gross_lev")) or 3.5

    # --- 1. Top Status Banner & Risk Telemetry ---
    is_paused = bool(health.get("paused"))
    pause_reason = str(health.get("pause_reason") or "").strip()
    if not running:
        badge = pal.bold_red("● STOPPED")
    elif is_paused:
        badge = pal.bold_yellow("● PAUSED")
    elif issues:
        badge = pal.bold_yellow("● DEGRADED")
    else:
        badge = pal.bold_green("● RUNNING")

    lv_part = f" (acctLv={acct_lv})" if acct_lv is not None else ""
    right_meta = (
        f"PID {pid or '-'} · Up {_fmt_duration(uptime)} · "
        f"Sync {f'{snapshot_age:.0f}s ago' if snapshot_age is not None else '-'}"
    )
    banner = f"{badge}  {pal.bold_white(str(name))}  {pal.cyan(ver_str + lv_part)}    {pal.dim(right_meta)}"
    divider = pal.dim("━" * max(88, min(116, _visible_len(banner) + 4)))

    # Equity & PnL line
    bal_parts = _fmt_balances_parts(balances)
    if equity_usd is not None and equity_usd > 0:
        eq_str = pal.bold_white(f"{equity_usd:,.2f} USDT")
        if avail_usdt is not None:
            eq_str += pal.dim(f" (Avail {avail_usdt:,.2f})")
    elif bal_parts:
        eq_str = " | ".join(f"{pal.bold_white(s)}" for _, s in bal_parts)
    else:
        eq_str = pal.dim("-")

    base_eq = (
        _to_float(acct_summary.get("baseline_equity_usd"))
        or _to_float(v31.get("baseline_equity_usd"))
        or _load_baseline_equity_usd(str(name), meta.get("file") or meta.get("config_file_path"))
    )
    pnl_detail_parts = [f"{pal.dim('Unreal')} {_color_pnl_text(_fmt_pnl(exch_upnl), exch_upnl, pal)}"]
    if abs(vbook_realized) >= 0.005:
        pnl_detail_parts.append(f"{pal.dim('vBook')} {_color_pnl_text(_fmt_pnl(vbook_realized), vbook_realized, pal)}")
    pnl_detail = " · ".join(pnl_detail_parts)

    if base_eq is not None and base_eq > 0 and equity_usd is not None and equity_usd > 0:
        eq_pnl = equity_usd - base_eq
        eq_pnl_pct = eq_pnl / base_eq * 100.0
        pnl_head = f"{_fmt_pnl(eq_pnl)} ({eq_pnl_pct:+.2f}%)"
        pnl_str = f"{_color_pnl_text(pnl_head, eq_pnl, pal)}  {pnl_detail}"
    else:
        pnl_str = pnl_detail

    # Exposure & Leverage Gauge line
    act_lev = _to_float(vt.get("actual_gross_lev"))
    if act_lev is None and equity_usd and equity_usd > 0:
        act_lev = gross_usd / equity_usd
    act_part = f" (act {act_lev:.2f}x)" if act_lev is not None else ""
    net_pct_str = f" ({net_usd / equity_usd * 100.0:+.1f}%)" if (equity_usd and equity_usd > 0) else ""
    lev_bar = _render_lev_bar(eff_lev, max_lev, pal)
    exp_line = (
        f"Long {pal.green(_fmt_usd(total_long_usd))} · "
        f"Short {pal.red(_fmt_usd(-total_short_usd))} · "
        f"Net {_color_pnl_text(_fmt_usd(net_usd, signed=True) + net_pct_str, net_usd, pal)} · "
        f"Gross {pal.bold_white(f'{eff_lev:.2f}x')}/{max_lev:.1f}x{pal.dim(act_part)} {lev_bar}"
    )

    # Vol-Targeting line
    vt_mode = str(vt.get("mode") or "full_ewma")
    vt_mode_lbl = (
        "Downside EWMA" if vt_mode == "downside_ewma" else ("Full EWMA" if vt_mode == "full_ewma" else "Off")
    )
    est_vol = _to_float(vt.get("est_ann_vol"))
    tgt_vol = _to_float(vt.get("target_vol")) or 0.0
    vt_scale = _to_float(vt.get("scale")) or 1.0
    vt_rebal_h = int(vt.get("rebal_hours") or 1)
    est_vol_str = pal.white(f"{est_vol * 100:.1f}%") if est_vol is not None else pal.yellow("warmup")
    tgt_vol_str = f"{tgt_vol * 100:.1f}%"
    scale_col = pal.yellow(f"{vt_scale:.2f}x") if vt_scale < 0.85 else (pal.cyan(f"{vt_scale:.2f}x") if vt_scale > 1.05 else pal.white(f"{vt_scale:.2f}x"))
    rebal_cd = _next_bucket_countdown(vt_rebal_h, now_ts) if vt_rebal_h > 1 else None
    vt_next_part = pal.dim(f" (next {vt_rebal_h}h in {rebal_cd})") if rebal_cd else ""
    vt_line = f"{pal.bold_white(vt_mode_lbl)}  Est {est_vol_str} / Tgt {tgt_vol_str} · Scale {scale_col}{vt_next_part}"

    # OnChain telemetry & live CEX Veto gate state
    onchain_line: Optional[str] = None
    cex_gate_tag: Optional[str] = None
    if onchain is not None:
        oc_ready = bool(onchain.get("ready"))
        oc_cov = int(onchain.get("assets_covered") or 0)
        oc_adr = int(onchain.get("adr_assets") or 0)
        oc_z3 = _to_float(onchain.get("cex_nf_z3"))
        oc_sp7 = _to_float(onchain.get("cex_sply_7d"))
        oc_ts = _to_float(onchain.get("last_refresh_ts"))
        oc_err = onchain.get("last_error")
        age_str = f" ({_fmt_duration(max(0.0, now_ts - oc_ts))} ago)" if oc_ts else ""
        cm_txt = f"CoinMetrics {oc_cov}/21"
        cm_str = pal.green(cm_txt) if (oc_ready and not oc_err) else pal.yellow(cm_txt)
        z3_str = f"{oc_z3:+.2f}" if oc_z3 is not None else "n/a"
        sp7_str = f"{oc_sp7 * 100.0:+.2f}%" if oc_sp7 is not None else "n/a"
        z_hi = oc_z3 is not None and oc_z3 > 1.5
        z_lo = oc_z3 is not None and oc_z3 < -1.5
        s_hi = oc_sp7 is not None and oc_sp7 > 0.01
        s_lo = oc_sp7 is not None and oc_sp7 < -0.01
        if oc_z3 is None and oc_sp7 is None:
            gate_str = pal.yellow("Gate DEGRADED (1.0x)")
        elif z_hi or s_hi:
            gate_str = pal.bold_yellow("Gate LONG×0.5 (inflow)")
            cex_gate_tag = "CEX LONG×0.5"
        elif z_lo and s_lo:
            gate_str = pal.bold_cyan("Gate SHORT×0.5 (outflow)")
            cex_gate_tag = "CEX SHORT×0.5"
        else:
            gate_str = pal.green("Gate NORMAL (1.0x)")
        adr_str = pal.white(f"ADR {oc_adr} coins") if oc_adr > 0 else pal.dim("ADR n/a")
        onchain_line = (
            f"{cm_str}{pal.dim(age_str)} · "
            f"CEX Z3 {pal.white(z3_str)} · Sply7d {pal.white(sp7_str)} · "
            f"{gate_str} · {adr_str}"
        )

    # Health + Guards + Errors line
    err_count = int(errors.get("count") or 0)
    err_window = int(errors.get("window") or ERROR_SCAN_LINES)
    err_short = pal.yellow(str(err_count)) if err_count else pal.green("0")
    wide_str = pal.green(f"{wide_pairs}/ready") if wide_ready else pal.yellow(f"{wide_pairs}/loading")
    health_extra = f"  ·  Wide {wide_str}"
    if has_disaster_info:
        managed_open = [
            p.get("trading_pair") for p in flat_positions
            if (p.get("trading_pair") in targets_swap) or (p.get("trading_pair") in disaster_stops)
        ]
        n_open_m = len(managed_open)
        n_sl = sum(1 for pair in managed_open if pair in disaster_stops)
        sl_txt = f"{n_sl}/{n_open_m}"
        sl_colored = pal.green(sl_txt) if n_sl == n_open_m else pal.bold_yellow(sl_txt)
        health_extra += f"  ·  SL Guards {sl_colored}"
    health_extra += f"  ·  Err {err_short}"

    overview_lines = [
        banner,
        divider,
        f"  {pal.dim('Equity  ')}  {eq_str}   ·  {pal.dim('PnL')} {pnl_str}",
        f"  {pal.dim('Exposure')}  {exp_line}",
        f"  {pal.dim('VolTgt  ')}  {vt_line}",
    ]
    if onchain_line is not None:
        overview_lines.append(f"  {pal.dim('OnChain ')}  {onchain_line}")
    crowd = v31.get("crowd") if isinstance(v31.get("crowd"), dict) else None
    if crowd is not None:
        cr_ready = bool(crowd.get("ready"))
        cr_g = int(crowd.get("glob_coins") or 0)
        cr_t = int(crowd.get("top_acc_coins") or 0)
        cr_u = int(crowd.get("universe_size") or 0)
        cr_ts = _to_float(crowd.get("last_refresh_ts"))
        cr_age = f" ({_fmt_duration(max(0.0, now_ts - cr_ts))} ago)" if cr_ts else ""
        cr_src = str(crowd.get("source_mode") or "").strip()
        cr_src_tag = f" [{cr_src}]" if cr_src else ""
        cr_deg_s = _to_float(crowd.get("degraded_s")) or 0.0
        cr_deg_tag = f" down {_fmt_duration(cr_deg_s)}" if (not cr_ready and cr_deg_s > 0) else ""
        cr_txt = f"glob {cr_g}/{cr_u} · top {cr_t}/{cr_u}"
        cr_status = (
            pal.green(f"READY{cr_src_tag}")
            if (cr_ready and cr_src != "okx_fallback")
            else (pal.yellow(f"READY{cr_src_tag}") if cr_ready else pal.yellow(f"STALE/DEGRADED{cr_src_tag}{cr_deg_tag} (0.0x)"))
        )
        overview_lines.append(f"  {pal.dim('Crowd   ')}  {cr_status}{pal.dim(cr_age)} · {pal.white(cr_txt)}")
    erc = v31.get("erc") if isinstance(v31.get("erc"), dict) else None
    if erc is not None:
        erc_en = bool(erc.get("enabled"))
        erc_sh = bool(erc.get("shadow_enabled"))
        if erc_en:
            erc_mode = pal.bold_cyan("LIVE")
        elif erc_sh:
            erc_mode = pal.cyan("SHADOW")
        else:
            erc_mode = pal.dim("OFF")
        mults = erc.get("multipliers") or {}
        if isinstance(mults, dict) and mults:
            label_map = {
                "core": "core",
                "xsec_adr": "adr",
                "xsec_struct": "struct",
                "xsec_pcarry": "pcarry",
                "xsec_crowd": "crowd",
                "carry": "carry",
            }
            m_parts = [f"{label_map.get(k, k)}={float(v):.2f}" for k, v in mults.items() if v is not None]
            m_str = " ".join(m_parts)
        else:
            m_str = "-"
        overview_lines.append(f"  {pal.dim('ERC     ')}  {erc_mode} · {pal.white(m_str)}")
    peak_eq = _to_float(health.get("peak_equity_usd"))
    dd_lim_q = _to_float(health.get("max_global_drawdown_quote"))
    dd_lim_pct = _to_float(health.get("max_global_drawdown_pct"))
    if (peak_eq and peak_eq > 0 and equity_usd and equity_usd > 0) and (dd_lim_q or dd_lim_pct):
        dd_q = max(0.0, peak_eq - equity_usd)
        dd_p = (dd_q / peak_eq * 100.0) if peak_eq > 0 else 0.0
        lim_parts: List[str] = []
        if dd_lim_q:
            lim_parts.append(f"-${dd_lim_q:,.0f}")
        if dd_lim_pct:
            lim_parts.append(f"-{dd_lim_pct * 100.0:.1f}%")
        dd_txt = f"-${dd_q:,.2f} (-{dd_p:.2f}%) / {' | '.join(lim_parts)}"
        if health.get("drawdown_halted"):
            dd_cell = pal.bold_red(f"HALTED  {dd_txt}")
        else:
            near_pct = bool(dd_lim_pct) and (dd_p / (dd_lim_pct * 100.0) >= 0.70)
            near_q = bool(dd_lim_q) and (dd_q / dd_lim_q >= 0.70)
            dd_cell = pal.yellow(dd_txt) if (near_pct or near_q) else pal.white(dd_txt)
        overview_lines.append(f"  {pal.dim('DDGuard ')}  {dd_cell} {pal.dim(f'(peak ${peak_eq:,.2f})')}")
    if is_paused:
        p_txt = pause_reason or "manual"
        overview_lines.append(f"  {pal.dim('Paused  ')}  {pal.bold_yellow(f'close-only ({p_txt})')}")
    if health:
        overview_lines.append(f"  {pal.dim('Health  ')}  {_render_health_line(health, pal)}{health_extra}")
    else:
        overview_lines.append(f"  {pal.dim('Status  ')}  Wide {wide_str}  ·  Err {err_short}")
    if issues:
        overview_lines.append(f"  {pal.dim('Issues  ')}  {pal.bold_yellow('; '.join(issues))}")

    blocks: List[str] = ["\n".join(overview_lines)]

    # --- 2. SLEEVES OVERVIEW ---
    sleeve_rows: List[List[str]] = []
    # Core 5m sleeve
    core_wt = _to_float(weights.get("core"))
    core_wt_str = f"{core_wt:.2f}" if core_wt is not None else "1.00"
    bk_counts: Dict[str, int] = {}
    core_vbook_upnl = 0.0
    for vb in vbooks_detail:
        bk = str(vb.get("book") or "SWING")
        bk_counts[bk] = bk_counts.get(bk, 0) + 1
        core_vbook_upnl += _to_float(vb.get("upnl")) or 0.0
    core_map = sleeve_swap.get("core") or {}
    core_gross = sum(abs(v) for v in core_map.values())
    core_net = sum(core_map.values())
    if core_gross == 0.0 and vbooks_detail:
        for vb in vbooks_detail:
            px = _to_float(vb.get("mark")) or _to_float(vb.get("entry")) or 0.0
            qty = _to_float(vb.get("qty")) or 0.0
            sgn = 1.0 if str(vb.get("side", "")).upper() == "BUY" else -1.0
            core_gross += abs(qty * px)
            core_net += sgn * qty * px
    core_detail_parts = [f"{k}:{v}" for k, v in sorted(bk_counts.items())]
    core_detail = "  ".join(core_detail_parts) if core_detail_parts else "flat (11 core pairs)"
    if cex_gate_tag is not None:
        core_detail += "  " + pal.bold_yellow(f"[{cex_gate_tag}]")
    sleeve_rows.append(
        [
            pal.bold_white("CORE 5m"),
            core_wt_str,
            pal.green(f"{len(vbooks_detail)} VBooks") if vbooks_detail else pal.dim("idle"),
            core_detail,
            _fmt_usd(core_gross),
            _fmt_usd(core_net, signed=True),
            _color_pnl_text(_fmt_pnl(core_vbook_upnl), core_vbook_upnl, pal),
        ]
    )

    # XSEC sleeve
    xsec_wt = _to_float(weights.get("xsec"))
    xsec_wt_str = f"{xsec_wt:.2f}" if xsec_wt is not None else "-"
    xsec_legs = int(v31.get("xsec_legs") or 0)
    xsec_l = v31.get("xsec_long_count")
    xsec_s = v31.get("xsec_short_count")
    xsec_map = sleeve_swap.get("xsec") or {}
    xsec_gross = sum(abs(v) for v in xsec_map.values())
    xsec_net = sum(xsec_map.values())
    xsec_name = "XSEC_V7" if (is_v7 or blend_mode == "blend") else ("XSEC_AQR" if is_v4 else "XSEC 4tr")
    next_ph = _next_utc_phase_label(xsec_phases, now_ts)
    mode_prefix = "blend 7F · " if blend_mode == "blend" else ("dual · " if blend_mode == "dual" else "")
    if xsec_l is not None and xsec_s is not None:
        xsec_det = f"{mode_prefix}L:{xsec_l}  S:{xsec_s}" + (f"  ({next_ph})" if next_ph else "")
    else:
        xsec_det = f"{mode_prefix}{xsec_legs} legs" + (f"  ({next_ph})" if next_ph else "")
    xsec_status = (
        pal.green(f"{len(xsec_phases)} tranches")
        if (wide_ready and xsec_legs > 0)
        else (pal.yellow("loading") if not wide_ready else pal.dim("flat"))
    )
    sleeve_rows.append(
        [
            pal.bold_white(xsec_name),
            xsec_wt_str,
            xsec_status,
            xsec_det,
            _fmt_usd(xsec_gross),
            _fmt_usd(xsec_net, signed=True),
            pal.dim("-"),
        ]
    )

    # TSMOM sleeve (only if active/configured)
    tsmom_wt = _to_float(weights.get("tsmom")) or 0.0
    tsmom_legs = int(v31.get("tsmom_legs") or 0)
    if tsmom_wt > 0.0 or tsmom_legs > 0:
        tsmom_map = sleeve_swap.get("tsmom") or {}
        sleeve_rows.append(
            [
                pal.bold_white("TSMOM_LO"),
                f"{tsmom_wt:.2f}",
                pal.green(f"{tsmom_legs} legs") if tsmom_legs else pal.dim("flat"),
                f"{tsmom_legs} long trend legs",
                _fmt_usd(sum(abs(v) for v in tsmom_map.values())),
                _fmt_usd(sum(tsmom_map.values()), signed=True),
                pal.dim("-"),
            ]
        )

    # CARRY sleeve
    carry_wt = _to_float(weights.get("carry"))
    carry_wt_str = f"{carry_wt:.2f}" if carry_wt is not None else "-"
    carry_pairs: List[str] = list(v31.get("carry_pairs") or [])
    carry_perp_map = sleeve_swap.get("carry") or {}
    carry_perp_net = sum(carry_perp_map.values())
    carry_gross = sum(abs(v) for v in carry_perp_map.values()) + spot_long_usd
    carry_net = spot_long_usd + carry_perp_net
    if carry_active:
        c_status = pal.green("ON (Spot)")
        if carry_pairs:
            short_names = [p.replace("-USDT", "") for p in carry_pairs]
            c_det = f"{len(carry_pairs)} pairs ({', '.join(short_names)})"
        else:
            c_det = "0 pairs (waiting funding >= enter)"
    else:
        c_status = pal.yellow("OFF")
        if acct_lv is not None and int(acct_lv) < 3:
            c_det = f"disabled (acctLv={acct_lv} < 3)"
        else:
            c_det = "disabled (config)"
    sleeve_rows.append(
        [
            pal.bold_white("CARRY"),
            carry_wt_str,
            c_status,
            c_det,
            _fmt_usd(carry_gross),
            _fmt_usd(carry_net, signed=True),
            pal.dim("-"),
        ]
    )

    regime_sub = _format_market_regime_subtitle(market_regime, pal)
    active_sleeves_n = sum(1 for w in (core_wt or 1.0, xsec_wt or 0.0, tsmom_wt, (carry_wt or 0.0) if carry_active else 0.0) if w > 0)
    sleeves_block = [_render_section_header(f"SLEEVES ({active_sleeves_n} active)", regime_sub, pal)]
    sleeves_block.extend(
        _render_terminal_table(
            ["ENGINE", "WT", "STATUS", "LEGS / DETAIL", "GROSS($)", "NET($)", "UPNL"],
            sleeve_rows,
            pal,
            right_align={1, 4, 5, 6},
        )
    )
    blocks.append("\n".join(sleeves_block))

    # --- 3. NET POSITIONS & ATTRIBUTION ---
    vbooks_by_pair: Dict[str, List[Dict[str, Any]]] = {}
    for vb in vbooks_detail:
        p = vb.get("pair")
        if p:
            vbooks_by_pair.setdefault(p, []).append(vb)

    def _pair_attribution(pair: str) -> str:
        parts: List[str] = []
        c_val = _to_float((sleeve_swap.get("core") or {}).get(pair))
        x_val = _to_float((sleeve_swap.get("xsec") or {}).get(pair))
        t_val = _to_float((sleeve_swap.get("tsmom") or {}).get(pair))
        k_val = _to_float((sleeve_swap.get("carry") or {}).get(pair))

        if c_val is not None and abs(c_val) >= 1.0:
            bks = sorted({str(vb.get("book") or "SWING") for vb in vbooks_by_pair.get(pair, [])})
            bk_tag = f":{'+'.join(bks)}" if bks else ""
            parts.append(pal.cyan(f"CORE{bk_tag}") + f" {_fmt_usd(c_val, signed=True)}")
        if x_val is not None and abs(x_val) >= 1.0:
            tr_c = xsec_tranche_counts.get(pair)
            tr_tag = f" ({tr_c}/{len(xsec_phases)}tr)" if (tr_c and not parts and (k_val is None or abs(k_val) < 1.0)) else ""
            parts.append(pal.white("XSEC") + f" {_fmt_usd(x_val, signed=True)}{pal.dim(tr_tag)}")
        if t_val is not None and abs(t_val) >= 1.0:
            parts.append(pal.white("TSMOM") + f" {_fmt_usd(t_val, signed=True)}")
        if k_val is not None and abs(k_val) >= 1.0:
            spot_u = _to_float(managed_spot_usd.get(pair))
            if spot_u is not None and spot_u > 0 and not parts:
                delta_h = spot_u + k_val
                parts.append(pal.yellow("CARRY") + f" {_fmt_usd(k_val, signed=True)}* " + pal.dim(f"(Spot +{_fmt_usd(spot_u)} Δ{_fmt_usd(delta_h, signed=True)})"))
            else:
                parts.append(pal.yellow("CARRY") + f" {_fmt_usd(k_val, signed=True)}*")

        if not parts:
            if pair in targets_swap:
                parts.append(pal.cyan("V7_NET" if is_v7 else ("V4_NET" if is_v4 else "V3.1_NET")))
            elif any(
                abs(_to_float((sleeve_swap.get(sk) or {}).get(pair)) or 0.0) >= 1.0
                for sk in ("xsec_adr", "xsec_struct", "xsec_pcarry", "xsec_crowd")
            ):
                parts.append(pal.dim("XSEC(net~0)"))
            else:
                parts.append(pal.dim("external"))

        pend = pending_swap.get(pair)
        if isinstance(pend, dict):
            otype = "Maker" if "MAKER" in str(pend.get("order_type", "")).upper() else "MKT"
            pside = str(pend.get("side") or "").upper()
            age_s = _to_float(pend.get("age_s")) or 0.0
            parts.append(pal.bold_yellow(f"[{otype} {pside} {age_s:.0f}s]"))
        if has_disaster_info and (pair in targets_swap) and (pair not in disaster_stops):
            parts.append(pal.red("!noSL"))
        return " | ".join(parts)

    pos_records: List[Tuple[float, List[str]]] = []
    pos_by_pair: Dict[str, Dict[str, Any]] = {}
    sum_abs_notional = 0.0
    sum_signed_target = 0.0
    sum_pos_upnl = 0.0

    for pos in flat_positions:
        pair = pos.get("trading_pair") or "-"
        side_raw = str(pos.get("side") or "-").upper()
        sgn = -1.0 if side_raw == "SHORT" else 1.0
        amt = _to_float(pos.get("amount")) or 0.0
        entry = _to_float(pos.get("entry_price")) or 0.0
        lev = _to_float(pos.get("leverage")) or 1.0
        upnl = _to_float(pos.get("unrealized_pnl")) or 0.0
        mark = _to_float(pos.get("mark_price")) or mark_by_pair.get(pair) or entry
        signed_notional = sgn * amt * mark
        margin = (amt * entry / lev) if (lev > 0 and entry > 0) else 0.0
        roe = (upnl / margin * 100.0) if margin > 0 else None
        roe_txt = f"{roe:+.1f}%" if roe is not None else "-"

        tgt_val = _to_float(targets_swap.get(pair))
        if tgt_val is not None:
            drift = signed_notional - tgt_val
            tgt_cell = _fmt_usd(tgt_val, signed=True)
            drift_txt = _fmt_usd(drift, signed=True)
            drift_cell = pal.yellow(drift_txt) if abs(drift) >= 25.0 else pal.dim(drift_txt)
            sum_signed_target += tgt_val
        else:
            tgt_cell = pal.dim("-")
            drift_cell = pal.dim("-")

        sum_abs_notional += abs(signed_notional)
        sum_pos_upnl += upnl
        entry_pos = pos_by_pair.setdefault(pair, {"sides": [], "amount": 0.0, "upnl": 0.0})
        entry_pos["sides"].append(side_raw)
        entry_pos["amount"] += amt
        entry_pos["upnl"] += upnl

        row = [
            pal.bold_white(pair),
            _color_side(side_raw, pal),
            _fmt_usd(signed_notional, signed=False),
            tgt_cell,
            drift_cell,
            _fmt_price(entry),
            _fmt_price(mark),
            _color_pnl_text(_fmt_pnl(upnl), upnl, pal),
            _color_pnl_text(roe_txt, roe, pal),
            _pair_attribution(pair),
        ]
        pos_records.append((abs(signed_notional), row))

    pos_records.sort(key=lambda item: -item[0])
    pos_rows = [r for _, r in pos_records]
    if pos_rows:
        pos_rows.append(
            [
                pal.bold_white(f"TOTAL ({len(pos_rows)})"),
                pal.dim("-"),
                pal.bold_white(_fmt_usd(sum_abs_notional)),
                pal.dim(_fmt_usd(sum_signed_target, signed=True)) if targets_swap else pal.dim("-"),
                pal.dim("-"),
                pal.dim("-"),
                pal.dim("-"),
                _color_pnl_text(_fmt_pnl(sum_pos_upnl), sum_pos_upnl, pal),
                _color_pnl_text(f"{total_roe:+.1f}%", total_roe, pal) if total_roe is not None else pal.dim("-"),
                pal.dim(f"Gross {_fmt_usd(gross_usd)} · Net {_fmt_usd(net_usd, signed=True)}"),
            ]
        )

    spot_n = len([q for q in managed_spot_pairs.values() if (_to_float(q) or 0.0) > 0])
    pos_title = f"NET POSITIONS & ATTRIBUTION ({len(pos_records)} swap" + (f" · {spot_n} spot)" if spot_n else ")")
    pos_block = [_render_section_header(pos_title, None, pal)]
    pos_block.extend(
        _render_terminal_table(
            ["PAIR", "SIDE", "NOTIONAL($)", "TARGET($)", "DRIFT", "ENTRY", "MARK", "UPNL", "ROE%", "ATTRIBUTION"],
            pos_rows,
            pal,
            right_align={2, 3, 4, 5, 6, 7, 8},
            summary_last_row=bool(pos_records),
        )
    )
    blocks.append("\n".join(pos_block))

    # --- 4. VIRTUAL SUB-BOOKS ---
    if v31.get("virtual_books", True):
        vb_rows: List[List[str]] = []
        for vb in vbooks_detail:
            pair = str(vb.get("pair") or "-")
            book = str(vb.get("book") or vb.get("mode") or "SWING")
            side = str(vb.get("side") or "-").upper()
            status_v = str(vb.get("status") or "ACTIVE").upper()
            entry = _to_float(vb.get("entry"))
            mark = _to_float(vb.get("mark")) or mark_by_pair.get(pair)
            qty = _to_float(vb.get("qty")) or 0.0
            orig_qty = _to_float(vb.get("orig_qty")) or qty
            rem_pct = (qty / orig_qty * 100.0) if orig_qty > 0 else (0.0 if status_v == "OPENING" else 100.0)
            peak_pct = _to_float(vb.get("peak_pct"))
            sl_floor = _to_float(vb.get("sl_floor_pct"))
            upnl_v = _to_float(vb.get("upnl"))
            opened_at = _to_float(vb.get("opened_at"))
            age_lbl = _fmt_duration(now_ts - opened_at) if opened_at else "-"

            flags: List[str] = []
            if status_v == "OPENING":
                flags.append(pal.yellow("OPENING"))
            if vb.get("tp1"):
                flags.append(pal.green("TP1✓"))
            if vb.get("tp2"):
                flags.append(pal.green("TP2✓"))
            if vb.get("soft_be"):
                flags.append(pal.cyan("BE✓"))
            if vb.get("b3_handoff"):
                flags.append(pal.cyan("Handoff"))
            flags_str = " ".join(flags) if flags else pal.dim("-")

            sl_str = _fmt_pct(sl_floor, signed=True, decimals=2) if sl_floor is not None else "-"
            sl_cell = pal.green(sl_str) if (sl_floor is not None and sl_floor >= 0) else pal.dim(sl_str)

            vb_rows.append(
                [
                    pal.bold_white(pair),
                    pal.cyan(book),
                    _color_side(side, pal),
                    _fmt_price(entry),
                    _fmt_price(mark),
                    f"{rem_pct:.0f}%",
                    _color_pnl_text(_fmt_pct(peak_pct, signed=True, decimals=1), peak_pct, pal),
                    sl_cell,
                    _color_pnl_text(_fmt_pnl(upnl_v), upnl_v, pal),
                    flags_str,
                    pal.dim(age_lbl),
                ]
            )
        vb_block = [_render_section_header(f"VIRTUAL SUB-BOOKS ({len(vb_rows)} active)", None, pal)]
        vb_block.extend(
            _render_terminal_table(
                ["PAIR", "BOOK", "SIDE", "ENTRY", "MARK", "REM%", "PEAK%", "SL_FLOOR", "UPNL", "FLAGS", "AGE"],
                vb_rows,
                pal,
                right_align={3, 4, 5, 6, 7, 8, 10},
            )
        )
        blocks.append("\n".join(vb_block))

    # --- 5. CORE 5m SIGNALS (compact 8-column table) ---
    if ctrls:
        ctrl_rows: List[List[str]] = []
        active_sig_count = 0
        for cid, info in ctrls.items():
            pair_name = info.get("trading_pair") or cid
            sig = info.get("custom_info") or {}
            status_txt = str(info.get("status") or "RUNNING").upper()
            pair_vbs = vbooks_by_pair.get(pair_name) or []

            if pair_vbs:
                tags: List[str] = []
                for vb in pair_vbs:
                    arr = "▲" if str(vb.get("side", "")).upper() == "BUY" else "▼"
                    bk = str(vb.get("book") or "SWING")
                    tag = f"{arr}{bk}"
                    tags.append(pal.green(tag) if arr == "▲" else pal.red(tag))
                vb_cell = "+".join(tags)
            else:
                vb_cell = pal.dim("-")

            regime_txt, regime_dir, sig_active = _signal_regime_raw(sig) if sig else ("-", None, False)
            if sig_active or pair_vbs:
                active_sig_count += 1
            if status_txt == "HALTED":
                regime_cell = pal.bold_red("■ HALT")
            elif sig_active:
                regime_cell = pal.bold_cyan(regime_txt + "*")
            elif regime_dir == 1:
                regime_cell = pal.green(regime_txt)
            elif regime_dir == -1:
                regime_cell = pal.red(regime_txt)
            elif regime_dir == 0:
                regime_cell = pal.yellow(regime_txt)
            else:
                regime_cell = pal.dim(regime_txt)

            z_raw = sig.get("chop_mr_z") if "chop_mr_z" in sig else sig.get("z_score")
            z_num = _to_float(z_raw)
            z_str = _fmt_num(z_raw, 2, signed=True)
            z_cell = pal.cyan(z_str) if (z_num is not None and abs(z_num) >= 1.5) else pal.dim(z_str)

            reason_raw = _truncate_plain(_signal_reason_label(sig), 28) if sig else "-"
            reason_cell = pal.bold_cyan(reason_raw) if sig_active else pal.dim(reason_raw)

            is_hl = sig_active or bool(pair_vbs)
            ctrl_rows.append(
                [
                    pal.bold_white(pair_name) if is_hl else pair_name,
                    vb_cell,
                    regime_cell,
                    _fmt_price(sig.get("reference_price")),
                    _fmt_num(sig.get("rsi9"), 1),
                    _fmt_num(sig.get("er4h"), 3),
                    z_cell,
                    reason_cell,
                ]
            )

        sig_title = f"CORE 5m SIGNALS ({len(ctrls)} pairs · {active_sig_count} active)"
        sig_block = [_render_section_header(sig_title, None, pal)]
        sig_block.extend(
            _render_terminal_table(
                ["PAIR", "VBOOK", "REGIME", "MID", "RSI9", "ER4H", "CHOP_Z", "REASON"],
                ctrl_rows,
                pal,
                right_align={3, 4, 5, 6},
            )
        )
        blocks.append("\n".join(sig_block))

    # --- 6. Recent Errors ---
    if err_count and errors.get("messages"):
        grouped = _dedup_error_messages(errors["messages"])
        err_block = [_render_section_header(f"RECENT ERRORS ({err_count} in last {err_window} lines)", None, pal)]
        for msg, cnt in grouped:
            prefix = f"x{cnt} " if cnt > 1 else "• "
            err_block.append(f"  {pal.red(prefix)}{msg}")
        blocks.append("\n".join(err_block))

    return "\n\n".join(blocks)


def _render_legacy_status(
    *,
    snapshot: Dict[str, Any],
    meta: Dict[str, Any],
    issues: Sequence[str],
    errors: Dict[str, Any],
    pal: Palette,
    now_ts: float,
) -> str:
    """Render Nabot's legacy single-layer terminal dashboard (when portfolio_v31 is disabled)."""
    running = bool(snapshot.get("running", True))
    name = snapshot.get("name") or meta.get("name") or "-"
    pid = snapshot.get("pid")
    cfg_file = meta.get("file") or meta.get("config_file_path")
    started_at = _to_float(meta.get("started_at"))
    updated_at = _to_float(snapshot.get("updated_at"))
    uptime = (now_ts - started_at) if (running and started_at) else None
    snapshot_age = max(0.0, now_ts - updated_at) if updated_at is not None else None

    health = snapshot.get("health") or {}
    balances = snapshot.get("balances") or {}
    account_positions = snapshot.get("account_positions") or {}
    ctrls: Dict[str, Dict[str, Any]] = (snapshot.get("strategy_data") or {}).get("controllers") or {}

    mark_by_pair: Dict[str, float] = {}
    active_by_pair: Dict[str, Dict[str, Any]] = {}
    for info in ctrls.values():
        pair = info.get("trading_pair")
        ci = info.get("custom_info") or {}
        perf = info.get("performance") or {}
        ref = _to_float(ci.get("reference_price"))
        if pair and ref is not None:
            mark_by_pair[pair] = ref
        if pair and isinstance(perf.get("active"), dict):
            active_by_pair[pair] = perf["active"]

    total_realized = sum(
        (_to_float((info.get("performance") or {}).get("realized_pnl_quote")) or 0.0)
        for info in ctrls.values()
    )
    ctrl_unrealized = sum(
        (_to_float((info.get("performance") or {}).get("unrealized_pnl_quote")) or 0.0)
        for info in ctrls.values()
    )
    exch_upnl = sum(
        (_to_float(pos.get("unrealized_pnl")) or 0.0)
        for plist in account_positions.values()
        if isinstance(plist, list)
        for pos in plist
    )
    total_unrealized = ctrl_unrealized if ctrl_unrealized != 0.0 else exch_upnl
    total_global = total_realized + total_unrealized
    total_margin = sum(
        (
            (_to_float(pos.get("amount")) or 0.0)
            * (_to_float(pos.get("entry_price")) or 0.0)
            / max(_to_float(pos.get("leverage")) or 1.0, 1.0)
        )
        for plist in account_positions.values()
        if isinstance(plist, list)
        for pos in plist
    )
    total_roe = (exch_upnl / total_margin * 100.0) if total_margin > 0 else None

    if not running:
        badge = pal.bold_red("● STOPPED")
    elif issues:
        badge = pal.bold_yellow("● DEGRADED")
    else:
        badge = pal.bold_green("● RUNNING")

    strat_info = f"nabot ({cfg_file})" if cfg_file else "nabot"
    right_meta = (
        f"PID {pid or '-'}  ·  Up {_fmt_duration(uptime)}  ·  "
        f"Sync {f'{snapshot_age:.0f}s ago' if snapshot_age is not None else '-'}"
    )
    banner = f"{badge}  {pal.bold_white(str(name))}  {pal.dim(strat_info)}    {pal.dim(right_meta)}"
    divider = pal.dim("━" * max(78, min(116, _visible_len(banner))))

    bal_parts = _fmt_balances_parts(balances)
    bal_str = (
        "  |  ".join(f"{pal.cyan(c)}: {pal.bold_white(s)}" for c, s in bal_parts)
        if bal_parts
        else pal.dim("-")
    )

    pnl_head = _fmt_pnl(total_global)
    if total_roe is not None:
        pnl_head += f" (ROE {total_roe:+.1f}%)"
    pnl_main = _color_pnl_text(pnl_head, total_global, pal)
    pnl_detail = (
        f"Realized {_color_pnl_text(_fmt_pnl(total_realized), total_realized, pal)}"
        f"  ·  Unreal {_color_pnl_text(_fmt_pnl(total_unrealized), total_unrealized, pal)}"
    )

    err_count = int(errors.get("count") or 0)
    err_window = int(errors.get("window") or ERROR_SCAN_LINES)
    err_str = (
        pal.yellow(f"{err_count} in last {err_window} lines")
        if err_count
        else pal.green(f"0 in last {err_window} lines")
    )

    overview_lines = [
        banner,
        divider,
        f"  {pal.dim('Balance ')}  {bal_str}",
        f"  {pal.dim('PnL     ')}  {pnl_main}   {pnl_detail}",
    ]
    if health:
        overview_lines.append(f"  {pal.dim('Health  ')}  {_render_health_line(health, pal)}")
    overview_lines.append(f"  {pal.dim('Errors  ')}  {err_str}")
    if issues:
        overview_lines.append(f"  {pal.dim('Issues  ')}  {pal.bold_yellow('; '.join(issues))}")

    blocks: List[str] = ["\n".join(overview_lines)]

    pos_rows: List[List[str]] = []
    pos_by_pair: Dict[str, Dict[str, Any]] = {}
    for _, plist in sorted(account_positions.items()):
        if not isinstance(plist, list):
            continue
        for pos in plist:
            pair = pos.get("trading_pair") or "-"
            side_raw = str(pos.get("side") or "-").upper()
            amt = _to_float(pos.get("amount")) or 0.0
            entry = _to_float(pos.get("entry_price")) or 0.0
            lev = _to_float(pos.get("leverage")) or 1.0
            upnl = _to_float(pos.get("unrealized_pnl")) or 0.0
            mark = _to_float(pos.get("mark_price")) or mark_by_pair.get(pair)
            notional = amt * (mark if mark is not None else entry)
            margin = (amt * entry / lev) if (lev > 0 and entry > 0) else 0.0
            roe = (upnl / margin * 100.0) if margin > 0 else None
            roe_txt = f"{roe:+.1f}%" if roe is not None else "-"

            act = active_by_pair.get(pair)
            if act:
                mode_lbl = str(act.get("mode") or "ACTIVE")
                opened_at = _to_float(act.get("opened_at"))
                age_lbl = _fmt_duration(now_ts - opened_at) if opened_at else "-"
                src_cell = f"{pal.cyan(mode_lbl)} {pal.dim(age_lbl)}"
            else:
                src_cell = pal.dim("external")

            entry_pos = pos_by_pair.setdefault(pair, {"sides": [], "amount": 0.0, "upnl": 0.0})
            entry_pos["sides"].append(side_raw)
            entry_pos["amount"] += amt
            entry_pos["upnl"] += upnl

            pos_rows.append(
                [
                    pal.bold_white(pair),
                    _color_side(side_raw, pal),
                    f"{lev:g}x",
                    f"{amt:g}",
                    _fmt_price(entry),
                    _fmt_price(mark),
                    f"{notional:,.2f}",
                    _color_pnl_text(_fmt_pnl(upnl), upnl, pal),
                    _color_pnl_text(roe_txt, roe, pal),
                    src_cell,
                ]
            )

    pos_block = [_render_section_header(f"POSITIONS ({len(pos_rows)})", None, pal)]
    pos_block.extend(
        _render_terminal_table(
            ["PAIR", "SIDE", "LEV", "QTY", "ENTRY", "MARK", "VALUE($)", "UPNL", "ROE%", "MODE / AGE"],
            pos_rows,
            pal,
            right_align={2, 3, 4, 5, 6, 7, 8},
        )
    )
    blocks.append("\n".join(pos_block))

    if ctrls:
        modes = {
            _signal_mode_label(info.get("custom_info") or {}, info.get("signal_mode"))
            for info in ctrls.values()
        }
        shared_mode = next(iter(modes)) if len(modes) == 1 else None

        ctrl_rows: List[List[str]] = []
        total_trades = 0
        for cid, info in ctrls.items():
            pair_name = info.get("trading_pair") or cid
            sig = info.get("custom_info") or {}
            perf = info.get("performance") or {}
            status_txt = str(info.get("status") or "RUNNING").upper()
            pair_pos = pos_by_pair.get(pair_name)

            if pair_pos:
                sides = set(pair_pos["sides"])
                arrow = "▲" if sides == {"LONG"} else ("▼" if sides == {"SHORT"} else "◆")
                pos_txt = f"{arrow}{pair_pos['amount']:g}"
                if sides == {"LONG"}:
                    pos_cell = pal.green(pos_txt)
                elif sides == {"SHORT"}:
                    pos_cell = pal.red(pos_txt)
                else:
                    pos_cell = pal.yellow(pos_txt)
            else:
                pos_cell = pal.dim("-")

            regime_txt, regime_dir, sig_active = _signal_regime_raw(sig) if sig else ("-", None, False)
            if status_txt == "HALTED":
                regime_cell = pal.bold_red("■ HALT")
            elif sig_active:
                regime_cell = pal.bold_cyan(regime_txt + "*")
            elif regime_dir == 1:
                regime_cell = pal.green(regime_txt)
            elif regime_dir == -1:
                regime_cell = pal.red(regime_txt)
            elif regime_dir == 0:
                regime_cell = pal.yellow(regime_txt)
            else:
                regime_cell = pal.dim(regime_txt)

            z_raw = sig.get("chop_mr_z") if "chop_mr_z" in sig else sig.get("z_score")
            z_num = _to_float(z_raw)
            z_str = _fmt_num(z_raw, 2, signed=True)
            z_cell = pal.cyan(z_str) if (z_num is not None and abs(z_num) >= 1.5) else z_str

            fz_num = _to_float(sig.get("chop_funding_z"))
            fz_str = _fmt_num(sig.get("chop_funding_z"), 2, signed=True)
            fz_cell = pal.cyan(fz_str) if (fz_num is not None and abs(fz_num) >= 2.0) else fz_str

            reason_raw = _truncate_plain(_signal_reason_label(sig), 26) if sig else "-"
            reason_cell = pal.bold_cyan(reason_raw) if sig_active else pal.dim(reason_raw)

            rpnl = _to_float(perf.get("realized_pnl_quote")) or 0.0
            upnl = _to_float(perf.get("unrealized_pnl_quote")) or 0.0
            gpnl = rpnl + upnl
            trades = int(perf.get("closed_trades") or 0)
            total_trades += trades

            is_active_row = sig_active or bool(pair_pos) or trades > 0
            row = [
                pal.bold_white(pair_name) if is_active_row else pair_name,
                pos_cell,
                regime_cell,
                _fmt_price(sig.get("reference_price")),
                _fmt_num(sig.get("rsi9"), 2),
                _fmt_num(sig.get("er4h"), 3),
                z_cell,
                fz_cell,
                reason_cell,
                _color_pnl_text(_fmt_pnl(upnl), upnl, pal),
                _color_pnl_text(_fmt_pnl(gpnl), gpnl, pal),
                str(trades) if trades else pal.dim("0"),
            ]
            if shared_mode is None:
                row.insert(1, pal.dim(_signal_mode_label(sig, info.get("signal_mode"))))
            ctrl_rows.append(row)

        tot_row = [
            pal.bold_white(f"TOTAL ({len(ctrl_rows)})"),
            pal.dim(f"{len(pos_rows)} pos"),
            pal.dim("-"),
            pal.dim("-"),
            pal.dim("-"),
            pal.dim("-"),
            pal.dim("-"),
            pal.dim("-"),
            pal.dim("-"),
            _color_pnl_text(_fmt_pnl(total_unrealized), total_unrealized, pal),
            _color_pnl_text(_fmt_pnl(total_global), total_global, pal),
            pal.bold_white(str(total_trades)) if total_trades else pal.dim("0"),
        ]
        if shared_mode is None:
            tot_row.insert(1, pal.dim("-"))
        ctrl_rows.append(tot_row)

        ctrl_headers = ["PAIR", "POS", "REGIME", "MID", "RSI9", "ER4H", "CHOP_Z", "FUND_Z", "REASON", "UPNL", "PNL", "TRADES"]
        ctrl_right = {3, 4, 5, 6, 7, 9, 10, 11}
        if shared_mode is None:
            ctrl_headers.insert(1, "MODE")
            ctrl_right = {4, 5, 6, 7, 8, 10, 11, 12}

        ctrl_sub = f"mode: {shared_mode}" if shared_mode else None
        ctrl_block = [_render_section_header(f"CONTROLLERS & SIGNALS ({len(ctrls)})", ctrl_sub, pal)]
        ctrl_block.extend(
            _render_terminal_table(
                ctrl_headers,
                ctrl_rows,
                pal,
                right_align=ctrl_right,
                summary_last_row=True,
            )
        )
        blocks.append("\n".join(ctrl_block))

    if err_count and errors.get("messages"):
        grouped = _dedup_error_messages(errors["messages"])
        err_block = [_render_section_header(f"RECENT ERRORS ({err_count} in last {err_window} lines)", None, pal)]
        for msg, cnt in grouped:
            prefix = f"x{cnt} " if cnt > 1 else "• "
            err_block.append(f"  {pal.red(prefix)}{msg}")
        blocks.append("\n".join(err_block))

    return "\n\n".join(blocks)


def render_structured_status(
    *,
    snapshot: Dict[str, Any],
    meta: Optional[Dict[str, Any]],
    issues: Sequence[str],
    errors: Dict[str, Any],
    pal: Palette,
    now: Optional[float] = None,
) -> str:
    """Render Nabot's live status snapshot as a colored terminal dashboard."""
    now_ts = time.time() if now is None else now
    meta_dict = meta or {}
    v31 = snapshot.get("v31_portfolio") if isinstance(snapshot.get("v31_portfolio"), dict) else None
    if v31 is not None:
        return _render_portfolio_cockpit(
            snapshot=snapshot,
            meta=meta_dict,
            issues=issues,
            errors=errors,
            pal=pal,
            now_ts=now_ts,
            v31=v31,
        )
    return _render_legacy_status(
        snapshot=snapshot,
        meta=meta_dict,
        issues=issues,
        errors=errors,
        pal=pal,
        now_ts=now_ts,
    )
