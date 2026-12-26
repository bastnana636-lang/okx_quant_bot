"""Rich ANSI-colored terminal status renderer for ``nabot status``.

Modeled after the previous Hummingbot terminal dashboard (borderless aligned tables,
dust-folded balances, color-coded sides/regimes/PnL, and a summary row) while surfacing
Nabot's live health telemetry and active position metadata.
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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
        head += "  " + pal.dim(subtitle)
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
    meta = meta or {}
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
    v31 = snapshot.get("v31_portfolio") if isinstance(snapshot.get("v31_portfolio"), dict) else None
    v31_swap_targets: Dict[str, Any] = (v31.get("targets_swap_usd") or {}) if v31 else {}

    # Lookups from controller data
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

    # PnL & margin rollups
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

    # --- Top Status Banner ---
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
    if v31:
        vt = v31.get("vol_target") or {}
        ver_str = str(v31.get("version", "V3.1"))
        is_v4 = ver_str.startswith("V4")
        label = "V4      " if is_v4 else "V3.1    "
        carry_txt = pal.green("ON") if v31.get("carry_active") else pal.yellow("OFF")
        ready_txt = pal.green("ready") if v31.get("wide_ready") else pal.yellow("loading")
        tsmom_legs = int(v31.get("tsmom_legs") or 0)
        tsmom_part = "" if (is_v4 and tsmom_legs == 0) else f" TSMOM={tsmom_legs}"
        vt_mode = str(vt.get("mode") or "")
        vt_tag = " down" if vt_mode == "downside_ewma" else (" full" if vt_mode == "full_ewma" else "")
        overview_lines.append(
            f"  {pal.dim(label)}  {pal.bold_white(ver_str)}  ·  "
            f"acctLv={v31.get('account_level')} carry={carry_txt}  ·  "
            f"wide={v31.get('wide_active_pairs', 0)}/{ready_txt}  ·  "
            f"XSEC={v31.get('xsec_legs', 0)}{tsmom_part} "
            f"Carry={len(v31.get('carry_pairs') or [])} VBooks={v31.get('virtual_open_count', 0)}  ·  "
            f"lev {float(vt.get('eff_gross_lev') or 0.0):.2f}x/{float(vt.get('max_gross_lev') or 3.0):.1f}x "
            f"(scale {float(vt.get('scale') or 1.0):.2f}{vt_tag})"
        )
    overview_lines.append(f"  {pal.dim('Errors  ')}  {err_str}")
    if issues:
        overview_lines.append(f"  {pal.dim('Issues  ')}  {pal.bold_yellow('; '.join(issues))}")

    blocks: List[str] = ["\n".join(overview_lines)]

    # --- Positions ---
    pos_rows: List[List[str]] = []
    pos_by_pair: Dict[str, Dict[str, Any]] = {}
    for conn, plist in sorted(account_positions.items()):
        if not isinstance(plist, list):
            continue
        for pos in plist:
            pair = pos.get("trading_pair") or "-"
            side_raw = str(pos.get("side") or "-").upper()
            amt = _to_float(pos.get("amount")) or 0.0
            entry = _to_float(pos.get("entry_price")) or 0.0
            lev = _to_float(pos.get("leverage")) or 1.0
            upnl = _to_float(pos.get("unrealized_pnl")) or 0.0
            mark = mark_by_pair.get(pair)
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
            elif pair in v31_swap_targets:
                src_cell = pal.cyan("V3.1_NET")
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

    # --- Controllers & Signals ---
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

    # --- Recent Errors ---
    if err_count and errors.get("messages"):
        grouped = _dedup_error_messages(errors["messages"])
        err_block = [_render_section_header(f"RECENT ERRORS ({err_count} in last {err_window} lines)", None, pal)]
        for msg, cnt in grouped:
            prefix = f"x{cnt} " if cnt > 1 else "• "
            err_block.append(f"  {pal.red(prefix)}{msg}")
        blocks.append("\n".join(err_block))

    return "\n\n".join(blocks)
