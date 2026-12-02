"""``hbot status`` — report the bot's live state (one bot per install)."""
import os
import re
import signal
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import typer

from hummingbot.cli import bot
from hummingbot.cli.output import echo, emit, json_option, render_kv

_ORIG_ECHO = echo

# How long `hbot status` waits for the engine to write a fresh snapshot after SIGUSR1.
REFRESH_TIMEOUT = 5.0
# How many recent log lines to scan for errors (a running-but-broken bot logs but stays alive).
ERROR_SCAN_LINES = 600

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

_CLOSE_TYPE_ABBR = {
    "TAKE_PROFIT": "TP",
    "STOP_LOSS": "SL",
    "TIME_LIMIT": "TL",
    "EARLY_STOP": "ES",
    "TRAILING_STOP": "TS",
    "FAILED": "FAIL",
    "MANUAL": "MAN",
}


class _Palette:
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
    if abs_num >= 1000:
        return f"{num:,.2f}"
    if abs_num >= 100:
        return f"{num:.4f}".rstrip("0").rstrip(".")
    if abs_num >= 1:
        return f"{num:.5f}".rstrip("0").rstrip(".")
    return f"{num:.6f}".rstrip("0").rstrip(".")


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


def _fmt_volume(value: Any) -> str:
    num = _to_float(value)
    if num is None:
        return "-"
    if num >= 1000:
        return f"{num:,.1f}"
    return f"{num:.2f}"


def _fmt_close_counts(counts: Optional[Dict[str, Any]]) -> str:
    if not counts:
        return "-"
    parts = []
    for key, cnt in sorted(counts.items()):
        if not cnt:
            continue
        short = _CLOSE_TYPE_ABBR.get(str(key).upper(), str(key)[:4])
        parts.append(f"{short}:{cnt}")
    return " ".join(parts) if parts else "-"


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


def _controller_pair_map(engine: Dict[str, Any], signals: Dict[str, Any],
                         positions_held: List[Dict[str, Any]]) -> Dict[str, str]:
    pairs: Dict[str, str] = {}
    for pos in positions_held:
        cid = pos.get("controller_id")
        pair = pos.get("pair")
        if cid and pair:
            pairs[cid] = pair

    known_pairs: List[str] = []
    for conn_info in (engine.get("connectors") or {}).values():
        if isinstance(conn_info, dict):
            known_pairs.extend(conn_info.get("trading_pairs") or [])

    for cid in signals:
        if cid in pairs:
            continue
        token = cid.rsplit("_", 1)[-1].upper()
        matched = next((p for p in known_pairs if p.split("-", 1)[0].upper() == token), None)
        if matched:
            pairs[cid] = matched
    return pairs


def _signal_regime_raw(sig: Dict[str, Any]) -> Tuple[str, Optional[int], bool]:
    regime_dir = sig.get("regime_dir")
    active = bool(sig.get("signal") or sig.get("chop_mr_signal") or sig.get("chop_funding_signal"))
    if regime_dir == 1:
        return "▲ BULL", 1, active
    if regime_dir == -1:
        return "▼ BEAR", -1, active
    if regime_dir == 0:
        return "◆ CHOP", 0, active
    return "-", None, active


def _signal_mode_label(sig: Dict[str, Any]) -> str:
    strategy = sig.get("strategy") or "-"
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
        return f"SIG({sig['signal']:+d}) {sig.get('reason', '-')}"
    if sig.get("chop_mr_signal"):
        return f"MR({sig['chop_mr_signal']:+d}) {sig.get('chop_mr_reason', '-')}"
    if sig.get("chop_funding_signal"):
        return f"FUND({sig['chop_funding_signal']:+d}) {sig.get('chop_funding_reason', '-')}"
    if sig.get("regime_dir") == 0 and sig.get("chop_mr_reason"):
        return str(sig["chop_mr_reason"])
    return str(sig.get("reason") or "-")


def _color_pnl_text(text: str, value: Optional[float], pal: _Palette) -> str:
    if value is None:
        return pal.dim(text)
    if value > 0.0001:
        return pal.green(text)
    if value < -0.0001:
        return pal.red(text)
    return pal.dim(text)


def _color_side(side: str, pal: _Palette) -> str:
    upper = side.upper()
    if upper in ("LONG", "BUY"):
        return pal.green(f"▲ {upper}")
    if upper in ("SHORT", "SELL"):
        return pal.red(f"▼ {upper}")
    return upper


def _render_terminal_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    pal: _Palette,
    *,
    right_align: Optional[Set[int]] = None,
    summary_last_row: bool = False,
    indent: str = "  ",
) -> List[str]:
    """Render a borderless, cleanly aligned terminal table (no Markdown pipes)."""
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


def _render_section_header(title: str, subtitle: Optional[str], pal: _Palette) -> str:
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


def _render_structured_status(
    *,
    name: Optional[str],
    running: bool,
    pid: Optional[int],
    meta: Dict[str, Any],
    strategy_name: Optional[str],
    uptime: Optional[float],
    snapshot_age: Optional[float],
    errors: Dict[str, Any],
    snapshot: Dict[str, Any],
    pal: _Palette,
) -> str:
    engine = snapshot.get("engine") or {}
    balances = snapshot.get("balances") or {}
    account_positions = snapshot.get("account_positions") or {}
    strategy_data = snapshot.get("strategy_data") or {}
    perf_list = strategy_data.get("performance") or []
    positions_held = strategy_data.get("positions_held") or []
    executors = strategy_data.get("executors") or []
    orders = strategy_data.get("orders") or []
    signals = strategy_data.get("signals") or {}

    total_realized = sum((_to_float(p.get("realized")) or 0.0) for p in perf_list)
    total_unrealized = sum((_to_float(p.get("unrealized")) or 0.0) for p in perf_list)
    exch_upnl = sum(
        (_to_float(pos.get("unrealized_pnl")) or 0.0)
        for plist in account_positions.values()
        if isinstance(plist, list)
        for pos in plist
    )
    if total_unrealized == 0.0 and exch_upnl != 0.0:
        total_unrealized = exch_upnl
    total_global = total_realized + total_unrealized
    total_volume = sum((_to_float(p.get("volume")) or 0.0) for p in perf_list)
    total_margin = sum(
        ((_to_float(pos.get("amount")) or 0.0) * (_to_float(pos.get("entry_price")) or 0.0)
         / max(_to_float(pos.get("leverage")) or 1.0, 1.0))
        for plist in account_positions.values()
        if isinstance(plist, list)
        for pos in plist
    )
    total_pct = (total_global / total_volume * 100.0) if total_volume > 0 else None
    total_roe = (exch_upnl / total_margin * 100.0) if total_margin > 0 else None

    # --- Top Status Banner ---
    badge = pal.bold_green("● RUNNING") if running else pal.bold_red("● STOPPED")
    bot_title = pal.bold_white(name or "-")
    strat_info = f"{strategy_name or '-'}"
    if meta.get("file"):
        strat_info += f" ({meta['file']})"
    right_meta = (
        f"PID {pid or '-'}  ·  Up {_fmt_duration(uptime)}  ·  "
        f"Sync {f'{snapshot_age:.0f}s ago' if snapshot_age is not None else '-'}"
    )
    banner = f"{badge}  {bot_title}  {pal.dim(strat_info)}    {pal.dim(right_meta)}"
    divider = pal.dim("━" * max(76, min(116, _visible_len(banner))))

    bal_parts = _fmt_balances_parts(balances)
    bal_str = "  |  ".join(f"{pal.cyan(c)}: {pal.bold_white(s)}" for c, s in bal_parts) if bal_parts else pal.dim("-")
    kill_on = bool(engine.get("kill_switch_enabled"))
    kill_str = pal.bold_red("ON") if kill_on else pal.green("OFF")

    pnl_head = _fmt_pnl(total_global)
    if total_pct is not None:
        pnl_head += f" ({total_pct:+.2f}%)"
    elif total_roe is not None:
        pnl_head += f" (ROE {total_roe:+.1f}%)"
    pnl_main = _color_pnl_text(pnl_head, total_global, pal)
    pnl_detail = (
        f"Realized {_color_pnl_text(_fmt_pnl(total_realized), total_realized, pal)}"
        f"  ·  Unreal {_color_pnl_text(_fmt_pnl(total_unrealized), total_unrealized, pal)}"
    )

    err_count = errors.get("count", 0)
    err_window = errors.get("window", ERROR_SCAN_LINES)
    err_str = (
        pal.yellow(f"{err_count} in last {err_window} lines")
        if err_count
        else pal.green(f"0 in last {err_window} lines")
    )

    blocks: List[str] = []
    overview_lines = [
        banner,
        divider,
        f"  {pal.dim('Balance ')}  {bal_str}    {pal.dim('Kill Switch')} {kill_str}",
        f"  {pal.dim('PnL     ')}  {pnl_main}   {pnl_detail}    {pal.dim('Volume')} {pal.white(_fmt_volume(total_volume))}",
        f"  {pal.dim('Errors  ')}  {err_str}",
    ]
    blocks.append("\n".join(overview_lines))

    # --- Pair -> mark price lookup ---
    pair_map = _controller_pair_map(engine, signals, positions_held)
    mark_by_pair: Dict[str, float] = {}
    for cid, sig in signals.items():
        pair = pair_map.get(cid)
        ref = _to_float(sig.get("reference_price"))
        if pair and ref is not None:
            mark_by_pair[pair] = ref

    # --- Positions ---
    pos_rows: List[List[str]] = []
    pos_by_pair: Dict[str, Dict[str, Any]] = {}
    seen_pos_pairs = set()
    for conn, plist in sorted(account_positions.items()):
        if not isinstance(plist, list):
            continue
        for pos in plist:
            pair = pos.get("trading_pair") or "-"
            side_raw = str(pos.get("side") or "-").upper()
            seen_pos_pairs.add((conn, pair, side_raw))
            amt = _to_float(pos.get("amount")) or 0.0
            entry = _to_float(pos.get("entry_price")) or 0.0
            lev = _to_float(pos.get("leverage")) or 1.0
            upnl = _to_float(pos.get("unrealized_pnl")) or 0.0
            mark = mark_by_pair.get(pair)
            notional = amt * (mark if mark is not None else entry)
            margin = (amt * entry / lev) if (lev > 0 and entry > 0) else 0.0
            roe = (upnl / margin * 100.0) if margin > 0 else None
            roe_txt = f"{roe:+.1f}%" if roe is not None else "-"
            entry_pos = pos_by_pair.setdefault(pair, {"sides": [], "amount": 0.0, "upnl": 0.0})
            entry_pos["sides"].append(side_raw)
            entry_pos["amount"] += amt
            entry_pos["upnl"] += upnl
            pos_rows.append([
                pal.bold_white(pair),
                _color_side(side_raw, pal),
                f"{lev:g}x",
                f"{amt:g}",
                _fmt_price(entry),
                _fmt_price(mark),
                f"{notional:,.2f}",
                _color_pnl_text(_fmt_pnl(upnl), upnl, pal),
                _color_pnl_text(roe_txt, roe, pal),
                pal.dim(conn),
            ])
    for pos in positions_held:
        conn = pos.get("connector") or "-"
        pair = pos.get("pair") or "-"
        side_raw = str(pos.get("side") or "-").upper()
        if (conn, pair, side_raw) in seen_pos_pairs:
            continue
        amt = _to_float(pos.get("amount")) or 0.0
        be = _to_float(pos.get("breakeven")) or 0.0
        mark = mark_by_pair.get(pair)
        val = _to_float(pos.get("value")) or (amt * be)
        upnl = _to_float(pos.get("unrealized")) or 0.0
        entry_pos = pos_by_pair.setdefault(pair, {"sides": [], "amount": 0.0, "upnl": 0.0})
        entry_pos["sides"].append(side_raw)
        entry_pos["amount"] += amt
        entry_pos["upnl"] += upnl
        pos_rows.append([
            pal.bold_white(pair),
            _color_side(side_raw, pal),
            "-",
            f"{amt:g}",
            _fmt_price(be),
            _fmt_price(mark),
            f"{val:,.2f}",
            _color_pnl_text(_fmt_pnl(upnl), upnl, pal),
            "-",
            pal.dim(pos.get("controller_id") or conn),
        ])

    pos_block = [_render_section_header(f"POSITIONS ({len(pos_rows)})", None, pal)]
    pos_block.extend(_render_terminal_table(
        ["PAIR", "SIDE", "LEV", "QTY", "ENTRY", "MARK", "VALUE($)", "UPNL", "ROE%", "SOURCE"],
        pos_rows,
        pal,
        right_align={2, 3, 4, 5, 6, 7, 8},
    ))
    blocks.append("\n".join(pos_block))

    # --- Orders ---
    order_rows: List[List[str]] = []
    for o in orders:
        price = _to_float(o.get("price")) or 0.0
        amt = _to_float(o.get("amount")) or 0.0
        order_rows.append([
            pal.bold_white(o.get("pair") or "-"),
            _color_side(str(o.get("side") or "-"), pal),
            _fmt_price(price),
            f"{amt:g}",
            f"{price * amt:,.2f}",
            _fmt_duration(o.get("age")),
            pal.dim(o.get("connector") or "-"),
        ])

    ord_block = [_render_section_header(f"ORDERS ({len(order_rows)})", None, pal)]
    ord_block.extend(_render_terminal_table(
        ["PAIR", "SIDE", "PRICE", "QTY", "NOTIONAL($)", "AGE", "CONNECTOR"],
        order_rows,
        pal,
        right_align={2, 3, 4, 5},
    ))
    blocks.append("\n".join(ord_block))

    # --- Controllers & Signals ---
    perf_by_cid = {p.get("controller"): p for p in perf_list if p.get("controller")}
    all_cids: List[str] = list(perf_by_cid.keys())
    for cid in signals:
        if cid not in perf_by_cid:
            all_cids.append(cid)

    modes = {_signal_mode_label(signals[cid]) for cid in all_cids if signals.get(cid)}
    shared_mode = next(iter(modes)) if len(modes) == 1 else None

    ctrl_rows: List[List[str]] = []
    total_closes: Dict[str, int] = {}
    attributed_pairs: Set[str] = set()
    for cid in all_cids:
        sig = signals.get(cid) or {}
        perf = perf_by_cid.get(cid) or {}
        counts = perf.get("close_type_counts") or {}
        for k, v in counts.items():
            total_closes[k] = total_closes.get(k, 0) + int(v or 0)

        pair_name = pair_map.get(cid)
        label_name = pair_name or cid
        pair_pos = pos_by_pair.get(pair_name) if pair_name else None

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
        if sig_active:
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

        rpnl = _to_float(perf.get("realized")) or 0.0
        upnl = _to_float(perf.get("unrealized")) or 0.0
        if upnl == 0.0 and pair_pos and pair_name and pair_name not in attributed_pairs:
            upnl = pair_pos["upnl"]
            attributed_pairs.add(pair_name)
        gpnl = rpnl + upnl if perf or pair_pos else None

        upnl_cell = _color_pnl_text(_fmt_pnl(upnl), upnl, pal) if (perf or pair_pos) else pal.dim("-")
        pnl_cell = _color_pnl_text(_fmt_pnl(gpnl), gpnl, pal) if gpnl is not None else pal.dim("-")

        vol_val = _to_float(perf.get("volume"))
        vol_cell = _fmt_volume(vol_val) if (vol_val or 0.0) > 0 else pal.dim("0.00")
        close_str = _fmt_close_counts(counts)
        close_cell = pal.dim("-") if close_str == "-" else close_str

        is_active_row = (vol_val or 0.0) > 0 or sig_active or bool(pair_pos)
        row = [
            pal.bold_white(label_name) if is_active_row else label_name,
            pos_cell,
            regime_cell,
            _fmt_price(sig.get("reference_price")),
            _fmt_num(sig.get("rsi9"), 2),
            _fmt_num(sig.get("er4h"), 3),
            z_cell,
            fz_cell,
            reason_cell,
            upnl_cell,
            pnl_cell,
            vol_cell,
            close_cell,
        ]
        if shared_mode is None:
            row.insert(1, pal.dim(_signal_mode_label(sig) if sig else "-"))
        ctrl_rows.append(row)

    if ctrl_rows:
        tot_upnl_cell = _color_pnl_text(_fmt_pnl(total_unrealized), total_unrealized, pal)
        tot_pnl_cell = _color_pnl_text(_fmt_pnl(total_global), total_global, pal)
        tot_row = [
            pal.bold_white(f"TOTAL ({len(ctrl_rows)})"),
            pal.dim(f"{len(pos_rows)} pos"),
            pal.dim("-"),
            pal.dim("-"),
            pal.dim("-"),
            pal.dim("-"),
            pal.dim("-"),
            pal.dim("-"),
            pal.dim(f"{len(order_rows)} ord"),
            tot_upnl_cell,
            tot_pnl_cell,
            pal.bold_white(_fmt_volume(total_volume)),
            _fmt_close_counts(total_closes),
        ]
        if shared_mode is None:
            tot_row.insert(1, pal.dim("-"))
        ctrl_rows.append(tot_row)

    ctrl_headers = ["PAIR", "POS", "REGIME", "MID", "RSI9", "ER4H", "CHOP_Z", "FUND_Z", "REASON", "UPNL", "PNL", "VOL", "EXIT"]
    ctrl_right = {3, 4, 5, 6, 7, 9, 10, 11}
    if shared_mode is None:
        ctrl_headers.insert(1, "MODE")
        ctrl_right = {4, 5, 6, 7, 8, 10, 11, 12}

    ctrl_sub = f"mode: {shared_mode}" if shared_mode else None
    ctrl_block = [_render_section_header(f"CONTROLLERS & SIGNALS ({len(all_cids)})", ctrl_sub, pal)]
    ctrl_block.extend(_render_terminal_table(
        ctrl_headers,
        ctrl_rows,
        pal,
        right_align=ctrl_right,
        summary_last_row=bool(ctrl_rows),
    ))
    blocks.append("\n".join(ctrl_block))

    # --- Recent Executors ---
    recent_execs = sorted(executors, key=lambda x: _to_float(x.get("age")) or 0.0)[:6]
    if recent_execs:
        exec_rows: List[List[str]] = []
        for exc in recent_execs:
            cid = exc.get("controller") or "-"
            label = pair_map.get(cid) or cid
            st = str(exc.get("status") or "-")
            st_cell = pal.bold_cyan(st) if st == "RUNNING" else pal.dim(st)
            net = _to_float(exc.get("net_pnl"))
            pct = _to_float(exc.get("net_pnl_pct"))
            pnl_txt = f"{_fmt_pnl(net)} ({pct * 100:+.2f}%)" if (net is not None and pct is not None) else _fmt_pnl(net)
            exec_rows.append([
                label,
                _color_side(str(exc.get("side") or "-"), pal),
                st_cell,
                exc.get("close_type") or pal.dim("-"),
                _fmt_volume(exc.get("volume")),
                _color_pnl_text(pnl_txt, net, pal),
                _fmt_duration(exc.get("age")),
            ])
        exec_block = [_render_section_header(f"RECENT EXECUTORS ({len(exec_rows)})", None, pal)]
        exec_block.extend(_render_terminal_table(
            ["PAIR", "SIDE", "STATUS", "CLOSE", "VOL($)", "NET PNL", "AGE"],
            exec_rows,
            pal,
            right_align={4, 5, 6},
        ))
        blocks.append("\n".join(exec_block))

    # --- Recent Errors ---
    if err_count and errors.get("messages"):
        grouped = _dedup_error_messages(errors["messages"])
        err_block = [_render_section_header(f"RECENT ERRORS ({err_count} in last {err_window} lines)", None, pal)]
        for msg, cnt in grouped:
            prefix = f"x{cnt} " if cnt > 1 else "• "
            err_block.append(f"  {pal.red(prefix)}{msg}")
        blocks.append("\n".join(err_block))

    return "\n\n".join(blocks)


def _recent_log_errors() -> Dict[str, Any]:
    """Scan the tail of the bot's structured log for ERROR/CRITICAL events.

    A bot can be process-alive + strategy_running while erroring every tick, so the snapshot alone
    can look healthy. This gives an agent a signal to investigate. Returns count + last few messages.
    """
    lines = bot.tail_lines(bot.structured_log_file(), ERROR_SCAN_LINES)
    errs = [ln for ln in lines if " - ERROR - " in ln or " - CRITICAL - " in ln]
    # line format: "<ts> - <pid> - <logger> - <LEVEL> - <message>"; keep just the message.
    messages = [ln.split(" - ", 4)[-1][:200] for ln in errs[-3:]]
    return {"count": len(errs), "messages": messages, "window": ERROR_SCAN_LINES}


def _request_fresh_snapshot(timeout: float = REFRESH_TIMEOUT) -> None:
    """Ask the running engine (via SIGUSR1) to write a current snapshot, and wait for it."""
    pid = bot.read_pid()
    if pid is None or not bot.is_engine_pid(pid):
        return
    prev = (bot.read_status() or {}).get("updated_at", 0)
    try:
        os.kill(pid, signal.SIGUSR1)
    except ProcessLookupError:
        return
    deadline = time.time() + timeout
    while time.time() < deadline:
        if (bot.read_status() or {}).get("updated_at", 0) > prev:
            return
        time.sleep(0.1)


def status(
    as_json: bool = json_option(),
    raw: bool = typer.Option(False, "--raw", help="Print raw strategy format_status text instead of terminal tables."),
    plain: bool = typer.Option(False, "--plain", help="Disable ANSI colors in terminal output."),
) -> None:
    """Show the bot's run state, live status, and errors."""
    # Unlike stop/logs/trades/history/update (which exit NOT_FOUND when there's no bot), `status` is a
    # poll: "is anything running?" is a valid question with a valid answer, so "no bot" is success
    # (exit 0, running=false) — a harness can poll status without treating the empty state as an error.
    if not bot.exists():
        # No bot has ever been started. If a config was `import`ed (loaded but not run), surface it so
        # the user sees what `hbot start` would launch — otherwise report the plain empty state.
        loaded = bot.read_loaded()
        if loaded and loaded.get("file"):
            record = {"running": False, "note": "imported, not started",
                      "config": loaded["file"], "type": loaded.get("type") or "-",
                      "next": "hbot start"}
        else:
            record = {"running": False, "note": "no strategy config loaded",
                      "next": "hbot create <strategy>  or  hbot import <file>"}
        emit(record, render_kv(record, title="status"), as_json)
        return

    running = bot.running()
    meta = bot.read_meta() or {}

    # A config imported after the last run supersedes the stopped bot's record: `hbot start` would
    # run the imported file, so that's what status must surface (matching what `hbot config` shows);
    # the previous run stays visible as last_run.
    if not running:
        loaded = bot.read_loaded()
        if loaded and loaded.get("file") and loaded["file"] != meta.get("file"):
            record = {"running": False, "note": "imported, not started",
                      "config": loaded["file"], "type": loaded.get("type") or "-",
                      "last_run": meta.get("name") or meta.get("file") or "-",
                      "next": "hbot start"}
            emit(record, render_kv(record, title="status"), as_json)
            return

    if running:
        _request_fresh_snapshot()
    # The snapshot describes the run that wrote it. Once the bot is stopped it's history, not status —
    # rendering its markets/orders/balances (or the stale pid) would present a dead run as live.
    snapshot = (bot.read_status() or {}) if running else {}
    engine = snapshot.get("engine") or {}
    started_at = meta.get("started_at")
    snapshot_age = (time.time() - snapshot["updated_at"]) if snapshot.get("updated_at") else None
    name = meta.get("name")
    strategy_name = engine.get("strategy_name") or meta.get("strategy_name")
    uptime = (time.time() - started_at) if (running and started_at) else None
    errors = _recent_log_errors()

    text = snapshot.get("format_status")

    if as_json:
        payload = {
            "running": running,
            "name": name,
            "pid": bot.read_pid() if running else None,
            "config": meta.get("file"),
            "type": meta.get("type"),
            "strategy": strategy_name,
            "uptime_s": round(uptime, 1) if uptime else None,
            "snapshot_age_s": round(snapshot_age, 1) if snapshot_age is not None else None,
            "errors": errors,
            "format_status": text,
            "balances": snapshot.get("balances"),
        }
        if running and snapshot.get("account_positions") is not None:
            payload["account_positions"] = snapshot.get("account_positions")
        if running and snapshot.get("strategy_data") is not None:
            payload["strategy_data"] = snapshot.get("strategy_data")
        emit(payload, "", True)
        return

    use_raw = raw is True
    use_color = (plain is not True) and (os.environ.get("NO_COLOR") is None)
    has_structured = running and (
        bool(snapshot.get("strategy_data"))
        or bool(snapshot.get("account_positions"))
    )
    if has_structured and not use_raw:
        rendered = _render_structured_status(
            name=name,
            running=running,
            pid=bot.read_pid(),
            meta=meta,
            strategy_name=strategy_name,
            uptime=uptime,
            snapshot_age=snapshot_age,
            errors=errors,
            snapshot=snapshot,
            pal=_Palette(enabled=use_color),
        )
        if echo is _ORIG_ECHO:
            typer.echo(rendered, color=use_color)
        else:
            echo(rendered)
        return

    fields = {
        "name": name,
        "state": "running" if running else "stopped",
        "pid": (bot.read_pid() if running else None) or "-",
        "config": meta.get("file") or "-",       # the strategy config file this bot runs
        "type": meta.get("type") or "-",          # v1-strategy / v2-script / controller
        "strategy": strategy_name or "-",
    }
    if uptime:
        fields["uptime"] = f"{uptime:.0f}s"
    if snapshot_age is not None:
        fields["snapshot"] = f"{snapshot_age:.0f}s ago"
    # Surface a running-but-broken bot: process is alive but the strategy is logging errors.
    if errors["count"]:
        last = errors["messages"][-1] if errors["messages"] else ""
        fields["errors"] = (f"{errors['count']} in last {errors['window']} log lines — last: "
                            f"{last[:120]} (run `hbot logs` for detail)")
    echo(render_kv(fields, title="status"))

    if text:
        echo("\n" + text)
