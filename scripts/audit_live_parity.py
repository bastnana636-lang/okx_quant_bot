"""Live-vs-Backtest Parity, Sleeve Attribution, TCA & Acceptance Audit Script.

Reads ``EquitySnapshot``, ``SleeveAttribution``, ``ExecutionTca``, ``TradeFill``,
and ``FundingPayment`` from the runtime SQLite ledger, optionally scans the
runtime log for ERROR/CRITICAL/halt markers, evaluates a weekly or 30-day
Go/No-Go acceptance scorecard, and prints/archives a report in text, JSON,
Markdown, or Telegram HTML format.

Usage:
    python -m scripts.audit_live_parity --db data/conf_okx_multi.sqlite --days 7
    python -m scripts.audit_live_parity --mode acceptance --scan-log --out-dir data/reports/parity
    python -m scripts.audit_live_parity --mode weekly --scan-log --send-telegram
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import html as _html
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from nabot.runtime import state as bot_state
from nabot.storage.db import LedgerDB

# Reference transaction-cost benchmarks from V10 backtest (bps per leg)
V10_REF_BASE_SLIP_BPS = 2.0
V10_REF_STRESS_SLIP_BPS = 5.0

_LOG_TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})")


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

    ts_list = sorted(int(s.hour_ts) for s in snaps)
    start_ts_ms = ts_list[0]
    end_ts_ms = ts_list[-1]
    span_hours = max(1, int((end_ts_ms - start_ts_ms) // 3_600_000) + 1)
    snapshot_coverage_pct = round(min(100.0, (len(snaps) / span_hours) * 100.0), 2)
    max_gap_hours = 0
    for i in range(1, len(ts_list)):
        gap = int((ts_list[i] - ts_list[i - 1]) // 3_600_000) - 1
        if gap > max_gap_hours:
            max_gap_hours = gap

    return {
        "hours": len(snaps),
        "span_hours": span_hours,
        "snapshot_coverage_pct": snapshot_coverage_pct,
        "max_gap_hours": max_gap_hours,
        "start_ts_ms": start_ts_ms,
        "end_ts_ms": end_ts_ms,
        "start_equity_usd": round(start_eq, 2),
        "end_equity_usd": round(end_eq, 2),
        "total_return_pct": round(total_ret * 100.0, 3),
        "max_drawdown_pct": round(max_dd * 100.0, 3),
        "ann_vol_pct": round(ann_vol * 100.0, 2) if ann_vol is not None else None,
        "sharpe": round(sharpe, 2) if sharpe is not None else None,
        "avg_gross_lev": round(sum(gross_levs) / len(gross_levs), 3),
        "max_gross_lev": round(max(gross_levs), 3),
        "avg_vol_scale": round(sum(vol_scales) / len(vol_scales), 3),
    }


def _scan_log_anomalies(log_path: Optional[str], days: float) -> Optional[Dict[str, Any]]:
    """Scan runtime log file for ERROR/CRITICAL/halt/reconciliation anomalies within window."""
    if not log_path:
        return None
    p = Path(log_path)
    if not p.is_file():
        return None

    cutoff_ts = time.time() - max(0.0, float(days)) * 86400.0
    lines_scanned = 0
    errors = 0
    critical = 0
    drawdown_halts = 0
    orphan_markers = 0
    reconcil_markers = 0
    samples: List[str] = []

    try:
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                line = raw.rstrip("\r\n")
                if not line:
                    continue
                m = _LOG_TS_RE.match(line)
                if m:
                    ts_str = m.group(1).replace("T", " ")
                    try:
                        parsed = dt.datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
                        # Treat naive timestamps as local time when filtering lookback.
                        if parsed.timestamp() < cutoff_ts:
                            continue
                    except ValueError:
                        pass
                lines_scanned += 1
                upper = line.upper()
                is_crit = " CRITICAL " in upper or upper.startswith("CRITICAL") or "| CRITICAL |" in upper or "[CRITICAL]" in upper
                is_err = (not is_crit) and (
                    " ERROR " in upper or upper.startswith("ERROR") or "| ERROR |" in upper or "[ERROR]" in upper
                )
                if is_crit:
                    critical += 1
                    if len(samples) < 5:
                        samples.append(line[:200])
                elif is_err:
                    errors += 1
                    if len(samples) < 5:
                        samples.append(line[:200])

                if "DRAWDOWN_HALT" in upper:
                    drawdown_halts += 1
                if "ORPHAN" in upper:
                    orphan_markers += 1
                if "RECONCIL" in upper:
                    reconcil_markers += 1
    except OSError:
        return None

    return {
        "log_path": str(p),
        "lines_scanned": lines_scanned,
        "errors": errors,
        "critical": critical,
        "drawdown_halts": drawdown_halts,
        "orphan_markers": orphan_markers,
        "reconcil_markers": reconcil_markers,
        "sample_lines": samples,
    }


def _check(
    check_id: str,
    label: str,
    status: str,
    value: Any,
    threshold: str,
    detail: str,
    *,
    advisory: bool = False,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "id": check_id,
        "label": label,
        "status": status,
        "value": value,
        "threshold": threshold,
        "detail": detail,
    }
    if advisory:
        out["advisory"] = True
    return out


def _evaluate_scorecard(
    report: Dict[str, Any],
    *,
    mode: str,
    max_gross_lev_cap: float,
) -> Dict[str, Any]:
    """Evaluate weekly or 30-day Go/No-Go acceptance scorecard."""
    eq = report.get("equity") or {}
    tca = report.get("tca") or {}
    la = report.get("ledger_activity") or {}
    attr = report.get("sleeve_attribution") or {}
    log_anom = report.get("log_anomalies")

    hours = int(eq.get("hours") or 0)
    is_acc = mode == "acceptance"
    checks: List[Dict[str, Any]] = []

    # 1. Sample duration
    min_hours = 648 if is_acc else 120
    checks.append(
        _check(
            "sample_duration",
            "样本时长 (小时)",
            "PASS" if hours >= min_hours else "WARMUP",
            hours,
            f">= {min_hours}h",
            f"已记录 {hours}h" + ("" if hours >= min_hours else f"（距验收还差 {min_hours - hours}h）"),
        )
    )

    # 2. Snapshot continuity
    if hours < 2:
        checks.append(
            _check(
                "snapshot_continuity",
                "权益快照连续性",
                "WARMUP",
                None,
                "覆盖率>=95%, 最大缺口<=4h",
                "快照不足 2 条，暂不判定",
            )
        )
    else:
        cov = float(eq.get("snapshot_coverage_pct") or 0.0)
        gap = int(eq.get("max_gap_hours") or 0)
        if cov >= 95.0 and gap <= 4:
            st = "PASS"
        elif cov >= 85.0 and gap <= 12:
            st = "WARN"
        else:
            st = "FAIL"
        checks.append(
            _check(
                "snapshot_continuity",
                "权益快照连续性",
                st,
                {"coverage_pct": cov, "max_gap_hours": gap},
                "覆盖率>=95%, 最大缺口<=4h",
                f"覆盖率 {cov:.2f}%，最大断档 {gap}h",
            )
        )

    # 3. Max drawdown
    if hours == 0:
        checks.append(
            _check("max_drawdown", "窗口最大回撤", "WARMUP", None, "<= 12.0% (WARN <= 15.0%)", "无快照数据")
        )
    else:
        mdd = float(eq.get("max_drawdown_pct") or 0.0)
        if mdd <= 12.0:
            st = "PASS"
        elif mdd <= 15.0:
            st = "WARN"
        else:
            st = "FAIL"
        checks.append(
            _check(
                "max_drawdown",
                "窗口最大回撤",
                st,
                mdd,
                "<= 12.0% (WARN <= 15.0%)",
                f"MaxDD {mdd:.2f}%",
            )
        )

    # 4. Leverage discipline
    if hours == 0:
        checks.append(
            _check(
                "leverage_discipline",
                "总杠杆纪律",
                "WARMUP",
                None,
                f"<= {max_gross_lev_cap + 0.15:.2f}x",
                "无快照数据",
            )
        )
    else:
        mlev = float(eq.get("max_gross_lev") or 0.0)
        if mlev <= max_gross_lev_cap + 0.15:
            st = "PASS"
        elif mlev <= max_gross_lev_cap + 0.55:
            st = "WARN"
        else:
            st = "FAIL"
        checks.append(
            _check(
                "leverage_discipline",
                "总杠杆纪律",
                st,
                mlev,
                f"<= {max_gross_lev_cap + 0.15:.2f}x (cap {max_gross_lev_cap:.2f}x)",
                f"峰值 {mlev:.2f}x，均值 {float(eq.get('avg_gross_lev') or 0.0):.2f}x",
            )
        )

    # 5. Weighted execution slippage
    filled_orders = int(tca.get("filled_orders") or 0)
    ws = tca.get("weighted_slippage_bps")
    if filled_orders < 5 or ws is None:
        checks.append(
            _check(
                "execution_slippage",
                "加权滑点 (bps)",
                "WARMUP",
                ws,
                "<= 2.0bps (WARN <= 5.0bps)",
                f"成交订单仅 {filled_orders} 笔 (<5)",
            )
        )
    else:
        ws_f = float(ws)
        if ws_f <= V10_REF_BASE_SLIP_BPS:
            st = "PASS"
        elif ws_f <= V10_REF_STRESS_SLIP_BPS:
            st = "WARN"
        else:
            st = "FAIL"
        checks.append(
            _check(
                "execution_slippage",
                "加权滑点 (bps)",
                st,
                ws_f,
                "<= 2.0bps (WARN <= 5.0bps)",
                f"{ws_f:+.2f} bps",
            )
        )

    # 6. Maker fill rate
    maker_attempts = int(tca.get("maker_attempts") or 0)
    mf = tca.get("maker_fill_rate")
    if maker_attempts < 5 or mf is None:
        checks.append(
            _check(
                "maker_fill_rate",
                "Maker 成交率",
                "WARMUP",
                mf,
                ">= 40% (WARN >= 25%)",
                f"Maker 挂单仅 {maker_attempts} 笔 (<5)",
            )
        )
    else:
        mf_f = float(mf)
        if mf_f >= 0.40:
            st = "PASS"
        elif mf_f >= 0.25:
            st = "WARN"
        else:
            st = "FAIL"
        checks.append(
            _check(
                "maker_fill_rate",
                "Maker 成交率",
                st,
                mf_f,
                ">= 40% (WARN >= 25%)",
                f"{mf_f * 100:.1f}% ({tca.get('maker_fills', 0)}/{maker_attempts})",
            )
        )

    # 7. Effective fee bps
    fills = int(la.get("fills") or 0)
    fee_bps = la.get("effective_fee_bps")
    if fee_bps is None or fills < 5:
        checks.append(
            _check(
                "effective_fee_bps",
                "实际费率 (bps)",
                "WARMUP",
                fee_bps,
                "<= 4.5bps (WARN <= 6.0bps)",
                f"成交仅 {fills} 笔 (<5)",
            )
        )
    else:
        fb = float(fee_bps)
        if fb <= 4.5:
            st = "PASS"
        elif fb <= 6.0:
            st = "WARN"
        else:
            st = "FAIL"
        checks.append(
            _check(
                "effective_fee_bps",
                "实际费率 (bps)",
                st,
                fb,
                "<= 4.5bps (WARN <= 6.0bps)",
                f"{fb:.2f} bps",
            )
        )

    # 8. Runtime log errors (optional)
    if log_anom is not None:
        crit_n = int(log_anom.get("critical") or 0)
        err_n = int(log_anom.get("errors") or 0)
        pass_lim = 20 if is_acc else 5
        warn_lim = 60 if is_acc else 20
        if crit_n > 0 or err_n > warn_lim:
            st = "FAIL"
        elif err_n <= pass_lim:
            st = "PASS"
        else:
            st = "WARN"
        checks.append(
            _check(
                "runtime_errors",
                "运行日志异常",
                st,
                {"errors": err_n, "critical": crit_n},
                f"CRITICAL=0, ERROR<={pass_lim}",
                f"CRITICAL={crit_n}, ERROR={err_n}, HALT={log_anom.get('drawdown_halts', 0)}",
            )
        )

    # 9. Advisory: ERC Shadow readiness
    erc_row = attr.get("erc_shadow")
    erc_hours = int(erc_row.get("hours") or 0) if isinstance(erc_row, dict) else 0
    erc_delta = report.get("erc_shadow_vs_live_pnl_usd")
    if erc_row and erc_hours >= 200:
        better = (
            "ERC 跑赢实盘"
            if erc_delta is not None and float(erc_delta) > 0
            else "实盘持平/领先 ERC"
        )
        checks.append(
            _check(
                "erc_shadow_readiness",
                "ERC Shadow 评估 (参考)",
                "PASS",
                {"hours": erc_hours, "delta_usd": erc_delta},
                ">= 200h",
                f"已积累 {erc_hours}h，delta={float(erc_delta or 0.0):+.2f} USDT ({better})",
                advisory=True,
            )
        )
    else:
        checks.append(
            _check(
                "erc_shadow_readiness",
                "ERC Shadow 评估 (参考)",
                "WARMUP",
                {"hours": erc_hours, "delta_usd": erc_delta},
                ">= 200h",
                f"当前 {erc_hours}h (<200h)，扩容时暂维持 Shadow 模式",
                advisory=True,
            )
        )

    summary = {"pass": 0, "warn": 0, "fail": 0, "warmup": 0}
    for c in checks:
        key = c["status"].lower()
        if key in summary:
            summary[key] += 1

    blocking = [c for c in checks if not c.get("advisory")]
    failed_ids = [c["id"] for c in blocking if c["status"] == "FAIL"]
    warn_ids = [c["id"] for c in blocking if c["status"] == "WARN"]
    warmup_ids = [c["id"] for c in blocking if c["status"] == "WARMUP"]

    if failed_ids:
        verdict = "NO_GO"
        rec = f"未通过项: {', '.join(failed_ids)}。暂缓扩容，先定位修复并继续观察。"
    elif warmup_ids:
        verdict = "HOLD_WARMUP"
        rec = f"样本仍在预热: {', '.join(warmup_ids)}。保持参数不变继续跑满周期。"
    elif warn_ids:
        verdict = "WARN"
        rec = f"存在关注项: {', '.join(warn_ids)}。建议复盘明细后再决定是否小步扩容。"
    else:
        verdict = "GO"
        rec = (
            "全部核心门槛通过，可按 README 扩容清单分批切换至 500U+（含 Carry 0.50 / acctLv>=3）或 1,500U+ 满血配置。"
            if is_acc
            else "本周运行一致性与执行指标健康，继续保持策略冻结。"
        )

    return {
        "mode": mode,
        "verdict": verdict,
        "summary": summary,
        "failed_ids": failed_ids,
        "warn_ids": warn_ids,
        "warmup_ids": warmup_ids,
        "recommendation": rec,
        "checks": checks,
    }


def build_parity_report(
    db_path: str,
    days: float = 14.0,
    *,
    mode: str = "weekly",
    log_file: Optional[str] = None,
    max_gross_lev_cap: float = 3.0,
) -> Dict[str, Any]:
    ledger = LedgerDB(db_path=db_path)
    try:
        snaps = ledger.get_equity_snapshots(days=days)
        attr = ledger.get_sleeve_attribution(days=days)
        tca = ledger.get_execution_tca_summary(days=days)
        fills = ledger.get_trades(days=days)
        fundings = ledger.get_funding_payments(days=days)
    finally:
        ledger.close()

    eq_metrics = _compute_equity_metrics(snaps)
    total_vol = sum(float(f.amount) * float(f.price) for f in fills) if fills else 0.0
    total_fees = sum(float(f.trade_fee_in_quote or 0.0) for f in fills) if fills else 0.0
    total_funding = sum(float(fp.amount or 0.0) for fp in fundings) if fundings else 0.0
    net_cost_drag = total_funding - total_fees

    effective_fee_bps = round((total_fees / total_vol) * 10_000.0, 3) if total_vol > 0 else None
    start_eq = float(eq_metrics.get("start_equity_usd") or 0.0)
    net_cost_drag_pct = round((net_cost_drag / start_eq) * 100.0, 3) if start_eq > 0 else None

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

    tca_enriched = dict(tca)
    maker_attempts = int(tca.get("maker_attempts") or 0)
    total_orders = int(tca.get("total_orders") or 0)
    tca_enriched["maker_timeout_rate"] = (
        round(int(tca.get("maker_timeouts") or 0) / maker_attempts, 4) if maker_attempts > 0 else None
    )
    tca_enriched["fill_ratio"] = (
        round(int(tca.get("filled_orders") or 0) / total_orders, 4) if total_orders > 0 else None
    )

    log_anomalies = _scan_log_anomalies(log_file, days)

    report: Dict[str, Any] = {
        "db_path": db_path,
        "window_days": days,
        "mode": mode,
        "equity": eq_metrics,
        "sleeve_attribution": attr,
        "erc_shadow_vs_live_pnl_usd": erc_delta,
        "tca": tca_enriched,
        "slippage_vs_v10_ref": slip_flag,
        "ledger_activity": {
            "fills": len(fills),
            "volume_usd": round(total_vol, 2),
            "fees_usd": round(total_fees, 4),
            "funding_usd": round(total_funding, 4),
            "net_cost_drag_usd": round(net_cost_drag, 4),
            "effective_fee_bps": effective_fee_bps,
            "net_cost_drag_pct": net_cost_drag_pct,
        },
        "log_anomalies": log_anomalies,
    }
    report["scorecard"] = _evaluate_scorecard(report, mode=mode, max_gross_lev_cap=max_gross_lev_cap)
    return report


def _print_report(report: Dict[str, Any]) -> None:
    eq = report["equity"]
    sc = report.get("scorecard") or {}
    mode_label = report.get("mode", "weekly")
    print(f"=== Nabot Live Parity Audit [{mode_label}] ({report['window_days']:g}d) ===")
    print(f"DB: {report['db_path']}")
    if sc:
        sm = sc.get("summary") or {}
        print(
            f"Verdict: {sc.get('verdict')} | "
            f"PASS={sm.get('pass', 0)} WARN={sm.get('warn', 0)} "
            f"FAIL={sm.get('fail', 0)} WARMUP={sm.get('warmup', 0)}"
        )
        print(f"Action: {sc.get('recommendation', '')}")

    if eq.get("hours", 0) == 0:
        print("\nNo EquitySnapshot rows found yet. Run the engine across at least one UTC hour boundary to begin tracking.")
    else:
        print(
            f"\n[Equity Curve] hours={eq['hours']}/{eq.get('span_hours', eq['hours'])} "
            f"(cov={eq.get('snapshot_coverage_pct', 100.0):.1f}%, max_gap={eq.get('max_gap_hours', 0)}h) | "
            f"${eq['start_equity_usd']:,.2f} -> ${eq['end_equity_usd']:,.2f} "
            f"({eq['total_return_pct']:+.2f}%) | MaxDD {eq['max_drawdown_pct']:.2f}%"
        )
        print(
            f"  Avg gross={eq['avg_gross_lev']:.2f}x (max={eq.get('max_gross_lev', eq['avg_gross_lev']):.2f}x) | "
            f"Avg vol_scale={eq['avg_vol_scale']:.3f} | "
            f"AnnVol={eq['ann_vol_pct'] if eq['ann_vol_pct'] is not None else 'warmup(<72h)'} | "
            f"Sharpe={eq['sharpe'] if eq['sharpe'] is not None else 'warmup(<72h)'}"
        )

    if sc.get("checks"):
        print("\n[Scorecard]")
        for c in sc["checks"]:
            tag = "[ref] " if c.get("advisory") else ""
            print(f"  {c['status']:<6} {tag}{c['id']:<22} {c['detail']}  (gate: {c['threshold']})")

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
    fee_bps_txt = f"{la['effective_fee_bps']:.2f}bps" if la.get("effective_fee_bps") is not None else "n/a"
    print(
        f"\n[Ledger Activity] fills={la['fills']} | vol=${la['volume_usd']:,.2f} | "
        f"fees=-${la['fees_usd']:.4f} ({fee_bps_txt}) | funding={la['funding_usd']:+.4f} | "
        f"net_drag={la['net_cost_drag_usd']:+.4f} USDT"
    )

    log_anom = report.get("log_anomalies")
    if log_anom is not None:
        print(
            f"\n[Log Health] scanned={log_anom['lines_scanned']} | "
            f"errors={log_anom['errors']} | critical={log_anom['critical']} | "
            f"halts={log_anom['drawdown_halts']} | orphan={log_anom['orphan_markers']}"
        )


def format_markdown_report(report: Dict[str, Any]) -> str:
    """Format parity & acceptance audit report as GitHub-Flavored Markdown."""
    eq = report.get("equity") or {}
    sc = report.get("scorecard") or {}
    sm = sc.get("summary") or {}
    tca = report.get("tca") or {}
    la = report.get("ledger_activity") or {}
    attr = report.get("sleeve_attribution") or {}
    log_anom = report.get("log_anomalies")

    lines = [
        f"# Nabot Parity Audit — `{report.get('mode', 'weekly')}` ({report['window_days']:g}d)",
        "",
        f"- **DB**: `{report['db_path']}`",
        f"- **Generated (UTC)**: `{dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- **Verdict**: **`{sc.get('verdict', 'n/a')}`** "
        f"(PASS={sm.get('pass', 0)}, WARN={sm.get('warn', 0)}, FAIL={sm.get('fail', 0)}, WARMUP={sm.get('warmup', 0)})",
        f"- **Action**: {sc.get('recommendation', '')}",
        "",
        "## Acceptance Scorecard",
        "",
        "| Check | Status | Detail | Gate |",
        "| :--- | :---: | :--- | :--- |",
    ]
    for c in sc.get("checks") or []:
        label = f"{c['label']} *(ref)*" if c.get("advisory") else c["label"]
        lines.append(f"| {label} | `{c['status']}` | {c['detail']} | `{c['threshold']}` |")

    lines.extend(["", "## Equity & Continuity", ""])
    if eq.get("hours", 0) > 0:
        lines.append(
            f"- Hours: **{eq['hours']} / {eq.get('span_hours', eq['hours'])}** "
            f"(coverage `{eq.get('snapshot_coverage_pct', 100.0):.2f}%`, max gap `{eq.get('max_gap_hours', 0)}h`)"
        )
        lines.append(
            f"- Equity: `${eq['start_equity_usd']:,.2f}` → **`${eq['end_equity_usd']:,.2f}`** "
            f"(`{eq['total_return_pct']:+.2f}%`), MaxDD `{eq['max_drawdown_pct']:.2f}%`"
        )
        lines.append(
            f"- Leverage: avg `{eq['avg_gross_lev']:.2f}x`, max `{eq.get('max_gross_lev', eq['avg_gross_lev']):.2f}x`, "
            f"avg vol_scale `{eq['avg_vol_scale']:.3f}`"
        )
    else:
        lines.append("- No `EquitySnapshot` rows found yet.")

    lines.extend(["", "## Sleeve Attribution", ""])
    if attr:
        lines.append("| Sleeve | Window PnL (USDT) | Cum PnL (USDT) | Avg Gross ($) | Hours |")
        lines.append("| :--- | ---: | ---: | ---: | ---: |")
        for sl, vals in sorted(attr.items()):
            lines.append(
                f"| `{sl}` | {vals['pnl_usd']:+.2f} | {vals['cum_pnl_usd']:+.2f} | "
                f"{vals['avg_gross_usd']:,.2f} | {vals['hours']} |"
            )
        if report.get("erc_shadow_vs_live_pnl_usd") is not None:
            lines.append(f"\n- **ERC Shadow vs Live delta**: `{report['erc_shadow_vs_live_pnl_usd']:+.2f} USDT`")
    else:
        lines.append("- No `SleeveAttribution` rows found yet.")

    lines.extend(["", "## Execution TCA & Ledger Activity", ""])
    if int(tca.get("total_orders") or 0) > 0:
        mf = tca.get("maker_fill_rate")
        tr = tca.get("maker_timeout_rate")
        ws = tca.get("weighted_slippage_bps")
        lines.append(
            "| Orders | Filled | Maker Fill Rate | Maker Timeout Rate | Weighted Slippage | Ref Check |"
        )
        lines.append("| ---: | ---: | ---: | ---: | ---: | :--- |")
        lines.append(
            f"| {tca['total_orders']} | {tca['filled_orders']} | "
            f"{f'{mf*100:.1f}%' if mf is not None else 'n/a'} | "
            f"{f'{tr*100:.1f}%' if tr is not None else 'n/a'} | "
            f"{f'{ws:+.2f} bps' if ws is not None else 'n/a'} | {report['slippage_vs_v10_ref']} |"
        )
    else:
        lines.append("- No `ExecutionTca` rows found yet.")

    fee_bps_txt = f"{la['effective_fee_bps']:.2f} bps" if la.get("effective_fee_bps") is not None else "n/a"
    drag_pct_txt = f"{la['net_cost_drag_pct']:+.3f}%" if la.get("net_cost_drag_pct") is not None else "n/a"
    lines.append(
        f"\n- **Ledger**: `{la.get('fills', 0)}` fills | volume `${la.get('volume_usd', 0):,.2f}` | "
        f"fees `-${la.get('fees_usd', 0):.4f}` (`{fee_bps_txt}`) | "
        f"funding `{la.get('funding_usd', 0):+.4f}` | "
        f"net drag `{la.get('net_cost_drag_usd', 0):+.4f} USDT` (`{drag_pct_txt}`)"
    )

    if log_anom is not None:
        lines.extend(
            [
                "",
                "## Log Health",
                "",
                f"- File: `{log_anom['log_path']}` (lines scanned: `{log_anom['lines_scanned']}`)",
                f"- `ERROR`: `{log_anom['errors']}` | `CRITICAL`: `{log_anom['critical']}` | "
                f"`DRAWDOWN_HALT`: `{log_anom['drawdown_halts']}` | `orphan`: `{log_anom['orphan_markers']}`",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def format_telegram_html(report: Dict[str, Any]) -> str:
    """Format parity audit report as compact Telegram HTML (no network send)."""
    eq = report.get("equity") or {}
    tca = report.get("tca") or {}
    la = report.get("ledger_activity") or {}
    sc = report.get("scorecard") or {}
    sm = sc.get("summary") or {}
    verdict = sc.get("verdict")
    title = "验收" if report.get("mode") == "acceptance" else "周报"

    lines = [f"<b>📋 Nabot Parity {title} ({report['window_days']:g}d)</b>"]
    if verdict:
        badge = {"GO": "✅ GO", "WARN": "⚠️ WARN", "HOLD_WARMUP": "⏳ HOLD_WARMUP", "NO_GO": "🛑 NO_GO"}.get(
            verdict, verdict
        )
        line = (
            f"结论: <b>{_html.escape(badge)}</b> | "
            f"P={sm.get('pass', 0)} W={sm.get('warn', 0)} F={sm.get('fail', 0)} WU={sm.get('warmup', 0)}"
        )
        issues = list(sc.get("failed_ids") or []) + list(sc.get("warn_ids") or [])
        if issues:
            line += f" (<code>{_html.escape(', '.join(issues))}</code>)"
        lines.append(line)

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


def _archive_report(report: Dict[str, Any], out_dir: str) -> Tuple[Path, Path]:
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    date_tag = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    mode = report.get("mode", "weekly")
    days_tag = f"{report['window_days']:g}d"
    stem = f"{date_tag}_{mode}_{days_tag}"
    md_path = target / f"{stem}.md"
    json_path = target / f"{stem}.json"
    md_path.write_text(format_markdown_report(report), encoding="utf-8")
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return md_path, json_path


def _redact_token(text: str, token: str) -> str:
    if not token:
        return text
    return text.replace(token, "***")


async def _send_telegram_html_async(html_text: str) -> Tuple[bool, str]:
    import aiohttp

    from nabot.okx.ws import resolve_http_proxy
    from nabot.runtime.alerts import chunk_telegram_text

    token = os.environ.get("NABOT_TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("NABOT_TELEGRAM_CHAT_ID", "").strip()
    thread_raw = os.environ.get("NABOT_TELEGRAM_THREAD_ID", "").strip()
    if not token or not chat_id:
        missing = "NABOT_TELEGRAM_CHAT_ID" if token else "NABOT_TELEGRAM_BOT_TOKEN"
        return False, f"Missing {missing}"

    thread_id: Optional[int] = None
    if thread_raw:
        try:
            thread_id = int(thread_raw)
        except ValueError:
            thread_id = None

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    proxy = resolve_http_proxy()
    chunks = chunk_telegram_text(html_text)
    timeout = aiohttp.ClientTimeout(total=15.0)
    last_status = 0
    try:
        async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
            for chunk in chunks:
                payload: Dict[str, Any] = {
                    "chat_id": chat_id,
                    "text": chunk,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                }
                if thread_id is not None:
                    payload["message_thread_id"] = thread_id
                async with session.post(url, json=payload, proxy=proxy) as resp:
                    last_status = resp.status
                    if resp.status >= 400:
                        body = _redact_token((await resp.text())[:200], token)
                        return False, f"HTTP {resp.status}: {body}"
    except Exception as exc:
        return False, _redact_token(str(exc), token)
    return True, f"HTTP {last_status}"


def send_telegram_html(html_text: str) -> Tuple[bool, str]:
    """Send an HTML-formatted message to the configured Telegram chat."""
    return asyncio.run(_send_telegram_html_async(html_text))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit live equity, sleeve attribution, TCA, and Go/No-Go acceptance scorecard."
    )
    parser.add_argument("--db", default=None, help="Path to SQLite ledger (default: auto-resolved runtime DB).")
    parser.add_argument(
        "--mode",
        choices=("weekly", "acceptance"),
        default="weekly",
        help="Scorecard mode: weekly (default 7d) or acceptance (default 30d).",
    )
    parser.add_argument(
        "--days",
        type=float,
        default=None,
        help="Lookback window in days (default: 7 for weekly, 30 for acceptance).",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Optional runtime log file path to scan for ERROR/CRITICAL/halt markers.",
    )
    parser.add_argument(
        "--scan-log",
        action="store_true",
        help="Scan the auto-resolved runtime log file (if --log-file is omitted).",
    )
    parser.add_argument(
        "--max-gross-lev",
        type=float,
        default=3.0,
        help="Configured hard gross leverage cap for discipline check (default: 3.0).",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    parser.add_argument("--markdown", action="store_true", dest="as_md", help="Emit Markdown report.")
    parser.add_argument("--telegram-html", action="store_true", dest="tg_html", help="Emit Telegram HTML summary.")
    parser.add_argument("--out-dir", default=None, help="Archive .md and .json reports into this directory.")
    parser.add_argument("--send-telegram", action="store_true", help="Send Telegram HTML report to configured chat.")
    parser.add_argument(
        "--strict-exit",
        action="store_true",
        help="Exit with status 2 when scorecard verdict is NO_GO.",
    )
    args = parser.parse_args(argv)

    days = args.days if args.days is not None else (30.0 if args.mode == "acceptance" else 7.0)
    db_path = args.db or bot_state.resolve_db_path()
    if not db_path or not Path(db_path).is_file():
        print(f"SQLite ledger not found: {db_path or '(none)'}", file=sys.stderr)
        return 1

    log_file: Optional[str] = args.log_file
    if not log_file and args.scan_log:
        log_file = str(bot_state.log_file())

    report = build_parity_report(
        db_path,
        days=days,
        mode=args.mode,
        log_file=log_file,
        max_gross_lev_cap=args.max_gross_lev,
    )

    saved_paths: Optional[Tuple[Path, Path]] = None
    if args.out_dir:
        saved_paths = _archive_report(report, args.out_dir)

    if args.as_json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    elif args.as_md:
        print(format_markdown_report(report))
    elif args.tg_html:
        print(format_telegram_html(report))
    else:
        _print_report(report)

    if saved_paths is not None:
        stream = sys.stderr if (args.as_json or args.tg_html or args.as_md) else sys.stdout
        print(f"Archived: {saved_paths[0]} | {saved_paths[1]}", file=stream)

    if args.send_telegram:
        ok, detail = send_telegram_html(format_telegram_html(report))
        if not ok:
            print(f"Telegram delivery failed: {detail}", file=sys.stderr)
            return 1

    if args.strict_exit and (report.get("scorecard") or {}).get("verdict") == "NO_GO":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
