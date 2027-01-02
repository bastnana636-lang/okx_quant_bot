"""Tests for automated weekly parity & 30-day Go/No-Go acceptance scorecard."""

from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path

import pytest

from nabot.storage.db import LedgerDB, TradeFillRow
from scripts.audit_live_parity import (
    build_parity_report,
    format_markdown_report,
    format_telegram_html,
    main as audit_main,
)


def _seed_trades_and_tca(
    ledger: LedgerDB,
    *,
    now_s: float,
    count: int = 8,
    slippage_bps: float = 1.2,
    maker_every: int = 2,
    fee_per_fill_usd: float = 0.03,
    notional_per_fill: float = 100.0,
) -> None:
    with ledger.session() as sess:
        for i in range(count):
            ts_ms = int((now_s - (count - i) * 3600) * 1000)
            cid = f"cid-{i}"
            is_maker = (i % maker_every == 0)
            ledger.record_execution_tca(
                client_order_id=cid,
                trading_pair="BTC-USDT",
                side="BUY" if i % 2 == 0 else "SELL",
                intended_order_type="LIMIT_MAKER",
                final_order_type="LIMIT_MAKER" if is_maker else "MARKET",
                signal_mid_price=50000.0,
                requested_qty=0.002,
                filled_qty=0.002,
                notional_usd=notional_per_fill,
                order_price=50000.0,
                avg_fill_price=50005.0,
                fee_usd=fee_per_fill_usd,
                slippage_bps=slippage_bps,
                maker_filled=1 if is_maker else 0,
                maker_timed_out=0 if is_maker else 1,
                latency_ms=120.0,
                timestamp_s=now_s - (count - i) * 3600,
            )
            sess.add(
                TradeFillRow(
                    config_file_path="conf_okx_multi.yml",
                    strategy="nabot",
                    market="okx_perpetual",
                    symbol="BTC-USDT",
                    base_asset="BTC",
                    quote_asset="USDT",
                    timestamp=ts_ms,
                    order_id=cid,
                    trade_type="BUY" if i % 2 == 0 else "SELL",
                    order_type="LIMIT_MAKER" if is_maker else "MARKET",
                    price=50000.0,
                    amount=notional_per_fill / 50000.0,
                    leverage=1,
                    trade_fee=json.dumps({"percent": None, "flat_fees": []}),
                    trade_fee_in_quote=fee_per_fill_usd,
                    exchange_trade_id=f"ex-{i}",
                    position="OPEN",
                )
            )
        sess.commit()


def test_acceptance_hold_warmup_on_short_history(tmp_path: Path):
    db_file = tmp_path / "warmup.sqlite"
    ledger = LedgerDB(db_path=db_file)
    now_s = time.time()
    h0 = (int(now_s) // 3600 - 2) * 3600
    h1 = h0 + 3600
    ledger.record_equity_snapshot(hour_ts_s=h0, equity_usd=110.0, available_usdt=80.0, gross_lev=1.2)
    ledger.record_equity_snapshot(hour_ts_s=h1, equity_usd=110.5, available_usdt=80.5, gross_lev=1.3)
    ledger.close()

    report = build_parity_report(str(db_file), days=30.0, mode="acceptance")
    sc = report["scorecard"]
    assert sc["verdict"] == "HOLD_WARMUP"
    assert "sample_duration" in sc["warmup_ids"]
    assert "execution_slippage" in sc["warmup_ids"]


def test_acceptance_go_on_healthy_30d_ledger(tmp_path: Path):
    db_file = tmp_path / "healthy_30d.sqlite"
    ledger = LedgerDB(db_path=db_file)
    now_s = time.time()
    start_h = (int(now_s) // 3600 - 700) * 3600

    for i in range(700):
        h = start_h + i * 3600
        eq = 110.0 + i * 0.02
        ledger.record_equity_snapshot(
            hour_ts_s=h,
            equity_usd=eq,
            available_usdt=eq * 0.6,
            gross_lev=1.5 + (i % 5) * 0.1,
            vol_scale=0.9,
        )
        if i < 250:
            ledger.record_sleeve_attribution(
                hour_ts_s=h,
                sleeve="xsec_crowd",
                gross_usd=100.0,
                net_usd=10.0,
                hourly_pnl_usd=0.05,
                hourly_ret=0.0005,
                cum_pnl_usd=(i + 1) * 0.05,
            )
            ledger.record_sleeve_attribution(
                hour_ts_s=h,
                sleeve="erc_shadow",
                gross_usd=100.0,
                net_usd=10.0,
                hourly_pnl_usd=0.06,
                hourly_ret=0.0006,
                cum_pnl_usd=(i + 1) * 0.06,
            )

    _seed_trades_and_tca(
        ledger,
        now_s=now_s,
        count=10,
        slippage_bps=1.2,
        maker_every=2,
        fee_per_fill_usd=0.03,
        notional_per_fill=100.0,
    )
    ledger.close()

    report = build_parity_report(str(db_file), days=30.0, mode="acceptance")
    assert report["equity"]["hours"] == 700
    assert report["equity"]["snapshot_coverage_pct"] == pytest.approx(100.0)
    assert report["equity"]["max_gap_hours"] == 0
    assert report["ledger_activity"]["effective_fee_bps"] == pytest.approx(3.0)
    assert report["scorecard"]["verdict"] == "GO"
    assert report["scorecard"]["failed_ids"] == []
    assert report["scorecard"]["warn_ids"] == []


def test_no_go_and_strict_exit_and_archiving(tmp_path: Path, capsys):
    db_file = tmp_path / "failing.sqlite"
    ledger = LedgerDB(db_path=db_file)
    now_s = time.time()
    base_h = (int(now_s) // 3600 - 150) * 3600

    # Inject a 24h snapshot gap and a >20% drawdown + leverage breach.
    hours = list(range(0, 60)) + list(range(85, 145))
    for i in hours:
        h = base_h + i * 3600
        eq = 120.0 if i < 60 else 90.0
        ledger.record_equity_snapshot(
            hour_ts_s=h,
            equity_usd=eq,
            available_usdt=eq * 0.5,
            gross_lev=4.2 if i == 90 else 1.5,
            vol_scale=0.8,
        )

    _seed_trades_and_tca(
        ledger,
        now_s=now_s,
        count=8,
        slippage_bps=7.5,
        maker_every=10,  # 12.5% maker fill rate (< 25%)
        fee_per_fill_usd=0.08,  # 8 bps (> 6 bps)
        notional_per_fill=100.0,
    )
    ledger.close()

    out_dir = tmp_path / "reports"
    rc = audit_main(
        [
            "--db",
            str(db_file),
            "--mode",
            "weekly",
            "--days",
            "7",
            "--out-dir",
            str(out_dir),
            "--telegram-html",
            "--strict-exit",
        ]
    )
    assert rc == 2
    captured = capsys.readouterr()
    assert "NO_GO" in captured.out
    assert "max_drawdown" in captured.out

    md_files = list(out_dir.glob("*.md"))
    json_files = list(out_dir.glob("*.json"))
    assert len(md_files) == 1
    assert len(json_files) == 1
    payload = json.loads(json_files[0].read_text(encoding="utf-8"))
    assert payload["scorecard"]["verdict"] == "NO_GO"
    assert set(
        ["snapshot_continuity", "max_drawdown", "leverage_discipline", "execution_slippage", "maker_fill_rate", "effective_fee_bps"]
    ).issubset(set(payload["scorecard"]["failed_ids"]))
    md_text = md_files[0].read_text(encoding="utf-8")
    assert "## Acceptance Scorecard" in md_text
    assert "`NO_GO`" in md_text


def test_log_anomaly_scanner_and_missing_log(tmp_path: Path):
    db_file = tmp_path / "logtest.sqlite"
    ledger = LedgerDB(db_path=db_file)
    now_s = time.time()
    h0 = (int(now_s) // 3600 - 1) * 3600
    ledger.record_equity_snapshot(hour_ts_s=h0, equity_usd=100.0, available_usdt=80.0, gross_lev=1.0)
    ledger.close()

    # Missing log file is gracefully ignored.
    rep_missing = build_parity_report(str(db_file), days=7.0, log_file=str(tmp_path / "nope.log"))
    assert rep_missing["log_anomalies"] is None

    # Present log file counts recent ERROR/CRITICAL/DRAWDOWN_HALT and skips stale lines.
    now_dt = dt.datetime.now()
    old_dt = now_dt - dt.timedelta(days=30)
    log_file = tmp_path / "bot.log"
    log_file.write_text(
        "\n".join(
            [
                f"{old_dt.strftime('%Y-%m-%d %H:%M:%S')} | CRITICAL | old crash ignored",
                f"{now_dt.strftime('%Y-%m-%d %H:%M:%S')} | INFO | heartbeat ok",
                f"{now_dt.strftime('%Y-%m-%d %H:%M:%S')} | ERROR | ws reconnect timeout",
                f"{now_dt.strftime('%Y-%m-%d %H:%M:%S')} | CRITICAL | DRAWDOWN_HALT triggered",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rep = build_parity_report(str(db_file), days=7.0, mode="weekly", log_file=str(log_file))
    anom = rep["log_anomalies"]
    assert anom is not None
    assert anom["errors"] == 1
    assert anom["critical"] == 1
    assert anom["drawdown_halts"] == 1
    assert rep["scorecard"]["verdict"] == "NO_GO"
    assert "runtime_errors" in rep["scorecard"]["failed_ids"]

    md = format_markdown_report(rep)
    assert "## Log Health" in md
    tg = format_telegram_html(rep)
    assert "NO_GO" in tg
